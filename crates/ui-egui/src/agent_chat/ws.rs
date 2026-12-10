//! A remote ACP agent over a WebSocket (desktop and iPad; not the web build): the same JSON-RPC
//! messages a local agent reads on stdin and writes on stdout, one per text frame (docs/agent-chat.md,
//! "Remote agent").
//!
//! One thread owns the socket: it connects (DNS, TCP, TLS for `wss://`, the WebSocket handshake
//! with the optional bearer token), then alternates between writing what was queued and reading
//! with a short timeout, so neither direction waits on the other and the frame never waits on
//! the network. TLS is rustls with the operating system's certificate checks (the same stack the
//! app's update check and API agents use). The token is sent only in the handshake's
//! `Authorization` header, only over `wss://` or to this computer, and never appears in an error.
//!
//! Hostile input: a frame or message over [`MAX_MESSAGE`] ends the connection; binary frames are
//! ignored; a text frame may hold several messages, one per line; nothing here panics.

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::time::{Duration, Instant};

use serde_json::Value;
use tungstenite::protocol::WebSocketConfig;
use tungstenite::{Message, WebSocket};

use super::agents::WsEndpoint;
use super::transport::{FromAgent, Transport};

/// Largest message (and frame) taken from the agent, as for a local agent's line.
pub const MAX_MESSAGE: usize = 8 << 20;
/// Longest token sent.
const MAX_TOKEN: usize = 8192;
/// How long connecting and the handshake may take.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(15);
/// How long a read waits before the queue of messages to send is looked at again.
const POLL: Duration = Duration::from_millis(25);
/// How long a closing connection waits for the agent's answer to the close.
const CLOSE_GRACE: Duration = Duration::from_millis(600);
/// Addresses tried for a host name.
const MAX_ADDRESSES: usize = 4;

/// The socket under the WebSocket: plain TCP (`ws://`) or TLS (`wss://`).
enum Stream {
    Plain(TcpStream),
    Tls(Box<rustls::StreamOwned<rustls::ClientConnection, TcpStream>>),
}

impl Read for Stream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Stream::Plain(s) => s.read(buf),
            Stream::Tls(s) => s.read(buf),
        }
    }
}

impl Write for Stream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Stream::Plain(s) => s.write(buf),
            Stream::Tls(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Stream::Plain(s) => s.flush(),
            Stream::Tls(s) => s.flush(),
        }
    }
}

/// A connection to a remote agent.
pub struct WsTransport {
    to_agent: Option<Sender<String>>,
    from_agent: Receiver<FromAgent>,
    /// Signalled (its sender dropped) when the socket's thread is done.
    done: Option<Receiver<()>>,
}

impl WsTransport {
    /// Check `endpoint` and `token` and start connecting in the background; messages sent
    /// meanwhile wait for the connection. A failure to connect arrives as [`FromAgent::Exited`]
    /// with the reason. `wake` is called whenever something arrives.
    pub fn connect(endpoint: &WsEndpoint, token: Option<&str>, wake: impl Fn() + Send + Sync + 'static) -> Result<WsTransport, String> {
        let auth = match token.map(str::trim).filter(|t| !t.is_empty()) {
            Some(t) => {
                if !endpoint.token_safe() {
                    return Err(crate::i18n::tr("ui.ai_token_needs_wss").to_string());
                }
                Some(bearer(t)?)
            }
            None => None,
        };
        let mut request = tungstenite::client::IntoClientRequest::into_client_request(endpoint.url.as_str())
            .map_err(|_| crate::i18n::tr("ui.ai_bad_ws_url").to_string())?;
        if let Some(value) = auth {
            request.headers_mut().insert(tungstenite::http::header::AUTHORIZATION, value);
        }
        let (to_agent, outgoing) = channel::<String>();
        let (tx, from_agent) = channel::<FromAgent>();
        let (done_tx, done) = channel::<()>();
        let endpoint = endpoint.clone();
        std::thread::Builder::new()
            .name("agent-chat-ws".into())
            .spawn(move || {
                let reason = match open(&endpoint, request) {
                    Ok(mut ws) => pump(&mut ws, &outgoing, &tx, &wake),
                    Err(e) => e,
                };
                let _ = tx.send(FromAgent::Exited(vec![reason]));
                wake();
                drop(done_tx);
            })
            .map_err(|e| e.to_string())?;
        Ok(WsTransport { to_agent: Some(to_agent), from_agent, done: Some(done) })
    }
}

/// The `Authorization` header for `token`, marked sensitive.
fn bearer(token: &str) -> Result<tungstenite::http::HeaderValue, String> {
    let bad = || crate::i18n::tr("ui.ai_bad_token").to_string();
    if token.len() > MAX_TOKEN {
        return Err(bad());
    }
    let mut value = tungstenite::http::HeaderValue::from_str(&format!("Bearer {token}")).map_err(|_| bad())?;
    value.set_sensitive(true);
    Ok(value)
}

impl Transport for WsTransport {
    fn send(&self, msg: &Value) {
        if let Some(t) = &self.to_agent {
            let _ = t.send(msg.to_string());
        }
    }

    fn incoming(&self) -> &Receiver<FromAgent> {
        &self.from_agent
    }

    fn shutdown(&mut self, wait: bool) {
        // The socket's thread sees the queue close, says goodbye (a close frame) and ends.
        self.to_agent = None;
        if let Some(done) = self.done.take()
            && wait
        {
            let _ = done.recv_timeout(CLOSE_GRACE + Duration::from_millis(400));
        }
    }
}

impl Drop for WsTransport {
    fn drop(&mut self) {
        self.shutdown(false);
    }
}

/// Connect, TLS and handshake. The error says why, in words for the panel.
fn open(endpoint: &WsEndpoint, request: tungstenite::handshake::client::Request) -> Result<WebSocket<Stream>, String> {
    // Messages name the host and port only: the path or query may carry a secret.
    let at = endpoint.place();
    let addrs: Vec<_> = (endpoint.host.as_str(), endpoint.port).to_socket_addrs().map_err(|e| format!("{at}: {e}"))?.take(MAX_ADDRESSES).collect();
    let mut last = format!("{at}: no address");
    let mut tcp = None;
    for a in addrs {
        match TcpStream::connect_timeout(&a, CONNECT_TIMEOUT) {
            Ok(s) => {
                tcp = Some(s);
                break;
            }
            Err(e) => last = format!("{at}: {e}"),
        }
    }
    let tcp = tcp.ok_or(last)?;
    let _ = tcp.set_nodelay(true);
    tcp.set_read_timeout(Some(HANDSHAKE_TIMEOUT)).map_err(|e| format!("{at}: {e}"))?;
    tcp.set_write_timeout(Some(HANDSHAKE_TIMEOUT)).map_err(|e| format!("{at}: {e}"))?;
    let stream = if endpoint.tls {
        let config = tls_config().map_err(|e| format!("{at}: TLS: {e}"))?;
        let name = rustls::pki_types::ServerName::try_from(endpoint.host.clone()).map_err(|e| format!("{at}: {e}"))?;
        let conn = rustls::ClientConnection::new(config, name).map_err(|e| format!("{at}: TLS: {e}"))?;
        Stream::Tls(Box::new(rustls::StreamOwned::new(conn, tcp)))
    } else {
        Stream::Plain(tcp)
    };
    let config = WebSocketConfig::default().max_message_size(Some(MAX_MESSAGE)).max_frame_size(Some(MAX_MESSAGE));
    let (mut ws, _response) = tungstenite::client::client_with_config(request, stream, Some(config)).map_err(|e| handshake_error(&at, e))?;
    // From now on a read gives up after `POLL`, so queued messages go out promptly.
    let sock = match ws.get_mut() {
        Stream::Plain(s) => &*s,
        Stream::Tls(s) => s.get_ref(),
    };
    sock.set_read_timeout(Some(POLL)).map_err(|e| format!("{at}: {e}"))?;
    Ok(ws)
}

/// rustls with the operating system's certificate checks (Keychain/Security on Apple systems,
/// the certificate store on Windows, the system roots elsewhere) and the ring provider.
fn tls_config() -> Result<Arc<rustls::ClientConfig>, rustls::Error> {
    use rustls_platform_verifier::BuilderVerifierExt;
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let config =
        rustls::ClientConfig::builder_with_provider(provider).with_safe_default_protocol_versions()?.with_platform_verifier()?.with_no_client_auth();
    Ok(Arc::new(config))
}

fn handshake_error<S: tungstenite::handshake::HandshakeRole>(at: &str, e: tungstenite::HandshakeError<S>) -> String {
    match e {
        tungstenite::HandshakeError::Interrupted(_) => format!("{at}: {}", crate::i18n::tr("ui.ai_no_answer")),
        tungstenite::HandshakeError::Failure(tungstenite::Error::Http(r)) => {
            let status = r.status().as_u16();
            if matches!(status, 401 | 403) {
                crate::i18n::format("ui.ai_remote_refused", &[("place", at), ("status", &status.to_string())])
            } else {
                crate::i18n::format("ui.ai_remote_not_ws", &[("place", at), ("status", &status.to_string())])
            }
        }
        tungstenite::HandshakeError::Failure(e) => format!("{at}: {e}"),
    }
}

/// A read or write that only timed out: try again later.
fn timed_out(e: &tungstenite::Error) -> bool {
    matches!(e, tungstenite::Error::Io(io) if matches!(io.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut))
}

/// Move messages both ways until either side ends; why it ended.
fn pump(ws: &mut WebSocket<Stream>, outgoing: &Receiver<String>, tx: &Sender<FromAgent>, wake: &(impl Fn() + ?Sized)) -> String {
    loop {
        // What the client queued.
        loop {
            match outgoing.try_recv() {
                Ok(text) => {
                    if let Err(e) = ws.write(Message::text(text))
                        && !timed_out(&e)
                    {
                        return e.to_string();
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    close(ws);
                    return crate::i18n::tr("ui.ai_remote_closed").to_string();
                }
            }
        }
        if let Err(e) = ws.flush()
            && !timed_out(&e)
        {
            return e.to_string();
        }
        match ws.read() {
            Ok(Message::Text(text)) => {
                let mut sent = false;
                for line in text.as_str().split('\n').map(str::trim).filter(|l| !l.is_empty()) {
                    if tx.send(FromAgent::Line(line.to_string())).is_err() {
                        close(ws);
                        return crate::i18n::tr("ui.ai_remote_closed").to_string();
                    }
                    sent = true;
                }
                if sent {
                    wake();
                }
            }
            // ACP is text: binary frames, pings and pongs carry nothing for the chat (pings are
            // answered by the library).
            Ok(Message::Binary(_) | Message::Ping(_) | Message::Pong(_) | Message::Frame(_)) => {}
            Ok(Message::Close(frame)) => {
                let _ = ws.flush();
                let why = frame.map(|f| f.reason.as_str().chars().take(200).collect::<String>()).filter(|r| !r.is_empty());
                return match why {
                    Some(r) => format!("{}: {r}", crate::i18n::tr("ui.ai_remote_closed")),
                    None => crate::i18n::tr("ui.ai_remote_closed").to_string(),
                };
            }
            Err(e) if timed_out(&e) => {}
            Err(tungstenite::Error::ConnectionClosed | tungstenite::Error::AlreadyClosed) => {
                return crate::i18n::tr("ui.ai_remote_closed").to_string();
            }
            Err(tungstenite::Error::Capacity(_)) => {
                // The oversized frame is still half read: reading again would trip the library's
                // own buffer checks, so only a close frame goes out.
                let _ = ws.close(None);
                let _ = ws.flush();
                return crate::i18n::tr("ui.ai_remote_too_big").to_string();
            }
            Err(e) => return e.to_string(),
        }
    }
}

/// Say goodbye: a close frame, then a short wait for the agent's answer.
fn close(ws: &mut WebSocket<Stream>) {
    if ws.close(None).is_err() {
        return;
    }
    let start = Instant::now();
    while start.elapsed() < CLOSE_GRACE {
        match ws.read() {
            Err(e) if timed_out(&e) => {
                let _ = ws.flush();
            }
            Ok(_) => {}
            Err(_) => return,
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::agent_chat::agents::parse_ws_url;
    use std::net::TcpListener;

    const LIMIT: Duration = Duration::from_secs(20);

    /// A server handshake that notes the client's `Authorization` header.
    pub(in crate::agent_chat) struct NoteAuth(pub Arc<std::sync::Mutex<Option<String>>>);

    impl tungstenite::handshake::server::Callback for NoteAuth {
        fn on_request(
            self,
            req: &tungstenite::handshake::server::Request,
            resp: tungstenite::handshake::server::Response,
        ) -> Result<tungstenite::handshake::server::Response, tungstenite::handshake::server::ErrorResponse> {
            if let Ok(mut seen) = self.0.lock() {
                *seen = req.headers().get("authorization").and_then(|v| v.to_str().ok()).map(str::to_string);
            }
            Ok(resp)
        }
    }

    /// A server handshake that refuses with 401.
    struct Refuse;

    impl tungstenite::handshake::server::Callback for Refuse {
        fn on_request(
            self,
            _: &tungstenite::handshake::server::Request,
            _: tungstenite::handshake::server::Response,
        ) -> Result<tungstenite::handshake::server::Response, tungstenite::handshake::server::ErrorResponse> {
            let mut r = tungstenite::handshake::server::ErrorResponse::new(Some("no".into()));
            *r.status_mut() = tungstenite::http::StatusCode::UNAUTHORIZED;
            Err(r)
        }
    }

    /// A one-connection WebSocket server on this computer: `handler` gets the accepted socket.
    fn serve(handler: impl FnOnce(WebSocket<TcpStream>) + Send + 'static) -> WsEndpoint {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            if let Ok((stream, _)) = listener.accept()
                && let Ok(ws) = tungstenite::accept(stream)
            {
                handler(ws);
            }
        });
        parse_ws_url(&format!("ws://127.0.0.1:{port}/acp")).unwrap()
    }

    /// Everything delivered until the connection ends: the lines, and why it ended.
    fn drain(t: &WsTransport) -> (Vec<String>, Vec<String>) {
        let mut lines = Vec::new();
        loop {
            match t.incoming().recv_timeout(LIMIT).expect("the connection neither delivered nor ended") {
                FromAgent::Line(l) => lines.push(l),
                FromAgent::Exited(why) => return (lines, why),
            }
        }
    }

    #[test]
    fn messages_go_both_ways_and_a_frame_may_hold_several() {
        let ep = serve(|mut ws| {
            let got = ws.read().unwrap();
            let Message::Text(t) = got else { panic!("not text: {got:?}") };
            ws.send(Message::text(format!("{t}\n\n{{\"second\":true}}"))).unwrap();
            ws.send(Message::binary(vec![0u8, 159, 146, 150])).unwrap();
            ws.send(Message::text("{\"third\":1}")).unwrap();
            let _ = ws.close(None);
            while ws.read().is_ok() {}
        });
        let t = WsTransport::connect(&ep, None, || {}).unwrap();
        t.send(&serde_json::json!({"first": 1}));
        let (lines, why) = drain(&t);
        assert_eq!(lines, ["{\"first\":1}", "{\"second\":true}", "{\"third\":1}"], "binary frames are skipped");
        assert_eq!(why.len(), 1);
    }

    #[test]
    fn the_token_goes_in_the_handshake_only() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let seen = Arc::new(std::sync::Mutex::new(None));
            let mut ws = tungstenite::accept_hdr(stream, NoteAuth(seen.clone())).unwrap();
            let _ = tx.send(seen.lock().unwrap().clone());
            let _ = ws.close(None);
            while ws.read().is_ok() {}
        });
        let ep = parse_ws_url(&format!("ws://localhost:{port}/")).unwrap();
        let t = WsTransport::connect(&ep, Some(" s3cret "), || {}).unwrap();
        assert_eq!(rx.recv_timeout(LIMIT).unwrap().as_deref(), Some("Bearer s3cret"));
        let (_, why) = drain(&t);
        assert!(!why.concat().contains("s3cret"));
    }

    #[test]
    fn a_token_never_goes_over_plain_ws_to_another_computer() {
        let ep = parse_ws_url("ws://agent.example.com/acp").unwrap();
        assert!(WsTransport::connect(&ep, Some("s3cret"), || {}).is_err());
        assert!(WsTransport::connect(&ep, Some("bad\ntoken"), || {}).is_err());
        let local = parse_ws_url("ws://127.0.0.1:9/acp").unwrap();
        let err = WsTransport::connect(&local, Some("bad\r\ntoken"), || {}).err().unwrap_or_default();
        assert!(!err.contains("bad"), "the token is not echoed: {err}");
        assert!(WsTransport::connect(&local, Some(&"x".repeat(MAX_TOKEN + 1)), || {}).is_err());
    }

    #[test]
    fn a_refused_handshake_says_so() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let _ = tungstenite::accept_hdr(stream, Refuse);
        });
        let ep = parse_ws_url(&format!("ws://127.0.0.1:{port}/a?token=hidden")).unwrap();
        let t = WsTransport::connect(&ep, None, || {}).unwrap();
        let (lines, why) = drain(&t);
        assert!(lines.is_empty());
        let why = why.concat();
        assert!(why.contains("401"), "{why}");
        assert!(!why.contains("hidden"), "the query is not shown: {why}");
    }

    #[test]
    fn nothing_listening_ends_the_connection_with_a_reason() {
        let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let ep = parse_ws_url(&format!("ws://127.0.0.1:{port}")).unwrap();
        let t = WsTransport::connect(&ep, None, || {}).unwrap();
        t.send(&serde_json::json!({"queued": true}));
        let (lines, why) = drain(&t);
        assert!(lines.is_empty() && !why.concat().is_empty());
    }

    #[test]
    fn wss_to_a_plain_server_fails_cleanly() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                let _ = s.write_all(b"HTTP/1.1 400 Bad Request\r\n\r\nnot tls");
            }
        });
        let ep = parse_ws_url(&format!("wss://localhost:{port}")).unwrap();
        let t = WsTransport::connect(&ep, Some("tok"), || {}).unwrap();
        let (lines, why) = drain(&t);
        assert!(lines.is_empty() && !why.concat().is_empty());
    }

    #[test]
    fn an_oversized_message_ends_the_connection() {
        let ep = serve(|mut ws| {
            let _ = ws.send(Message::text("{\"before\":1}"));
            let _ = ws.send(Message::text("x".repeat(MAX_MESSAGE + 16)));
            while ws.read().is_ok() {}
        });
        let t = WsTransport::connect(&ep, None, || {}).unwrap();
        let (lines, why) = drain(&t);
        assert_eq!(lines, ["{\"before\":1}"]);
        assert_eq!(why, [crate::i18n::tr("ui.ai_remote_too_big")]);
    }

    /// A socket that writes in small pieces with pauses longer than the client's read timeout, so
    /// a frame arrives across many timed-out reads.
    struct Slow(TcpStream);

    impl Read for Slow {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.0.read(buf)
        }
    }

    impl Write for Slow {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let n = buf.len().min(256 << 10);
            self.0.write_all(buf.get(..n).unwrap_or_default())?;
            self.0.flush()?;
            std::thread::sleep(POLL * 3);
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.0.flush()
        }
    }

    #[test]
    fn a_large_message_arriving_across_timeouts_comes_whole() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let big = format!("{{\"big\":\"{}\"}}", "y".repeat(3 << 20));
        let sent = big.clone();
        std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut ws = tungstenite::accept(Slow(stream)).unwrap();
            ws.send(Message::text(sent)).unwrap();
            ws.send(Message::text("{\"after\":1}")).unwrap();
            let _ = ws.close(None);
            while ws.read().is_ok() {}
        });
        let ep = parse_ws_url(&format!("ws://127.0.0.1:{port}")).unwrap();
        let t = WsTransport::connect(&ep, None, || {}).unwrap();
        let (lines, _) = drain(&t);
        assert_eq!(lines.len(), 2);
        assert!(lines.first() == Some(&big), "the large message arrived whole");
    }

    #[test]
    fn a_server_dropping_mid_stream_ends_the_connection() {
        let ep = serve(|mut ws| {
            let _ = ws.send(Message::text("{\"partial\":"));
            let _ = ws.send(Message::text("{\"ok\":1}"));
            // Gone without a close frame.
            drop(ws);
        });
        let t = WsTransport::connect(&ep, None, || {}).unwrap();
        let (lines, why) = drain(&t);
        assert_eq!(lines, ["{\"partial\":", "{\"ok\":1}"], "malformed text is handed on for the parser to drop");
        assert!(!why.concat().is_empty());
    }

    #[test]
    fn shutting_down_closes_the_socket() {
        let (tx, rx) = channel();
        let ep = serve(move |mut ws| {
            let closed = loop {
                match ws.read() {
                    Ok(Message::Close(_)) => break true,
                    Ok(_) => {}
                    Err(_) => break false,
                }
            };
            let _ = tx.send(closed);
        });
        let mut t = WsTransport::connect(&ep, None, || {}).unwrap();
        t.send(&serde_json::json!({"hello": 1}));
        std::thread::sleep(Duration::from_millis(200));
        t.shutdown(true);
        assert_eq!(rx.recv_timeout(LIMIT), Ok(true), "the agent got a close frame");
    }
}
