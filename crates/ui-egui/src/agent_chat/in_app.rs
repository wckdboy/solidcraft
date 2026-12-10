//! SolidCraft's MCP server run inside the app, for an API agent where `solidcraft-cli` can't be
//! started (iPadOS can't start programs). It is the server `solidcraft-cli mcp --connect` runs,
//! with the same tools and folder limits, but its tool calls go straight to the chat's own
//! endpoint channel instead of over the loopback port: they pass the same gate, limits and
//! approvals ([`super::pump_tools`]), and nothing listens on the network.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender};
use std::time::Duration;

use serde_json::{Value, json};

use super::process::AgentProcess;
use super::transport::FromAgent;
use crate::ControlRequest;

/// How long one call may wait for the window: as long as the chat's own endpoint lets a request
/// wait (a person may be deciding on it).
const WAIT: Duration = Duration::from_secs(3600);

/// Tool calls answered by this window through the chat's endpoint channel.
pub struct InAppBackend {
    tools: Sender<ControlRequest>,
    wake: Arc<dyn Fn() + Send + Sync>,
}

impl InAppBackend {
    pub fn new(tools: Sender<ControlRequest>, wake: Arc<dyn Fn() + Send + Sync>) -> Self {
        Self { tools, wake }
    }
}

impl solidcraft_mcp::Backend for InAppBackend {
    fn call(&mut self, method: &str, params: Value) -> Result<Value, String> {
        let mut params = params;
        // The window confines the files this request reaches to the agent's folders, as for a
        // request on the loopback port (solidcraft_mcp::Remote does the same).
        if let (Some(scope), Some(o)) = (solidcraft_engine::io::vfs::current_scope(), params.as_object_mut()) {
            o.insert("allow_paths".into(), json!(scope.roots().iter().map(|r| r.to_string_lossy()).collect::<Vec<_>>()));
        }
        let (req, reply) = ControlRequest::new(method, params);
        self.tools.send(req).map_err(|_| "the SolidCraft window closed".to_string())?;
        (self.wake)();
        let v = reply.recv_timeout(WAIT).map_err(|_| format!("`{method}` got no answer from the SolidCraft window"))?;
        if v.get("ok").and_then(Value::as_bool) == Some(true) {
            Ok(v.get("result").cloned().unwrap_or(Value::Null))
        } else {
            Err(v.get("error").and_then(Value::as_str).unwrap_or("error").to_string())
        }
    }
    fn has_ui(&self) -> bool {
        true
    }
    fn describe(&self) -> String {
        // The skills tell a bridged session from a headless one by "connected to the SolidCraft app".
        "connected to the SolidCraft app in this window (the user watches the viewport)".into()
    }
}

/// The MCP server on a thread, talking JSON-RPC lines like the `solidcraft-cli mcp` program would.
pub fn start(tools: Sender<ControlRequest>, wake: Arc<dyn Fn() + Send + Sync>) -> AgentProcess {
    AgentProcess::in_thread(move |lines: Receiver<String>, out: Sender<FromAgent>| {
        let backend = InAppBackend::new(tools, wake.clone());
        let mut server = solidcraft_mcp::Server::new(Box::new(backend)).with_path_scope(Some(solidcraft_mcp::agent_scope(Vec::new())));
        for line in lines {
            if let Some(reply) = server.handle_line(&line) {
                if out.send(FromAgent::Line(reply)).is_err() {
                    return;
                }
                wake();
            }
        }
    })
}

/// MCP-over-ACP (ACP RFD `mcp-over-acp`): SolidCraft's tools offered to a remote agent over its own
/// ACP connection. Each `mcp/message` request from the agent is handed to the server here and its
/// MCP outcome goes back in the request's result as the RFD carries it: `{"result": …}`, or
/// `{"error": …}` for an MCP error.
pub struct AcpTools {
    pub server_id: String,
    server: AgentProcess,
    next: u64,
    /// Our id for a request in the server → the agent's outer request id.
    waiting: HashMap<u64, Value>,
}

/// ACP's code for a server registration that isn't there (RFD `mcp-over-acp`).
pub const UNKNOWN_SERVER: i64 = -32002;

impl AcpTools {
    pub fn start(tools: Sender<ControlRequest>, wake: Arc<dyn Fn() + Send + Sync>, server_id: String) -> AcpTools {
        let server = start(tools, wake);
        // The RFD has no MCP handshake: the agent sends tool requests straight away. The server
        // here wants one, so it gets it before anything else (its reply is skipped: id 0).
        server.send(&json!({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
            "protocolVersion": solidcraft_mcp::PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "acp", "version": "1"}
        }}));
        server.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
        AcpTools { server_id, server, next: 0, waiting: HashMap::new() }
    }

    /// One `mcp/message` from the agent. A malformed one, or one for another server, is answered
    /// at once (returned); a request otherwise waits for the server ([`Self::poll`]).
    pub fn message(&mut self, rpc: Option<Value>, params: &Value) -> Option<Value> {
        let field = |k: &str| params.get(k).and_then(Value::as_str);
        let error = |rpc: Option<Value>, code: i64, m: &str| rpc.map(|id| super::acp::reply_error(id, code, m));
        if field("serverId") != Some(self.server_id.as_str()) {
            return error(rpc, UNKNOWN_SERVER, "no such MCP server on this connection");
        }
        let Some(method) = field("method") else { return error(rpc, super::acp::INVALID_PARAMS, "mcp/message needs a method") };
        let inner = params.get("params").cloned().filter(|p| !p.is_null()).unwrap_or(json!({}));
        match rpc {
            Some(rpc) => {
                self.next += 1;
                self.waiting.insert(self.next, rpc);
                self.server.send(&json!({"jsonrpc": "2.0", "id": self.next, "method": method, "params": inner}));
            }
            None => self.server.send(&json!({"jsonrpc": "2.0", "method": method, "params": inner})),
        }
        None
    }

    /// Replies to send to the agent for requests the server has answered.
    pub fn poll(&mut self) -> Vec<Value> {
        let mut out = Vec::new();
        while let Ok(FromAgent::Line(line)) = self.server.from_agent.try_recv() {
            let Ok(v) = serde_json::from_str::<Value>(line.trim()) else { continue };
            let Some(rpc) = v.get("id").and_then(Value::as_u64).and_then(|id| self.waiting.remove(&id)) else { continue };
            // The RFD's carrier: the MCP outcome inside the ACP result, `{result}` or `{error}`.
            let outcome = match v.get("error") {
                Some(e) => json!({"error": e}),
                None => json!({"result": v.get("result").cloned().unwrap_or(json!({}))}),
            };
            out.push(super::acp::reply(rpc, outcome));
        }
        out
    }

    pub fn shutdown(&mut self) {
        self.server.shutdown(false);
    }
}
