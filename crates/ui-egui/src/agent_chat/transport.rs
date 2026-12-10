//! The pipe an ACP conversation runs over (desktop and iPad; not the web build). The ACP client
//! (`acp_client.rs`) speaks the same JSON-RPC messages whatever carries them:
//!
//! - a child process's stdin and stdout, one message per line (`process.rs`), for the agents
//!   installed on this computer;
//! - a WebSocket, one message per text frame (`ws.rs`), for a remote agent (another computer, a
//!   server), and on devices that can't start programs (iPad).
//!
//! A transport only moves text: it never looks inside a message, and everything it hands over is
//! hostile input that `acp::parse` reads with care.

use std::sync::mpsc::Receiver;

use serde_json::Value;

/// What arrives from the agent.
pub enum FromAgent {
    /// One message (a line of stdout, or a line of a text frame).
    Line(String),
    /// The agent is gone (its stdout closed, or the connection ended): its last error output, or
    /// why the connection ended, for the panel.
    Exited(Vec<String>),
}

/// A connection to an ACP agent. Sending never blocks the frame: messages are queued for a
/// thread of the transport's own, and replies arrive on [`Transport::incoming`].
pub trait Transport {
    /// Queue one message for the agent.
    fn send(&self, msg: &Value);
    /// Messages from the agent, then one [`FromAgent::Exited`] when it is gone.
    fn incoming(&self) -> &Receiver<FromAgent>;
    /// The agent's process, when it is one on this computer.
    fn pid(&self) -> Option<u32> {
        None
    }
    /// End it (and, for a process, everything it started). `wait`: block until done (quitting).
    fn shutdown(&mut self, wait: bool);
}
