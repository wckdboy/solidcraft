//! SolidCraft's MCP server run inside the app, for an API agent where `solidcraft-cli` can't be
//! started (iPadOS can't start programs). It is the server `solidcraft-cli mcp --connect` runs,
//! with the same tools and folder limits, but its tool calls go straight to the chat's own
//! endpoint channel instead of over the loopback port: they pass the same gate, limits and
//! approvals ([`super::pump_tools`]), and nothing listens on the network.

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
