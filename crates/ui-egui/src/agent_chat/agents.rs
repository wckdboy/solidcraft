//! The agents the chat can use: the installed ones it finds by itself (Claude Code, Codex,
//! Antigravity, OpenCode, …) and the ones the user adds (another ACP command, an ACP agent
//! reached over a WebSocket, or an OpenAI-compatible endpoint such as Ollama, LM Studio or
//! OpenAI). Also the permission modes.
//! Preferences only: no design data, no keys (those are in the system keychain).

use serde::{Deserialize, Serialize};

/// How much the agent may do without asking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// Every change to the design, file and destructive action asks first.
    Ask,
    /// Modelling commands run; files and destructive actions still ask (the default).
    #[default]
    Edits,
    /// Nothing asks (crash reports and the folder limits still hold).
    All,
}

impl Mode {
    pub const ALL: [Mode; 3] = [Mode::Ask, Mode::Edits, Mode::All];
    pub fn id(self) -> &'static str {
        match self {
            Mode::Ask => "ask",
            Mode::Edits => "edits",
            Mode::All => "all",
        }
    }
    pub fn parse(s: &str) -> Option<Mode> {
        Mode::ALL.into_iter().find(|m| m.id() == s)
    }
    pub fn label(self) -> &'static str {
        crate::i18n::tr(match self {
            Mode::Ask => "ui.ai_mode_ask",
            Mode::Edits => "ui.ai_mode_edits",
            Mode::All => "ui.ai_mode_all",
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// A program that speaks the Agent Client Protocol.
    #[default]
    Acp,
    /// An OpenAI-compatible chat completions endpoint.
    Api,
    /// An agent that speaks the Agent Client Protocol over a WebSocket (`ws://`, `wss://`).
    Remote,
}

/// Whether this platform can start agent programs. iPadOS (and Apple's other mobile systems)
/// can't: there only remote agents and model APIs work.
pub const CAN_START_PROGRAMS: bool = !cfg!(any(target_os = "ios", target_os = "tvos", target_os = "watchos", target_os = "visionos"));

/// An agent the user added.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AgentConfig {
    pub id: String,
    pub name: String,
    pub kind: Kind,
    /// ACP: the command line.
    pub command: String,
    /// API: the endpoint (`…/v1`) and model.
    pub base_url: String,
    pub model: String,
    /// API: a key is stored for it in the system keychain. Remote: a bearer token is.
    /// (Remote keeps its `ws(s)://` URL in `base_url`.)
    pub key: bool,
}

/// An agent as the picker and the switcher show it.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub id: String,
    pub name: String,
    pub kind: Kind,
    /// ACP: what to start.
    pub argv: Vec<String>,
    pub version: Option<String>,
    /// `signed_in`, `key`, `signed_out`, `unknown` (found agents), or empty.
    pub login: &'static str,
    /// Found installed (not added by the user).
    pub found: bool,
    pub base_url: String,
    pub model: String,
    pub key: bool,
}

impl Entry {
    fn from_config(c: &AgentConfig) -> Entry {
        Entry {
            id: c.id.clone(),
            name: if c.name.trim().is_empty() { c.id.clone() } else { c.name.clone() },
            kind: c.kind,
            argv: super::acp::split_command(&c.command),
            version: None,
            login: "",
            found: false,
            base_url: c.base_url.clone(),
            model: c.model.clone(),
            key: c.key,
        }
    }
    /// A short line under the name: the version, the model, or the command.
    pub fn detail(&self) -> String {
        match self.kind {
            Kind::Api => format!("{} · {}", self.model, self.base_url),
            Kind::Remote => self.base_url.clone(),
            Kind::Acp => match &self.version {
                Some(v) => v.clone(),
                None => super::panel::short_command(&self.argv.join(" ")),
            },
        }
    }
}

/// Every agent the chat can use: the installed ones found, then the ones the user added.
pub fn entries(app: &crate::SolveApp) -> Vec<Entry> {
    entries_for(app, CAN_START_PROGRAMS)
}

/// [`entries`], where `programs` says whether agent programs can be started here: without, the
/// ACP commands the user added are left out (they stay in the preferences).
pub fn entries_for(app: &crate::SolveApp, programs: bool) -> Vec<Entry> {
    let mut out = Vec::new();
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(d) = &app.agent_chat.detection {
        out.extend(d.found.iter().map(|f| Entry {
            id: f.id.to_string(),
            name: f.name.to_string(),
            kind: Kind::Acp,
            argv: f.argv.clone(),
            version: f.version.clone(),
            login: f.login.id(),
            found: true,
            base_url: String::new(),
            model: String::new(),
            key: false,
        }));
    }
    out.extend(app.preferences.agents.iter().filter(|a| programs || a.kind != Kind::Acp).map(Entry::from_config));
    out
}

/// The agent a conversation uses: the one picked in the panel, else the default, else the first.
pub fn current(app: &crate::SolveApp) -> Option<Entry> {
    let all = entries(app);
    let pick = |id: &str| all.iter().find(|e| e.id == id).cloned();
    app.agent_chat.agent_id.as_deref().and_then(pick).or_else(|| pick(&app.preferences.agent_default)).or_else(|| all.first().cloned())
}

/// The permission mode for an agent: its own, else the global one.
pub fn mode_for(p: &crate::prefs::Prefs, id: &str) -> Mode {
    p.agent_permissions.get(id).copied().unwrap_or(p.ai_permissions)
}

/// Whether `tool` is always allowed for `agent`.
pub fn always_allowed(p: &crate::prefs::Prefs, agent: &str, tool: &str) -> bool {
    p.agent_always_allow.get(agent).is_some_and(|t| t.iter().any(|x| x == tool))
}

/// Remember an "always allow" answer.
pub fn remember(p: &mut crate::prefs::Prefs, agent: &str, tool: &str) {
    let list = p.agent_always_allow.entry(agent.to_string()).or_default();
    if !list.iter().any(|x| x == tool) && list.len() < 500 {
        list.push(tool.chars().take(200).collect());
    }
}

/// A free id for a new agent: `prefix-1`, `prefix-2`, …
pub fn new_id(p: &crate::prefs::Prefs, prefix: &str) -> String {
    (1..).map(|n| format!("{prefix}-{n}")).find(|id| !p.agents.iter().any(|a| &a.id == id)).unwrap_or_else(|| prefix.to_string())
}

/// OpenAI-compatible endpoints people use: name, base URL, whether it needs a key.
pub const API_PRESETS: &[(&str, &str, bool)] = &[
    ("Ollama", "http://localhost:11434/v1", false),
    ("LM Studio", "http://localhost:1234/v1", false),
    ("OpenAI", "https://api.openai.com/v1", true),
];

/// Whether a key may be sent to `url`: only over HTTPS, or to this computer.
pub fn key_safe_for(url: &str) -> bool {
    let u = url.trim().to_ascii_lowercase();
    if u.starts_with("https://") {
        return true;
    }
    let Some(rest) = u.strip_prefix("http://") else { return false };
    let host = rest.split(['/', '?']).next().unwrap_or("");
    let host = host.rsplit_once('@').map_or(host, |(_, h)| h);
    let name = if host.starts_with('[') {
        host.split(']').next().map(|h| format!("{h}]")).unwrap_or_default()
    } else {
        host.split(':').next().unwrap_or("").to_string()
    };
    matches!(name.as_str(), "localhost" | "127.0.0.1" | "[::1]")
}

/// A base URL the API backend accepts: `http(s)://host…`, without a trailing slash.
pub fn normalize_url(url: &str) -> Result<String, String> {
    let u = url.trim().trim_end_matches('/').to_string();
    let lower = u.to_ascii_lowercase();
    if !(lower.starts_with("http://") || lower.starts_with("https://")) || u.len() < 10 || u.contains(char::is_whitespace) {
        return Err(crate::i18n::tr("ui.ai_bad_url").to_string());
    }
    Ok(u)
}

/// A remote agent's address, as [`parse_ws_url`] reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WsEndpoint {
    /// `wss://`: TLS.
    pub tls: bool,
    /// The host name or address (an IPv6 address without its brackets).
    pub host: String,
    pub port: u16,
    /// The URL, trimmed, with its scheme in lower case.
    pub url: String,
}

impl WsEndpoint {
    /// Where it is, for messages: the host and port only (a path or query may carry a secret).
    pub fn place(&self) -> String {
        if self.host.contains(':') { format!("[{}]:{}", self.host, self.port) } else { format!("{}:{}", self.host, self.port) }
    }
    /// Whether a token may be sent to it: over TLS, or to this computer.
    pub fn token_safe(&self) -> bool {
        self.tls || matches!(self.host.to_ascii_lowercase().as_str(), "localhost" | "127.0.0.1" | "::1")
    }
}

/// Longest remote agent URL taken.
const MAX_WS_URL: usize = 2048;

/// A remote agent's URL: `ws://` or `wss://`, a host, an optional port, path and query; no user
/// name or password (the token goes in the keychain), no fragment, no spaces.
pub fn parse_ws_url(url: &str) -> Result<WsEndpoint, String> {
    let bad = || crate::i18n::tr("ui.ai_bad_ws_url").to_string();
    let u = url.trim();
    if u.len() > MAX_WS_URL || u.chars().any(|c| c.is_whitespace() || c.is_control()) || u.contains('#') {
        return Err(bad());
    }
    let (tls, rest) = match (u.get(..6), u.get(..5)) {
        (Some(p), _) if p.eq_ignore_ascii_case("wss://") => (true, u.get(6..).unwrap_or("")),
        (_, Some(p)) if p.eq_ignore_ascii_case("ws://") => (false, u.get(5..).unwrap_or("")),
        _ => return Err(bad()),
    };
    let end = rest.find(['/', '?']).unwrap_or(rest.len());
    let (authority, path) = (rest.get(..end).unwrap_or(""), rest.get(end..).unwrap_or(""));
    if authority.contains('@') {
        return Err(bad());
    }
    let (host, port) = if let Some(inner) = authority.strip_prefix('[') {
        let (h, after) = inner.split_once(']').ok_or_else(bad)?;
        if h.is_empty() || !h.chars().all(|c| c.is_ascii_hexdigit() || c == ':' || c == '.') {
            return Err(bad());
        }
        let port = if after.is_empty() { None } else { Some(after.strip_prefix(':').ok_or_else(bad)?) };
        (h, port)
    } else {
        let (h, p) = match authority.split_once(':') {
            Some((h, p)) => (h, Some(p)),
            None => (authority, None),
        };
        if h.is_empty() || !h.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '.' | '_')) {
            return Err(bad());
        }
        (h, p)
    };
    let port = match port {
        Some(p) => p.parse::<u16>().ok().filter(|p| *p != 0).ok_or_else(bad)?,
        None => {
            if tls {
                443
            } else {
                80
            }
        }
    };
    let scheme = if tls { "wss://" } else { "ws://" };
    Ok(WsEndpoint { tls, host: host.to_string(), port, url: format!("{scheme}{authority}{path}") })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_go_only_over_https_or_to_this_computer() {
        assert!(key_safe_for("https://api.openai.com/v1"));
        assert!(key_safe_for("http://localhost:11434/v1"));
        assert!(key_safe_for("http://127.0.0.1:1234/v1"));
        assert!(key_safe_for("http://[::1]:8080/v1"));
        assert!(!key_safe_for("http://192.168.1.20:11434/v1"));
        assert!(!key_safe_for("http://localhost.evil.example/v1"));
        assert!(!key_safe_for("http://user@evil.example/v1"));
        assert!(!key_safe_for("ftp://x"));
    }

    #[test]
    fn modes_and_ids_round_trip() {
        for m in Mode::ALL {
            assert_eq!(Mode::parse(m.id()), Some(m));
        }
        let mut p = crate::prefs::Prefs::default();
        assert_eq!(p.ai_permissions, Mode::Edits, "model edits run, files ask: the default");
        p.agent_permissions.insert("codex".into(), Mode::Ask);
        assert_eq!(mode_for(&p, "codex"), Mode::Ask);
        assert_eq!(mode_for(&p, "claude"), Mode::Edits);
        remember(&mut p, "claude", "mcp__solidcraft__save");
        remember(&mut p, "claude", "mcp__solidcraft__save");
        assert!(always_allowed(&p, "claude", "mcp__solidcraft__save") && !always_allowed(&p, "codex", "mcp__solidcraft__save"));
        assert_eq!(p.agent_always_allow["claude"].len(), 1);
        p.agents.push(AgentConfig { id: "api-1".into(), ..Default::default() });
        assert_eq!(new_id(&p, "api"), "api-2");
        assert_eq!(normalize_url(" http://localhost:11434/v1/ ").as_deref(), Ok("http://localhost:11434/v1"));
        assert!(normalize_url("localhost:11434").is_err());
    }

    #[test]
    fn remote_urls_are_ws_or_wss_with_a_host() {
        let e = parse_ws_url(" WSS://agent.example.com/acp?x=1 ").unwrap();
        assert_eq!((e.tls, e.host.as_str(), e.port, e.url.as_str()), (true, "agent.example.com", 443, "wss://agent.example.com/acp?x=1"));
        assert_eq!(e.place(), "agent.example.com:443", "no path or query in messages");
        let e = parse_ws_url("ws://127.0.0.1:8765").unwrap();
        assert_eq!((e.tls, e.port), (false, 8765));
        let e = parse_ws_url("ws://[::1]:9000/a").unwrap();
        assert_eq!((e.host.as_str(), e.port, e.place().as_str()), ("::1", 9000, "[::1]:9000"));
        for bad in [
            "",
            "http://agent.example.com",
            "ws://",
            "ws:///acp",
            "ws://user:pw@agent.example.com/",
            "ws://agent.example.com:0/",
            "ws://agent.example.com:99999/",
            "ws://agent.example.com:12ab/",
            "ws://agent example.com/",
            "ws://agent.example.com/#frag",
            "ws://[::1/",
            "ws://[zz]/",
            "ws://[::1]x/",
            "ws://a\u{0}b/",
            "wss://é.example/",
        ] {
            assert!(parse_ws_url(bad).is_err(), "{bad:?}");
        }
        assert!(parse_ws_url(&format!("ws://a.example/{}", "x".repeat(MAX_WS_URL))).is_err());
        assert!(parse_ws_url("wss://agent.example.com").unwrap().token_safe());
        assert!(parse_ws_url("ws://localhost:1/").unwrap().token_safe());
        assert!(parse_ws_url("ws://[::1]:1/").unwrap().token_safe());
        assert!(!parse_ws_url("ws://192.168.1.20:8765/").unwrap().token_safe());
        assert!(!parse_ws_url("ws://localhost.evil.example/").unwrap().token_safe());
    }

    /// Where agent programs can't be started (iPad), the commands the user added are not offered;
    /// remote agents and model APIs are.
    #[test]
    fn without_programs_only_remote_and_api_agents_are_listed() {
        let mut app = crate::SolveApp::new(solidcraft_engine::Session::default(), crate::Services::default());
        for (id, kind) in [("custom-1", Kind::Acp), ("api-1", Kind::Api), ("remote-1", Kind::Remote)] {
            app.preferences.agents.push(AgentConfig { id: id.into(), kind, ..Default::default() });
        }
        let ids = |programs| entries_for(&app, programs).into_iter().map(|e| e.id).collect::<Vec<_>>();
        assert_eq!(ids(true), ["custom-1", "api-1", "remote-1"]);
        assert_eq!(ids(false), ["api-1", "remote-1"]);
        assert_eq!(app.preferences.agents.len(), 3, "kept in the preferences");
    }
}
