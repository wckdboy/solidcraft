//! A host's own document around SolidCraft's design: an app built on SolidCraft (Trigon's
//! `.trigon`) keeps its own data (materials, scenes) in a file that wraps the design's bytes.
//! The host registers its format once; `doc.open` then reads the design out of such a file and
//! `file.save` / `file.save_as` write the design back into one, and the user interface offers
//! the host's files where it offers designs. Opening anything else, or starting a new design,
//! resets the host's part ([`HostDocument::reset`]).

use std::sync::{Arc, RwLock};

/// A host's document format.
pub trait HostDocument: Send + Sync {
    /// The extension of the host's files: lowercase ASCII, no dot (`trigon`).
    fn extension(&self) -> &str;
    /// A host file as read from disk: the design's bytes inside it, and the host's own part to
    /// take up once the design has opened.
    fn unwrap(&self, file: Vec<u8>) -> Result<Unwrapped, String>;
    /// A host file around a design's bytes (a `.solidcraft` container), with the host's own part.
    fn wrap(&self, design: Vec<u8>) -> Result<Vec<u8>, String>;
    /// A design not in this format was opened, or a new one started: the host's part starts
    /// empty.
    fn reset(&self) {}
}

/// What [`HostDocument::unwrap`] found in a host file.
pub struct Unwrapped {
    /// The design (a `.solidcraft` container or JSON).
    pub design: Vec<u8>,
    /// Takes up the host's own part; run only when the design opened.
    pub adopt: Box<dyn FnOnce() + Send>,
}

/// Tell every host that a design not in its format opened or a new one started.
pub(crate) fn reset_all() {
    let hosts = HOSTS.read().map(|h| h.clone()).unwrap_or_default();
    for h in hosts {
        h.reset();
    }
}

static HOSTS: RwLock<Vec<Arc<dyn HostDocument>>> = RwLock::new(Vec::new());

/// Register a host format for this process, replacing one with the same extension. The first
/// registered is the one new designs are saved as ([`save_extension`]).
pub fn register(host: Arc<dyn HostDocument>) {
    if let Ok(mut hosts) = HOSTS.write() {
        let ext = host.extension().to_ascii_lowercase();
        match hosts.iter().position(|h| h.extension().eq_ignore_ascii_case(&ext)) {
            Some(i) => hosts[i] = host,
            None => hosts.push(host),
        }
    }
}

/// The host format a file at `path` is in, by its extension.
pub fn for_path(path: &str) -> Option<Arc<dyn HostDocument>> {
    let ext = std::path::Path::new(path).extension()?.to_str()?;
    HOSTS.read().ok()?.iter().find(|h| h.extension().eq_ignore_ascii_case(ext)).cloned()
}

/// The extension a design is saved under by default: the first host format's, else
/// `.solidcraft`.
pub fn save_extension() -> String {
    HOSTS.read().ok().and_then(|h| h.first().map(|h| h.extension().to_ascii_lowercase())).unwrap_or_else(|| solidcraft_io::DESIGN_EXT.to_string())
}

/// Every registered host extension.
pub fn extensions() -> Vec<String> {
    HOSTS.read().map(|h| h.iter().map(|h| h.extension().to_ascii_lowercase()).collect()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Session;
    use serde_json::json;
    use solidcraft_doc::Document;

    /// A host file: "HOST" + the host's note + NUL + the design. Unwrapping records the note.
    struct Wrapper {
        note: RwLock<String>,
    }

    impl HostDocument for Wrapper {
        fn extension(&self) -> &str {
            "hosttest"
        }
        fn unwrap(&self, file: Vec<u8>) -> Result<Unwrapped, String> {
            let rest = file.strip_prefix(b"HOST").ok_or("not a host file")?;
            let nul = rest.iter().position(|b| *b == 0).ok_or("no note")?;
            let note = String::from_utf8_lossy(&rest[..nul]).into_owned();
            let me = NOTE.get().cloned().ok_or("no host")?;
            Ok(Unwrapped {
                design: rest[nul + 1..].to_vec(),
                adopt: Box::new(move || {
                    if let Ok(mut n) = me.note.write() {
                        *n = note;
                    }
                }),
            })
        }
        fn wrap(&self, design: Vec<u8>) -> Result<Vec<u8>, String> {
            let note = self.note.read().map_err(|e| e.to_string())?.clone();
            Ok([b"HOST".as_slice(), note.as_bytes(), &[0], &design].concat())
        }
        fn reset(&self) {
            if let Ok(mut n) = self.note.write() {
                *n = "reset".into();
            }
        }
    }

    static NOTE: std::sync::OnceLock<Arc<Wrapper>> = std::sync::OnceLock::new();

    /// A design saved under the host's extension is wrapped with the host's part, opens again
    /// with its features and gives the host its part back. A damaged host file, or a host file
    /// whose design is damaged, is an error that leaves the host's part alone; opening a plain
    /// design or starting a new one resets it.
    #[test]
    fn a_design_round_trips_through_the_host_format() -> Result<(), String> {
        let host = NOTE.get_or_init(|| Arc::new(Wrapper { note: RwLock::new("looks v1".into()) })).clone();
        register(host.clone());
        assert!(for_path("/d/Part.HOSTTEST").is_some() && for_path("/d/part.solidcraft").is_none());
        assert!(extensions().contains(&"hosttest".to_string()));

        let dir = std::env::temp_dir().join(format!("solidcraft-host-document-{}", std::process::id()));
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let path = dir.join("part.hosttest").to_string_lossy().into_owned();
        let mut s = Session::new(Document::new("Part"));
        s.execute("solid.box", &json!({"length": 10, "width": 10, "height": 10})).map_err(|e| e.to_string())?;
        let features = s.doc.features.len();
        assert!(features > 0);
        s.execute("file.save_as", &json!({"path": path})).map_err(|e| e.to_string())?;
        let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
        assert!(bytes.starts_with(b"HOSTlooks v1\0"), "the host's part leads the file");

        *host.note.write().map_err(|e| e.to_string())? = String::new();
        let mut opened = Session::new(Document::new("Other"));
        let r = opened.execute("doc.open", &json!({"path": path})).map_err(|e| e.to_string())?;
        assert_eq!(r["features"], json!(features));
        assert_eq!(opened.path.as_deref(), Some(path.as_str()));
        assert_eq!(*host.note.read().map_err(|e| e.to_string())?, "looks v1", "the host took its part back");

        std::fs::write(&path, b"HOSTbroken").map_err(|e| e.to_string())?;
        assert!(opened.execute("doc.open", &json!({"path": path})).is_err());
        std::fs::write(&path, b"HOSTother looks\0not a design").map_err(|e| e.to_string())?;
        assert!(opened.execute("doc.open", &json!({"path": path})).is_err());
        assert_eq!(*host.note.read().map_err(|e| e.to_string())?, "looks v1", "a failed open leaves the host's part");

        let plain = dir.join("plain.solidcraft").to_string_lossy().into_owned();
        opened.execute("file.save_as", &json!({"path": plain})).map_err(|e| e.to_string())?;
        *host.note.write().map_err(|e| e.to_string())? = "looks v2".into();
        opened.execute("doc.open", &json!({"path": plain})).map_err(|e| e.to_string())?;
        assert_eq!(*host.note.read().map_err(|e| e.to_string())?, "reset", "a plain design has no host part");
        *host.note.write().map_err(|e| e.to_string())? = "looks v3".into();
        opened.execute("file.new", &json!({})).map_err(|e| e.to_string())?;
        assert_eq!(*host.note.read().map_err(|e| e.to_string())?, "reset", "nor has a new one");
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
