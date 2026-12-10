//! The product identity the window shows: its name, the application bar's logo and colours, the
//! web addresses it opens, and the features a host app may switch off. A host that embeds this
//! crate under its own name sets one with [`crate::SolveApp::with_brand`] (docs/embedding.md);
//! [`Brand::default`] is SolidCraft, exactly as its own builds show it.
//!
//! Only what a person reads or opens follows the brand. Crate names, file formats (`.solidcraft`,
//! `solidcraft/N`), settings and recovery folders, environment variables, the MCP server name and
//! the compatibility shims in docs/compatibility.md stay SolidCraft's.

use std::sync::Arc;

use egui::Color32;

/// The product name in SolidCraft's own message catalogs and texts. A brand with another name
/// shows its own name wherever a catalog message or a UI text says this one.
pub const SOLIDCRAFT: &str = "SolidCraft";

/// Who the window says it is. Build one from the default and change what differs:
/// `Brand { name: "Trigon".into(), short_name: "Trigon".into(), ..Brand::default() }`.
#[derive(Clone, Debug, PartialEq)]
pub struct Brand {
    /// The product's name as people read it: About, menus, dialogs, status messages, tooltips,
    /// Preferences, the agent chat ("About SolidCraft", "SolidCraft is up to date.").
    pub name: String,
    /// The name next to the logo on the application bar (where room is short).
    pub short_name: String,
    /// The application bar's logo.
    pub logo: Logo,
    /// The colours of the built-in mark (light, mid and dark faces, and its edge); `None`: the
    /// theme's (`Tokens::logo`, which theme files may set). Only [`Logo::Mark`] uses them.
    pub mark_colors: Option<[Color32; 4]>,
    /// The web addresses the window opens.
    pub urls: Urls,
    /// Features a host may switch off.
    pub features: Features,
    /// The version the application bar shows; `None`: SolidCraft's own.
    pub version: Option<String>,
    /// Ids of theme files the host ships and adds to `custom_themes` itself: Preferences calls
    /// them built in and offers no Remove for them.
    pub host_themes: Vec<String>,
}

impl Default for Brand {
    fn default() -> Self {
        Brand {
            name: SOLIDCRAFT.into(),
            short_name: SOLIDCRAFT.into(),
            logo: Logo::Mark,
            mark_colors: None,
            urls: Urls::default(),
            features: Features::default(),
            version: None,
            host_themes: Vec::new(),
        }
    }
}

impl Brand {
    /// The version the application bar shows: the host's, else SolidCraft's.
    pub fn shown_version(&self) -> &str {
        self.version.as_deref().unwrap_or(crate::update::current_version())
    }

    /// SolidCraft's own name: catalog messages and texts are shown as they are written.
    pub fn is_default_name(&self) -> bool {
        self.name == SOLIDCRAFT
    }

    /// `text` with the product name in place of SolidCraft's (unchanged for SolidCraft).
    pub fn named(&self, text: &str) -> String {
        if self.is_default_name() { text.to_string() } else { text.replace(SOLIDCRAFT, &self.name) }
    }
}

/// The application bar's logo.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Logo {
    /// SolidCraft's mark, drawn in code (`icons::glyphs::brand_mark`), in [`Brand::mark_colors`].
    #[default]
    Mark,
    /// A picture the host supplies (straight RGBA), drawn 20 points high on the application bar,
    /// its width following its aspect ratio (at most 40 points).
    Image(Arc<egui::ColorImage>),
    /// No logo: the name alone.
    None,
}

/// The web addresses the window shows or opens.
#[derive(Clone, Debug, PartialEq)]
pub struct Urls {
    /// The product's website.
    pub website: String,
    /// Help › Documentation.
    pub docs: String,
    /// Report a bug: a GitHub-style "new issue" form; the reviewed draft is appended as
    /// `?title=…&body=…`.
    pub report_bug: String,
    /// Where update checks look for releases.
    pub releases: ReleaseFeed,
}

impl Default for Urls {
    fn default() -> Self {
        Urls {
            website: "https://solidcraft.io".into(),
            docs: crate::help::DOCS_URL.into(),
            report_bug: crate::issue_report::ISSUE_URL.into(),
            releases: ReleaseFeed::default(),
        }
    }
}

/// The release feed an update check reads: a GitHub `releases/latest` answer.
#[derive(Clone, Debug, PartialEq)]
pub struct ReleaseFeed {
    /// The one request a check makes.
    pub latest_api: String,
    /// Where Download goes when no package fits this installation.
    pub page: String,
    /// Release pages and assets must start with one of these (each ending in `/releases/`).
    pub prefixes: Vec<String>,
}

impl Default for ReleaseFeed {
    fn default() -> Self {
        ReleaseFeed {
            latest_api: crate::update::LATEST_API.into(),
            page: crate::update::RELEASES_PAGE.into(),
            prefixes: crate::update::RELEASE_PREFIXES.iter().map(|p| (*p).to_string()).collect(),
        }
    }
}

/// Features a host may switch off. All on by default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Features {
    /// Update checks: the automatic check, Check now, the Update button and window. Off, the
    /// window never asks the release feed anything.
    pub update_check: bool,
    /// One-click updates (Update now). Off, the Update window offers Download only.
    pub one_click_updates: bool,
    /// Report a bug: the application bar's button, Help › Report an Issue, a dialog's Create
    /// Issue and a crash report's Report.
    pub report_bug: bool,
}

impl Default for Features {
    fn default() -> Self {
        Features { update_check: true, one_click_updates: true, report_bug: true }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The default brand is SolidCraft as its own builds show it.
    #[test]
    fn the_default_brand_is_solidcraft_as_today() {
        let b = Brand::default();
        assert_eq!((b.name.as_str(), b.short_name.as_str()), ("SolidCraft", "SolidCraft"));
        assert_eq!(b.logo, Logo::Mark);
        assert_eq!(b.mark_colors, None);
        assert_eq!(b.urls.website, "https://solidcraft.io");
        assert_eq!(b.urls.docs, "https://docs.solidcraft.io/");
        assert_eq!(b.urls.report_bug, "https://github.com/tangency-labs/solidcraft/issues/new");
        assert_eq!(b.urls.releases.latest_api, "https://api.github.com/repos/bherbruck/solidcraft/releases/latest");
        assert_eq!(b.urls.releases.page, "https://github.com/bherbruck/solidcraft/releases/latest");
        assert_eq!(
            b.urls.releases.prefixes,
            ["https://github.com/bherbruck/solidcraft/releases/", "https://github.com/tangency-labs/solidcraft/releases/"]
        );
        assert_eq!(b.features, Features { update_check: true, one_click_updates: true, report_bug: true });
        assert!(b.is_default_name());
        assert_eq!(b.named("About SolidCraft"), "About SolidCraft");
        assert_eq!(b.version, None);
        assert_eq!(b.shown_version(), crate::update::current_version());
    }

    #[test]
    fn a_host_version_replaces_solidcrafts_on_the_application_bar() {
        let b = Brand { version: Some("0.1.0".into()), ..Brand::default() };
        assert_eq!(b.shown_version(), "0.1.0");
    }

    #[test]
    fn another_name_replaces_solidcrafts_in_texts() {
        let b = Brand { name: "Trigon".into(), ..Brand::default() };
        assert!(!b.is_default_name());
        assert_eq!(b.named("SolidCraft {version} is available"), "Trigon {version} is available");
        assert_eq!(b.named("SolidCraft's tools"), "Trigon's tools");
        assert_eq!(b.named("a .solidcraft design"), "a .solidcraft design");
    }
}
