# Embedding SolidCraft under another brand

A host app that builds its window from `solidcraft-ui-egui` (an iPadOS or macOS shell, a kiosk
build) can show its own name, logo, colours and links instead of SolidCraft's. Everything goes
through one value, `solidcraft_ui_egui::brand::Brand`, handed to the app once:

```rust
use solidcraft_ui_egui::brand::{Brand, Features, Logo, Urls};
use solidcraft_ui_egui::{Services, SolveApp};

let brand = Brand {
    name: "Trigon".into(),       // About Trigon, "Trigon is up to date.", dialogs, Preferences…
    short_name: "Trigon".into(), // next to the logo on the application bar
    logo: Logo::Image(std::sync::Arc::new(logo_rgba)), // egui::ColorImage, drawn in a 20 pt square
    mark_colors: None,           // only for Logo::Mark: the built-in mark's four colours
    urls: Urls {
        website: "https://example.com".into(),
        docs: "https://example.com/help/".into(),
        report_bug: "https://github.com/example/trigon/issues/new".into(),
        ..Urls::default()
    },
    // A host that updates itself (an App Store build) turns SolidCraft's updater off.
    features: Features { update_check: false, one_click_updates: false, report_bug: true },
    version: Some("1.2.0".into()), // the application bar's version; None: SolidCraft's
    host_themes: vec!["trigon".into()], // theme files the host adds itself: shown as built in
};
let app = SolveApp::new(session, services).with_brand(brand);
```

`Brand::default()` is SolidCraft exactly as its own builds show it, so SolidCraft's apps don't set
one. `SolveApp::set_brand` changes it later (from the next frame), and `SolveApp::brand` reads it.

## What follows the brand

- **The product name** in every message a person reads: the message catalogs
  (`assets/locales/*.json`, in every language) and the texts written in the UI code. Catalogs keep
  saying "SolidCraft"; while a frame is drawn, each catalog message is shown with the brand's name in
  its place. Translators need do nothing for a brand.
- **The application bar**: `logo` (`Logo::Mark`, SolidCraft's mark in `mark_colors` or the theme's
  `logo` colours; `Logo::Image`, the host's picture; `Logo::None`) and `short_name`, and the
  version at its right (`version`, else SolidCraft's). About and diagnostics keep SolidCraft's
  version and build: they describe the engine.
- **Web addresses**: Help › Documentation opens `urls.docs`; Report a bug opens `urls.report_bug`
  with `?title=…&body=…` (a GitHub-style new-issue form); update checks read
  `urls.releases.latest_api` (a GitHub `releases/latest` answer), accept only pages and downloads
  under `urls.releases.prefixes`, and fall back to `urls.releases.page`.
- **Features a host may switch off** (`features`):
  - `update_check`: no automatic check, no Check now, no Update button or window, and no Updates
    section in Preferences. The release feed is never asked anything.
  - `one_click_updates`: the Update window offers Download only. One-click updates verify packages
    with the release key this crate was built with, so a host with its own feed keeps this off
    unless it builds with its own key.
  - `report_bug`: no Report a bug button, no Help › Report an Issue, no Create Issue in a failing
    dialog and no Report in Crash Reports.

## What stays SolidCraft's

The brand changes what a person reads, never what programs or files depend on: crate names, the
`.solidcraft` format and its `solidcraft/N` tag, settings, recovery and thumbnail folders,
`SOLIDCRAFT_*` environment variables, the shortcuts file's `solidcraft-shortcuts/1` tag, release
asset names, the MCP server name, what the agent chat tells the agent about itself (its client
info, the session's system note and protocol error replies), log lines, and the compatibility shims in
[compatibility.md](compatibility.md). The licence, notice and attribution texts in About stay as
written: they are SolidCraft's licences. The window's title and the operating system's menus belong
to the host's own window setup, not to this crate.
