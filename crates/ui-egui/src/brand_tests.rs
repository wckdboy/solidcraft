//! A host app's brand (`brand`): with another name, no text a frame paints says SolidCraft on
//! the surfaces a person meets (start page, window, Help menu, About, every Preferences page, the
//! agent chat, Crash Reports, the Update window), in English and in a translated catalog; the
//! default brand keeps SolidCraft's own texts; switched-off features are gone.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::json;
use solidcraft_engine::Session;

use crate::brand::{Brand, Features, Logo, ReleaseFeed};
use crate::scenario::Harness;
use crate::{Services, SolveApp};

/// Every text one more frame paints (whole texts and the parts of composed ones).
fn painted(h: &mut Harness) -> BTreeSet<String> {
    fn walk(shape: &egui::Shape, out: &mut BTreeSet<String>) {
        match shape {
            egui::Shape::Text(t) => {
                let text = t.galley.job.text.trim();
                out.insert(text.to_string());
            }
            egui::Shape::Vec(shapes) => shapes.iter().for_each(|s| walk(s, out)),
            _ => {}
        }
    }
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 1000.0));
    let mut out = h.ctx.run_ui(egui::RawInput { screen_rect: Some(screen), ..Default::default() }, |ui| {
        h.app.logic(ui.ctx());
        h.app.ui(ui);
    });
    out.textures_delta.clear();
    let mut texts = BTreeSet::new();
    out.shapes.iter().for_each(|s| walk(&s.shape, &mut texts));
    texts
}

fn trigon(features: Features) -> Brand {
    // A host's own picture for the logo (two pixels wide, one high).
    let logo = Logo::Image(std::sync::Arc::new(egui::ColorImage::from_rgba_unmultiplied([2, 1], &[255; 8])));
    Brand { name: "Trigon".into(), short_name: "Trigon".into(), logo, features, ..Brand::default() }
}

/// A release newer than this build, as the brand's feed would answer.
fn newer_release(brand: &Brand) -> crate::update::Release {
    let answer = json!({"tag_name": "v999.0.0", "body": "Notes"}).to_string();
    crate::update::Release::parse_from(answer.as_bytes(), &brand.urls.releases, &brand.name).unwrap()
}

/// The surfaces a person meets, each painted after a few frames: (surface, texts).
fn sweep(brand: Brand, language: &str) -> BTreeMap<String, BTreeSet<String>> {
    let mut h = Harness::new();
    let mut session = Session::default();
    session.run_script(&solidcraft_engine::sample::script()).unwrap();
    h.app = SolveApp::new(session, Services::default()).with_brand(brand);
    h.app.preferences.language = language.into();
    let mut seen = BTreeMap::new();
    h.app.home.open = true;
    h.frames(3);
    seen.insert("start page".to_string(), painted(&mut h));
    h.app.home.open = false;
    h.frames(3);
    seen.insert("window".to_string(), painted(&mut h));
    h.app.help.menu = true;
    h.frames(2);
    seen.insert("help menu".to_string(), painted(&mut h));
    h.app.help.menu = false;
    h.app.help.about = true;
    h.frames(2);
    seen.insert("about".to_string(), painted(&mut h));
    h.app.help.about = false;
    crate::crash_ui::open(&mut h.app);
    h.frames(2);
    seen.insert("crash reports".to_string(), painted(&mut h));
    h.app.crashes.open = false;
    h.app.updater.release = Some(newer_release(h.app.brand()));
    h.app.updater.open = true;
    h.frames(2);
    seen.insert("update".to_string(), painted(&mut h));
    h.app.updater.open = false;
    h.app.agent_chat.open = true;
    h.app.agent_chat.detection = Some(Default::default());
    h.frames(2);
    seen.insert("agent chat".to_string(), painted(&mut h));
    h.app.agent_chat.open = false;
    for page in crate::prefs::PAGES {
        h.call("ui.prefs", json!({"open": page}));
        h.frames(2);
        seen.insert(format!("preferences {page}"), painted(&mut h));
    }
    h.call("ui.prefs", json!({"button": "cancel"}));
    seen
}

/// Texts naming SolidCraft, by surface. A folder path's `SolidCraft` segment (the crash and
/// plugin folders) is storage, which stays SolidCraft's, not a name a host shows.
fn solidcraft_texts(seen: &BTreeMap<String, BTreeSet<String>>) -> Vec<(String, String)> {
    let named = |t: &str| t.replace("/SolidCraft/", "/").replace("\\SolidCraft\\", "\\").contains("SolidCraft");
    seen.iter().flat_map(|(surface, texts)| texts.iter().filter(|t| named(t)).map(|t| (surface.clone(), t.clone()))).collect()
}

/// With a host's name, nothing a person reads names SolidCraft, in English and in a translated
/// catalog; the host's name shows instead.
#[test]
fn another_brand_never_shows_solidcraft() {
    for language in ["en", "ja"] {
        let seen = sweep(trigon(Features::default()), language);
        let leaks = solidcraft_texts(&seen);
        assert!(leaks.is_empty(), "{language}: {leaks:#?}");
        let named = |surface: &str| seen.get(surface).is_some_and(|t| t.iter().any(|t| t.contains("Trigon")));
        for surface in ["window", "start page", "about", "update", "preferences General"] {
            assert!(named(surface), "{language}: {surface} doesn't name Trigon: {:#?}", seen.get(surface));
        }
    }
}

/// The default brand is SolidCraft exactly as before: its name on the application bar, in the
/// Help menu, About, the Update window and Preferences.
#[test]
fn the_default_brand_keeps_solidcrafts_texts() {
    let seen = sweep(Brand::default(), "en");
    let has = |surface: &str, text: &str| seen.get(surface).is_some_and(|t| t.contains(text));
    assert!(has("window", "SolidCraft"), "{:#?}", seen.get("window"));
    assert!(has("help menu", "About SolidCraft"), "{:#?}", seen.get("help menu"));
    assert!(has("about", "About SolidCraft"), "{:#?}", seen.get("about"));
    assert!(has("preferences Interface", "How SolidCraft looks and where its parts sit."), "{:#?}", seen.get("preferences Interface"));
    assert!(has("preferences Interface", "SolidCraft 95"), "the built-in theme keeps its name");
    assert!(seen.values().all(|t| !t.iter().any(|t| t.contains("Trigon"))));
    assert_eq!(newer_release(&Brand::default()).name, "SolidCraft v999.0.0");
}

/// Catalog lookups name the brand only inside its scope; other threads and later lookups show
/// the catalogs as written.
#[test]
fn catalog_messages_follow_the_apps_brand() {
    let app = SolveApp::new(Session::default(), Services::default());
    assert_eq!(app.tr("update.up_to_date"), "SolidCraft is up to date.");
    let app = app.with_brand(trigon(Features::default()));
    assert_eq!(app.tr("update.up_to_date"), "Trigon is up to date.");
    assert_eq!(app.tr_label("About SolidCraft"), "About Trigon");
    assert_eq!(crate::i18n::tr("update.up_to_date"), "SolidCraft is up to date.");
    {
        let _product = crate::i18n::product_scope(crate::i18n::intern_product("Trigon"));
        assert_eq!(crate::i18n::format("update.available", &[("version", "1.0")]), "Trigon 1.0 is available");
    }
    assert_eq!(crate::i18n::format("update.available", &[("version", "1.0")]), "SolidCraft 1.0 is available");
    assert_eq!(crate::i18n::intern_product("SolidCraft"), None);
    // Text that is not a catalog message (a design's name) is never changed.
    let _product = crate::i18n::product_scope(crate::i18n::intern_product("Trigon"));
    assert_eq!(crate::i18n::tr_label("SolidCraft bracket"), "SolidCraft bracket");
}

/// A host may switch off update checks and Report a bug: no Report button, no Help menu item,
/// no Create Issue, no Updates section, no check and no Update window.
#[test]
fn switched_off_features_are_gone() {
    let off = Features { update_check: false, one_click_updates: false, report_bug: false };
    let mut h = Harness::new();
    h.app.home.open = false;
    h.frames(3);
    assert!(crate::scenario::rect_of("titlebar:report").is_some(), "SolidCraft has Report a bug");
    assert!(crate::update::available(&mut h.app) || !crate::update::release_build(), "checks may run in a release build");
    h.app.set_brand(trigon(off));
    h.frames(3);
    assert!(crate::scenario::rect_of("titlebar:report").is_none());
    assert!(!crate::update::available(&mut h.app));
    assert!(crate::update::install_method(&mut h.app).is_none());
    h.app.updater.release = Some(newer_release(h.app.brand()));
    assert!(crate::update::offered(&h.app).is_none(), "no Update button");
    h.app.help.menu = true;
    h.frames(2);
    let menu = painted(&mut h);
    assert!(menu.contains("About Trigon") && !menu.contains("Report an Issue…"), "{menu:#?}");
    crate::help::run(&mut h.app, &h.ctx.clone(), "report");
    assert!(h.app.issue_report.draft.is_none(), "no report draft");
    h.call("ui.prefs", json!({"open": "General"}));
    h.frames(2);
    let general = painted(&mut h);
    let updates = crate::i18n::Locale::for_language("en").text("prefs.updates");
    assert!(!general.contains(updates), "{general:#?}");
}

/// A brand's release feed: its own prefixes decide which links a release may carry.
#[test]
fn a_brands_release_feed_checks_its_own_links() {
    let feed = ReleaseFeed {
        latest_api: "https://api.example.com/trigon/latest".into(),
        page: "https://example.com/trigon/releases/".into(),
        prefixes: vec!["https://example.com/trigon/releases/".into()],
    };
    let answer = json!({"tag_name": "v2.0.0", "html_url": "https://github.com/bherbruck/solidcraft/releases/v2.0.0", "assets": [
        {"name": "a.dmg", "browser_download_url": "https://example.com/trigon/releases/a.dmg"},
        {"name": "b.dmg", "browser_download_url": "https://github.com/bherbruck/solidcraft/releases/download/v2.0.0/b.dmg"},
    ]})
    .to_string();
    let r = crate::update::Release::parse_from(answer.as_bytes(), &feed, "Trigon").unwrap();
    assert_eq!(r.page, feed.page, "SolidCraft's page isn't this feed's");
    assert_eq!(r.assets.iter().map(|a| a.name.as_str()).collect::<Vec<_>>(), ["a.dmg"]);
    assert_eq!(r.name, "Trigon v2.0.0");
    let empty = ReleaseFeed { prefixes: vec![String::new()], ..feed };
    assert!(crate::update::Release::parse_from(answer.as_bytes(), &empty, "Trigon").unwrap().assets.is_empty(), "an empty prefix allows nothing");
}

/// The report draft goes to the brand's own form, and a crash draft names the brand.
#[test]
fn reports_go_to_the_brands_form_and_name_it() {
    let (url, _) = crate::issue_report::draft_url_to("https://example.com/trigon/issues/new", "Title", "Body");
    assert!(url.starts_with("https://example.com/trigon/issues/new?title=Title"), "{url}");
    let report = json!({"kind": "unclean_exit", "message": "m", "app": {"version": "1.0"}});
    let draft = crate::issue_report::crash_draft_named(&report, "Trigon");
    assert!(
        draft.body.contains("An earlier Trigon session") && draft.body.contains("Trigon 1.0") && !draft.body.contains("SolidCraft"),
        "{}",
        draft.body
    );
    let draft = crate::issue_report::crash_draft(&report);
    assert!(draft.body.contains("An earlier SolidCraft session") && draft.body.contains("SolidCraft 1.0"), "{}", draft.body);
}
