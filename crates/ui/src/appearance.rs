//! The look of the window, by the Craft suite's standard (craft-libs `docs/suite-themes.md`,
//! "Selection" and "In an app"): one theme selection shared by the Craft apps, this app's own
//! defaults for what nobody has chosen (dark, the suite's theme), and an optional choice of
//! mode, theme and size for this app alone. `System` takes the OS's answer; where the OS gives
//! none the window is dark. Each frame the app asks [`Appearance::root_env`] for the root
//! values craft-ui resolves its tokens from, and egui's own fills follow those tokens
//! (the `ink` module).
//!
//! Without a suite folder (tests, the web build) the suite is in memory; the desktop app opens
//! the machine's folder and saves the app's own choice in its preferences.

use std::sync::Arc;

use craft_theme::{
    AppChoice, AppDefaults, AppId, AppSizes, ComponentSet, Fallback, Mode, ModeChoice, Selection, Size,
    SuiteChoice, SystemAppearance, ThemeId, ThemePair, resolve_selection,
};
use craft_theme_store::{SelectionChange, SuiteClient, SuiteView};
use craft_ui::runtime::env::RootEnv;

/// The id a theme file's pins for this app are under.
pub const APP_ID: &str = "parallaxcraft";

/// What a fresh install shows: the suite's theme, dark. The other fields follow the suite.
pub fn defaults() -> AppDefaults {
    AppDefaults {
        theme: ThemePair::same(ThemeId::suite_default()),
        mode: ModeChoice::Dark,
        size: Size::default(),
        sizes: AppSizes::default(),
        set: ComponentSet::default(),
    }
}

/// The app's own choice that follows the suite in everything.
pub fn follow_suite() -> AppChoice {
    AppChoice::new(None, None, None)
}

/// The root values of one resolution, and what made them.
struct Resolution {
    selection: Selection,
    system: SystemAppearance,
    root: RootEnv,
    /// The OS gave no light or dark answer to a `System` mode.
    silent: bool,
}

/// The suite selection as this app shows it.
pub struct Appearance {
    pub suite: SuiteClient,
    /// This app's own mode, theme and size; `None` fields follow the suite.
    pub own: AppChoice,
    defaults: AppDefaults,
    /// One identity for the whole run: craft-ui caches its tokens by it.
    sizes: Arc<AppSizes>,
    resolution: Option<Resolution>,
    /// The failure last given to [`Appearance::take_notice`].
    noticed: Option<String>,
}

impl std::fmt::Debug for Appearance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Appearance").field("own", &self.own).finish_non_exhaustive()
    }
}

impl Default for Appearance {
    fn default() -> Self {
        Appearance::new(SuiteClient::memory(), follow_suite())
    }
}

impl Appearance {
    pub fn new(suite: SuiteClient, own: AppChoice) -> Self {
        let defaults = defaults();
        let sizes = Arc::new(defaults.sizes.clone());
        Appearance { suite, own, defaults, sizes, resolution: None, noticed: None }
    }

    /// Whether the app keeps a mode, theme or size of its own.
    pub fn is_own(&self) -> bool {
        self.own != follow_suite()
    }

    /// The suite's selection with this app's defaults and own choice laid over it.
    pub fn selection(&self) -> Selection {
        self.own.apply(&self.suite.shown().with_defaults(&self.defaults))
    }

    /// The root values of this frame, for the OS's answer `system`.
    pub fn root_env(&mut self, system: SystemAppearance) -> RootEnv {
        let changed = self.suite.sync();
        self.suite.set_app_theme(self.own.theme.clone());
        let selection = self.selection();
        if !changed
            && let Some(r) = &self.resolution
            && r.selection == selection
            && r.system == system
        {
            return r.root.clone();
        }
        let app = AppId::parse(APP_ID).ok();
        let suite = &self.suite;
        let shown =
            resolve_selection(&selection, system, Mode::Dark, &self.defaults, app.as_ref(), &mut |id| {
                suite.theme(id)
            });
        let mut root = RootEnv::new()
            .mode(shown.appearance.mode)
            .contrast(shown.appearance.contrast)
            .density(shown.appearance.size);
        root.text_size = shown.appearance.text_size;
        root.motion = selection.motion;
        root.sizes = Arc::clone(&self.sizes);
        let root = match suite.theme(&shown.theme) {
            Some(def) if !shown.theme.is_builtin() => root.library_theme(Arc::new(def)),
            _ => root.theme(shown.theme),
        };
        let silent = shown.notices.contains(&Fallback::SystemSilent);
        self.resolution = Some(Resolution { selection, system, root: root.clone(), silent });
        root
    }

    /// Whether the last resolution found no OS answer for a `System` mode.
    pub fn system_silent(&self) -> bool {
        self.resolution.as_ref().is_some_and(|r| r.silent)
    }

    /// The page's view of the suite: what the app shows now, with its defaults filled in, so that
    /// an unchosen mode reads as the app's (dark) and not as the system's. With `own`, the
    /// app's own choice is in it.
    pub fn view(&self, own: bool) -> SuiteView {
        let mut view = self.suite.view();
        let suite = view.shown.with_defaults(&self.defaults);
        view.shown = SuiteChoice::from(if own { self.own.apply(&suite) } else { suite });
        view
    }

    /// Puts the page's `draft` in force. With `own`, mode, theme and size stay in this app (the
    /// rest of the page is the suite's); without it the app follows the suite again and the
    /// draft is the user's choice for every Craft app.
    pub fn accept(&mut self, draft: &SelectionChange, own: bool) {
        if !own {
            self.own = follow_suite();
            self.suite.change(draft.clone());
            return;
        }
        let now = self.selection();
        let theme = ThemePair {
            light: draft.theme_light.clone().unwrap_or(now.theme.light),
            dark: draft.theme_dark.clone().unwrap_or(now.theme.dark),
        };
        self.own = AppChoice::new(
            Some(theme),
            Some(draft.mode.unwrap_or(now.mode)),
            Some(draft.size.unwrap_or(now.size)),
        );
        self.suite.change(SelectionChange {
            contrast: draft.contrast,
            motion: draft.motion,
            text_size: draft.text_size,
            ..SelectionChange::default()
        });
    }

    /// A choice of the user that did not reach the suite, once, for the log.
    pub fn take_notice(&mut self) -> Option<String> {
        let notice = if self.suite.conflict().is_some() {
            Some("Another Craft app changed the appearance first: this choice was not saved.".to_owned())
        } else {
            self.suite.failure().map(|(_, e)| format!("The appearance choice was not saved: {e}"))
        };
        if notice == self.noticed {
            return None;
        }
        self.noticed.clone_from(&notice);
        notice
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn says(mode: Option<Mode>) -> SystemAppearance {
        SystemAppearance { mode, ..SystemAppearance::default() }
    }

    fn mode_of(a: &mut Appearance, system: SystemAppearance) -> Mode {
        a.root_env(system).resolved_for(system).mode
    }

    fn pick(mode: ModeChoice) -> SelectionChange {
        SelectionChange { mode: Some(mode), ..SelectionChange::default() }
    }

    /// pxc-lu1v: the window was light everywhere (craft-ui's root defaults to light). A fresh
    /// install is dark and writes nothing to the suite; `System` follows the OS and is dark when
    /// the OS says nothing; the user's mode overrides the OS; the app's own choice leaves the
    /// suite's alone and can be given up again.
    #[test]
    fn the_mode_follows_the_suite_standard() {
        let (light, dark, silent) = (says(Some(Mode::Light)), says(Some(Mode::Dark)), says(None));
        let mut a = Appearance::default();
        assert_eq!(mode_of(&mut a, light), Mode::Dark, "a fresh install");
        assert_eq!(mode_of(&mut a, silent), Mode::Dark);
        assert!(a.suite.accepted().suite.is_empty(), "nothing is written until the user picks");

        a.accept(&pick(ModeChoice::System), false);
        assert_eq!(mode_of(&mut a, light), Mode::Light);
        assert_eq!(mode_of(&mut a, dark), Mode::Dark);
        assert_eq!(mode_of(&mut a, silent), Mode::Dark, "no OS answer");
        assert!(a.system_silent());

        a.accept(&pick(ModeChoice::Light), false);
        assert_eq!(mode_of(&mut a, dark), Mode::Light, "the setting overrides the OS");

        a.accept(&pick(ModeChoice::Dark), true);
        assert_eq!(mode_of(&mut a, light), Mode::Dark, "this app's own mode");
        assert!(a.is_own());
        assert_eq!(a.suite.accepted().suite.mode, Some(ModeChoice::Light), "the suite keeps its own");

        a.accept(&SelectionChange::default(), false);
        assert!(!a.is_own());
        assert_eq!(mode_of(&mut a, dark), Mode::Light, "the suite's again");
    }
}
