//! Translations: every text the shell shows goes through `craft-i18n` (app subplan §6.7). The
//! shell has English source text only so far; a missing translation is the English itself.

use craft_i18n::{I18n, Lang};

/// The translator of the shell.
pub struct Tr {
    i18n: I18n,
    lang: Lang,
}

impl std::fmt::Debug for Tr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tr").field("lang", &self.i18n.code(self.lang)).finish()
    }
}

impl Default for Tr {
    fn default() -> Self {
        let (i18n, _) = I18n::from_owned(Vec::new(), &["en"]);
        let lang = i18n.system_lang();
        Self { i18n, lang }
    }
}

impl Tr {
    /// The text of `source` in the user's language.
    pub fn t<'a>(&'a self, source: &'a str) -> &'a str {
        self.i18n.t(self.lang, source)
    }
}
