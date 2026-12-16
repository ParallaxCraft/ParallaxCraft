//! The GUI entry of C7, the confidence threshold (app subplan §6.5 "Confidence threshold (FV,
//! C7)", §3.5, §6.6).
//!
//! C7 has no parameter schema (its one value is a saved setting, not a job parameter), so it
//! does not use the shared dialog host: it adds a Process menu item and its own dialog. The
//! dialog shows the value, the support histogram of the dense cloud (with the cloud's name), and
//! the number and share of points below the value, or "not known". An optional maximum (empty:
//! none) bounds the points from above for the point export and the cloud view; the surface
//! reads only the minimum, and the dialog says so. The shell asks the engine
//! (`cloud.histogram`) and saves through the registered command `threshold.save`; this module
//! only holds what the dialog shows and draws it.

use egui::{Sense, Stroke, Ui, Vec2};
use parallaxcraft_client::SupportCounts;
use parallaxcraft_types::{ConfidenceFilter, ConfidenceThreshold};

use super::StageUi;
use crate::tr::Tr;

/// The entries of this stage: none; the threshold is a saved setting and has its own dialog
/// ([`ThresholdDialog`]), opened by the Process menu item of the shell.
pub static ENTRIES: &[StageUi] = &[];

/// The command of the Process menu item and the label it shows.
pub const COMMAND: &str = "threshold.save";
pub const LABEL: &str = "Confidence threshold…";

/// What the threshold dialog shows and what the user typed.
#[derive(Clone, Debug, PartialEq)]
pub struct ThresholdDialog {
    /// The dense cloud the histogram comes from (its product header), if one exists.
    pub cloud: Option<String>,
    /// The value as typed.
    pub text: String,
    /// The maximum as typed; empty: no maximum.
    pub max_text: String,
    /// The saved value and the revision it was read at, once the engine has answered.
    pub saved: Option<u8>,
    /// The saved maximum, when there is one.
    pub saved_max: Option<u8>,
    pub revision: Option<String>,
    /// The support histogram (index 0 is count 1), or none: "not known".
    pub histogram: Option<Vec<u64>>,
    /// The counts for the value last asked, or none: "not known".
    pub counts: Option<SupportCounts>,
    /// The value the counts are for, and the maximum.
    pub counted_for: Option<u8>,
    pub counted_max: Option<u8>,
    /// Why the engine refused the query, if it did.
    pub refusal: Option<String>,
    /// The filter of the newest query sent (a new one is sent only when it changes).
    pub(crate) asked: Option<ConfidenceFilter>,
}

impl ThresholdDialog {
    /// A dialog that starts at the default until the engine gives the saved value.
    pub fn new(cloud: Option<String>) -> Self {
        Self {
            cloud,
            text: ConfidenceThreshold::DEFAULT.to_string(),
            max_text: String::new(),
            saved: None,
            saved_max: None,
            revision: None,
            histogram: None,
            counts: None,
            counted_for: None,
            counted_max: None,
            refusal: None,
            asked: None,
        }
    }

    /// The typed value, by the value rule (a whole number from 1 to 255), or why not.
    pub fn value(&self) -> Result<ConfidenceThreshold, String> {
        ConfidenceThreshold::from_text(self.text.trim()).map_err(|e| e.to_string())
    }

    /// The typed value and maximum, by the rule (the maximum empty, or 1 to 255 and at least
    /// the value), or why not.
    pub fn filter(&self) -> Result<ConfidenceFilter, String> {
        let min = self.value()?;
        let max = match self.max_text.trim() {
            "" => None,
            text => Some(ConfidenceThreshold::from_text(text).map_err(|e| format!("maximum: {e}"))?),
        };
        ConfidenceFilter::new(min, max).map_err(|e| e.to_string())
    }

    /// The share of the points below the counted value, in percent; none when the counts are
    /// not known, or are for another value than the typed one, or the cloud is empty.
    pub fn share_below(&self) -> Option<f64> {
        let counts = self.counts?;
        let typed = self.filter().ok();
        if counts.total == 0
            || self.counted_for != typed.map(|f| f.min.get())
            || self.counted_max != typed.and_then(|f| f.max).map(ConfidenceThreshold::get)
        {
            return None;
        }
        Some(100.0 * counts.below as f64 / counts.total as f64)
    }

    /// The line of the counts: the number and the share below the value, or "not known".
    pub fn counts_text(&self, tr: &Tr) -> String {
        match (self.counts, self.share_below()) {
            (Some(c), Some(share)) => {
                let mut text = format!(
                    "{} {} ({share:.1} %) · {} {}",
                    tr.t("Below the value:"),
                    c.below,
                    tr.t("of"),
                    c.total
                );
                if self.counted_max.is_some() {
                    text.push_str(&format!(" · {} {}", tr.t("Above the maximum:"), c.above));
                }
                text
            }
            _ => format!("{} {}", tr.t("Below the value:"), tr.t("not known")),
        }
    }

    /// The name of the cloud the histogram comes from.
    pub fn cloud_text(&self, tr: &Tr) -> String {
        match &self.cloud {
            Some(c) => format!("{} {}", tr.t("Dense cloud:"), c.get(..12).unwrap_or(c)),
            None => format!("{} {}", tr.t("Dense cloud:"), tr.t("none yet")),
        }
    }

    /// Shows the dialog body; the window's footer has Save and Cancel.
    pub fn show(&mut self, ui: &mut Ui, tr: &Tr) {
        ui.label(self.cloud_text(tr));
        ui.horizontal(|ui| {
            let caption = ui.label(tr.t("Minimum support count (1 to 255)"));
            let field = ui.text_edit_singleline(&mut self.text);
            crate::panes::name_field(field, &caption, tr.t("Minimum support count (1 to 255)"));
        });
        ui.horizontal(|ui| {
            let caption = ui.label(tr.t("Maximum support count (empty: none)"));
            let field = ui.text_edit_singleline(&mut self.max_text);
            crate::panes::name_field(field, &caption, tr.t("Maximum support count (empty: none)"));
        });
        if let Err(reason) = self.filter() {
            ui.colored_label(ui.visuals().error_fg_color, reason);
        }
        if let Some(saved) = self.saved {
            match self.saved_max {
                Some(max) => ui.label(format!("{} {saved} {} {max}", tr.t("Saved value:"), tr.t("to"))),
                None => ui.label(format!("{} {saved}", tr.t("Saved value:"))),
            };
        }
        ui.label(
            tr.t(
                "The maximum applies to the point export and the cloud view, to look at or export only the \
             weak points. The surface reads only the minimum.",
            ),
        );
        self.histogram_plot(ui, tr);
        ui.label(self.counts_text(tr));
        ui.label(
            tr.t("These are dense points. They do not tell how many surface faces a later stage keeps. \
             The threshold never deletes points: a lower value gets them back."),
        );
        if let Some(reason) = &self.refusal {
            ui.colored_label(ui.visuals().error_fg_color, reason.as_str());
        }
    }

    /// The histogram as bars, one per support count, with the typed value marked. It is
    /// a picture of the numbers that the lines around it give in text.
    fn histogram_plot(&self, ui: &mut Ui, tr: &Tr) {
        let Some(histogram) = &self.histogram else {
            ui.label(format!("{} {}", tr.t("Support histogram:"), tr.t("not known")));
            return;
        };
        let size = Vec2::new(ui.available_width().clamp(255.0, 510.0), 90.0);
        let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, ui.visuals().extreme_bg_color);
        let max = histogram.iter().copied().max().unwrap_or(0).max(1) as f32;
        let bar = rect.width() / histogram.len().max(1) as f32;
        let ink = crate::ink::ink(ui.ctx());
        for (i, n) in histogram.iter().enumerate() {
            let h = rect.height() * (*n as f32 / max);
            let x = rect.left() + bar * i as f32;
            let top = rect.bottom() - h;
            painter.rect_filled(
                egui::Rect::from_min_max(egui::pos2(x, top), egui::pos2(x + bar.max(1.0), rect.bottom())),
                0.0,
                ink.bars,
            );
        }
        if let Ok(f) = self.filter() {
            let x = rect.left() + bar * f32::from(f.min.get() - 1);
            painter.vline(x, rect.y_range(), Stroke::new(2.0, ink.low));
            if let Some(max) = f.max {
                let x = rect.left() + bar * f32::from(max.get());
                painter.vline(x, rect.y_range(), Stroke::new(2.0, ink.high));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The value rule is the engine's: 0, 256 and text are refused before anything is sent; the
    /// counts are shown only for the value they were made for, and "not known" never reads 0.
    #[test]
    fn the_dialog_follows_the_value_rule_and_never_shows_a_guess() {
        let tr = Tr::default();
        let mut d = ThresholdDialog::new(None);
        assert!(d.counts_text(&tr).ends_with("not known"), "no cloud: not known");
        for bad in ["0", "256", "x", ""] {
            d.text = bad.into();
            assert!(d.value().is_err(), "{bad:?}");
        }
        d.text = " 255 ".into();
        assert_eq!(d.value().map(ConfidenceThreshold::get), Ok(255));
        d.counts = Some(SupportCounts { total: 200, kept: 150, below: 50, above: 0 });
        d.counted_for = Some(5);
        d.text = "5".into();
        assert_eq!(d.share_below(), Some(25.0));
        d.text = "6".into();
        assert_eq!(d.share_below(), None, "the counts are for 5, not 6");
        d.text = "5".into();
        d.counts = Some(SupportCounts { total: 0, kept: 0, below: 0, above: 0 });
        assert_eq!(d.share_below(), None, "an empty cloud has no share");
        // The maximum: empty is none; below the value is refused; counts for another maximum
        // are not shown.
        d.counts = Some(SupportCounts { total: 200, kept: 100, below: 50, above: 50 });
        assert_eq!(d.filter().map(|f| f.max), Ok(None));
        d.max_text = "4".into();
        assert!(d.filter().is_err(), "a maximum below the value keeps nothing");
        d.max_text = "9".into();
        assert_eq!(d.share_below(), None, "the counts are for no maximum, not 9");
        d.counted_max = Some(9);
        assert_eq!(d.share_below(), Some(25.0));
        assert!(d.counts_text(&tr).contains("50"));
    }
}
