//! The theme's colours for what a pane paints itself (app subplan §6.5 "Theme": theme tokens, no
//! fixed values in panels). They come from craft-theme's tokens through craft-ui, so they follow
//! the user's appearance and contrast.

use craft_theme::Mode;
use craft_ui::runtime::env::Env;
use craft_ui::style::StyleCx;
use egui::Color32;

/// The colours of a pane's own painting.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ink {
    /// Behind a view's content (the raster view's empty pixels).
    pub canvas: Color32,
    /// Text drawn on the canvas.
    pub text: Color32,
    /// The outline of a drawn frame (the raster's extent).
    pub frame: Color32,
    /// Bars of a chart (the threshold histogram).
    pub bars: Color32,
    /// A chart's lower and upper limit marks.
    pub low: Color32,
    pub high: Color32,
    /// A selection rectangle dragged over a view.
    pub marquee: Color32,
}

/// The colours of the theme the window shows now.
pub(crate) fn ink(ctx: &egui::Context) -> Ink {
    StyleCx::with_root(ctx, |cx| {
        let c = &cx.tokens.color;
        Ink {
            canvas: cx.color(c.surface.canvas).egui(),
            text: cx.color(c.text.normal).egui(),
            frame: cx.color(c.line.frame).egui(),
            bars: cx.color(c.text.muted).egui(),
            low: cx.color(c.data.red).egui(),
            high: cx.color(c.data.blue).egui(),
            marquee: cx.color(c.overlay.marquee).egui(),
        }
    })
}

/// Sets egui's own theme to the light or dark mode the UI tokens resolve in, and its colours to
/// the tokens', so the fills egui paints (panels, windows, plain widgets) and the ink of
/// craft-ui's widgets come from one theme. The tokens decide and egui follows them: left to
/// itself egui resolves `System` on its own, which drew dark menu and tree text on dark panels
/// (pxc-qvzt), and its own greys are not the theme's. Returns whether egui's style changed (the
/// pass then repaints, since parts of it ran with the old one).
pub(crate) fn follow_tokens(ctx: &egui::Context) -> bool {
    let wanted = match Env::of_root(ctx).view().mode() {
        Mode::Dark => egui::Theme::Dark,
        Mode::Light => egui::Theme::Light,
    };
    let mut changed = false;
    if ctx.theme() != wanted || ctx.options(|o| o.theme_preference) != wanted.into() {
        ctx.set_theme(wanted);
        changed = true;
    }
    let before = ctx.style_of(wanted).visuals.clone();
    let mut visuals = before.clone();
    token_visuals(ctx, &mut visuals);
    if visuals != before {
        ctx.style_mut_of(wanted, |style| style.visuals = visuals);
        changed = true;
    }
    if changed {
        ctx.request_repaint();
    }
    changed
}

/// Writes the theme's colours into the visuals egui's own widgets and panels read.
fn token_visuals(ctx: &egui::Context, v: &mut egui::Visuals) {
    StyleCx::with_root(ctx, |cx| {
        let c = &cx.tokens.color;
        let panel = cx.color(c.surface.panel).egui();
        let control = cx.color(c.surface.control).egui();
        let sunken = cx.color(c.surface.sunken).egui();
        let text = cx.color(c.text.normal).egui();
        let edge = cx.color(c.line.control_edge).egui();
        v.panel_fill = panel;
        v.window_fill = cx.color(c.surface.raised).egui();
        v.window_stroke.color = cx.color(c.line.frame).egui();
        v.extreme_bg_color = sunken;
        v.code_bg_color = sunken;
        v.text_edit_bg_color = Some(sunken);
        v.faint_bg_color = cx.color(c.state.stripe).egui();
        v.weak_text_color = Some(cx.color(c.text.muted).egui());
        v.hyperlink_color = cx.color(c.accent.text).egui();
        v.warn_fg_color = cx.color(c.status.warn.fg).egui();
        v.error_fg_color = cx.color(c.status.bad.fg).egui();
        v.selection.bg_fill = cx.color(c.state.selected).egui();
        v.selection.stroke.color = cx.color(c.text.on_selected).egui();
        let hover = cx.color(c.state.hover).egui();
        let divider = cx.color(c.line.divider).egui();
        // A press shows in the accent outline over the hover fill: the theme's pressed fill
        // under egui's plain labels reads at less than 4.5 in the suite theme's dark mode.
        let press = cx.color(c.accent.solid).egui();
        let w = &mut v.widgets;
        for (widget, fill, line) in [
            (&mut w.noninteractive, panel, divider),
            (&mut w.inactive, control, edge),
            (&mut w.hovered, hover, edge),
            (&mut w.active, hover, press),
            (&mut w.open, control, edge),
        ] {
            widget.bg_fill = fill;
            widget.weak_bg_fill = fill;
            widget.bg_stroke.color = line;
            widget.fg_stroke.color = text;
        }
    });
}
