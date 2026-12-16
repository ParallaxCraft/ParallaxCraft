//! The Raster view (app subplan §6.5 row "Raster view", §6.6; MVP-Cn for C10): a simple 2D view
//! of a plan-view orthomosaic.
//!
//! It follows the rules of §6.6 from the MVP:
//!
//! - **Bounded reads.** It reads only the tiles of the level that the zoom needs, each one
//!   region of at most [`TILE`] × [`TILE`] pixels through the engine's `orthomosaic.region`
//!   (the product's own bounded reader), never the whole raster. At most [`IN_FLIGHT`] reads wait
//!   at once, and at most [`KEPT_TILES`] tiles are kept; the oldest go first.
//! - **Off the UI thread.** The reads run in the backend's query thread; the pane only makes the
//!   texture of a tile that has come.
//! - **No late answer for an old view.** Each product shown has a generation; an answer for an
//!   older one is dropped.
//! - **One grid, filled apart from observed.** The colours, the valid mask (empty pixels) and the
//!   fill mask come in the same region, so they share the grid. A filled pixel is never drawn as
//!   an observed one: it is tinted with the fill colour, or hidden like an empty pixel when the
//!   fill toggle is off. Empty pixels show the background.
//! - **Less detail is said.** A coarser level does not change the grid or the pixel size, and
//!   the view says when it shows less detail than the product holds.

use std::collections::{BTreeMap, VecDeque};

use parallaxcraft_client::{QueryResult, RasterInfo, RegionAsk, Status};

/// The side of a tile that the view reads, in pixels of its level.
pub const TILE: u32 = 256;
/// Tiles kept at most (pixels and texture).
pub const KEPT_TILES: usize = 96;
/// Reads that wait at most.
pub const IN_FLIGHT: usize = 8;
/// The colour a filled pixel is tinted with: it is never an observation.
pub const FILL_TINT: [u8; 3] = [255, 0, 255];

/// One tile: asked for, or its pixels until the pane makes the texture, then the texture.
enum Tile {
    Asked,
    Ready { w: u32, h: u32, rgb: Vec<u8>, state: Vec<u8>, texture: Option<(bool, egui::TextureHandle)> },
    Problem(String),
}

/// The Raster view: the product shown and what was read of it.
#[derive(Default)]
pub struct RasterView {
    /// The product header of the orthomosaic shown.
    pub header: Option<String>,
    generation: u64,
    /// The grid, once the engine has answered.
    pub info: Option<RasterInfo>,
    /// Why the grid or a tile could not be read.
    pub problem: Option<String>,
    /// Filled pixels are shown, tinted (else hidden like empty ones).
    pub show_filled: bool,
    /// Screen points per pixel of level 0; none: fit the pane when the grid comes.
    pub zoom: Option<f32>,
    /// The point of level 0 at the centre of the pane, in pixels.
    pub centre: [f32; 2],
    tiles: BTreeMap<(u32, u32, u32), Tile>,
    order: VecDeque<(u32, u32, u32)>,
    in_flight: usize,
}

impl std::fmt::Debug for RasterView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RasterView").field("header", &self.header).finish_non_exhaustive()
    }
}

impl RasterView {
    /// Shows another product: what was read of the one before is forgotten, and its late
    /// answers are dropped. Gives the generation of the new view.
    pub fn open(&mut self, header: String) -> u64 {
        self.generation += 1;
        self.header = Some(header);
        self.info = None;
        self.problem = None;
        self.show_filled = true;
        self.zoom = None;
        self.tiles.clear();
        self.order.clear();
        self.generation
    }

    /// Shows nothing (another project).
    pub fn close(&mut self) {
        self.generation += 1;
        self.header = None;
        self.info = None;
        self.problem = None;
        self.tiles.clear();
        self.order.clear();
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Takes the grid of the product.
    pub fn take_info(&mut self, generation: u64, result: QueryResult) {
        if generation != self.generation {
            return;
        }
        match (result.status, result.raster) {
            (Status::Ok, Some(info)) => {
                self.centre =
                    info.levels.first().map_or([0.0; 2], |l| [l[0] as f32 / 2.0, l[1] as f32 / 2.0]);
                self.info = Some(*info);
            }
            _ => self.problem = Some(result.reasons.join("; ")),
        }
    }

    /// The level for a zoom: the coarsest whose pixel is not larger than a screen point (level
    /// `l` has a pixel of `2^l` pixels of level 0).
    pub fn level_for(&self, zoom: f32) -> u32 {
        let levels = self.info.as_ref().map_or(1, |i| i.levels.len()).max(1) as u32;
        let mut level = 0;
        while level + 1 < levels && zoom * (1u32 << (level + 1)) as f32 <= 1.0 {
            level += 1;
        }
        level
    }

    /// The tiles of `level` that cover a rectangle of level 0 (`[x0, y0, x1, y1]`, in pixels),
    /// clipped to the level.
    pub fn tiles_for(&self, level: u32, view: [f32; 4]) -> Vec<RegionAsk> {
        let Some([w, h]) = self.info.as_ref().and_then(|i| i.levels.get(level as usize)).copied() else {
            return Vec::new();
        };
        if w == 0 || h == 0 {
            return Vec::new();
        }
        let scale = (1u32 << level) as f32;
        let side = (TILE as f32) * scale;
        let tile = |v: f32, n: u32| ((v / side).floor().max(0.0) as u32).min((n - 1) / TILE);
        let (tx0, tx1) = (tile(view[0], w), tile(view[2], w));
        let (ty0, ty1) = (tile(view[1], h), tile(view[3], h));
        let mut out = Vec::new();
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                let (x0, y0) = (tx * TILE, ty * TILE);
                out.push(RegionAsk { level, x0, y0, w: TILE.min(w - x0), h: TILE.min(h - y0) });
            }
        }
        out
    }

    /// Of the tiles the pane needs, those to ask for now: not held or asked yet, and no more
    /// than the free places of the read queue. They are marked asked.
    pub fn wanted(&mut self, needed: &[RegionAsk]) -> Vec<RegionAsk> {
        let mut out = Vec::new();
        for ask in needed {
            if self.in_flight + out.len() >= IN_FLIGHT {
                break;
            }
            let key = (ask.level, ask.x0 / TILE, ask.y0 / TILE);
            if self.tiles.contains_key(&key) {
                continue;
            }
            self.tiles.insert(key, Tile::Asked);
            out.push(*ask);
        }
        self.in_flight += out.len();
        out
    }

    /// Takes the answer of a tile read. An answer for an older view only frees its place in the
    /// queue.
    pub fn take_tile(&mut self, generation: u64, ask: RegionAsk, result: QueryResult) {
        self.in_flight = self.in_flight.saturating_sub(1);
        if generation != self.generation {
            return;
        }
        let key = (ask.level, ask.x0 / TILE, ask.y0 / TILE);
        let tile = match (result.status, result.region) {
            (Status::Ok, Some(r))
                if r.ask == ask
                    && r.state.len() == (ask.w * ask.h) as usize
                    && r.rgb.len() == 3 * r.state.len() =>
            {
                Tile::Ready { w: ask.w, h: ask.h, rgb: r.rgb, state: r.state, texture: None }
            }
            (Status::Ok, _) => Tile::Problem("the engine gave a region of another size".into()),
            _ => Tile::Problem(result.reasons.join("; ")),
        };
        if let Tile::Problem(reason) = &tile {
            self.problem = Some(reason.clone());
        }
        self.tiles.insert(key, tile);
        self.order.push_back(key);
        while self.order.len() > KEPT_TILES {
            if let Some(old) = self.order.pop_front() {
                self.tiles.remove(&old);
            }
        }
    }

    /// The tiles held, for tests and the status line.
    pub fn held(&self) -> usize {
        self.order.len()
    }

    /// The texture of a tile that has come, made now if needed (with the fill toggle as it is).
    pub fn texture(&mut self, ctx: &egui::Context, ask: &RegionAsk) -> Option<egui::TextureHandle> {
        let key = (ask.level, ask.x0 / TILE, ask.y0 / TILE);
        let show_filled = self.show_filled;
        let Some(Tile::Ready { w, h, rgb, state, texture }) = self.tiles.get_mut(&key) else { return None };
        if let Some((shown, t)) = texture
            && *shown == show_filled
        {
            return Some(t.clone());
        }
        let pixels = state
            .iter()
            .zip(rgb.as_chunks::<3>().0)
            .map(|(s, c)| {
                let [r, g, b, a] = colour(*c, *s, show_filled);
                egui::Color32::from_rgba_unmultiplied(r, g, b, a)
            })
            .collect();
        let image = egui::ColorImage::new([*w as usize, *h as usize], pixels);
        let name = format!("pxc-raster-{}-{}-{}", key.0, key.1, key.2);
        let t = ctx.load_texture(name, image, egui::TextureOptions::NEAREST);
        *texture = Some((show_filled, t.clone()));
        Some(t)
    }

    /// The note of a level: what the view shows of the product.
    pub fn detail_note(&self, level: u32) -> Option<String> {
        (level > 0).then(|| {
            format!(
                "Less detail than the product holds: level {level}, one shown pixel is {0} × {0} \
                 pixels of the orthomosaic. The grid and the pixel size are not changed.",
                1u32 << level
            )
        })
    }
}

/// The opacity of a filled pixel: an observed pixel is always opaque, so a filled one never has
/// the RGBA of an observed one, whatever its colour.
pub const FILL_ALPHA: u8 = 176;

/// The colour of a pixel (RGBA): an observed pixel has its own colour, opaque; a filled one is
/// tinted half with [`FILL_TINT`] and part transparent over the background, or hidden when
/// filled pixels are not shown; an empty one (or a state the view does not know) is clear, so
/// the background shows.
pub fn colour(rgb: [u8; 3], state: u8, show_filled: bool) -> [u8; 4] {
    match state {
        2 => [rgb[0], rgb[1], rgb[2], 255],
        1 if show_filled => {
            let mix = |a: u8, b: u8| ((u16::from(a) + u16::from(b)) / 2) as u8;
            [mix(rgb[0], FILL_TINT[0]), mix(rgb[1], FILL_TINT[1]), mix(rgb[2], FILL_TINT[2]), FILL_ALPHA]
        }
        _ => [0, 0, 0, 0],
    }
}

#[cfg(test)]
mod tests {
    use parallaxcraft_client::RasterRegion;

    use super::*;

    fn info() -> RasterInfo {
        RasterInfo {
            levels: vec![[600, 300], [300, 150], [150, 75]],
            pixel_size: 0.5,
            unit: "model units".into(),
            observed: 1,
            filled: 1,
            empty: 1,
        }
    }

    fn region(ask: RegionAsk) -> QueryResult {
        let n = (ask.w * ask.h) as usize;
        let mut r = QueryResult::new("orthomosaic.region", Status::Ok);
        r.region = Some(Box::new(RasterRegion { ask, rgb: vec![9; 3 * n], state: vec![2; n] }));
        r
    }

    /// A filled pixel never has the RGBA of an observed pixel of any colour (the fill tint
    /// itself included); with the fill hidden it is drawn as an empty one.
    #[test]
    fn filled_pixels_never_look_observed() {
        let colours = [[0, 0, 0], FILL_TINT, [255, 255, 255], [128, 64, 200], [191, 32, 227]];
        for rgb in colours {
            let filled = colour(rgb, 1, true);
            assert!(colours.iter().all(|o| colour(*o, 2, true) != filled), "{rgb:?}");
            assert_eq!(colour(rgb, 1, false), colour(rgb, 0, true), "hidden fill is empty");
        }
        assert_eq!(colour([1, 2, 3], 0, true)[3], 0, "an empty pixel is clear");
    }

    /// The view reads only the tiles of the level the zoom needs, clipped to the level, at most
    /// IN_FLIGHT at once; an answer for an older product is dropped and frees its place.
    #[test]
    fn reads_are_bounded_and_late_answers_dropped() {
        let mut v = RasterView::default();
        let g1 = v.open("a".into());
        let mut grid = QueryResult::new("orthomosaic.region", Status::Ok);
        grid.raster = Some(Box::new(info()));
        v.take_info(g1, grid.clone());
        assert_eq!(v.level_for(2.0), 0);
        assert_eq!(v.level_for(0.5), 1);
        assert_eq!(v.level_for(0.01), 2, "never past the coarsest level");

        // Level 0, the whole raster: 3 × 2 tiles, the last column and row clipped.
        let all = v.tiles_for(0, [0.0, 0.0, 600.0, 300.0]);
        assert_eq!(all.len(), 6);
        assert!(all.iter().all(|a| a.x0 + a.w <= 600 && a.y0 + a.h <= 300 && a.w * a.h <= TILE * TILE));
        assert_eq!(all.last().map(|a| (a.w, a.h)), Some((600 - 512, 300 - 256)));
        // Level 2 covers it with one tile.
        assert_eq!(v.tiles_for(2, [0.0, 0.0, 600.0, 300.0]).len(), 1);

        let many: Vec<RegionAsk> =
            (0..20).map(|i| RegionAsk { level: 0, x0: i * TILE, y0: 0, w: 1, h: 1 }).collect();
        let first = v.wanted(&many);
        assert_eq!(first.len(), IN_FLIGHT);
        assert!(v.wanted(&many).is_empty(), "the queue is full");

        // Another product is shown; the old answers are dropped but free their places.
        let g2 = v.open("b".into());
        v.take_info(g2, grid);
        for ask in &first {
            v.take_tile(g1, *ask, region(*ask));
        }
        assert_eq!(v.held(), 0, "no tile of the old product");
        let ask = v.tiles_for(0, [0.0, 0.0, 10.0, 10.0]);
        assert_eq!(v.wanted(&ask).len(), 1, "the places are free again");
        v.take_tile(g2, ask[0], region(ask[0]));
        assert_eq!(v.held(), 1);
        assert!(v.wanted(&ask).is_empty(), "a held tile is not read again");
    }
}
