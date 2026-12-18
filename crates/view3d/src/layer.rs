//! The one interface of a viewer layer (app subplan §6.6 "Products in one view").
//!
//! A layer is bound to one product (its header) and the frame of its coordinates, both from the
//! engine's data for that product. It gives its geometry in that frame, in `f64`. The renderer
//! draws layers together only when the engine says that their frames agree; a layer in another
//! frame is held back with the reason, never drawn in the wrong place.

use parallaxcraft_commands::view::{PointColour, ShownProduct};

/// A vertex in the frame of its layer, with its colour (sRGB, alpha).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vertex {
    pub position: [f64; 3],
    pub colour: [u8; 4],
}

/// How vertices are joined.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Topology {
    Points,
    /// Pairs of vertices.
    Lines,
    /// Triples of vertices, one face each (both sides drawn).
    Triangles,
}

/// A batch of drawn geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct Geometry {
    pub topology: Topology,
    pub vertices: Vec<Vertex>,
    /// The items of its product that the vertices draw, by which the view selects them
    /// ([`crate::select`]); [`Items::None`] for geometry with no items (a work volume box).
    pub items: Items,
    /// The values its points can be coloured by (a dense cloud's), one per vertex.
    pub values: Option<PointValues>,
}

impl Geometry {
    /// A batch with no items.
    pub fn plain(topology: Topology, vertices: Vec<Vertex>) -> Self {
        Self { topology, vertices, items: Items::None, values: None }
    }

    /// A batch of items.
    pub fn of_items(topology: Topology, vertices: Vec<Vertex>, items: Items) -> Self {
        Self { topology, vertices, items, values: None }
    }
}

/// The values of the points of a batch that a display mode colours them by (app subplan §6.6
/// "Display modes"), one per vertex.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PointValues {
    /// The colour of each point; none for a cloud made without colours.
    pub colours: Option<Vec<[u8; 3]>>,
    /// The support count of each point (its confidence).
    pub support: Vec<u8>,
}

/// The colour scale of a display mode, as its legend shows it: the values at its two ends in
/// their unit.
#[derive(Clone, Debug, PartialEq)]
pub struct Legend {
    pub title: String,
    pub low: f64,
    pub high: f64,
    pub unit: String,
}

/// The kind of the items of a batch, which gives their key text (the keys of
/// [`parallaxcraft_commands::view::ViewState::selection`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ItemKind {
    /// Points of a dense cloud: the id is `block << 32 | index`, the key `block:index`.
    CloudPoint,
    /// Tie points of an orientation: the id is the index in the component's track order, the
    /// key `tie:<index>`.
    TiePoint,
    /// Cameras: the id is the image id, the key its decimal text.
    Image,
}

impl ItemKind {
    /// The key text of item `id`.
    pub fn key(self, id: u64) -> String {
        match self {
            ItemKind::CloudPoint => format!("{}:{}", id >> 32, id & u64::from(u32::MAX)),
            ItemKind::TiePoint => format!("tie:{id}"),
            ItemKind::Image => id.to_string(),
        }
    }

    /// The id of a key text of this kind, none for a key of another kind.
    pub fn parse(self, key: &str) -> Option<u64> {
        let number = |t: &str| t.bytes().all(|b| b.is_ascii_digit()).then(|| t.parse::<u64>().ok()).flatten();
        match self {
            ItemKind::CloudPoint => {
                let (block, index) = key.split_once(':')?;
                let (block, index) = (number(block)?, number(index)?);
                (block <= u64::from(u32::MAX) && index <= u64::from(u32::MAX)).then_some(block << 32 | index)
            }
            ItemKind::TiePoint => number(key.strip_prefix("tie:")?),
            ItemKind::Image => number(key),
        }
    }
}

/// The items the vertices of a batch draw.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Items {
    /// No items.
    #[default]
    None,
    /// Vertex `i` draws item `first + i` (tie points, in track order).
    Numbered { kind: ItemKind, first: u64 },
    /// Vertex `i` draws item `ids[i]` (the points of a cloud page).
    Each { kind: ItemKind, ids: Vec<u64> },
    /// Runs of vertices, each `(id, vertices)` drawing one item (a camera's frustum lines).
    Runs { kind: ItemKind, runs: Vec<(u64, u32)> },
}

impl Items {
    /// The kind of the items, none for [`Items::None`].
    pub fn kind(&self) -> Option<ItemKind> {
        match self {
            Items::None => None,
            Items::Numbered { kind, .. } | Items::Each { kind, .. } | Items::Runs { kind, .. } => Some(*kind),
        }
    }

    /// The id of the item of each of `n` vertices, in order (none where a vertex draws none).
    pub fn ids(&self, n: usize) -> Box<dyn Iterator<Item = Option<u64>> + '_> {
        match self {
            Items::None => Box::new(std::iter::repeat_n(None, n)),
            Items::Numbered { first, .. } => Box::new((0..n as u64).map(move |i| Some(first + i))),
            Items::Each { ids, .. } => {
                Box::new(ids.iter().map(|id| Some(*id)).chain(std::iter::repeat(None)).take(n))
            }
            Items::Runs { runs, .. } => Box::new(
                runs.iter()
                    .flat_map(|(id, count)| std::iter::repeat_n(Some(*id), *count as usize))
                    .chain(std::iter::repeat(None))
                    .take(n),
            ),
        }
    }

    /// The id of the item vertex `i` draws.
    pub fn id(&self, i: usize) -> Option<u64> {
        match self {
            Items::None => None,
            Items::Numbered { first, .. } => Some(first + i as u64),
            Items::Each { ids, .. } => ids.get(i).copied(),
            Items::Runs { runs, .. } => {
                let mut start = 0usize;
                runs.iter().find_map(|(id, count)| {
                    start += *count as usize;
                    (i < start).then_some(*id)
                })
            }
        }
    }
}

/// A viewer layer: the drawn form of one product. A stage package implements it for its
/// product kind; the GUI makes it from the product row and the reader.
pub trait Layer: Send {
    /// The product it draws and the frame of its coordinates.
    fn product(&self) -> &ShownProduct;

    /// Its geometry, in the product's frame.
    fn geometry(&self) -> &[Geometry];

    /// Whether it shows less than the product holds (a read budget or a bounded part), and
    /// why. The view says so.
    fn shows_less(&self) -> Option<String> {
        None
    }

    /// Takes more geometry of its product, read later in bounded pages (a layer filled page by
    /// page, such as a dense cloud), and why it shows less than the product holds, when the
    /// reads stop before its end. A layer made whole at once keeps what it has.
    fn extend(&mut self, _geometry: Geometry, _less: Option<String>) {}

    /// The display modes of its points with why each cannot be taken (none: it can); empty for
    /// a layer with no points to colour by a mode.
    fn point_modes(&self) -> Vec<(PointColour, Option<String>)> {
        Vec::new()
    }

    /// Colours its points by `by`, the heights along the unit `up`; a mode it cannot take
    /// colours them by the first it can. A layer with no points to colour keeps its colours.
    fn colour_points(&mut self, _by: PointColour, _up: [f64; 3]) {}

    /// A key of the colours of its vertices: it changes when [`Layer::colour_points`] colours
    /// them again, so the renderer uploads them again.
    fn colour_key(&self) -> u64 {
        0
    }

    /// The legend of the scale its points are coloured by, when it is a scale.
    fn legend(&self) -> Option<Legend> {
        None
    }

    /// The key of its batch `i` when the batch stands for one part of the product whatever its
    /// place in the list (a tile of a surface drawn by levels of detail): the renderer then holds
    /// each batch in a buffer of its own and frees it when the batch leaves the list. None: the
    /// batches are pages that only grow, held by their place.
    fn batch_key(&self, _i: usize) -> Option<u64> {
        None
    }

    /// The layer as a surface drawn by its display tree ([`crate::lod`]), when it is one.
    fn tiles(&mut self) -> Option<&mut crate::lod::TiledSurface> {
        None
    }

    fn tiles_ref(&self) -> Option<&crate::lod::TiledSurface> {
        None
    }
}

/// Layers that are drawn together, and those held back with the reason.
#[derive(Debug, Default)]
pub struct Composition<'a> {
    pub drawn: Vec<&'a dyn Layer>,
    pub held_back: Vec<(&'a ShownProduct, String)>,
}

impl std::fmt::Debug for dyn Layer + '_ {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Layer").field("product", self.product()).finish()
    }
}

/// Composes the layers of one view. The first layer sets the frame of the view; a later layer
/// is drawn only when `agree(view_frame, layer_frame)`, the engine's answer, says the frames
/// agree.
pub fn compose<'a>(layers: &'a [Box<dyn Layer>], agree: impl Fn(&str, &str) -> bool) -> Composition<'a> {
    let mut out = Composition::default();
    let Some(first) = layers.first() else { return out };
    let frame = first.product().frame.clone();
    for layer in layers {
        let shown = layer.product();
        if agree(&frame, &shown.frame) {
            out.drawn.push(layer.as_ref());
        } else {
            out.held_back
                .push((shown, format!("its frame {} is not the frame {frame} of the view", shown.frame)));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixed(ShownProduct, Vec<Geometry>);

    impl Layer for Fixed {
        fn product(&self) -> &ShownProduct {
            &self.0
        }
        fn geometry(&self) -> &[Geometry] {
            &self.1
        }
    }

    fn layer(header: &str, frame: &str) -> Box<dyn Layer> {
        Box::new(Fixed(
            ShownProduct { header: header.into(), kind: "stub".into(), frame: frame.into() },
            Vec::new(),
        ))
    }

    /// A layer in another frame is never drawn with the others: it is held back with the reason.
    #[test]
    fn layers_in_frames_that_do_not_agree_are_not_drawn_together() {
        let layers = vec![
            layer("a", "component:1/internal"),
            layer("b", "component:2/internal"),
            layer("c", "component:1/internal"),
        ];
        let c = compose(&layers, |a, b| a == b);
        let drawn: Vec<&str> = c.drawn.iter().map(|l| l.product().header.as_str()).collect();
        assert_eq!(drawn, ["a", "c"]);
        assert_eq!(c.held_back.len(), 1);
        assert!(c.held_back[0].1.contains("component:2/internal"));
    }
}
