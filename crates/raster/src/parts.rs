//! The part of the surface that the tasks of a tile need: the faces that a ray asked for its
//! pixels can meet (plans/fv/dense.md §5.14a "The part of the surface a task holds"; pxc-i8ie). A
//! task that holds the parts of its tiles, in the face order of the whole surface and with its
//! shared vertices ([`parallaxcraft_visibility::chunks`]), gives the bytes of one that holds the
//! whole surface: every query has the same hits.
//!
//! # The rays of a tile
//!
//! - The plan rays: at its pixels, those of the rim rule's halo and of the ring of the second
//!   sources ([`sample_margin`] about it), and at the nodes of the slope lattices whose heights
//!   the slopes of these pixels read ([`plan_margin`]). A plan ray meets only faces whose plan box
//!   holds it.
//! - The view segments: from a camera centre to a top point of such a pixel, or to a sub-sample of
//!   its footprint, which lies on the plane of the top's face at most half a pixel from the
//!   pixel's centre along each axis. So the points asked are bounded by the faces about the tile's
//!   pixels, each with the rise of its plane over half a pixel ([`targets`]), and the cameras that
//!   ask by the facing and the valid-region tests that come before every segment
//!   ([`parallaxcraft_visibility::reach`]).
//!
//! The measured sharpness reads nodes centred in the task's tiles ([`crate::sharp`]) and the
//! ghosting filter's cells lie in them ([`crate::ghost`]): the same rays, from the same margins.
//! The gap fill, the focus and the automatic pixel size ask rays of the whole raster or of whole
//! photos: they hold the whole surface.
//!
//! # The bounds
//!
//! The points asked are kept as boxes per square of pixels, layer of the same height and main
//! direction of the faces' normals, and the segments of a camera to a box as one bundle
//! ([`parallaxcraft_visibility::chunks::Chunks::between`]). Each square's bundles are walked once,
//! for all the tiles that read it.

use std::collections::BTreeMap;

use nalgebra::Vector3;
use parallaxcraft_visibility::SurfaceIndex;
use parallaxcraft_visibility::chunks::Chunks;
use parallaxcraft_visibility::reach::{Bound, Reach};
use rayon::prelude::*;

use crate::grid::{Grid, Rect};
use crate::surface::Scene;

/// The side of the squares of pixels whose points are bounded together, and the height of their
/// layers, on a raster of at most [`SQUARES`] of them; it doubles until they are no more, so the
/// memory of their sets of chunks is bounded.
const SQUARE: u32 = 128;
const SQUARES: u64 = 1 << 16;

/// The room about every bound, output pixels, for the rounding of the pixel positions.
const ROOM: f64 = 0.01;

/// The distance from a face, output pixels, within which a pixel's centre may still be a hit: the
/// margin of the hit test ([`parallaxcraft_visibility::BARYCENTRIC_MARGIN`]) and the rounding.
const EDGE: f64 = 1e-5;

/// The rise of a face over half a pixel, output pixels, above which a pixel centre must lie in the
/// face for its sub-samples to count (a wall's faces hold almost none, and would reach far).
const STEEP: f64 = 2.0;

/// The faces of a chunk: at most this many, or more where the surface has more than [`CHUNKS`]
/// times as many. On gopro-415 (10 M faces) 8192 chunks with squares of 128 pixels take 5 s of the
/// plan task; 4096 with squares of 64 take 11 s, for parts 4 % smaller.
const CHUNK_FACES: usize = 1024;
const CHUNKS: usize = 8192;

/// The index cut into the chunks that the parts are made of.
pub fn chunks(index: &SurfaceIndex) -> Chunks {
    index.chunks(CHUNK_FACES.max(index.faces().div_ceil(CHUNKS)))
}

/// The pixels past a tile whose samples its tasks ask: the halo of the rim rule, the ring of the
/// second sources, the patches of the sharpness nodes centred in the tile.
pub fn sample_margin() -> u32 {
    crate::colour::rim_reach().max(crate::seams::ring_margin()).max(crate::sharp::PATCH)
}

/// The pixels past a tile at which its tasks ask plan rays: the lattice nodes about the samples
/// and one more for their differences ([`crate::surface::Slopes`]).
pub fn plan_margin() -> u32 {
    sample_margin() + 2 * crate::NORMAL_STEP.max(crate::SLOPE_STEP) + 1
}

/// A set of chunks: a bit each, the lowest first.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChunkSet(pub Vec<u64>);

impl ChunkSet {
    fn none(chunks: usize) -> Self {
        Self(vec![0; chunks.div_ceil(64)])
    }

    fn add(&mut self, chunk: usize) {
        self.0[chunk / 64] |= 1 << (chunk % 64);
    }

    /// Adds the chunks of `other`.
    pub fn join(&mut self, other: &ChunkSet) {
        if self.0.len() < other.0.len() {
            self.0.resize(other.0.len(), 0);
        }
        self.0.iter_mut().zip(&other.0).for_each(|(a, b)| *a |= b);
    }

    /// The numbers of its chunks, ascending.
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        (0..64 * self.0.len()).filter(|c| self.0[c / 64] >> (c % 64) & 1 == 1)
    }
}

/// A box of points asked, in the internal frame.
#[derive(Clone, Copy, Debug)]
struct Points {
    lo: Vector3<f64>,
    hi: Vector3<f64>,
}

impl Points {
    const NONE: Points = Points {
        lo: Vector3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
        hi: Vector3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
    };

    const ALL: Points = Points { lo: Points::NONE.hi, hi: Points::NONE.lo };

    fn add(&mut self, p: &Vector3<f64>) {
        *self = if p.iter().all(|v| v.is_finite()) {
            Points { lo: self.lo.inf(p), hi: self.hi.sup(p) }
        } else {
            Points::ALL
        };
    }

    fn join(&mut self, other: &Points) {
        *self = Points { lo: self.lo.inf(&other.lo), hi: self.hi.sup(&other.hi) };
    }

    fn corners(&self) -> [Vector3<f64>; 8] {
        std::array::from_fn(|i| {
            Vector3::from_fn(|k, _| if i >> k & 1 == 0 { self.lo[k] } else { self.hi[k] })
        })
    }
}

/// The squares of a raster.
#[derive(Clone, Copy, Debug)]
struct Squares<'a> {
    grid: &'a Grid,
    side: u32,
}

/// The points of one square: the square (row, column), its layer, and the main direction of the
/// normals (an axis, and 3 more for its negative side).
type Key = ((u32, u32), i64, u8);

/// The points asked over some faces.
type Asked = BTreeMap<Key, Points>;

/// A point in the coordinates of the raster: continuous pixel column and row, model height.
fn in_pixels(scene: &Scene<'_>, grid: &Grid, p: &Vector3<f64>) -> Vector3<f64> {
    let m = scene.frame.to_model(p);
    Vector3::new(m.x / grid.pixel - grid.left as f64, grid.top as f64 - m.y / grid.pixel, m.z)
}

/// The inverse of [`in_pixels`].
fn from_pixels(scene: &Scene<'_>, grid: &Grid, p: &Vector3<f64>) -> Vector3<f64> {
    scene.plan_point(grid.plan_at(p.x, p.y), p.z)
}

/// The part of a convex polygon where `sign · p[axis] ≤ sign · bound`.
fn clip(polygon: &[Vector3<f64>], axis: usize, sign: f64, bound: f64) -> Vec<Vector3<f64>> {
    let past = |p: &Vector3<f64>| sign * (p[axis] - bound);
    let mut out = Vec::with_capacity(polygon.len() + 1);
    for (i, a) in polygon.iter().enumerate() {
        let b = &polygon[(i + 1) % polygon.len()];
        let (da, db) = (past(a), past(b));
        if da <= 0.0 {
            out.push(*a);
        }
        if (da < 0.0 && db > 0.0) || (da > 0.0 && db < 0.0) {
            out.push(a + (b - a) * (da / (da - db)));
        }
    }
    out
}

/// Whether the centre of a pixel over the box of `polygon` (a part of the face with the plan
/// triangle `t`) lies in the face, or within [`EDGE`] of it.
fn holds_centre(t: &[Vector3<f64>; 3], polygon: &[Vector3<f64>]) -> bool {
    let area = (t[1].x - t[0].x) * (t[2].y - t[0].y) - (t[1].y - t[0].y) * (t[2].x - t[0].x);
    let turn = if area < 0.0 { -1.0 } else { 1.0 };
    let ends = |axis: usize| {
        let lo = polygon.iter().map(|p| p[axis]).fold(f64::INFINITY, f64::min);
        let hi = polygon.iter().map(|p| p[axis]).fold(f64::NEG_INFINITY, f64::max);
        ((lo - 0.5 - ROOM).ceil() as i64, (hi - 0.5 + ROOM).floor() as i64)
    };
    let ((i0, i1), (j0, j1)) = (ends(0), ends(1));
    (j0..=j1).any(|j| {
        (i0..=i1).any(|i| {
            let (x, y) = (i as f64 + 0.5, j as f64 + 0.5);
            (0..3).all(|k| {
                let (a, b) = (&t[k], &t[(k + 1) % 3]);
                let (dx, dy) = (b.x - a.x, b.y - a.y);
                turn * (dx * (y - a.y) - dy * (x - a.x)) >= -EDGE * dx.hypot(dy)
            })
        })
    })
}

/// Adds the points that the pixels over one face ask to the boxes of their squares.
fn targets(
    scene: &Scene<'_>,
    squares: Squares<'_>,
    corners: &[Vector3<f64>; 3],
    normal: &Vector3<f64>,
    out: &mut Asked,
) {
    let Squares { grid, side } = squares;
    let t = corners.map(|p| in_pixels(scene, grid, &p));
    // The squares under the face's plan box.
    let span = |axis: usize, n: u32| -> Option<(u32, u32)> {
        let lo = t.iter().map(|p| p[axis]).fold(f64::INFINITY, f64::min) - ROOM;
        let hi = t.iter().map(|p| p[axis]).fold(f64::NEG_INFINITY, f64::max) + ROOM;
        (hi >= 0.0 && lo <= f64::from(n)).then(|| {
            let last = f64::from(n - 1);
            (lo.clamp(0.0, last) as u32 / side, hi.clamp(0.0, last) as u32 / side)
        })
    };
    let (Some((cx0, cx1)), Some((cy0, cy1))) = (span(0, grid.width), span(1, grid.height)) else { return };
    // The rise of the face's plane per pixel along the columns and the rows.
    let n = (t[1] - t[0]).cross(&(t[2] - t[0]));
    let rise = [-n.x / n.z, -n.y / n.z];
    let half = 0.5 + ROOM;
    let steep = half * (rise[0].abs() + rise[1].abs()) / grid.pixel;
    let main = normal.iamax();
    let facing = main as u8 + if normal[main] < 0.0 { 3 } else { 0 };
    for cy in cy0..=cy1 {
        for cx in cx0..=cx1 {
            let (x0, y0) = (f64::from(cx * side), f64::from(cy * side));
            let (x1, y1) = (x0 + f64::from(side), y0 + f64::from(side));
            let mut polygon = t.to_vec();
            for (axis, sign, bound) in
                [(0, -1.0, x0 - ROOM), (0, 1.0, x1 + ROOM), (1, -1.0, y0 - ROOM), (1, 1.0, y1 + ROOM)]
            {
                polygon = clip(&polygon, axis, sign, bound);
            }
            if polygon.is_empty() {
                continue;
            }
            // A steep face (or one whose rise is no number) reaches past itself only where it is
            // the top of a pixel.
            let reaches = steep <= STEEP || holds_centre(&t, &polygon);
            let mut points = Points::NONE;
            let mut height = 0.0;
            for p in &polygon {
                height += p.z / polygon.len() as f64;
                points.add(&from_pixels(scene, grid, p));
                if reaches {
                    for (dx, dy) in [(-half, -half), (half, -half), (-half, half), (half, half)] {
                        let q = Vector3::new(p.x + dx, p.y + dy, p.z + dx * rise[0] + dy * rise[1]);
                        points.add(&from_pixels(scene, grid, &q));
                    }
                }
            }
            let layer = (height / (f64::from(side) * grid.pixel)).floor() as i64;
            out.entry(((cy, cx), layer, facing)).or_insert(Points::NONE).join(&points);
        }
    }
}

/// The chunks that the tasks of each of the tiles `tiles` need.
pub fn tile_chunks(scene: &Scene<'_>, grid: &Grid, chunks: &Chunks, tiles: &[Rect]) -> Vec<ChunkSet> {
    let index = scene.index;
    let mut side = SQUARE;
    while u64::from(grid.width.div_ceil(side)) * u64::from(grid.height.div_ceil(side)) > SQUARES {
        side *= 2;
    }
    let squares = Squares { grid, side };
    let faces = |c: usize| {
        index.chunk_faces(chunks, c).iter().filter_map(|&f| Some((index.corners(f)?, index.face_normal(f)?)))
    };
    // Per chunk its plan box in pixels, and the points asked over its faces.
    let plan: Vec<[f64; 4]> = (0..chunks.len())
        .into_par_iter()
        .map(|c| {
            let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
            for p in faces(c).flat_map(|(corners, _)| corners) {
                let p = in_pixels(scene, grid, &p);
                b = [b[0].min(p.x), b[1].min(p.y), b[2].max(p.x), b[3].max(p.y)];
            }
            b
        })
        .collect();
    let asked: Asked = (0..chunks.len())
        .into_par_iter()
        .fold(Asked::new, |mut out, c| {
            for (corners, normal) in faces(c) {
                targets(scene, squares, &corners, &normal, &mut out);
            }
            out
        })
        .reduce(Asked::new, |a, b| {
            let (mut into, from) = if a.len() < b.len() { (b, a) } else { (a, b) };
            for (key, points) in from {
                into.entry(key).or_insert(Points::NONE).join(&points);
            }
            into
        });
    let mut by_square: BTreeMap<(u32, u32), Vec<(u8, Points)>> = BTreeMap::new();
    for ((square, _, facing), points) in asked {
        by_square.entry(square).or_default().push((facing, points));
    }
    // The chunks that the segments to each square's points can meet.
    let valid: Vec<Reach> =
        scene.cameras.iter().map(|c| Reach::valid(c.model.valid_radius().atan())).collect();
    let met: BTreeMap<(u32, u32), ChunkSet> = by_square
        .into_par_iter()
        .map(|(square, boxes)| {
            let mut met = chunks.none_met();
            for (facing, points) in boxes {
                let bound = Bound::new(&points.corners(), &normals_of(facing), 0.0);
                for (camera, valid) in scene.cameras.iter().zip(&valid) {
                    let (r, t) = (camera.rotation(), &camera.pose.translation);
                    if bound.may_see(|x| r * x + t, t, camera.centre(), valid) {
                        chunks.between(camera.centre(), &points.lo, &points.hi, &mut met);
                    }
                }
            }
            let mut set = ChunkSet::none(chunks.len());
            chunks.met(&met).for_each(|c| set.add(c));
            (square, set)
        })
        .collect();
    tiles
        .par_iter()
        .map(|r| {
            let mut set = ChunkSet::none(chunks.len());
            let m = sample_margin();
            let ends = |at: u32, n: u32| {
                (at.saturating_sub(m) / side, at.saturating_add(n.max(1) - 1).saturating_add(m) / side)
            };
            let ((cx0, cx1), (cy0, cy1)) = (ends(r.x0, r.w), ends(r.y0, r.h));
            for cy in cy0..=cy1 {
                for (_, of) in met.range((cy, cx0)..=(cy, cx1)) {
                    set.join(of);
                }
            }
            let m = f64::from(plan_margin()) + ROOM;
            let (x0, y0) = (f64::from(r.x0) - m, f64::from(r.y0) - m);
            let (x1, y1) = (f64::from(r.x0) + f64::from(r.w) + m, f64::from(r.y0) + f64::from(r.h) + m);
            for (c, b) in plan.iter().enumerate() {
                if b[0] <= x1 && b[2] >= x0 && b[1] <= y1 && b[3] >= y0 {
                    set.add(c);
                }
            }
            set
        })
        .collect()
}

/// The corners of the pyramid of the directions whose largest component is that of `facing`: they
/// bound its normals.
fn normals_of(facing: u8) -> [Vector3<f64>; 4] {
    let axis = usize::from(facing % 3);
    let sign = if facing < 3 { 1.0 } else { -1.0 };
    [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)].map(|(a, b)| {
        let mut n = Vector3::zeros();
        n[axis] = sign;
        n[(axis + 1) % 3] = a;
        n[(axis + 2) % 3] = b;
        n
    })
}
