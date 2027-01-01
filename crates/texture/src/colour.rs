//! Vertex colours of a surface (dense §5.13 "Vertex colours"; plans/plan.md §3.8).
//!
//! For each vertex and each camera of the surface's orientation, in the stable physical-image
//! order: the camera sees the vertex when the vertex faces it (the angle between the vertex
//! normal and the ray to the camera centre at most [`ColourParams::max_facing_deg`]), its
//! projection through the camera's own lens model (a frame or a fisheye camera: a fisheye sees
//! past 90° from its axis) at the vertex's level is in the raster, and the shared
//! visibility operation ([`parallaxcraft_visibility::SurfaceIndex::face_point_visible`], with a
//! face around the vertex as the target) finds it visible: only faces that share a vertex with
//! the target are self-hits, any earlier hit hides the vertex, and an undecided case gives no
//! sample. The hiding geometry includes the border fins ([`crate::index`]),
//! [`ColourParams::border_cells`] voxels wide: a near surface that the extraction ended short of
//! its true outline still hides what lies behind its edge, so a depth edge does not leave a
//! halo of the near surface's colour on the far one.
//! The colour is read bilinearly from the photo at the vertex's level in linear light. Each of the
//! four texels is back-projected through the lens model; a texel counts only when the first
//! face its ray meets is a face of the surface (not a fin) and lies near the vertex (within one
//! voxel plus [`ColourParams::tap_footprints`] pixel footprints, widened by the facing angle):
//! only footprint samples on the visible target surface enter, so a foreground edge does not
//! bleed into the colour. With less than
//! [`ColourParams::min_tap_weight`] of the bilinear weight valid, the camera gives no sample.
//! The samples are averaged in linear light with the weight cos²(facing angle): a camera that
//! faces the surface counts more. The mean is stored as 8-bit sRGB.
//!
//! A vertex with no valid sample is marked "not observed" and counted, with a third of the
//! area of each face around it. For display only, it takes the mean (in linear light) of its
//! observed neighbours along edges, else the neutral grey; never the colour of another
//! unobserved vertex, so no chains form.
//!
//! An image whose photo cannot be decoded is left out and counted. An image with an empty
//! depth map is still a colour camera (it is a camera of the orientation).
//!
//! # The ray tests on the device
//!
//! The ray tests of an image (the vertex itself, then the four texel rays of each visible
//! vertex) are asked in batches ([`Rays`]): of the CPU operation, or of the device
//! (`parallaxcraft_visibility::gpu`, kernel `visibility.rays`), whose close answers the CPU
//! operation decides (plans/speed.md §S4 "Vertex colours"). The facing test, the projection,
//! the back-projection, the nearness test, the bilinear read and the sums stay on the CPU in
//! `f64` in the same order, and a face that the device names gets its `t` from the CPU's own
//! ray–triangle function: the device path gives the colours of the CPU path bit for bit. A
//! texel ray asks for the first hit up to the reach of the vertex ([`reach`]): a hit beyond it
//! is never near the vertex, so the nearness is that of the first hit on the whole ray, and the
//! device's range stays finite.
//!
//! The images of a shared camera go further ([`Rays::Taps`], [`crate::taps`]; pxc-q4vb): the
//! device makes each texel ray from the camera's ray table and decides its nearness itself, and
//! sends back one word per vertex and the few texels it left undecided, which the CPU decides as
//! above. The colours are the same.
//!
//! # The texel rays of a shared camera
//!
//! The ray of a texel in the camera frame depends on the camera and the pixel only, and its
//! back-projection through the lens is an iterative solve (`parallaxcraft_camera`). Images of one
//! camera (the same calibration at the same level, to the bit) share a table of those rays
//! ([`PixelRays`]), filled in blocks of [`RAY_BLOCK`]² pixels the first time a texel of the block
//! is asked: each pixel is back-projected once per camera, not once per texel of every vertex in
//! every image (pxc-he26: gopro-415's C9 colour task asked 1.39 G texels of 0.90 G distinct
//! pixels of one camera, and the solves were a third of its CPU time). A camera of one image keeps
//! no table. The ray is the same either way, so are the colours.
//!
//! # The level of a vertex in an image
//!
//! Each vertex reads each image at the pyramid level that fits its footprint there (M5-07,
//! [`footprint_level`]): its side is the vertex spacing (the square root of a third of the area
//! of the faces around it), in pixels at the finest level that side times the focal length over
//! the distance to the camera centre; the level is the finest at which it covers less than two
//! pixels, so the 2 × 2 texels of the bilinear sample span the footprint and no texel is skipped.
//! The levels run from [`ColourSource::levels`]' finest (the stage gives the depth maps' level: a
//! vertex is no finer than its depth samples) to the coarsest level of the photo, so a close
//! camera reads a coarser level than a far one. The texel tests run at the vertex's level, so a
//! coarse texel that straddles a depth edge counts by its centre ray: along such an edge the band
//! of about one vertex spacing can mix the two surfaces. The samples of each level are reported
//! ([`Observed::levels`]).
//!
//! # The spatial order and the broad test
//!
//! The pass takes the vertices of its range in a spatial order (Morton order of their
//! positions, [`Ordered`]), in blocks of [`BLOCK`] and tiles of 64 blocks, each with a ball
//! around its positions and a cone around its normals ([`parallaxcraft_visibility::reach`], the
//! broad test that the orthomosaic shares; dense §5.13 "Visibility budget"). Before the facing
//! test and the projection of each vertex, an image leaves out a tile, then a block, none of
//! whose vertices can pass them (pxc-b02m: gopro-415's colour task projected every vertex in
//! every image, 415 × 6.85 M, and 22 % were seen): its normals all lie further than the facing
//! angle from the direction to the camera centre, or its ball lies outside the cone of the
//! camera's valid region (the frame model's `atan` of its valid radius, the fisheye model's field
//! angle, which can pass 90°; outside it [`CameraModel::project`] gives no projection). An image
//! that keeps a block of a range is a candidate of it ([`Observed::candidates`]). Each bound adds
//! to the angles a slack of `10⁻⁶` rad and to the ball's radius `10⁻⁹` of the magnitudes it
//! meets, far above the rounding of the per-vertex tests in `f64` (some `10⁻¹⁶` of them): a
//! vertex of a part left out fails its own tests too, so the set of vertices seen is the same. A
//! vertex's sum is over the images in image order whatever the order of the vertices, so the
//! colours are the same; the spatial order also keeps the texel, photo and device reads of
//! nearby vertices together.
//!
//! # Start values
//!
//! | Value | Start | Reason |
//! | --- | --- | --- |
//! | max_facing_deg | 80° | Beyond it a texel spreads over more than five vertex spacings |
//! | tap_footprints | 2 | Two pixels on the surface, divided by the facing cosine |
//! | min_tap_weight | 0.5 | At least half of the bilinear sample is of this surface |
//! | border_cells | 1 | An open border stops at most a cell short of the measured surface (a cell needs eight known corners) |
//! | neutral | sRGB (128, 128, 128) | Mid grey for display |

use std::collections::BTreeMap;
use std::ops::{Range, RangeInclusive};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};

use nalgebra::{Vector2, Vector3};
use parallaxcraft_camera::{Camera, CameraModel, Projection};
use parallaxcraft_fusion::colour::{ColourImage, WindowBounds, linear_to_srgb8, srgb_to_linear};
use parallaxcraft_types::Pose;
use parallaxcraft_types::canonical::format_es_number;
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use rayon::slice::{ParallelSlice, ParallelSliceMut};

use parallaxcraft_gpu::GpuError;
use parallaxcraft_visibility::rays::{
    Beam, FIRST_WORDS, FirstAnswer, Ray, RayService, Segment, SegmentAnswer, Target,
};
use parallaxcraft_visibility::reach::{Bound, Reach};
use parallaxcraft_visibility::{Hit, Seen, SurfaceIndex};

use crate::index::HidingIndex;
use crate::taps::{FAR, LISTED, NEAR, PRESENT, TapImage, TapVertex, Taps, texel_bits};

/// The id and version of the colour kernel.
pub const COLOUR_KERNEL: &str = "texture.cpu_vertex_colour/2";

/// The colour of a vertex with no observed neighbour (sRGB, display only).
pub const NEUTRAL: [u8; 3] = [128, 128, 128];

/// The computation inputs of the colour pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColourParams {
    pub max_facing_deg: f64,
    pub tap_footprints: f64,
    pub min_tap_weight: f64,
    /// The width of the border fins in voxels.
    pub border_cells: f64,
}

impl Default for ColourParams {
    fn default() -> Self {
        Self { max_facing_deg: 80.0, tap_footprints: 2.0, min_tap_weight: 0.5, border_cells: 1.0 }
    }
}

impl ColourParams {
    /// The values in canonical text, with the kernel.
    pub fn canonical(&self) -> std::collections::BTreeMap<String, String> {
        let num = |v: f64| format_es_number(v).unwrap_or_else(|_| "NaN".into());
        let mut m = std::collections::BTreeMap::new();
        m.insert("colour.kernel".into(), COLOUR_KERNEL.into());
        m.insert("colour.visibility_kernel".into(), parallaxcraft_visibility::KERNEL_VERSION.to_string());
        m.insert("colour.max_facing_deg".into(), num(self.max_facing_deg));
        m.insert("colour.tap_footprints".into(), num(self.tap_footprints));
        m.insert("colour.min_tap_weight".into(), num(self.min_tap_weight));
        m.insert("colour.border_cells".into(), num(self.border_cells));
        m
    }
}

/// The cameras and photos of the colour pass.
pub trait ColourSource {
    type Error;
    /// The colour cameras, in the stable physical-image order.
    fn images(&self) -> usize;
    /// The pyramid levels of image `i` that the pass may sample, finest first (level 0 is the
    /// photo, level `l` its `2^l` times smaller raster): each vertex takes the level that fits its
    /// footprint, within these ([`footprint_level`]).
    fn levels(&self, i: usize) -> RangeInclusive<u32>;
    /// The lens model of image `i` at `level` (one of [`ColourSource::levels`]) and its pose
    /// (internal frame to camera, the same at every level).
    fn view(&self, i: usize, level: u32) -> Result<(Camera, Pose), Self::Error>;
    /// The photo of image `i` at each level of `seen`, in that order, in linear light: at least
    /// the part that bilinear reads at the raster positions of its bounds need
    /// (`WindowBounds::window` with no margin). A source may give the whole raster or only that
    /// window (pxc-118o: a range of vertices sees a part of most photos, and the whole level of
    /// hundreds of photos does not fit a cache), and may decode the photo once for all levels;
    /// the colours are the same. None when it cannot be decoded.
    fn photos(&self, i: usize, seen: &[(u32, WindowBounds)])
    -> Result<Option<Vec<ColourImage>>, Self::Error>;
    fn cancelled(&self) -> bool;
}

/// The colour pass stopped.
#[derive(Debug, Clone, PartialEq)]
pub enum ColourError<E> {
    Source(E),
    Cancelled,
    /// The device of the ray tests failed (its limits, its memory, a lost device).
    Gpu(GpuError),
}

/// Who answers the ray tests of the colour pass.
#[derive(Clone, Copy)]
pub enum Rays<'a> {
    /// The CPU visibility operation.
    Cpu,
    /// The device's answers over the same index, each close one decided by the CPU operation.
    Device(&'a dyn RayService),
    /// The device's segments, texel rays and nearness for the images whose camera has a ray table
    /// on the device, the undecided ones decided by the CPU ([`crate::taps`]); the device's
    /// answers ([`Taps::rays`]) for the other images.
    Taps(&'a dyn Taps),
}

impl std::fmt::Debug for Rays<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Rays::Cpu => "Rays::Cpu",
            Rays::Device(_) => "Rays::Device",
            Rays::Taps(_) => "Rays::Taps",
        })
    }
}

impl Rays<'_> {
    /// The vertices of an image tested together: few on the CPU (the work stays in the cache),
    /// many on the device (one round trip each).
    fn batch(&self) -> usize {
        match self {
            Rays::Cpu => 256,
            Rays::Device(_) => 1 << 16,
            Rays::Taps(t) => t.most_vertices().clamp(1, 1 << 16),
        }
    }

    fn visible(&self, index: &SurfaceIndex, queries: &[Segment]) -> Result<Vec<bool>, GpuError> {
        let answers = match self {
            Rays::Cpu => vec![SegmentAnswer::Close; queries.len()],
            Rays::Device(d) => d.segments(queries)?,
            Rays::Taps(t) => t.rays().segments(queries)?,
        };
        Ok(answers
            .into_iter()
            .zip(queries)
            .map(|(a, q)| index.confirm_segment(q, a) == Seen::Visible)
            .collect())
    }

    /// Whether the first hit of each ray `j` is a face of the surface (not a fin) near the
    /// vertex of `end(j)`, as the CPU operation and its `t` decide it, into `near`. A clear
    /// device hit whose `t` interval decides it ([`near_in`]) needs no CPU test
    /// of its face: its confirmation would be that face with a `t` in the interval. So does an
    /// answer among faces with a finite interval, which holds the `t` of its first hit. The
    /// device's answers go into `answers`, kept for the next batch, and are decided after in one
    /// loop (pxc-sf35: deciding each as it is read, through the callback, cost more).
    fn near_hits(
        &self,
        hiding: &HidingIndex,
        origin: &Vector3<f64>,
        beams: &[Beam],
        end: impl Fn(usize) -> Near,
        answers: &mut Vec<FirstAnswer>,
        near: &mut Vec<bool>,
    ) -> Result<(), GpuError> {
        answers.clear();
        match self {
            Rays::Cpu => answers.resize(beams.len(), FirstAnswer::Close),
            Rays::Device(d) => d.first_hits_from(origin, beams, answers)?,
            Rays::Taps(t) => t.rays().first_hits_from(origin, beams, answers)?,
        }
        near.clear();
        near.extend(
            answers.iter().enumerate().map(|(j, a)| decide(hiding, &beams[j].from(origin), &end(j), *a)),
        );
        Ok(())
    }
}

/// Whether the first hit of ray `r` is a face of the surface (not a fin) near `vertex`, from the
/// device's answer `a` as the CPU operation and its `t` decide it. A clear device hit whose `t`
/// interval decides it ([`near_in`]) needs no CPU test of its face: its confirmation would be
/// that face with a `t` in the interval. So does an answer among faces with a finite interval,
/// which holds the `t` of its first hit.
fn decide(hiding: &HidingIndex, r: &Ray, vertex: &Near, a: FirstAnswer) -> bool {
    match a {
        FirstAnswer::Hit { face, lo, hi } => {
            let (lo, hi) = (f64::from(lo), f64::from(hi));
            // The confirmation is this face: its CPU t lies in [lo, hi] within the range.
            if lo >= f64::MIN_POSITIVE && hi <= r.t_max {
                if hiding.is_fin(face) {
                    return false;
                }
                if let Some(near) = vertex.on(r, lo, hi) {
                    return near;
                }
            }
        }
        // A finite interval: the confirmation is one of the faces, with its CPU t in [lo, hi]
        // within the range (pxc-b02m). Far at every t of it is not near whichever face it is;
        // near at every t is near when none is a fin.
        FirstAnswer::Among { count, faces, lo, hi } => {
            let (lo, hi) = (f64::from(lo), f64::from(hi));
            if lo >= f64::MIN_POSITIVE && hi <= r.t_max {
                match vertex.on(r, lo, hi) {
                    Some(false) => return false,
                    Some(true) if !faces[..count as usize].iter().any(|f| hiding.is_fin(*f)) => {
                        return true;
                    }
                    _ => {}
                }
            }
        }
        FirstAnswer::Miss | FirstAnswer::Close => {}
    }
    hiding.index().confirm_first(r, a).is_some_and(|h| near_hit(hiding, r, &h, &vertex.p, vertex.tolerance))
}

/// Whether hit `h` of ray `r` is near the vertex `p`: a face of the surface (a fin only hides)
/// within `tolerance` of `p`.
fn near_hit(hiding: &HidingIndex, r: &Ray, h: &Hit, p: &Vector3<f64>, tolerance: f64) -> bool {
    !hiding.is_fin(h.face) && (r.origin + r.dir * h.t - p).norm() <= tolerance
}

/// The nearness test of [`near_hit`] at every `t` in `[lo, hi]` when they all give one answer,
/// else None ([`Near::on`] of the vertex at `p`).
pub fn near_in(r: &Ray, lo: f64, hi: f64, p: &Vector3<f64>, tolerance: f64) -> Option<bool> {
    Near::new(&r.origin, *p, tolerance).on(r, lo, hi)
}

/// The slack of the nearness test on an interval and of a unit direction's length.
const SLACK: f64 = 1.0 / 1_099_511_627_776.0;

/// Whether a direction whose computed squared length is `dd` is a unit direction for the bounds
/// of [`Near::on`] and [`reach_along`]: its length lies within `2⁻⁴⁰` of 1 (the computed square
/// is off by at most `2⁻⁵¹`, so the length within `2⁻⁴¹ + 2⁻⁵²`). Every texel ray is one: a
/// back-projection gives a unit direction and the rotation keeps its length within a few
/// roundings (pxc-umfa: a square root and a division less for each of 1.4 G texel rays).
fn unit(dd: f64) -> bool {
    (1.0 - SLACK..=1.0 + SLACK).contains(&dd)
}

/// The nearness test of a vertex at `p` for the rays from `o`: its tolerance, and the terms of
/// the rounding slack that are the vertex's own (`|o|₁ + |p|₁ + tolerance`), computed once for
/// all its texel rays.
#[derive(Clone, Copy, Debug)]
pub struct Near {
    pub p: Vector3<f64>,
    pub tolerance: f64,
    pub(crate) own: f64,
}

impl Near {
    pub fn new(o: &Vector3<f64>, p: Vector3<f64>, tolerance: f64) -> Self {
        Self { p, tolerance, own: o.abs().sum() + p.abs().sum() + tolerance }
    }

    /// The nearness test of [`near_hit`] for ray `r` (from the `o` of [`Near::new`]) at every `t`
    /// in `[lo, hi]` when they all give one answer, else None. The computed distance at any `t`
    /// differs from the exact distance of the `f64` inputs at that `t` by far less than `e`
    /// (three roundings of at most `2⁻⁵³` of `|o| + |d|t + |p|` in each component, a few of the
    /// distance itself in the norm; `e` takes `2⁻⁴⁰`), and the exact distance moves by at most
    /// `|d|·(hi − lo)/2` from the midpoint `m`, `|d|` at most `1 + 2⁻⁴⁰` for a unit direction
    /// ([`unit`]): so when the computed distance at `m` is below the tolerance by more than both,
    /// every `t` gives near, and when it is above by more than both, none does. A bound that
    /// decides fewer cases leaves them to the CPU's own `t`, so the colours are the same.
    pub fn on(&self, r: &Ray, lo: f64, hi: f64) -> Option<bool> {
        if !(0.0 <= lo && lo <= hi && hi.is_finite()) {
            return None;
        }
        let (o, d) = (&r.origin, &r.dir);
        let m = 0.5 * (lo + hi);
        let c = (o + d * m - self.p).norm();
        let dd = d.norm_squared();
        let length = if unit(dd) { 1.0 + SLACK } else { dd.sqrt() };
        let reach = length * (hi - lo) * 0.5 * (1.0 + SLACK);
        let e = SLACK * (self.own + d.abs().sum() * hi + c);
        if c + reach + e < self.tolerance {
            Some(true)
        } else if c - reach - e > self.tolerance {
            Some(false)
        } else {
            None
        }
    }
}

/// The end of a texel ray's range (the module document): a hit with a larger `t` is farther
/// than `tolerance` from the vertex `p` also as the nearness test computes it. The terms of
/// `2⁻⁴⁰` are far above the rounding of that test (`2⁻⁵⁰` of the coordinates and of the
/// distance), so the reach is a bound, not an estimate.
pub fn reach(o: &Vector3<f64>, d: &Vector3<f64>, p: &Vector3<f64>, tolerance: f64) -> f64 {
    reach_along(reach_distance(o, p, tolerance), d)
}

const REACH_SLACK: f64 = 1.0 / 1_099_511_627_776.0;

/// The distance of [`reach`], the same for every ray from `o` to near `p`.
fn reach_distance(o: &Vector3<f64>, p: &Vector3<f64>, tolerance: f64) -> f64 {
    (o - p).norm() + tolerance + REACH_SLACK * (o.norm() + p.norm())
}

/// [`reach`] of a ray of direction `d` from its distance ([`reach_distance`]). A unit direction
/// ([`unit`], its length at least `1 − 2⁻⁴⁰`) takes `distance·(1 + 2⁻³⁸)`, above
/// `distance/|d|·(1 + 2⁻⁴⁰)` by far more than the roundings: a bound too.
fn reach_along(distance: f64, d: &Vector3<f64>) -> f64 {
    const UNIT_REACH: f64 = 1.0 + 4.0 * SLACK;
    let dd = d.norm_squared();
    let t = if unit(dd) { distance * UNIT_REACH } else { distance / dd.sqrt() * (1.0 + REACH_SLACK) };
    if t.is_finite() && t >= 0.0 { t } else { f64::INFINITY }
}

/// The vertices of a range of a surface as the colour pass sees them: their positions, their
/// area-weighted normals of unit length (zero where their faces have no area) and the first face
/// around each, held for the range only (pxc-hxps: a task held them for the whole surface
/// whatever its range); the pass takes them into its spatial order ([`Ordered`]).
#[derive(Clone, Debug)]
pub struct RangeVertices {
    pub(crate) first: usize,
    pub(crate) positions: Vec<Vector3<f64>>,
    pub(crate) normals: Vec<Vector3<f64>>,
    /// The first face around each vertex (in face order); `u32::MAX`: none.
    pub(crate) faces: Vec<u32>,
    /// The side of the vertex's footprint on the surface: the square root of its area, a third
    /// of the area of each face around it ([`footprint_level`]).
    pub(crate) spacing: Vec<f64>,
}

impl RangeVertices {
    /// The vertices `range` of the surface of `positions` and `faces` (vertex numbers checked
    /// by the caller).
    pub fn new<P: Copy + Into<Vector3<f64>>>(
        positions: &[P],
        faces: &[[u32; 3]],
        range: Range<usize>,
    ) -> Self {
        let first = range.start;
        let n = range.len();
        let mut sums = vec![Vector3::zeros(); n];
        let mut around = vec![u32::MAX; n];
        let mut area = vec![0f64; n];
        let at = |v: u32| (v as usize).checked_sub(first).filter(|k| *k < n);
        for (k, f) in faces.iter().enumerate() {
            if f.iter().all(|v| at(*v).is_none()) {
                continue;
            }
            let [a, b, c]: [Vector3<f64>; 3] = f.map(|i| positions[i as usize].into());
            let w = (b - a).cross(&(c - a));
            let third = w.norm() / 6.0;
            for v in f {
                if let Some(i) = at(*v) {
                    sums[i] += w;
                    area[i] += third;
                    if around[i] == u32::MAX {
                        around[i] = k as u32;
                    }
                }
            }
        }
        Self {
            first,
            positions: positions[range].iter().map(|p| (*p).into()).collect(),
            normals: sums
                .into_iter()
                .map(|v| if v.norm() > 0.0 { v.normalize() } else { Vector3::zeros() })
                .collect(),
            faces: around,
            spacing: area.into_iter().map(f64::sqrt).collect(),
        }
    }

    /// The vertex numbers of the range.
    pub fn range(&self) -> Range<usize> {
        self.first..self.first + self.positions.len()
    }
}

/// The linear colours of a range of vertices (None: not observed), and the images used.
#[derive(Clone, Debug, PartialEq)]
pub struct Observed {
    pub colours: Vec<Option<[f64; 3]>>,
    /// Images that gave a sample to a vertex of the range.
    pub images: u64,
    /// Images left out because their photo cannot be decoded.
    pub undecodable: u64,
    /// The ray tests that the pass asked (the segments and the texel rays): the same on both
    /// paths, for the task's statistics, never for its result.
    pub ray_queries: u64,
    /// The candidate images: those that the broad test kept for a block of the range
    /// ([`parallaxcraft_visibility::reach`]; dense §5.13 "Visibility budget"), for the report.
    pub candidates: u64,
    /// The samples taken at each pyramid level ([`footprint_level`]), for the report.
    pub levels: BTreeMap<u32, u64>,
    /// Busy time per step, summed over the threads (statistics only, never compared).
    pub busy: Busy,
}

/// The busy time of the steps of the colour pass, in nanoseconds, summed over the threads
/// (pxc-oj58): statistics beside the result. Two are always equal, so a result compares by its
/// colours.
#[derive(Clone, Copy, Debug, Default)]
pub struct Busy {
    /// The block cull, the facing test and the projection.
    pub facing: u64,
    /// The photo read and decode.
    pub photo: u64,
    /// The queries and the tap vertices made for a batch.
    pub build: u64,
    /// The device batch (or, on the CPU path, the ray tests), wall time of the calling thread.
    pub rays: u64,
    /// The answers: the segment confirm, the texel decisions and the colour reads (tap path), or
    /// the sums of a batch (CPU path).
    pub answers: u64,
    /// Of `answers`, the segment confirms, from every 64th call scaled.
    pub confirm: u64,
    /// Of `answers`, the texel decisions of the CPU (the ray walk of `decide`).
    pub decide: u64,
    /// Of `answers`, the texel directions of the CPU's texels (the table's fills included).
    pub direction: u64,
}

impl PartialEq for Busy {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Busy {
    fn add(&mut self, o: &Busy) {
        self.facing += o.facing;
        self.photo += o.photo;
        self.build += o.build;
        self.rays += o.rays;
        self.answers += o.answers;
        self.confirm += o.confirm;
        self.decide += o.decide;
        self.direction += o.direction;
    }

    /// The steps by name, in milliseconds.
    pub fn millis(&self) -> [(&'static str, u64); 8] {
        [
            ("facing", self.facing / 1_000_000),
            ("photo", self.photo / 1_000_000),
            ("build", self.build / 1_000_000),
            ("rays", self.rays / 1_000_000),
            ("answers", self.answers / 1_000_000),
            ("confirm", self.confirm / 1_000_000),
            ("decide", self.decide / 1_000_000),
            ("direction", self.direction / 1_000_000),
        ]
    }
}

fn since(t: std::time::Instant) -> u64 {
    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// What one image gives the vertices of a range.
enum Taken {
    /// No vertex of the range is in its raster, or the photo gave no sample.
    Nothing,
    Undecodable,
    /// The samples, in rank order.
    Samples(Vec<Sample>),
}

/// A sample of an image: the rank of the spatial order, the weighted colour term, and the weight.
type Sample = (usize, [f64; 3], f64);

/// What one image gives, the ray tests it asked for, whether the broad test kept it, and its
/// samples by level.
struct Sampled {
    taken: Taken,
    queries: u64,
    busy: Busy,
    candidate: bool,
    levels: Vec<(u32, u64)>,
}

/// The side of a block of a [`PixelRays`] table, in pixels.
pub const RAY_BLOCK: u32 = 32;

/// The bytes a [`PixelRays`] table of `camera` holds when every block is filled.
pub fn ray_table_bytes(camera: &Camera) -> u64 {
    let (w, h) = camera.size();
    let pad = |n: u32| u64::from(n.div_ceil(RAY_BLOCK) * RAY_BLOCK);
    pad(w) * pad(h) * std::mem::size_of::<[f64; 3]>() as u64
}

/// The levels of image `i` (from its finest) that a vertex of a tile the image does not leave out
/// can take: each tile's least and largest footprint from its ball (the distance within the
/// radius, widened by `10⁻⁹`) and its spacings. A superset of the levels the vertices take; none
/// when the image's view fails (its pass fails in its turn).
fn levels_needed<S: ColourSource>(ordered: &Ordered, source: &S, i: usize) -> Option<Vec<bool>> {
    let (fine, coarse) = level_range(source.levels(i));
    let (camera, pose) = source.view(i, fine).ok()?;
    let (centre, f, valid) = (pose.centre(), camera.terms().f, valid_cone(&camera));
    let mut out = vec![false; (coarse - fine) as usize + 1];
    for (tile, &(lo, hi)) in ordered.tiles.iter().zip(&ordered.spacings) {
        if tile.faces_away(&centre) || outside(tile, &pose, &valid) {
            continue;
        }
        let (d, r) = ((centre - tile.centre()).norm(), tile.radius());
        let (near, far) = ((d - r) * (1.0 - 1e-9), (d + r) * (1.0 + 1e-9));
        let first = if far.is_finite() { footprint_level(lo, far, f, fine, coarse) } else { fine };
        let last = if near > 0.0 && near.is_finite() && hi.is_finite() {
            footprint_level(hi, near, f, fine, coarse)
        } else {
            coarse
        };
        for k in first.min(last)..=last.max(first) {
            out[(k - fine) as usize] = true;
        }
    }
    Some(out)
}

/// The cameras that get [`PixelRays`] tables: those of two images or more, the same to the bit
/// (the module document). Returns the table of each image (`None`: its own camera, or no
/// camera) and the cameras of the tables.
pub fn shared_cameras<C: std::fmt::Debug + Clone>(cameras: &[Option<C>]) -> (Vec<Option<usize>>, Vec<C>) {
    // The debug form of a camera gives each of its numbers to the bit (and -0 apart from 0).
    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, c) in cameras.iter().enumerate() {
        if let Some(c) = c {
            groups.entry(format!("{c:?}")).or_default().push(i);
        }
    }
    let mut table = vec![None; cameras.len()];
    let mut shared = Vec::new();
    let mut groups: Vec<Vec<usize>> = groups.into_values().filter(|g| g.len() > 1).collect();
    groups.sort_unstable();
    for g in groups {
        for &i in &g {
            table[i] = Some(shared.len());
        }
        shared.extend(cameras[g[0]].clone());
    }
    (table, shared)
}

/// The lens models of an image at each of its levels, from the finest ([`ColourSource::levels`]):
/// images of one physical camera share them, and the [`PixelRays`] tables of each level.
#[derive(Clone, Debug)]
pub struct Chain {
    pub fine: u32,
    pub cameras: Vec<Camera>,
}

/// The finest and the coarsest level of a source's range (an empty range: its first level only).
pub fn level_range(levels: RangeInclusive<u32>) -> (u32, u32) {
    let (fine, coarse) = levels.into_inner();
    (fine, coarse.max(fine))
}

/// The level of a vertex whose footprint side is `spacing` at `dist` from the camera centre, in an
/// image whose focal length at the level `fine` is `f`, within `fine..=coarse`: the finest level at
/// which the footprint covers less than two pixels, so the bilinear sample of its 2 × 2 texels
/// spans it (dense §5.13 "Vertex colours": the level that fits the footprint). The footprint in
/// pixels is `spacing · f / dist` at the level `fine`, halved at each coarser level, the halving
/// exact in `f64`, so the level does not depend on a logarithm's rounding. A footprint that is
/// not finite or not positive takes `fine`.
pub fn footprint_level(spacing: f64, dist: f64, f: f64, fine: u32, coarse: u32) -> u32 {
    let mut px = spacing * f / dist;
    let mut level = fine;
    while level < coarse && px >= 2.0 {
        px *= 0.5;
        level += 1;
    }
    level
}

/// The camera-frame directions of the texel rays of one camera ([`RAY_BLOCK`]² pixels a block,
/// each block filled the first time one of its pixels is asked): `back_project` once a pixel. The
/// device's table of the camera is made from it ([`crate::taps::RayTable`]).
#[derive(Debug)]
pub struct PixelRays {
    camera: Camera,
    width: u32,
    height: u32,
    across: u32,
    /// The directions of a block's pixels, row by row (`NaN`: the pixel has no ray).
    blocks: Vec<OnceLock<Box<[[f64; 3]]>>>,
}

impl PixelRays {
    pub(crate) fn new(camera: Camera) -> Self {
        let (width, height) = camera.size();
        let across = width.div_ceil(RAY_BLOCK);
        let blocks =
            (0..across as usize * height.div_ceil(RAY_BLOCK) as usize).map(|_| OnceLock::new()).collect();
        Self { camera, width, height, across, blocks }
    }

    /// The camera whose pixels' rays these are.
    pub(crate) fn camera(&self) -> &Camera {
        &self.camera
    }

    /// The direction of the ray of the pixel at whole-number raster coordinates (x, y), as
    /// [`texel_direction`] gives it.
    pub(crate) fn direction(&self, x: f64, y: f64) -> Option<Vector3<f64>> {
        let (px, py) = (x as u32, y as u32);
        if !(x >= 0.0 && y >= 0.0 && px < self.width && py < self.height) {
            return texel_direction(&self.camera, x, y);
        }
        let (x0, y0) = (px - px % RAY_BLOCK, py - py % RAY_BLOCK);
        let (x1, y1) = ((x0 + RAY_BLOCK).min(self.width), (y0 + RAY_BLOCK).min(self.height));
        let block =
            self.blocks[((y0 / RAY_BLOCK) * self.across + x0 / RAY_BLOCK) as usize].get_or_init(|| {
                (y0..y1)
                    .flat_map(|v| (x0..x1).map(move |u| (u, v)))
                    .map(|(u, v)| {
                        texel_direction(&self.camera, f64::from(u), f64::from(v))
                            .map_or([f64::NAN; 3], Into::into)
                    })
                    .collect()
            });
        let d = block[((py - y0) * (x1 - x0) + (px - x0)) as usize];
        (!d[0].is_nan()).then(|| Vector3::from(d))
    }
}

/// The direction of the ray of the pixel (x, y) in the camera frame; None where it has none. A
/// frame camera's rays start at the centre (origin zero).
pub(crate) fn texel_direction(camera: &Camera, x: f64, y: f64) -> Option<Vector3<f64>> {
    camera.back_project(&Vector2::new(x, y)).ok().map(|r| r.direction.into_inner())
}

/// The vertices of a block of the spatial order (the module document).
pub const BLOCK: usize = 64;

/// The blocks of a tile of the spatial order (the module document): an image tests a tile's
/// bound before its blocks'.
pub const TILE_BLOCKS: usize = 64;

/// The vertices of a range in the spatial order, each rank with its vertex, position, normal,
/// footprint side and first face around it, the blocks of [`BLOCK`] ranks and the tiles of
/// [`TILE_BLOCKS`] blocks (the module document).
pub(crate) struct Ordered {
    pub(crate) vertex: Vec<u32>,
    pub(crate) position: Vec<Vector3<f64>>,
    pub(crate) normal: Vec<Vector3<f64>>,
    spacing: Vec<f64>,
    /// The first face around the vertex; `u32::MAX` when it has none.
    face: Vec<u32>,
    pub(crate) blocks: Vec<Bound>,
    pub(crate) tiles: Vec<Bound>,
    /// The least and the largest vertex spacing of each tile (the least 0 when a spacing is not
    /// finite: that vertex takes the finest level).
    spacings: Vec<(f64, f64)>,
}

impl Ordered {
    /// The vertices of a range in Morton order of their positions (ties and non-finite
    /// positions by vertex number, at the end), with the facing angle whose cosine is
    /// `cos_max`; each layer of `vertices` is let go once it is in that order.
    pub(crate) fn new(vertices: RangeVertices, cos_max: f64) -> Self {
        let RangeVertices { first, positions, normals, faces, spacing } = vertices;
        let finite = |p: &Vector3<f64>| p.iter().all(|c| c.is_finite());
        let (mut lo, mut hi) = (Vector3::repeat(f64::INFINITY), Vector3::repeat(f64::NEG_INFINITY));
        for p in positions.iter().filter(|p| finite(p)) {
            lo = lo.inf(p);
            hi = hi.sup(p);
        }
        const BITS: u32 = 21;
        let top = f64::from((1u32 << BITS) - 1);
        let scale = (hi - lo).map(|e| if e > 0.0 { top / e } else { 0.0 });
        let code = |p: &Vector3<f64>| -> u64 {
            if !finite(p) {
                return u64::MAX;
            }
            let mut c = 0u64;
            for k in 0..3 {
                let q = (((p[k] - lo[k]) * scale[k]).clamp(0.0, top)) as u64;
                for b in 0..u64::from(BITS) {
                    c |= ((q >> b) & 1) << (3 * b + k as u64);
                }
            }
            c
        };
        let mut keys: Vec<(u64, u32)> =
            positions.iter().enumerate().map(|(k, p)| (code(p), (first + k) as u32)).collect();
        keys.par_sort_unstable();
        let vertex: Vec<u32> = keys.into_iter().map(|(_, v)| v).collect();
        let at = |v: &u32| *v as usize - first;
        let position: Vec<Vector3<f64>> = vertex.iter().map(|v| positions[at(v)]).collect();
        drop(positions);
        let normal: Vec<Vector3<f64>> = vertex.iter().map(|v| normals[at(v)]).collect();
        drop(normals);
        let face = vertex.iter().map(|v| faces[at(v)]).collect();
        drop(faces);
        let spacing: Vec<f64> = vertex.iter().map(|v| spacing[at(v)]).collect();
        let blocks = position
            .par_chunks(BLOCK)
            .zip(normal.par_chunks(BLOCK))
            .map(|(p, n)| Bound::new(p, n, cos_max))
            .collect();
        let tiles = position
            .par_chunks(BLOCK * TILE_BLOCKS)
            .zip(normal.par_chunks(BLOCK * TILE_BLOCKS))
            .map(|(p, n)| Bound::new(p, n, cos_max))
            .collect();
        let spacings = spacing
            .par_chunks(BLOCK * TILE_BLOCKS)
            .map(|s: &[f64]| {
                s.iter().fold((f64::INFINITY, 0f64), |(lo, hi), &v| {
                    if v.is_finite() { (lo.min(v), hi.max(v)) } else { (0.0, hi) }
                })
            })
            .collect();
        Self { vertex, position, normal, spacing, face, blocks, tiles, spacings }
    }
}

/// Whether no vertex of a block (or of a tile of blocks) has a projection in `pose`'s camera,
/// whose valid region is `valid` ([`parallaxcraft_visibility::reach`]).
pub(crate) fn outside(bound: &Bound, pose: &Pose, valid: &Reach) -> bool {
    bound.outside(&pose.scene_to_camera(&bound.ball_of().0), &pose.translation, valid)
}

/// The cone test of a camera's valid disc: its angle from the optical axis (`atan(r)` of the frame
/// model's radius, the fisheye model's field angle θ itself, which may pass 90°) and the slack
/// (the module document).
pub(crate) fn valid_cone(camera: &Camera) -> Reach {
    let angle = match camera {
        Camera::Frame(c) => c.valid_radius().atan(),
        Camera::Fisheye(c) => c.valid_radius(),
    };
    Reach::valid(angle)
}

/// The colour samples of the vertices of a range of a surface (see the module text). `hiding`
/// is the index of the surface with its fins; `resolution` is its voxel size;
/// `rays` answers the ray tests (the same colours either way). The images are sampled in
/// parallel (the threads of the caller's pool) and their samples are summed in image order, so
/// the colours do not depend on the thread count. A vertex's colour is the sum of its own terms
/// only, so neither do they depend on the range: one pass over a large range decodes each photo
/// once where passes over its parts decode it once each (pxc-crrd).
///
/// The images are taken in order, and an image's samples are summed as soon as it and every
/// image before it are done, so the pass holds the samples of at most [`AHEAD`] images per
/// thread (pxc-crrd: it held those of every image, ~40 bytes per sample, 3 GB for a range of 1 M
/// vertices of `gopro-415`). The first failure in image order is returned, as from the
/// sequential pass; no image after it is started.
pub fn observe<S: ColourSource + Sync>(
    hiding: &HidingIndex,
    vertices: RangeVertices,
    resolution: f64,
    params: &ColourParams,
    source: &S,
    rays: Rays<'_>,
) -> Result<Observed, ColourError<S::Error>>
where
    S::Error: Send,
{
    let n = source.images();
    let range = vertices.range();
    // The ray tables of the cameras that images share, at each of their levels. An image whose
    // view fails gets none: its failure comes in image order from its own pass.
    let chains: Vec<Option<Chain>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (fine, coarse) = level_range(source.levels(i));
            let cameras: Option<Vec<Camera>> =
                (fine..=coarse).map(|l| source.view(i, l).ok().map(|(c, _)| c)).collect();
            cameras.map(|cameras| Chain { fine, cameras })
        })
        .collect();
    let (table_of, shared) = shared_cameras(&chains);
    drop(chains);
    let cos_max = params.max_facing_deg.to_radians().cos();
    let ordered = Ordered::new(vertices, cos_max);
    let tables: Vec<Vec<PixelRays>> =
        shared.into_iter().map(|c| c.cameras.into_iter().map(PixelRays::new).collect()).collect();
    // The tables on the device of the tap path (crate::taps), by shared camera and level: only
    // at the levels a vertex can take in an image of the camera (a table back-projects every
    // pixel of its level). A level without one reads its rays on the CPU, the same rays.
    let on_device: Vec<Vec<Option<usize>>> = match rays {
        Rays::Taps(t) => {
            let mut needed: Vec<Vec<bool>> = tables.iter().map(|t| vec![false; t.len()]).collect();
            let per_image: Vec<Option<(usize, Vec<bool>)>> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let g = table_of[i]?;
                    Some((g, levels_needed(&ordered, source, i)?))
                })
                .collect();
            for (g, levels) in per_image.into_iter().flatten() {
                for (k, on) in levels.into_iter().enumerate() {
                    if let Some(n) = needed[g].get_mut(k) {
                        *n |= on;
                    }
                }
            }
            let flat: Vec<&PixelRays> = tables
                .iter()
                .zip(&needed)
                .flat_map(|(t, need)| t.iter().zip(need).filter(|(_, n)| **n).map(|(t, _)| t))
                .collect();
            let mut on = t.tables(&flat).map_err(ColourError::Gpu)?.into_iter();
            needed
                .iter()
                .map(|need| need.iter().map(|n| if *n { on.next().flatten() } else { None }).collect())
                .collect()
        }
        _ => tables.iter().map(|t| vec![None; t.len()]).collect(),
    };
    let threads = rayon::current_num_threads().max(1);
    let ahead = AHEAD * threads;
    let sums = Mutex::new(Sums {
        next: 0,
        done: BTreeMap::new(),
        sum: vec![[0f64; 3]; range.len()],
        weight: vec![0f64; range.len()],
        images: 0,
        undecodable: 0,
        ray_queries: 0,
        candidates: 0,
        levels: BTreeMap::new(),
        busy: Busy::default(),
        failed: None,
        spare: Vec::new(),
    });
    let turn = Condvar::new();
    let taken = AtomicUsize::new(0);
    let lock = || sums.lock().unwrap_or_else(PoisonError::into_inner);
    let work = || {
        let surface = Surface { hiding, ordered: &ordered, resolution };
        let mut scratch = Scratch::default();
        loop {
            let i = taken.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                return;
            }
            // Wait while the sums are more than `ahead` images behind; the image they wait for is
            // in the hands of a thread that does not wait (its index is below this one's).
            {
                let mut s = lock();
                while s.failed.is_none() && i >= s.next + ahead {
                    s = turn.wait(s).unwrap_or_else(PoisonError::into_inner);
                }
                if s.failed.is_some() {
                    return;
                }
            }
            let table = table_of[i].map(|t| (tables[t].as_slice(), on_device[t].as_slice()));
            let sampled = image_samples(&surface, params, source, i, table, rays, &mut scratch);
            let mut s = lock();
            s.done.insert(i, sampled);
            s.drain();
            if scratch.samples.capacity() == 0 {
                scratch.samples = s.spare.pop().unwrap_or_default();
            }
            turn.notify_all();
        }
    };
    rayon::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|_| work());
        }
    });
    let s = sums.into_inner().unwrap_or_else(PoisonError::into_inner);
    if let Some(e) = s.failed {
        return Err(e);
    }
    // The sums are by rank of the spatial order.
    let mut colours = vec![None; range.len()];
    for ((s, w), v) in s.sum.iter().zip(&s.weight).zip(&ordered.vertex) {
        colours[*v as usize - range.start] = (*w > 0.0).then(|| s.map(|c| c / w));
    }
    Ok(Observed {
        colours,
        images: s.images,
        undecodable: s.undecodable,
        ray_queries: s.ray_queries,
        candidates: s.candidates,
        levels: s.levels,
        busy: s.busy,
    })
}

/// The images per thread that the colour pass samples ahead of its sums ([`observe`]).
pub const AHEAD: usize = 2;

/// The sums of the colour pass over the images before `next`, and the images done after it.
struct Sums<E> {
    next: usize,
    done: BTreeMap<usize, Result<Sampled, ColourError<E>>>,
    sum: Vec<[f64; 3]>,
    weight: Vec<f64>,
    images: u64,
    undecodable: u64,
    ray_queries: u64,
    candidates: u64,
    levels: BTreeMap<u32, u64>,
    busy: Busy,
    failed: Option<ColourError<E>>,
    /// The sample vectors summed, emptied for the next images (their capacity kept).
    spare: Vec<Vec<Sample>>,
}

impl<E> Sums<E> {
    /// Adds the images done in order from `next`; stops at the first failure.
    fn drain(&mut self) {
        while self.failed.is_none() {
            let Some(t) = self.done.remove(&self.next) else { return };
            self.next += 1;
            let Sampled { taken, queries, busy, candidate, levels } = match t {
                Ok(t) => t,
                Err(e) => {
                    self.failed = Some(e);
                    self.done.clear();
                    return;
                }
            };
            self.ray_queries += queries;
            self.candidates += u64::from(candidate);
            for (l, n) in levels {
                *self.levels.entry(l).or_default() += n;
            }
            self.busy.add(&busy);
            match taken {
                Taken::Nothing => {}
                Taken::Undecodable => self.undecodable += 1,
                Taken::Samples(mut samples) => {
                    self.images += 1;
                    for &(k, term, w) in &samples {
                        for c in 0..3 {
                            self.sum[k][c] += term[c];
                        }
                        self.weight[k] += w;
                    }
                    samples.clear();
                    self.spare.push(samples);
                }
            }
        }
    }
}

/// The surface of the colour pass: its hiding index, the vertices of the range in the spatial
/// order, and its voxel size.
struct Surface<'a> {
    hiding: &'a HidingIndex,
    ordered: &'a Ordered,
    resolution: f64,
}

/// The texels of the bilinear sample at the raster position `px`: the whole-number corner below
/// it, and each texel's offset from that corner and its bilinear weight. The texel setup and the
/// sums both take them from here, so they meet the same numbers.
fn bilinear(px: &Vector2<f64>) -> (f64, f64, [(f64, f64, f64); 4]) {
    let (x0, y0) = (px.x.floor(), px.y.floor());
    let (fx, fy) = (px.x - x0, px.y - y0);
    (
        x0,
        y0,
        [
            (0.0, 0.0, (1.0 - fx) * (1.0 - fy)),
            (1.0, 0.0, fx * (1.0 - fy)),
            (0.0, 1.0, (1.0 - fx) * fy),
            (1.0, 1.0, fx * fy),
        ],
    )
}

/// The vectors of one thread of the colour pass, kept from image to image and from batch to
/// batch (pxc-mu89, pxc-umfa: fresh ones of tens of MB an image, the vertices seen and the
/// samples above all, cost a page fault every 4 KB, 11 M of them in gopro-415's colour task).
#[derive(Default)]
struct Scratch {
    /// The vertices that pass the facing test and project into the raster: the rank, the
    /// raster position, the facing value and the distance to the camera centre.
    seen: Vec<SeenVertex>,
    tested: Vec<usize>,
    queries: Vec<Segment>,
    visible: Vec<usize>,
    /// A texel of the bilinear sample of a visible vertex: its place in the batch times 4 plus
    /// the texel's corner ([`bilinear`]), in the order of the vertices and their corners.
    taps: Vec<u32>,
    tap_rays: Vec<Beam>,
    /// The nearness test of each visible vertex, by its place in the batch.
    vertex: Vec<Near>,
    answers: Vec<FirstAnswer>,
    near: Vec<bool>,
    /// The samples of the image, given away with its result; an empty one from the spare ones
    /// of the sums takes its place.
    samples: Vec<Sample>,
    /// The vertices of a batch of the tap path, the device's words of them and its undecided
    /// texels ([`crate::taps`]).
    tap_vertices: Vec<TapVertex>,
    words: Vec<u32>,
    listed: Vec<(u32, [u32; FIRST_WORDS])>,
}

/// A vertex that an image sees in its raster: the rank, the raster position at its level, the
/// facing value, the distance to the camera centre, and the level.
type SeenVertex = (usize, Vector2<f64>, f64, f64, u32);

/// The samples that image `i` gives the vertices of the range, by rank of the spatial order.
/// Each vertex is sampled at the level that fits its footprint ([`footprint_level`]); the
/// vertices of one level are tested and read together, with the camera, the photo and the ray
/// table of that level. A vertex takes one sample of an image at most, so the sums do not depend
/// on the order of the levels.
fn image_samples<S: ColourSource>(
    surface: &Surface<'_>,
    params: &ColourParams,
    source: &S,
    i: usize,
    table: Option<(&[PixelRays], &[Option<usize>])>,
    rays: Rays<'_>,
    scratch: &mut Scratch,
) -> Result<Sampled, ColourError<S::Error>> {
    let mut busy = Busy::default();
    let none = |taken, busy| Ok(Sampled { taken, queries: 0, busy, candidate: false, levels: Vec::new() });
    let Surface { ordered, .. } = *surface;
    let positions = &ordered.position;
    let cos_max = params.max_facing_deg.to_radians().cos();
    if source.cancelled() {
        return Err(ColourError::Cancelled);
    }
    let (fine, coarse) = level_range(source.levels(i));
    let (camera, pose) = source.view(i, fine).map_err(ColourError::Source)?;
    let centre = pose.centre();
    let f = camera.terms().f;
    // The valid region does not change with the level.
    let valid = valid_cone(&camera);
    // The lens model at each level, made when a vertex first needs it.
    let mut cameras: Vec<Option<Camera>> = vec![None; (coarse - fine) as usize + 1];
    cameras[0] = Some(camera);
    let mut seen = std::mem::take(&mut scratch.seen);
    seen.clear();
    let mut candidate = false;
    let t0 = std::time::Instant::now();
    for (t, tile) in ordered.tiles.iter().enumerate() {
        if tile.faces_away(&centre) || outside(tile, &pose, &valid) {
            continue;
        }
        let blocks = t * TILE_BLOCKS..((t + 1) * TILE_BLOCKS).min(ordered.blocks.len());
        for (b, block) in
            ordered.blocks[blocks.clone()].iter().enumerate().map(|(k, b)| (blocks.start + k, b))
        {
            if block.faces_away(&centre) || outside(block, &pose, &valid) {
                continue;
            }
            candidate = true;
            let ranks = b * BLOCK..((b + 1) * BLOCK).min(positions.len());
            for v in ranks {
                let (p, n) = (&positions[v], &ordered.normal[v]);
                let d = centre - p;
                let dist = d.norm();
                let facing = n.dot(&d) / dist;
                if !(dist > 0.0 && facing >= cos_max) {
                    continue;
                }
                let level = footprint_level(ordered.spacing[v], dist, f, fine, coarse);
                let at = &mut cameras[(level - fine) as usize];
                if at.is_none() {
                    let (c, _) = match source.view(i, level) {
                        Ok(v) => v,
                        Err(e) => {
                            scratch.seen = seen;
                            return Err(ColourError::Source(e));
                        }
                    };
                    *at = Some(c);
                }
                let Some(camera) = at else { continue };
                if let Projection::InRaster(px) = camera.project(&pose.scene_to_camera(p)) {
                    seen.push((v, px, facing, dist, level));
                }
            }
        }
    }
    busy.facing = since(t0);
    if seen.is_empty() {
        scratch.seen = seen;
        return Ok(Sampled { taken: Taken::Nothing, queries: 0, busy, candidate, levels: Vec::new() });
    }
    // The vertices of a level together, in rank order within it.
    seen.sort_by_key(|s| s.4);
    let mut groups: Vec<(u32, Range<usize>)> = Vec::new();
    let mut bounds: Vec<(u32, WindowBounds)> = Vec::new();
    for (k, s) in seen.iter().enumerate() {
        match groups.last_mut() {
            Some((l, r)) if *l == s.4 => r.end = k + 1,
            _ => {
                groups.push((s.4, k..k + 1));
                bounds.push((s.4, WindowBounds::default()));
            }
        }
        if let Some((_, b)) = bounds.last_mut() {
            b.add(&s.1);
        }
    }
    let t0 = std::time::Instant::now();
    let photos = source.photos(i, &bounds);
    busy.photo = since(t0);
    let photos = match photos {
        Ok(Some(p)) if p.len() == groups.len() => p,
        Ok(_) => {
            scratch.seen = seen;
            return none(Taken::Undecodable, busy);
        }
        Err(e) => {
            scratch.seen = seen;
            return Err(ColourError::Source(e));
        }
    };
    scratch.samples.clear();
    let mut asked = 0u64;
    let mut levels = Vec::with_capacity(groups.len());
    for ((level, ranks), photo) in groups.iter().zip(&photos) {
        let k = (level - fine) as usize;
        let Some(camera) = cameras[k].as_ref() else { continue };
        let before = scratch.samples.len();
        let at = Level { camera, pose: &pose, photo, table: table.map(|(t, d)| (&t[k], d[k])) };
        let level_asked =
            level_samples(surface, params, source, &at, &seen[ranks.clone()], rays, scratch, &mut busy);
        match level_asked {
            Ok(n) => asked += n,
            Err(e) => {
                scratch.seen = seen;
                return Err(e);
            }
        }
        let taken = (scratch.samples.len() - before) as u64;
        if taken > 0 {
            levels.push((*level, taken));
        }
    }
    scratch.seen = seen;
    let samples = &mut scratch.samples;
    let taken = if samples.is_empty() { Taken::Nothing } else { Taken::Samples(std::mem::take(samples)) };
    Ok(Sampled { taken, queries: asked, busy, candidate, levels })
}

/// What the vertices of one level of an image are tested and read with.
struct Level<'a> {
    camera: &'a Camera,
    pose: &'a Pose,
    photo: &'a ColourImage,
    /// The camera's table at the level, and its table on the device.
    table: Option<(&'a PixelRays, Option<usize>)>,
}

/// The samples of the vertices `seen` of one level of an image into `scratch.samples`; returns
/// the ray tests asked.
#[allow(clippy::too_many_arguments)]
fn level_samples<S: ColourSource>(
    surface: &Surface<'_>,
    params: &ColourParams,
    source: &S,
    at: &Level<'_>,
    seen: &[SeenVertex],
    rays: Rays<'_>,
    scratch: &mut Scratch,
    busy: &mut Busy,
) -> Result<u64, ColourError<S::Error>> {
    let Surface { hiding, ordered, resolution } = *surface;
    let positions = &ordered.position;
    let index = hiding.index();
    let Level { camera, pose, photo, table } = *at;
    let centre = pose.centre();
    let f = camera.terms().f;
    let Scratch {
        tested,
        queries,
        visible,
        taps,
        tap_rays,
        vertex,
        answers,
        near,
        samples,
        tap_vertices,
        words,
        listed,
        ..
    } = scratch;
    let mut asked = 0u64;
    let to_scene = pose.rotation.inverse();
    let origin = pose.camera_to_scene(&Vector3::zeros());
    let gpu = ColourError::Gpu;
    // The tap path: the camera's table on the device, of the photo's raster.
    if let (Rays::Taps(t), Some((pixels, Some(k)))) = (rays, table)
        && t.table_size(k) == (photo.width, photo.height)
    {
        let image = TapImage { table: k, origin, to_scene: to_scene.to_rotation_matrix().into_inner() };
        let mut cpu = 0u64;
        for batch in seen.chunks(rays.batch()) {
            if source.cancelled() {
                return Err(ColourError::Cancelled);
            }
            let t0 = std::time::Instant::now();
            tested.clear();
            queries.clear();
            tap_vertices.clear();
            for (k, &(v, px, facing, dist, _)) in batch.iter().enumerate() {
                let face = ordered.face[v];
                if face == u32::MAX {
                    continue;
                }
                let target = Target::Vertex { vertex: ordered.vertex[v], face };
                queries.push(Segment { centre, point: positions[v], target });
                tested.push(k);
                let tolerance = resolution + params.tap_footprints * (dist / f) / facing;
                let (x0, y0, corners) = bilinear(&px);
                let mut mask = 0;
                for (c, (dx, dy, w)) in corners.into_iter().enumerate() {
                    let (x, y) = (x0 + dx, y0 + dy);
                    let inside =
                        x >= 0.0 && y >= 0.0 && x < f64::from(photo.width) && y < f64::from(photo.height);
                    if w > 0.0 && inside {
                        mask |= 1 << c;
                    }
                }
                tap_vertices.push(TapVertex {
                    p: positions[v],
                    tolerance,
                    distance: reach_distance(&origin, &positions[v], tolerance),
                    own: Near::new(&origin, positions[v], tolerance).own,
                    x0: x0 as i64,
                    y0: y0 as i64,
                    mask,
                });
            }
            busy.build += since(t0);
            words.clear();
            listed.clear();
            let t0 = std::time::Instant::now();
            t.batch(&image, queries, tap_vertices, words, listed).map_err(gpu)?;
            listed.sort_unstable_by_key(|e| e.0);
            busy.rays += since(t0);
            asked += queries.len() as u64;
            let t_answers = std::time::Instant::now();
            for (j, &k) in tested.iter().enumerate() {
                let word = words[j];
                let answer = SegmentAnswer::from_words([word & 0xf, 0]).map_err(gpu)?;
                cpu += u64::from(answer == SegmentAnswer::Close);
                let confirmed = if j % 64 == 0 {
                    let t0 = std::time::Instant::now();
                    let c = index.confirm_segment(&queries[j], answer);
                    busy.confirm += 64 * since(t0);
                    c
                } else {
                    index.confirm_segment(&queries[j], answer)
                };
                if confirmed != Seen::Visible {
                    continue;
                }
                let (v, px, facing, ..) = batch[k];
                let tv = &tap_vertices[j];
                let near_v = Near::new(&origin, positions[v], tv.tolerance);
                let (x0, y0, corners) = bilinear(&px);
                let mut colour = [0f64; 3];
                let mut valid = 0f64;
                for (c, (dx, dy, w)) in corners.into_iter().enumerate() {
                    let bits = texel_bits(word, c);
                    if bits & PRESENT == 0 {
                        continue;
                    }
                    let (x, y) = (x0 + dx, y0 + dy);
                    let near = match bits & 3 {
                        state @ (FAR | NEAR) => {
                            asked += 1;
                            state == NEAR
                        }
                        state => {
                            let id = (4 * j + c) as u32;
                            let a = match listed.binary_search_by_key(&id, |e| e.0) {
                                Ok(at) if state == LISTED => {
                                    FirstAnswer::from_words(listed[at].1).map_err(gpu)?
                                }
                                _ => FirstAnswer::Close,
                            };
                            let t0 = std::time::Instant::now();
                            let direction = pixels.direction(x, y);
                            busy.direction += since(t0);
                            // A texel that the device did not look at may have no ray, so no test.
                            asked += u64::from(direction.is_some());
                            cpu += u64::from(direction.is_some());
                            let t0 = std::time::Instant::now();
                            let near = direction.is_some_and(|direction| {
                                let d = to_scene * direction;
                                let r = Ray { origin, dir: d, t_max: reach_along(tv.distance, &d) };
                                decide(hiding, &r, &near_v, a)
                            });
                            busy.decide += since(t0);
                            near
                        }
                    };
                    if near {
                        let win = &photo.window;
                        let s = photo.rgb[(y as usize - win.y0 as usize) * win.width() as usize
                            + (x as usize - win.x0 as usize)];
                        for k in 0..3 {
                            colour[k] += w * f64::from(s[k]);
                        }
                        valid += w;
                    }
                }
                if valid < params.min_tap_weight {
                    continue;
                }
                let w = facing * facing;
                samples.push((v, colour.map(|c| w * c / valid), w));
            }
            busy.answers += since(t_answers);
        }
        t.decided_on_cpu(cpu);
        return Ok(asked);
    }
    let table = table.map(|t| t.0);
    // A texel is its vertex's place in the batch times 4 plus its corner.
    const _: () = assert!(1 << 16 <= u32::MAX as usize / 4);
    for batch in seen.chunks(rays.batch()) {
        if source.cancelled() {
            return Err(ColourError::Cancelled);
        }
        // The vertex itself, on a face around it: no other face or fin before it.
        let t0 = std::time::Instant::now();
        tested.clear();
        queries.clear();
        for (k, &(v, ..)) in batch.iter().enumerate() {
            let face = ordered.face[v];
            if face != u32::MAX {
                let target = Target::Vertex { vertex: ordered.vertex[v], face };
                queries.push(Segment { centre, point: positions[v], target });
                tested.push(k);
            }
        }
        busy.build += since(t0);
        let t0 = std::time::Instant::now();
        let seen_now = rays.visible(index, queries).map_err(gpu)?;
        busy.rays += since(t0);
        let t0 = std::time::Instant::now();
        visible.clear();
        visible.extend(tested.iter().zip(seen_now).filter_map(|(&k, seen)| seen.then_some(k)));
        // The texels of the bilinear sample of each visible vertex and their rays.
        taps.clear();
        tap_rays.clear();
        vertex.clear();
        vertex.resize(batch.len(), Near::new(&origin, Vector3::zeros(), 0.0));
        for &k in visible.iter() {
            let (v, px, facing, dist, _) = batch[k];
            let tolerance = resolution + params.tap_footprints * (dist / f) / facing;
            let distance = reach_distance(&origin, &positions[v], tolerance);
            vertex[k] = Near::new(&origin, positions[v], tolerance);
            let (x0, y0, corners) = bilinear(&px);
            for (c, (dx, dy, w)) in corners.into_iter().enumerate() {
                let (x, y) = (x0 + dx, y0 + dy);
                if w <= 0.0
                    || x < 0.0
                    || y < 0.0
                    || x >= f64::from(photo.width)
                    || y >= f64::from(photo.height)
                {
                    continue;
                }
                let direction = match table {
                    Some(t) => t.direction(x, y),
                    None => texel_direction(camera, x, y),
                };
                let Some(direction) = direction else { continue };
                let d = to_scene * direction;
                tap_rays.push(Beam { dir: d, t_max: reach_along(distance, &d) });
                taps.push((k * 4 + c) as u32);
            }
        }
        busy.build += since(t0);
        let t0 = std::time::Instant::now();
        rays.near_hits(hiding, &origin, tap_rays, |j| vertex[taps[j] as usize / 4], answers, near)
            .map_err(gpu)?;
        busy.rays += since(t0);
        let t0 = std::time::Instant::now();
        asked += (queries.len() + tap_rays.len()) as u64;
        // The sums in the order of the vertices and of their texels.
        let mut next = taps.iter().zip(near.iter().copied()).peekable();
        for &k in visible.iter() {
            let (v, px, facing, ..) = batch[k];
            let (x0, y0, corners) = bilinear(&px);
            let mut colour = [0f64; 3];
            let mut valid = 0f64;
            while let Some((&tap, near)) = next.next_if(|(t, _)| **t as usize / 4 == k) {
                if near {
                    let (dx, dy, w) = corners[tap as usize % 4];
                    let (x, y) = (x0 + dx, y0 + dy);
                    // Every texel read lies in the window of the positions seen.
                    let win = &photo.window;
                    let s = photo.rgb[(y as usize - win.y0 as usize) * win.width() as usize
                        + (x as usize - win.x0 as usize)];
                    for c in 0..3 {
                        colour[c] += w * f64::from(s[c]);
                    }
                    valid += w;
                }
            }
            if valid < params.min_tap_weight {
                continue;
            }
            let w = facing * facing;
            samples.push((v, colour.map(|c| w * c / valid), w));
        }
        busy.answers += since(t0);
    }
    Ok(asked)
}

/// The stored colours: sRGB, the "observed" marks, and the area of the unobserved vertices.
#[derive(Clone, Debug, PartialEq)]
pub struct Finished {
    pub colours: Vec<[u8; 3]>,
    pub observed: Vec<bool>,
    pub not_observed_area: f64,
}

/// The stored sRGB colour of a linear colour.
pub fn to_srgb(c: [f64; 3]) -> [u8; 3] {
    c.map(linear_to_srgb8)
}

/// The linear value of a stored sRGB colour.
pub fn to_linear(c: [u8; 3]) -> [f64; 3] {
    c.map(|v| srgb_to_linear(f64::from(v) / 255.0))
}

/// The stored colours of all vertices from the stored colours of the observed ones (None: not
/// observed): an unobserved vertex takes the mean in linear light of its observed neighbours
/// along edges, else [`NEUTRAL`].
pub fn finish<P: Copy + Into<Vector3<f64>>>(
    positions: &[P],
    faces: &[[u32; 3]],
    stored: &[Option<[u8; 3]>],
) -> Finished {
    let n = positions.len();
    // The observed neighbours of the vertices that no image saw, which alone make their colours, in
    // one list, each once per face: at most two a face, whichever vertices those are (pxc-29kb: a
    // list of its own for each such vertex took more than the surface when no vertex was seen).
    let pairs = |f: &[u32; 3]| {
        let [a, b, c] = *f;
        [(a, b), (b, a), (b, c), (c, b), (c, a), (a, c)]
            .into_iter()
            .filter(|(v, u)| stored[*v as usize].is_none() && stored[*u as usize].is_some())
    };
    // The place after the list of each vertex; while the lists are filled, that of its next entry.
    let mut end = vec![0usize; n + 1];
    for (v, _) in faces.iter().flat_map(pairs) {
        end[v as usize + 1] += 1;
    }
    let mut count = 0;
    for e in &mut end {
        count += *e;
        *e = count;
    }
    let mut neighbours = vec![0u32; count];
    let mut not_observed_area = 0.0;
    for f in faces {
        for (v, u) in pairs(f) {
            let e = &mut end[v as usize];
            neighbours[*e] = u;
            *e += 1;
        }
        let [a, b, c]: [Vector3<f64>; 3] = f.map(|i| positions[i as usize].into());
        let third = (b - a).cross(&(c - a)).norm() / 6.0;
        not_observed_area += third * f.iter().filter(|v| stored[**v as usize].is_none()).count() as f64;
    }
    let mut start = 0;
    let colours = (0..n)
        .map(|v| match stored[v] {
            Some(c) => c,
            None => {
                let list = &mut neighbours[start..end[v]];
                start = end[v];
                list.sort_unstable();
                let seen: Vec<[f64; 3]> = list
                    .chunk_by(|a, b| a == b)
                    .filter_map(|u| stored[u[0] as usize].map(to_linear))
                    .collect();
                if seen.is_empty() {
                    NEUTRAL
                } else {
                    let k = seen.len() as f64;
                    to_srgb([0, 1, 2].map(|c| seen.iter().map(|s| s[c]).sum::<f64>() / k))
                }
            }
        })
        .collect();
    Finished { colours, observed: stored.iter().map(Option::is_some).collect(), not_observed_area }
}
