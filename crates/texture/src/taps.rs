//! The texel rays of the colour pass made and decided on the device (pxc-q4vb; plans/speed.md
//! §S4 "Vertex colours"). For a batch of one image's vertices the device answers the segment of
//! each vertex (the CPU's words, as [`crate::colour::Rays::Device`] asks them), makes the ray of
//! each texel of the bilinear sample of a vertex that is not hidden from the camera's ray table
//! and the image's rotation, walks the first hit of each (`visibility.rays` with the direction's
//! error bound, rays.rs "A direction made on the device"), and decides the nearness of each hit
//! with a guard band ([`near`]). It returns for each vertex one word ([`vertex_word`]: the
//! segment's class, then for each texel whether it has a ray and whether its hit is near, not
//! near, or undecided) and a list of the undecided texels with their answer words, which the CPU
//! decides as before ([`crate::colour`]). The facing test, the projection, the photo, the
//! bilinear read and the sums stay on the CPU in `f64`, so the colours are the CPU path's bit
//! for bit.
//!
//! # The texel ray on the device
//!
//! The CPU's texel ray is `R·t` in `f64`, `R` the image's rotation (camera to scene) and `t` the
//! direction of the pixel's ray in the camera frame ([`crate::colour::PixelRays`], the
//! table of the camera's pixels). The device holds `t` rounded to `f32` ([`RayTable`]) and the
//! rows of `R` rounded to `f32`, and takes each component as a dot product: by the WGSL rules
//! (rays.rs, the bounds) each component is within `4u·Σⱼ|Rₖⱼ||tⱼ| ≤ 4u‖t‖₁` of the CPU's (the
//! two inputs' roundings, `u/2` each, and the dot product's `3u`), plus the CPU's own rounding of
//! its quaternion product, far below `2⁻⁴⁰‖t‖₁`. [`RayTable::dir_err`] is that bound over the
//! table with a 1 % slack, and the first-hit walk widens its bands by it.
//!
//! The range of a texel ray on the device is at least the CPU's ([`crate::colour::reach`]): the
//! vertex's reach distance rounded up, over a lower bound of the CPU direction's length, with a
//! slack of `10⁻⁴`. A first hit beyond the CPU's range is never near the vertex, so the
//! nearness of the first hit over the longer range is that over the CPU's (and a confirmation on
//! the CPU, [`parallaxcraft_visibility::SurfaceIndex::confirm_first`], takes an answer over the
//! longer range: a face it names past the CPU's range sends it to its own walk).
//!
//! # The nearness on the device
//!
//! [`near`] is [`crate::colour::Near::on`] in `f32` with the device's bounds: the distance at
//! the midpoint `m` of the hit's `t` interval from the vertex, its error against the CPU's at
//! `m` (the roundings of the origin, the vertex and the direction as they reach the device, of
//! the sum and of the norm, the CPU's own rounding as in `Near::on`), and the move of the
//! distance over the interval. A texel is near when the distance with both is clearly below
//! the tolerance, not near when clearly above it, else undecided.
//!
//! The functions of this module are the Rust mirror of `taps.wgsl`, the same arithmetic in the
//! same order; a change of one is made in the other.

use nalgebra::{Matrix3, Vector3};
use parallaxcraft_camera::Camera;
use parallaxcraft_gpu::GpuError;
use parallaxcraft_visibility::rays::{FIRST_WORDS, Mirror, RayService, Segment};
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

use crate::colour::{PixelRays, RAY_BLOCK};

/// One rounding of an `f32` operation: 2⁻²³.
const U: f32 = f32::EPSILON;
/// The absolute term of a bound for flushed subnormals: 2⁻¹⁰⁰.
const ETA: f32 = 1.0 / 1_267_650_600_228_229_401_496_703_205_376.0;
/// The CPU's rounding of its nearness test and of its quaternion product: 2⁻⁴⁰ of the
/// magnitudes they meet (as [`crate::colour::Near::on`]).
pub(crate) const SLACK: f32 = 1.0 / 1_099_511_627_776.0;
/// The domain of the device numbers of a query (rays.rs `encode`).
const MIN_DIR: f32 = 1.0 / 1_099_511_627_776.0;
const MAX_COORD: f32 = 1_073_741_824.0;
const MAX_LENGTH: f32 = 2_147_483_648.0;
/// The range end of a texel ray outside the domain of the device: its query is close (a texel
/// with no ray has `-1`, `ABSENT` of `taps.wgsl`, and walks nothing).
pub(crate) const OUTSIDE: f32 = -2.0;
/// The slack of a texel ray's range on the device over the CPU's.
const REACH_SLACK: f32 = 1.0001;

/// The state of a texel in [`vertex_word`]: its hit is not near (or it has none).
pub const FAR: u32 = 0;
/// Its hit is near the vertex.
pub const NEAR: u32 = 1;
/// Undecided; its answer words are in the list.
pub const LISTED: u32 = 2;
/// Undecided, and the list was full: the CPU walks it whole.
pub const UNLISTED: u32 = 3;
/// The texel has a ray (its bit in the texel's four bits).
pub const PRESENT: u32 = 4;

/// The word of a vertex: the segment's answer class plus one in bits 0 to 3, then four bits a
/// texel of the bilinear sample ([`crate::colour`]'s corner order): [`PRESENT`] and the state.
pub fn vertex_word(segment_word: u32, texels: [u32; 4]) -> u32 {
    let mut w = segment_word & 0xf;
    for (c, t) in texels.into_iter().enumerate() {
        w |= (t & 0xf) << (4 + 4 * c);
    }
    w
}

/// The word of a vertex that no device looked at (the device was another task's): the CPU decides
/// its segment and walks each texel that the photo has, with the same colours. Such a texel is
/// [`PRESENT`] also where its pixel has no ray, which the CPU then finds.
pub fn undecided_word(v: &TapVertex) -> u32 {
    let texel = |c: usize| if v.mask & (1 << c) == 0 { 0 } else { PRESENT | UNLISTED };
    vertex_word(CLOSE, [0, 1, 2, 3].map(texel))
}

/// The answer class of a close segment plus one ([`SegmentAnswer::from_words`]).
///
/// [`SegmentAnswer::from_words`]: parallaxcraft_visibility::rays::SegmentAnswer::from_words
const CLOSE: u32 = 3;

/// The four bits of texel `c` of a vertex word.
pub fn texel_bits(word: u32, c: usize) -> u32 {
    (word >> (4 + 4 * c)) & 0xf
}

/// The directions of the pixels' rays of one camera in the camera frame as the device holds
/// them: the bytes of `f32` words, four a pixel (`x`, `y`, `z`, zero; `NaN` where the pixel has
/// no ray), little-endian, row by row, and the bound of a direction made from them
/// ([`RayTable::dir_err`]).
#[derive(Clone, Debug)]
pub struct RayTable {
    pub width: u32,
    pub height: u32,
    pub bytes: Vec<u8>,
    /// The largest `‖t‖₁` of the table.
    pub sum: f32,
}

/// The bytes of a pixel of a [`RayTable`].
pub const PIXEL_BYTES: usize = 16;

impl RayTable {
    /// The table of a camera's `pixels`, the rows in parallel.
    pub fn of(pixels: &PixelRays) -> Self {
        let (width, height) = pixels.camera().size_of();
        let (bytes, sum) = Self::rows(pixels, 0..height);
        Self { width, height, bytes, sum }
    }

    /// The bytes of rows `rows` of the table of a camera's `pixels` and their largest `‖t‖₁`, the
    /// rows in parallel, those of a block together. The blocks it fills stay in `pixels` for the
    /// texels that the CPU decides, so each pixel is back-projected once for both (pxc-e9hd).
    pub fn rows(pixels: &PixelRays, rows: std::ops::Range<u32>) -> (Vec<u8>, f32) {
        let (width, _) = pixels.camera().size_of();
        let mut bytes = vec![0u8; width as usize * rows.len() * PIXEL_BYTES];
        let row = (width as usize * PIXEL_BYTES).max(1);
        let sum = bytes
            .par_chunks_mut(row * RAY_BLOCK as usize)
            .enumerate()
            .map(|(k, out)| {
                let first = f64::from(rows.start) + k as f64 * f64::from(RAY_BLOCK);
                let mut sum = 0f32;
                for (at, px) in out.as_chunks_mut::<PIXEL_BYTES>().0.iter_mut().enumerate() {
                    let (x, y) = (at % width as usize, at / width as usize);
                    let w = match pixels.direction(x as f64, first + y as f64) {
                        Some(d) => {
                            let t = [d.x as f32, d.y as f32, d.z as f32];
                            sum = sum.max(t[0].abs() + t[1].abs() + t[2].abs());
                            [t[0], t[1], t[2], 0.0]
                        }
                        None => [f32::NAN; 4],
                    };
                    for (b, v) in px.as_chunks_mut::<4>().0.iter_mut().zip(w) {
                        *b = v.to_le_bytes();
                    }
                }
                sum
            })
            .reduce(|| 0f32, f32::max);
        (bytes, sum)
    }

    /// The bound of a direction made from a table whose largest `‖t‖₁` is `sum` ([`RayTable::dir_err`]).
    pub fn dir_err_of(sum: f32) -> f32 {
        let s = f64::from(sum) * 1.0001;
        ((4.04 * f64::from(U) + f64::from(SLACK)) * s * 1.01 + 4.0 * f64::from(ETA)) as f32 * (1.0 + 2.0 * U)
    }

    /// The bound of each component of a direction made on the device from this table and an
    /// image's rotation against the CPU's ([`crate::taps`] module document), rounded up.
    pub fn dir_err(&self) -> f32 {
        Self::dir_err_of(self.sum)
    }

    /// The direction of pixel (x, y), `NaN` where it has none.
    fn at(&self, x: u32, y: u32) -> [f32; 3] {
        let at = (y as usize * self.width as usize + x as usize) * PIXEL_BYTES;
        let w = |k: usize| {
            let b = &self.bytes[at + 4 * k..at + 4 * k + 4];
            f32::from_le_bytes([b[0], b[1], b[2], b[3]])
        };
        [w(0), w(1), w(2)]
    }
}

/// The size of a camera's raster.
trait SizeOf {
    fn size_of(&self) -> (u32, u32);
}

impl SizeOf for Camera {
    fn size_of(&self) -> (u32, u32) {
        use parallaxcraft_camera::CameraModel;
        self.size()
    }
}

/// What the device needs of one image: its table ([`Taps::tables`]), its texel rays' origin, and
/// its rotation from the camera frame to the scene.
#[derive(Clone, Copy, Debug)]
pub struct TapImage {
    pub table: usize,
    pub origin: Vector3<f64>,
    pub to_scene: Matrix3<f64>,
}

/// One vertex of a batch: its position, the tolerance of its nearness test, its reach distance
/// ([`crate::colour`]), the CPU's own terms of the nearness test's rounding (`|o|₁ + |p|₁ +
/// tolerance`), the whole-number corner of its bilinear sample, and which of the sample's four
/// texels the photo has (positive weight, inside the raster).
#[derive(Clone, Copy, Debug)]
pub struct TapVertex {
    pub p: Vector3<f64>,
    pub tolerance: f64,
    pub distance: f64,
    pub own: f64,
    pub x0: i64,
    pub y0: i64,
    pub mask: u32,
}

/// What answers the taps of the colour pass: the device ([`crate::gpu::GpuTaps`]) or its mirror
/// ([`MirrorTaps`]).
pub trait Taps: Sync {
    /// The ray queries of the images whose camera has no table on the device, and of the CPU's
    /// confirmations.
    fn rays(&self) -> &dyn RayService;
    /// The tables of `cameras` on the device, by number, made from their pixels' rays; None for a
    /// camera the device does not take (its raster is beyond the device's texture side).
    fn tables(&self, cameras: &[&PixelRays]) -> Result<Vec<Option<usize>>, GpuError>;
    /// The size of table `table`.
    fn table_size(&self, table: usize) -> (u32, u32);
    /// The most vertices of one batch.
    fn most_vertices(&self) -> usize;
    /// The words of the vertices of one batch ([`vertex_word`]) into `words`, and the undecided
    /// texels (vertex in the batch times 4 plus the texel, and the answer words) into `listed`.
    fn batch(
        &self,
        image: &TapImage,
        segments: &[Segment],
        vertices: &[TapVertex],
        words: &mut Vec<u32>,
        listed: &mut Vec<(u32, [u32; FIRST_WORDS])>,
    ) -> Result<(), GpuError>;
    /// Counts `n` queries that the CPU decided.
    fn decided_on_cpu(&self, n: u64);
}

/// The input words of a vertex for the device: its position relative to the index centre
/// (`origin_words` of it), its tolerance (to nearest), its reach distance and the CPU's slack
/// (rounded up), the corner (`x0 + 1`, `y0 + 1` in 16 bits each) and the texel mask (a texel
/// whose pixel does not fit the corner's words is left out).
pub(crate) fn vertex_input(p: [f32; 3], v: &TapVertex) -> [u32; 8] {
    let fits = |c: i64| (0..=0xfffe).contains(&(c + 1));
    let mask = if fits(v.x0) && fits(v.y0) { v.mask & 0xf } else { 0 };
    let corner = if mask == 0 { 0 } else { ((v.x0 + 1) as u32) | (((v.y0 + 1) as u32) << 16) };
    [
        p[0].to_bits(),
        p[1].to_bits(),
        p[2].to_bits(),
        (v.tolerance as f32).to_bits(),
        up(v.distance).to_bits(),
        up(f64::from(SLACK) * v.own).to_bits(),
        corner,
        mask,
    ]
}

/// `x` rounded up to `f32` (infinity for a value beyond).
fn up(x: f64) -> f32 {
    let f = x as f32;
    if f64::from(f) < x { f.next_up() } else { f }
}

/// The rows of a rotation as the device takes them.
pub(crate) fn rotation_rows(r: &Matrix3<f64>) -> [[f32; 3]; 3] {
    [0, 1, 2].map(|k| [r[(k, 0)] as f32, r[(k, 1)] as f32, r[(k, 2)] as f32])
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn vmax(v: [f32; 3]) -> f32 {
    v[0].abs().max(v[1].abs()).max(v[2].abs())
}

fn vsum(v: [f32; 3]) -> f32 {
    v[0].abs() + v[1].abs() + v[2].abs()
}

/// "`x > y` clearly", with a term for the rounding of the comparison and of its operands.
fn gt(x: f32, y: f32) -> bool {
    x - y > (2.0 * U) * (x.abs() + y.abs())
}

/// The ray of a texel on the device (the `texel_rays` kernel): the direction `rows·t` and the end of its
/// range from the vertex's reach distance `distance` ([`OUTSIDE`] outside the domain of the
/// device's queries).
pub(crate) fn texel_beam(rows: &[[f32; 3]; 3], t: [f32; 3], distance: f32, dir_err: f32) -> [f32; 4] {
    let d = [dot(rows[0], t), dot(rows[1], t), dot(rows[2], t)];
    let dn = vmax(d);
    let len = dot(d, d).sqrt() * (1.0 - 16.0 * U) - 2.0 * dir_err;
    let t1 = distance * REACH_SLACK / len;
    let ok = len > 0.0
        && (MIN_DIR..=MAX_COORD).contains(&dn)
        && dir_err * 1024.0 <= dn
        && t1 > 0.0
        && t1 <= f32::MAX
        && t1 * dn <= MAX_LENGTH;
    [d[0], d[1], d[2], if ok { t1 } else { OUTSIDE }]
}

/// The nearness of a hit with its CPU `t` in `[lo, hi]` on the ray of direction `d` from `o`
/// (the device's words) to the vertex at `p` ([`crate::colour::Near::on`] with the device's
/// bounds, module document): [`NEAR`], [`FAR`], or [`LISTED`] for undecided.
#[allow(clippy::too_many_arguments)]
pub(crate) fn near(
    o: [f32; 3],
    d: [f32; 3],
    p: [f32; 3],
    tol: f32,
    slack: f32,
    lo: f32,
    hi: f32,
    dir_err: f32,
) -> u32 {
    if !(lo >= 0.0 && lo <= hi && hi <= f32::MAX) {
        return LISTED;
    }
    let m = 0.5 * (lo + hi);
    let w = [o[0] + d[0] * m - p[0], o[1] + d[1] * m - p[1], o[2] + d[2] * m - p[2]];
    let c = dot(w, w).sqrt();
    let epsw = 3.51 * U * (vmax(o) + vmax(d) * m + vmax(p)) + 1.01 * dir_err * m + ETA;
    let len = dot(d, d).sqrt() * (1.0 + 16.0 * U) + 2.0 * dir_err;
    let half = (hi - lo) * 0.5 * (1.0 + 2.0 * U) + 2.0 * U * hi;
    let reach = len * half * (1.0 + 4.0 * U);
    let e = 1.75 * epsw + 16.0 * U * c + slack + 1.01 * SLACK * (vsum(d) * hi + c) + ETA;
    if gt(tol * (1.0 - 4.0 * U), c + reach + e) {
        NEAR
    } else if gt(c - reach - e, tol * (1.0 + 4.0 * U)) {
        FAR
    } else {
        LISTED
    }
}

/// The state of a texel from its first-hit answer words `a` (the `decide` kernel): a miss is
/// [`FAR`]; a clear hit on a fin with a positive `t` is [`FAR`]; a clear hit, or a first hit
/// among faces with a finite interval, takes its nearness ([`near`]), where near among faces
/// needs no fin among them; anything else is [`LISTED`]. A NaN end is listed: the negated
/// comparisons say so.
#[allow(clippy::too_many_arguments, clippy::neg_cmp_op_on_partial_ord)]
pub(crate) fn texel_state(
    a: &[u32; FIRST_WORDS],
    fins: u32,
    o: [f32; 3],
    d: [f32; 3],
    p: [f32; 3],
    tol: f32,
    slack: f32,
    dir_err: f32,
) -> u32 {
    const MISS: u32 = 1;
    const HIT: u32 = 2;
    const AMONG: u32 = 4;
    let (lo, hi) = (f32::from_bits(a[2]), f32::from_bits(a[3]));
    match a[0] & 0xff {
        MISS => FAR,
        HIT => {
            if !(lo > 0.0) {
                LISTED
            } else if a[1] >= fins {
                FAR
            } else {
                near(o, d, p, tol, slack, lo, hi, dir_err)
            }
        }
        AMONG => {
            let count = (a[0] >> 8) as usize;
            if !(lo > 0.0 && hi <= f32::MAX) {
                return LISTED;
            }
            match near(o, d, p, tol, slack, lo, hi, dir_err) {
                FAR => FAR,
                NEAR if [a[1], a[4], a[5]].iter().take(count).all(|f| *f < fins) => NEAR,
                _ => LISTED,
            }
        }
        _ => LISTED,
    }
}

/// The taps on the CPU with the kernels' mirror ([`Mirror`] for the walks): the device's words
/// without a device (the tests of the colour pass).
#[derive(Debug)]
pub struct MirrorTaps {
    mirror: Mirror,
    fins: u32,
    tables: std::sync::Mutex<Vec<std::sync::Arc<RayTable>>>,
    /// The texels with a ray that the mirror answered, and the queries the CPU decided.
    pub texels: std::sync::atomic::AtomicU64,
    pub cpu: std::sync::atomic::AtomicU64,
}

impl MirrorTaps {
    /// The mirror over the hiding index whose faces from `fins` on are fins.
    pub fn new(index: &parallaxcraft_visibility::SurfaceIndex, fins: u32) -> Result<Self, GpuError> {
        Ok(Self {
            mirror: Mirror::new(index)?,
            fins,
            tables: std::sync::Mutex::default(),
            texels: std::sync::atomic::AtomicU64::new(0),
            cpu: std::sync::atomic::AtomicU64::new(0),
        })
    }

    fn table(&self, k: usize) -> Option<std::sync::Arc<RayTable>> {
        self.tables.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(k).cloned()
    }
}

impl Taps for MirrorTaps {
    fn rays(&self) -> &dyn RayService {
        &self.mirror
    }

    fn tables(&self, cameras: &[&PixelRays]) -> Result<Vec<Option<usize>>, GpuError> {
        let mut t = self.tables.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(cameras
            .iter()
            .map(|c| {
                t.push(std::sync::Arc::new(RayTable::of(c)));
                Some(t.len() - 1)
            })
            .collect())
    }

    fn table_size(&self, table: usize) -> (u32, u32) {
        self.table(table).map_or((0, 0), |t| (t.width, t.height))
    }

    fn most_vertices(&self) -> usize {
        1 << 16
    }

    fn batch(
        &self,
        image: &TapImage,
        segments: &[Segment],
        vertices: &[TapVertex],
        words: &mut Vec<u32>,
        listed: &mut Vec<(u32, [u32; FIRST_WORDS])>,
    ) -> Result<(), GpuError> {
        let table = self.table(image.table).ok_or_else(|| GpuError::Kernel("no such ray table".into()))?;
        let rows = rotation_rows(&image.to_scene);
        let o = self.mirror.origin_words(&image.origin);
        let dir_err = table.dir_err();
        for (j, (q, v)) in segments.iter().zip(vertices).enumerate() {
            let s = self.mirror.segment_words(q);
            let input = vertex_input(self.mirror.origin_words(&v.p), v);
            let p = [0, 1, 2].map(|k| f32::from_bits(input[k]));
            let (tol, distance, slack) =
                (f32::from_bits(input[3]), f32::from_bits(input[4]), f32::from_bits(input[5]));
            let hidden = s[0] & 0xff == 2;
            let mut texels = [0u32; 4];
            for (c, state) in texels.iter_mut().enumerate() {
                if hidden || input[7] & (1 << c) == 0 {
                    continue;
                }
                let x = (input[6] & 0xffff).wrapping_sub(1).wrapping_add(c as u32 & 1);
                let y = (input[6] >> 16).wrapping_sub(1).wrapping_add(c as u32 >> 1);
                if x >= table.width || y >= table.height {
                    continue;
                }
                let t = table.at(x, y);
                if t.iter().any(|v| v.is_nan()) {
                    continue;
                }
                let beam = texel_beam(&rows, t, distance, dir_err);
                let d = [beam[0], beam[1], beam[2]];
                let a = self.mirror.first_hit_words(o, d, beam[3], dir_err);
                let st = texel_state(&a, self.fins, o, d, p, tol, slack, dir_err);
                if st == LISTED {
                    listed.push(((4 * j + c) as u32, a));
                }
                *state = PRESENT | st;
                self.texels.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            words.push(vertex_word(s[0], texels));
        }
        Ok(())
    }

    fn decided_on_cpu(&self, n: u64) {
        self.cpu.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
}
