//! The frozen rendered scenes (`synthetic-aerial`, `synthetic-reference`), written again for the
//! evaluator: their ground texture and the scene seen straight down, the truth of the plan-view
//! orthomosaic measure (plans/fv/evaluation.md §8.4 "Plan-view orthomosaic": "the ideal image is
//! rendered from the known scene").
//!
//! The scenes were made by the generator of the reference repository (`examples/make_scene.py`,
//! named in each truth file and in `generator.txt`). Their truth files state the boxes, the
//! ground, the targets, the texture size and tile, and the seed, but not the texture itself: it
//! is drawn from NumPy's default generator (`default_rng(seed)`, a `SeedSequence` feeding
//! `PCG64`) as the first draws of the scene. This module repeats those draws ([`NumpyRng`]) and
//! the texture recipe ([`TextureRecipe`]), then shades a point seen from above as the generator's
//! ray caster does for a ray going down ([`FrozenScene::from_above`]).
//!
//! The texture is a sum of 40 plane waves and 30,000 added squares, scaled to 0..1 over the
//! whole texture; a world point samples its nearest texel (no filter). The waves are evaluated
//! here as `sin(A + B) = sin A cos B + cos A sin B` with `A` from the column and `B` from the row,
//! which differs from NumPy's direct `sin` by rounding only (the tier-0 test bounds it).

use std::path::Path;

use serde::Deserialize;

/// The generator that this module repeats, as the truth files name it.
pub const GENERATOR: &str = "examples/make_scene.py";

/// The scenes of that generator whose texture is the first draw of their generator.
const SCENES: &[&str] = &["aerial", "reference"];

// ------------------------------------------------------------------------------------------
// NumPy's default generator: SeedSequence → PCG64, and the draws the generator uses.

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const POOL_SIZE: usize = 4;
const PCG_MULTIPLIER: u128 = (0x2360_ED05_1FC6_5DA4_u128 << 64) | 0x4385_DF64_9FCC_F645;

fn hashmix(value: u32, hash_const: &mut u32) -> u32 {
    let mut v = value ^ *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    v = v.wrapping_mul(*hash_const);
    v ^ (v >> 16)
}

fn mix(x: u32, y: u32) -> u32 {
    let r = MIX_MULT_L.wrapping_mul(x).wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    r ^ (r >> 16)
}

/// `SeedSequence(seed).generate_state(4, uint64)`.
fn seed_state(seed: u32) -> [u64; 4] {
    let mut hash_const = INIT_A;
    let mut pool = [0u32; POOL_SIZE];
    for (i, p) in pool.iter_mut().enumerate() {
        *p = hashmix(if i == 0 { seed } else { 0 }, &mut hash_const);
    }
    for src in 0..POOL_SIZE {
        for dst in 0..POOL_SIZE {
            if src != dst {
                let h = hashmix(pool[src], &mut hash_const);
                pool[dst] = mix(pool[dst], h);
            }
        }
    }
    let mut hash_const = INIT_B;
    let mut words = [0u32; 8];
    for (i, w) in words.iter_mut().enumerate() {
        let mut v = pool[i % POOL_SIZE] ^ hash_const;
        hash_const = hash_const.wrapping_mul(MULT_B);
        v = v.wrapping_mul(hash_const);
        *w = v ^ (v >> 16);
    }
    std::array::from_fn(|k| u64::from(words[2 * k]) | (u64::from(words[2 * k + 1]) << 32))
}

/// NumPy's `default_rng(seed)` for a seed below 2³², with the draws of the generator:
/// `uniform` (one double from the top 53 bits of a 64-bit output) and `integers` (Lemire's
/// method on 32-bit outputs, which take the low then the high half of a 64-bit output).
#[derive(Clone, Debug)]
pub struct NumpyRng {
    state: u128,
    inc: u128,
    half: Option<u32>,
}

impl NumpyRng {
    pub fn new(seed: u32) -> Self {
        let s = seed_state(seed);
        let initstate = (u128::from(s[0]) << 64) | u128::from(s[1]);
        let initseq = (u128::from(s[2]) << 64) | u128::from(s[3]);
        let mut rng = Self { state: 0, inc: (initseq << 1) | 1, half: None };
        rng.step();
        rng.state = rng.state.wrapping_add(initstate);
        rng.step();
        rng
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULTIPLIER).wrapping_add(self.inc);
    }

    /// The next raw 64-bit output (`bit_generator.random_raw()`).
    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let s = self.state;
        (((s >> 64) as u64) ^ (s as u64)).rotate_right((s >> 122) as u32)
    }

    fn next_u32(&mut self) -> u32 {
        if let Some(h) = self.half.take() {
            return h;
        }
        let v = self.next_u64();
        self.half = Some((v >> 32) as u32);
        v as u32
    }

    /// `uniform(low, high)`.
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        let unit = (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0);
        low + (high - low) * unit
    }

    /// `integers(low, high)` (high excluded) for a range below 2³²: the generator's ranges.
    pub fn integer(&mut self, low: i64, high: i64) -> i64 {
        let range = (high - low - 1) as u32;
        if range == 0 {
            return low;
        }
        let excl = u64::from(range) + 1;
        let mut m = u64::from(self.next_u32()) * excl;
        if (m as u32 as u64) < excl {
            let threshold = (u64::from(u32::MAX - range)) % excl;
            while (m as u32 as u64) < threshold {
                m = u64::from(self.next_u32()) * excl;
            }
        }
        low + (m >> 32) as i64
    }
}

// ------------------------------------------------------------------------------------------
// The texture.

#[derive(Clone, Debug, PartialEq)]
struct Wave {
    frequency: f64,
    angle: f64,
    phase: f64,
    weight: [f32; 3],
}

#[derive(Clone, Debug, PartialEq)]
struct Square {
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    add: [f64; 3],
}

/// The draws of the texture, in the generator's order: 40 waves (frequency, angle, phase, a
/// colour weight), then 30,000 squares (centre column, centre row, half side, colour to add).
#[derive(Clone, Debug, PartialEq)]
pub struct TextureRecipe {
    size: usize,
    waves: Vec<Wave>,
    squares: Vec<Square>,
}

impl TextureRecipe {
    pub fn draw(rng: &mut NumpyRng, size: usize) -> Self {
        let tau = 2.0 * std::f64::consts::PI;
        let waves = (0..40)
            .map(|_| {
                let frequency = rng.uniform(2.0, 200.0);
                let angle = rng.uniform(0.0, tau);
                let phase = rng.uniform(0.0, tau);
                let weight = std::array::from_fn(|_| rng.uniform(0.2, 1.0) as f32);
                Wave { frequency, angle, phase, weight }
            })
            .collect();
        let n = size as i64;
        let squares = (0..30_000)
            .map(|_| {
                let cx = rng.integer(0, n);
                let cy = rng.integer(0, n);
                let r = rng.integer(2, 20);
                let add = std::array::from_fn(|_| rng.uniform(-1.5, 1.5));
                let span = |c: i64| (c - r).max(0) as usize..(c + r).min(n) as usize;
                Square { rows: span(cy), cols: span(cx), add }
            })
            .collect();
        Self { size, waves, squares }
    }

    /// The per-wave terms `sin A`, `cos A` along one axis: `A = 2π f (k / size) c + φ_part`.
    fn axis_terms(&self, wave: &Wave, along_x: bool) -> (Vec<f64>, Vec<f64>) {
        let tau_f = 2.0 * std::f64::consts::PI * wave.frequency;
        let (c, phase) = if along_x { (wave.angle.cos(), wave.phase) } else { (wave.angle.sin(), 0.0) };
        let t = self.size as f32;
        (0..self.size)
            .map(|k| {
                let a = tau_f * (f64::from(k as f32 / t) * c) + phase;
                (a.sin(), a.cos())
            })
            .unzip()
    }

    /// The value of one texel before the scaling to 0..1 (row `i`, column `j`).
    pub fn raw(&self, i: usize, j: usize) -> [f32; 3] {
        let mut v = [0f32; 3];
        let t = self.size as f32;
        for w in &self.waves {
            let a = 2.0
                * std::f64::consts::PI
                * w.frequency
                * (f64::from(j as f32 / t) * w.angle.cos() + f64::from(i as f32 / t) * w.angle.sin())
                + w.phase;
            let s = a.sin();
            for c in 0..3 {
                v[c] = (f64::from(v[c]) + s * f64::from(w.weight[c]) / w.frequency.sqrt()) as f32;
            }
        }
        for q in &self.squares {
            if q.rows.contains(&i) && q.cols.contains(&j) {
                for c in 0..3 {
                    v[c] = (f64::from(v[c]) + q.add[c]) as f32;
                }
            }
        }
        v
    }

    /// The whole texture, scaled to 0..1 over all texels and channels.
    pub fn render(&self) -> Texture {
        let n = self.size;
        let mut tex = vec![[0f32; 3]; n * n];
        for w in &self.waves {
            let (sx, cx) = self.axis_terms(w, true);
            let (sy, cy) = self.axis_terms(w, false);
            let scale = w.weight.map(|c| f64::from(c) / w.frequency.sqrt());
            for i in 0..n {
                let row = &mut tex[i * n..(i + 1) * n];
                for (j, texel) in row.iter_mut().enumerate() {
                    let s = sx[j] * cy[i] + cx[j] * sy[i];
                    for c in 0..3 {
                        texel[c] = (f64::from(texel[c]) + s * scale[c]) as f32;
                    }
                }
            }
        }
        for q in &self.squares {
            for i in q.rows.clone() {
                for texel in &mut tex[i * n + q.cols.start..i * n + q.cols.end] {
                    for c in 0..3 {
                        texel[c] = (f64::from(texel[c]) + q.add[c]) as f32;
                    }
                }
            }
        }
        let (lo, hi) = tex
            .iter()
            .flatten()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
        let span = hi - lo;
        for texel in &mut tex {
            for v in texel.iter_mut() {
                *v = (*v - lo) / span;
            }
        }
        Texture { size: n, texels: tex }
    }
}

/// The scaled texture, rows first.
#[derive(Clone, Debug, PartialEq)]
pub struct Texture {
    size: usize,
    texels: Vec<[f32; 3]>,
}

impl Texture {
    /// The nearest texel of a texture coordinate in metres, the texture repeating every `tile`.
    fn sample(&self, u: f64, v: f64, tile: f64) -> [f32; 3] {
        let n = self.size as f64;
        let index = |x: f64| ((x * n / tile).rem_euclid(n) as usize).min(self.size - 1);
        self.texels[index(v) * self.size + index(u)]
    }
}

// ------------------------------------------------------------------------------------------
// The scene seen from above.

/// The part of the scene that a point seen from above lies on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Surface {
    Ground,
    /// The top face of box `n` (its index in the truth file).
    BoxTop(usize),
}

/// The fields of a frozen truth file that the scene needs.
#[derive(Deserialize)]
struct SceneFile {
    scene: String,
    generator: String,
    seed: u32,
    texture: TextureSize,
    texture_tile_m: f64,
    #[serde(default)]
    boxes: Vec<[[f64; 3]; 2]>,
    #[serde(default)]
    ground_z: Option<f64>,
    #[serde(default)]
    targets: std::collections::BTreeMap<String, TargetFile>,
    #[serde(default)]
    target_radius_m: f64,
}

#[derive(Deserialize)]
struct TextureSize {
    size: usize,
}

#[derive(Deserialize)]
struct TargetFile {
    local: [f64; 3],
}

/// A frozen scene: its texture and geometry, in the truth world frame (z up, metres).
#[derive(Clone, Debug)]
pub struct FrozenScene {
    texture: Texture,
    tile: f64,
    pub boxes: Vec<[[f64; 3]; 2]>,
    pub ground: Option<f64>,
    targets: Vec<[f64; 3]>,
    target_radius: f64,
}

impl FrozenScene {
    /// Reads the truth file and draws the texture. Fails for a file that another generator
    /// made, or a scene whose texture is not the first draw.
    pub fn read(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let f: SceneFile = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        if f.generator != GENERATOR || !SCENES.contains(&f.scene.as_str()) {
            return Err(format!(
                "the scene {:?} of {:?} is not one this evaluator renders",
                f.scene, f.generator
            ));
        }
        if !(f.texture.size > 0 && f.texture_tile_m > 0.0) {
            return Err("the texture size or tile is not positive".into());
        }
        let texture = TextureRecipe::draw(&mut NumpyRng::new(f.seed), f.texture.size).render();
        Ok(Self {
            texture,
            tile: f.texture_tile_m,
            boxes: f.boxes,
            ground: f.ground_z,
            targets: f.targets.into_values().map(|t| t.local).collect(),
            target_radius: f.target_radius_m,
        })
    }

    /// A small scene for tests: one box on the ground, a 256-texel texture over `tile` metres, and
    /// one target.
    #[cfg(test)]
    pub(crate) fn small(tile: f64) -> Self {
        Self {
            texture: TextureRecipe::draw(&mut NumpyRng::new(3), 256).render(),
            tile,
            boxes: vec![[[-1.0, -0.6, 0.0], [0.8, 1.0, 1.5]]],
            ground: Some(0.0),
            targets: vec![[1.6, -1.4, 0.0]],
            target_radius: 0.3,
        }
    }

    /// The highest surface at plan position (x, y): the top of the highest box over it, else the
    /// ground; none outside both. With its height.
    pub fn top(&self, x: f64, y: f64) -> Option<(Surface, f64)> {
        let over = self
            .boxes
            .iter()
            .enumerate()
            .filter(|(_, [lo, hi])| lo[0] < x && x < hi[0] && lo[1] < y && y < hi[1])
            .max_by(|a, b| a.1[1][2].total_cmp(&b.1[1][2]));
        match (over, self.ground) {
            (Some((i, [_, hi])), _) => Some((Surface::BoxTop(i), hi[2])),
            (None, Some(z)) => Some((Surface::Ground, z)),
            (None, None) => None,
        }
    }

    /// The colour (0..1, the generator's linear values that the photos store) of the point seen
    /// straight down at (x, y), with its surface and height.
    pub fn from_above(&self, x: f64, y: f64) -> Option<(Surface, f64, [f64; 3])> {
        let (surface, z) = self.top(x, y)?;
        let tile = self.tile;
        let colour = match surface {
            // The ground is shaded 0.9.
            Surface::Ground => self.texture.sample(x, y, tile).map(|c| c * 0.9),
            // A top face, hit from above (its first face, of the z axis): the generator's offset
            // of the texture by box and face.
            Surface::BoxTop(i) => {
                let n = (i + 1) as f64;
                let off = 5.0 * 0.113 * tile;
                self.texture.sample(x + 0.31 * tile * n + off, y + 0.17 * tile * n + 0.7 * off, tile)
            }
        };
        let mut colour = colour.map(f64::from);
        // A painted target on this face: a disc in quadrants, white where dx and dy differ in sign.
        for t in &self.targets {
            let (dx, dy) = (x - t[0], y - t[1]);
            if (z - t[2]).abs() < 1e-6 && dx * dx + dy * dy < self.target_radius * self.target_radius {
                colour = [if (dx > 0.0) ^ (dy > 0.0) { 1.0 } else { 0.0 }; 3];
            }
        }
        Some((surface, z, colour))
    }

    /// Whether the segment from `from` to the point `p` passes through no box (the point itself
    /// excluded).
    pub fn clear(&self, from: &[f64; 3], p: &[f64; 3]) -> bool {
        let d: [f64; 3] = std::array::from_fn(|k| p[k] - from[k]);
        let dist = d.iter().map(|v| v * v).sum::<f64>().sqrt();
        let d = d.map(|v| v / dist);
        self.boxes.iter().all(|[lo, hi]| {
            let (mut tn, mut tf) = (f64::NEG_INFINITY, f64::INFINITY);
            for k in 0..3 {
                let (a, b) = ((lo[k] - from[k]) / d[k], (hi[k] - from[k]) / d[k]);
                tn = tn.max(a.min(b));
                tf = tf.min(a.max(b));
            }
            !(tn < tf && 0.0 < tn && tn < dist - 1e-6)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// NumPy 2.5.5: `SeedSequence(7).generate_state(4, uint64)`, `PCG64` raw outputs, and the
    /// draws `integers(0, 4096, 2)`, `integers(2, 20)`, `uniform(-1.5, 1.5, 3)`,
    /// `integers(0, 4096, 2)` of `default_rng(7)`. A wrong word here is a different texture.
    #[test]
    fn numpy_default_rng_draws_repeat_numpy() {
        assert_eq!(
            seed_state(7),
            [0xead0f7017c326e58, 0x0879c4f0f97e037a, 0x623a8c4b6745675f, 0xb3443fad60386cac]
        );
        let mut r = NumpyRng::new(7);
        let raw: Vec<u64> = (0..3).map(|_| r.next_u64()).collect();
        assert_eq!(raw, [11530976094092348043, 16550673365885938325, 14308875409591826786]);
        let mut r = NumpyRng::new(7);
        assert_eq!((r.integer(0, 4096), r.integer(0, 4096), r.integer(2, 20)), (3870, 2560, 14));
        let u: Vec<f64> = (0..3).map(|_| r.uniform(-1.5, 1.5)).collect();
        for (a, b) in u.iter().zip([0.82705707, -0.82437843, -0.59950115]) {
            assert!((a - b).abs() < 1e-8, "{a} {b}");
        }
        // The high half of the integers' 64-bit output is kept for the next 32-bit draw.
        assert_eq!((r.integer(0, 4096), r.integer(0, 4096)), (3674, 1167));
        let mut r = NumpyRng::new(7);
        assert!((r.uniform(2.0, 200.0) - 125.76890238772405).abs() < 1e-12);
        assert!((r.uniform(0.0, std::f64::consts::TAU) - 5.637360571650786).abs() < 1e-12);
    }

    /// The texture of the frozen scenes (seed 7, 4,096 texels) before its scaling, at four
    /// texels, as the generator computes it with NumPy 2.5.5: the waves, the squares, and their
    /// order of draws. Its range was −7.351837 to 6.771217.
    #[test]
    fn texture_recipe_repeats_the_generator() {
        let recipe = TextureRecipe::draw(&mut NumpyRng::new(7), 4096);
        let numpy = [
            ((0, 0), [0.09814586490392685, 0.24079635739326477, -0.28540682792663574]),
            ((1234, 3210), [0.07392501085996628, -0.2591562271118164, -0.568381130695343]),
            ((4095, 17), [-0.02521885558962822, 0.20324458181858063, -0.34132784605026245]),
            ((2048, 2048), [0.11354842036962509, 1.4321315288543701, -0.3308587372303009]),
        ];
        for ((i, j), want) in numpy {
            let got = recipe.raw(i, j);
            for c in 0..3 {
                assert!((f64::from(got[c]) - want[c]).abs() < 1e-5, "texel ({i}, {j}): {got:?} {want:?}");
            }
        }
    }
}
