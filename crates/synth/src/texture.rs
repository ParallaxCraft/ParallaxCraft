//! Procedural textures (plans/fv/evaluation.md §8.3 "Textures"): value noise over the surface
//! point (Perlin 2002 is the gradient form of the same idea), cellular noise for rock (Worley
//! 1996), and a value noise with a known period for the repeated-texture hard case.
//!
//! Every value comes from a 32-bit integer hash of the lattice cell (`lowbias32`, Wellons) and
//! `+`, `·`, `floor`: the WGSL renderer ([`crate::gpu`]) computes the same lattice values, so a
//! difference between the two paths is rounding, never a different pattern. The noise of normal
//! scenes does not repeat within the scene extent (a hash, not a tile).

use nalgebra::Vector3;
use serde::{Deserialize, Serialize};

/// The texture of the surfaces of a scene.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct Texture {
    pub kind: TextureKind,
    /// The lattice spacing, in scene units.
    pub cell: f64,
    pub seed: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextureKind {
    /// Three octaves of value noise: no repetition.
    Value,
    /// Value noise whose lattice wraps every `period_cells` cells in x and y: the texture
    /// repeats exactly with the period `period_cells · cell`.
    Repeated { period_cells: u32 },
    /// Cellular noise (the gap between the nearest and second nearest feature point) mixed
    /// with value noise: a rock-like wall.
    Rock,
}

/// The 32-bit hash `lowbias32`.
pub fn hash32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// The hash of a lattice cell, in [0, 1) with 24 bits (exact in `f32`).
pub fn lattice(seed: u32, x: i32, y: i32, z: i32) -> f64 {
    let h = hash32((x as u32) ^ hash32((y as u32) ^ hash32((z as u32) ^ hash32(seed))));
    f64::from(h >> 8) / f64::from(1u32 << 24)
}

/// A seed of 64 bits folded to 32.
pub fn fold(seed: u64) -> u32 {
    (seed ^ (seed >> 32)) as u32
}

/// Value noise in [0, 1] at `p` (lattice units), the lattice wrapped every `wrap` cells in x and
/// y when `wrap > 0`.
pub fn value_noise(seed: u32, p: &Vector3<f64>, wrap: i32) -> f64 {
    let cell = p.map(f64::floor);
    let f = p - cell;
    let s = f.map(|t| t * t * (3.0 - 2.0 * t));
    let base = cell.map(|c| c as i64);
    let w = |c: i64| if wrap > 0 { c.rem_euclid(i64::from(wrap)) as i32 } else { c as i32 };
    let corner =
        |dx: i64, dy: i64, dz: i64| lattice(seed, w(base.x + dx), w(base.y + dy), (base.z + dz) as i32);
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let x00 = lerp(corner(0, 0, 0), corner(1, 0, 0), s.x);
    let x10 = lerp(corner(0, 1, 0), corner(1, 1, 0), s.x);
    let x01 = lerp(corner(0, 0, 1), corner(1, 0, 1), s.x);
    let x11 = lerp(corner(0, 1, 1), corner(1, 1, 1), s.x);
    lerp(lerp(x00, x10, s.y), lerp(x01, x11, s.y), s.z)
}

/// The cellular value `F2 − F1` in [0, 1]: one feature point per lattice cell, the distances to
/// the nearest two among the 27 cells around `p` (lattice units).
pub fn cellular(seed: u32, p: &Vector3<f64>) -> f64 {
    let base = p.map(|v| v.floor() as i32);
    let (mut f1, mut f2) = (f64::INFINITY, f64::INFINITY);
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (x, y, z) = (base.x + dx, base.y + dy, base.z + dz);
                let q = Vector3::new(
                    f64::from(x) + lattice(seed, x, y, z),
                    f64::from(y) + lattice(seed ^ 0x68e3_1da4, x, y, z),
                    f64::from(z) + lattice(seed ^ 0xb5c0_fbcf, x, y, z),
                );
                let d = (q - p).norm();
                if d < f1 {
                    f2 = f1;
                    f1 = d;
                } else if d < f2 {
                    f2 = d;
                }
            }
        }
    }
    (f2 - f1).clamp(0.0, 1.0)
}

impl Texture {
    /// The texture value in [0, 1] at the scene point `x`.
    pub fn value(&self, x: &Vector3<f64>) -> f64 {
        let p = x / self.cell;
        let s = self.seed;
        match self.kind {
            TextureKind::Value => {
                0.55 * value_noise(s, &p, 0)
                    + 0.3 * value_noise(s ^ 0x9e37, &(p * 2.7), 0)
                    + 0.15 * value_noise(s ^ 0x51ed, &(p * 7.3), 0)
            }
            TextureKind::Repeated { period_cells } => {
                let n = period_cells as i32;
                0.55 * value_noise(s, &p, n)
                    + 0.3 * value_noise(s ^ 0x9e37, &(p * 2.0), 2 * n)
                    + 0.15 * value_noise(s ^ 0x51ed, &(p * 4.0), 4 * n)
            }
            TextureKind::Rock => 0.5 * cellular(s, &p) + 0.5 * value_noise(s ^ 0x2545, &(p * 2.3), 0),
        }
    }

    /// The period of a repeated texture, in scene units.
    pub fn period(&self) -> Option<f64> {
        match self.kind {
            TextureKind::Repeated { period_cells } => Some(f64::from(period_cells) * self.cell),
            _ => None,
        }
    }
}
