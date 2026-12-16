//! A tiny photographed scene for stage tests: a textured corner (a floor and a wall, value noise
//! on both) seen from an arc of cameras, 320 × 240 baseline JPEG with Exif focal tags. The real
//! C1 to C4 ingest, match, and orient it in seconds (C2 at full size: at half size it gives too
//! few tie points for a start of C3). No truth file: the tests that use it check the stages'
//! own relations, not accuracy.

use std::path::Path;

use nalgebra::Vector3;

use crate::scene::look_at;

const W: usize = 320;
const H: usize = 240;
const F: f64 = 300.0;

fn hash(i: i64, j: i64, plane: i64) -> f64 {
    let mut x = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (j as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
        ^ (plane as u64).wrapping_mul(0x1656_67b1_9e37_79f9);
    x ^= x >> 31;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 29;
    (x >> 11) as f64 / (1u64 << 53) as f64
}

/// Value noise of one cell size: smooth between the random values at the lattice corners.
fn noise(u: f64, v: f64, cell: f64, plane: i64) -> f64 {
    let (x, y) = (u / cell, v / cell);
    let (i, j) = (x.floor() as i64, y.floor() as i64);
    let (s, t) = (x - x.floor(), y - y.floor());
    let (s, t) = (s * s * (3.0 - 2.0 * s), t * t * (3.0 - 2.0 * t));
    let a = hash(i, j, plane) * (1.0 - s) + hash(i + 1, j, plane) * s;
    let b = hash(i, j + 1, plane) * (1.0 - s) + hash(i + 1, j + 1, plane) * s;
    a * (1.0 - t) + b * t
}

fn texture(u: f64, v: f64, plane: i64) -> f64 {
    0.7 * noise(u, v, 0.06, plane) + 0.3 * noise(u, v, 0.025, plane + 7)
}

/// Writes `n` photos `corner_<k>.jpg` into `folder`, 8° apart on the arc.
pub fn corner_photos(folder: &Path, n: usize) -> std::io::Result<()> {
    let aim = Vector3::new(0.0, 0.7, 0.3);
    let app1 = crate::exif::app1(W as u32, H as u32, F);
    for k in 0..n {
        let angle = (k as f64 - (n as f64 - 1.0) / 2.0) * 8f64.to_radians();
        let centre = aim + Vector3::new(2.0 * angle.sin(), -2.0 * angle.cos(), 0.8);
        let pose = look_at(&centre, &aim);
        let to_world = pose.rotation.inverse();
        let mut rgb = Vec::with_capacity(W * H * 3);
        for v in 0..H {
            for u in 0..W {
                let d = to_world
                    * Vector3::new((u as f64 - W as f64 / 2.0) / F, (v as f64 - H as f64 / 2.0) / F, 1.0);
                // The floor z = 0 (y < 1) and the wall y = 1 (z > 0); the nearer hit.
                let floor = (d.z < 0.0).then(|| -centre.z / d.z).filter(|s| centre.y + s * d.y < 1.0);
                let wall = (d.y > 0.0).then(|| (1.0 - centre.y) / d.y).filter(|s| centre.z + s * d.z > 0.0);
                let value = match (floor, wall) {
                    (Some(s), w) if w.is_none_or(|w| s < w) => {
                        let p = centre + s * d;
                        texture(p.x, p.y, 1)
                    }
                    (_, Some(s)) => {
                        let p = centre + s * d;
                        texture(p.x, p.z, 2)
                    }
                    _ => 0.5,
                };
                let grey = (255.0 * (0.1 + 0.8 * value)) as u8;
                rgb.extend([grey, grey, grey]);
            }
        }
        let jpeg = craft_jpeg::encode_baseline(
            &rgb,
            W,
            H,
            3,
            92,
            craft_jpeg::ChromaSubsampling::S444,
            &[(0xE1, app1.clone())],
        )
        .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
        std::fs::write(folder.join(format!("corner_{k}.jpg")), jpeg)?;
    }
    Ok(())
}
