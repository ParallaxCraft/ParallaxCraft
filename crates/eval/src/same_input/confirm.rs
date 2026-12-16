//! Which far points of a mesh the depth maps confirm (bead pxc-t7lm).
//!
//! The reference's mesh is not truth. C8's accuracy and completeness count every part of one mesh
//! that is not near the other as wrong; this tells such a part that maps hold as real surface from
//! one that no map supports. The rule is the one of the C5 far pixels (pxc-p4ni): a point is
//! confirmed by a map when the map has a depth within [`CONFIRM_REL`] of the point's own depth
//! inside [`CONFIRM_PIXELS`] of the pixel it projects to, and by the maps when at least
//! [`CONFIRM_MAPS`] of them confirm it.

use std::sync::atomic::{AtomicU32, Ordering};

use nalgebra::Vector3;
use parallaxcraft_artifact::depth::{DepthLevel, DepthMap, DepthView};
use parallaxcraft_store::ArtifactStore;
use parallaxcraft_types::ContentHash;
use rayon::prelude::*;

/// The window around the pixel a point projects to, in pixels of level 0.
pub const CONFIRM_PIXELS: usize = 6;
/// The depth tolerance, relative to the point's depth.
pub const CONFIRM_REL: f64 = 0.01;
/// Maps that must confirm a point.
pub const CONFIRM_MAPS: u32 = 2;

/// Whether `level` (of `view`) holds a valid depth within [`CONFIRM_REL`] of the depth of the
/// scene point `p` inside [`CONFIRM_PIXELS`] of its pixel; the window is cut at the border, and a
/// point outside the raster or behind the camera is not confirmed ([`counts`] applies it).
#[cfg(test)]
fn supports(view: &DepthView, level: &DepthLevel, p: &Vector3<f64>) -> bool {
    pixel(view, level, p).is_some_and(|(x, y, z)| holds(level, x, y, z))
}

/// The pixel of level 0 that the scene point `p` projects to and its depth, when it lies in the
/// raster in front of the camera.
fn pixel(view: &DepthView, level: &DepthLevel, p: &Vector3<f64>) -> Option<(usize, usize, f64)> {
    let c = view.pose.scene_to_camera(p);
    let (u, v) = view.project(&c)?;
    if !view.in_raster(u, v) {
        return None;
    }
    let (w, h) = (level.width as usize, level.height as usize);
    Some(((u.round().max(0.0) as usize).min(w - 1), (v.round().max(0.0) as usize).min(h - 1), c.z))
}

/// Whether `level` holds a valid depth within [`CONFIRM_REL`] of `z` inside [`CONFIRM_PIXELS`] of
/// pixel (`x`, `y`).
fn holds(level: &DepthLevel, x: usize, y: usize, z: f64) -> bool {
    let (w, h) = (level.width as usize, level.height as usize);
    let (x0, x1) = (x.saturating_sub(CONFIRM_PIXELS), (x + CONFIRM_PIXELS).min(w - 1));
    (y.saturating_sub(CONFIRM_PIXELS)..=(y + CONFIRM_PIXELS).min(h - 1)).any(|yy| {
        (yy * w + x0..=yy * w + x1)
            .any(|i| level.valid[i] && (f64::from(level.depth[i]) - z).abs() <= CONFIRM_REL * z)
    })
}

/// The least and greatest valid depth of `level` inside [`CONFIRM_PIXELS`] of each pixel (+inf
/// and -inf where none), the window cut at the border: a depth outside that range widened by
/// [`CONFIRM_REL`] cannot be held, so most points skip the window scan (pxc-ugkf: a cloud has
/// tens of millions of far points).
fn window_range(level: &DepthLevel) -> (Vec<f32>, Vec<f32>) {
    let (w, h) = (level.width as usize, level.height as usize);
    let r = CONFIRM_PIXELS;
    let span = move |i: usize, n: usize| i.saturating_sub(r)..=(i + r).min(n - 1);
    let none = (f32::INFINITY, f32::NEG_INFINITY);
    let across: Vec<(f32, f32)> = (0..h)
        .into_par_iter()
        .flat_map_iter(|y| {
            (0..w).map(move |x| {
                span(x, w)
                    .filter(|xx| level.valid[y * w + xx])
                    .fold(none, |(a, b), xx| (a.min(level.depth[y * w + xx]), b.max(level.depth[y * w + xx])))
            })
        })
        .collect();
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            span(y, h).fold(none, |(a, b), yy| {
                let (l, g) = across[yy * w + x];
                (a.min(l), b.max(g))
            })
        })
        .unzip()
}

/// For each point, the number of maps of `product` (a C5 product: its maps, level 0, in the
/// frame of the points) that confirm it, counted up to [`CONFIRM_MAPS`] (a point stops being
/// tested once it has that many). Map by map, each decoded, tested and dropped: a set of hundreds
/// of 20 MP photos does not hold its pixels at once.
pub fn counts(
    store: &dyn ArtifactStore,
    maps: &[ContentHash],
    points: &[[f64; 3]],
) -> Result<Vec<u32>, String> {
    let found: Vec<AtomicU32> = points.iter().map(|_| AtomicU32::new(0)).collect();
    let vectors: Vec<Vector3<f64>> = points.iter().map(|p| Vector3::from(*p)).collect();
    maps.par_iter().try_for_each(|hash| -> Result<(), String> {
        let bytes = store.get(hash, &super::budget()).map_err(|e| e.to_string())?;
        let map = DepthMap::decode(hash, &bytes).map_err(|e| e.to_string())?;
        drop(bytes);
        let (view, level) = (&map.header.view, &map.levels[0]);
        let (lo, hi) = window_range(level);
        vectors.par_iter().zip(&found).for_each(|(p, n)| {
            if n.load(Ordering::Relaxed) >= CONFIRM_MAPS {
                return;
            }
            let Some((x, y, z)) = pixel(view, level, p) else { return };
            let i = y * level.width as usize + x;
            if z * (1.0 + CONFIRM_REL) < f64::from(lo[i]) || z * (1.0 - CONFIRM_REL) > f64::from(hi[i]) {
                return;
            }
            if holds(level, x, y, z) {
                n.fetch_add(1, Ordering::Relaxed);
            }
        });
        Ok(())
    })?;
    Ok(found.into_iter().map(AtomicU32::into_inner).collect())
}

/// The hashes of the maps of a C5 product.
pub fn map_hashes(store: &dyn ArtifactStore, product: &ContentHash) -> Result<Vec<ContentHash>, String> {
    let p =
        parallaxcraft_pipeline::stages::c05_depth::read_product(store, product).map_err(|e| e.to_string())?;
    Ok(p.maps.iter().map(|(_, hash)| *hash).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use parallaxcraft_types::Pose;

    fn view(w: u32, h: u32) -> DepthView {
        DepthView {
            view: 0,
            width: w,
            height: h,
            fx: 10.0,
            fy: 10.0,
            skew: 0.0,
            cx: f64::from(w) / 2.0 - 0.5,
            cy: f64::from(h) / 2.0 - 0.5,
            pose: Pose::identity(),
            from_physical: [1.0, 0.0, 0.0, 0.0],
        }
    }

    /// A point is confirmed by a depth within 1 % inside 6 pixels of its pixel, the window cut at
    /// the border; a point outside the raster or behind the camera is not (the split of C8's far
    /// surface rests on it).
    #[test]
    fn window_tolerance_and_border() {
        let (w, h) = (20u32, 5u32);
        let v = view(w, h);
        let mut level = DepthLevel::empty(w, h);
        let at = |x: usize, y: usize| y * w as usize + x;
        level.valid[at(10, 2)] = true;
        level.depth[at(10, 2)] = 100.0;
        // The pixel (x, y) at depth z, as a scene point.
        let p = |x: f64, y: f64, z: f64| v.point(x, y, z);
        assert!(supports(&v, &level, &p(4.0, 2.0, 100.9)));
        assert!(!supports(&v, &level, &p(4.0, 2.0, 102.0)), "2 % apart");
        assert!(!supports(&v, &level, &p(3.0, 2.0, 100.0)), "7 pixels away");
        assert!(!supports(&v, &level, &p(19.0, 0.0, 100.0)), "9 pixels away");
        level.valid[at(19, 4)] = true;
        level.depth[at(19, 4)] = 100.0;
        assert!(supports(&v, &level, &p(16.0, 4.0, 100.0)), "the window is cut at the border");
        assert!(!supports(&v, &level, &p(40.0, 2.0, 100.0)), "outside the raster");
        assert!(!supports(&v, &level, &p(10.0, 2.0, -100.0)), "behind the camera");
        level.valid[at(10, 2)] = false;
        assert!(!supports(&v, &level, &p(10.0, 2.0, 100.0)), "an invalid pixel holds no depth");
    }

    /// The window's depth range is the quick reject of [`counts`] (pxc-ugkf): a depth that the
    /// window scan finds held is never outside the range widened by the tolerance, and the range
    /// is exact (holes and the border included).
    #[test]
    fn window_range_never_rejects_a_held_depth() {
        let (w, h) = (23u32, 17u32);
        let mut level = DepthLevel::empty(w, h);
        for i in 0..(w * h) as usize {
            level.valid[i] = i % 7 != 3;
            level.depth[i] = 10.0 + ((i * 37) % 101) as f32 * 0.05;
        }
        let (lo, hi) = window_range(&level);
        let (w, h, r) = (w as usize, h as usize, CONFIRM_PIXELS);
        for i in 0..w * h {
            let (x, y) = (i % w, i / w);
            let window: Vec<f32> = (y.saturating_sub(r)..=(y + r).min(h - 1))
                .flat_map(|yy| (x.saturating_sub(r)..=(x + r).min(w - 1)).map(move |xx| yy * w + xx))
                .filter(|j| level.valid[*j])
                .map(|j| level.depth[j])
                .collect();
            assert_eq!(lo[i], window.iter().copied().fold(f32::INFINITY, f32::min));
            assert_eq!(hi[i], window.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            for k in 0..80 {
                let z = 9.5 + f64::from(k) * 0.04;
                if holds(&level, x, y, z) {
                    assert!(
                        z * (1.0 + CONFIRM_REL) >= f64::from(lo[i])
                            && z * (1.0 - CONFIRM_REL) <= f64::from(hi[i])
                    );
                }
            }
        }
    }
}
