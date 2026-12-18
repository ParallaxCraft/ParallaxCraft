//! Which far points of a mesh the depth maps confirm (bead pxc-t7lm).
//!
//! The reference's mesh is not truth. C8's accuracy and completeness count every part of one mesh
//! that is not near the other as wrong; this tells such a part that maps hold as real surface from
//! one that no map supports. The rule is the one of the C5 far pixels (pxc-p4ni): a point is
//! confirmed by a map when the map has a depth within [`CONFIRM_REL`] of the point's own depth
//! inside [`CONFIRM_PIXELS`] of the pixel it projects to, and by the maps when at least
//! [`CONFIRM_MAPS`] of them confirm it.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering};

use nalgebra::Vector3;
use parallaxcraft_artifact::depth::{DepthLevel, DepthMap, DepthView, MapChunks};
use parallaxcraft_store::ArtifactStore;
use parallaxcraft_types::{ContentHash, ImageId};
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

/// Depth over a map's baseline below which the map counts as near (pxc-uw0i, the 6sm8 kit's
/// value: z/B < 3 of 4+ maps gave the same sign on gopro-415). Where at least [`CONFIRM_MAPS`]
/// near maps hold a point of the reference mesh, those maps fixed the mesh; elsewhere the mesh was
/// made from far depths only.
pub const NEAR_DEPTH_OVER_BASELINE: f64 = 4.0;

/// One set of points that [`counts`] counts: the points, and the greatest depth over a map's
/// baseline at which a map counts for them, exclusive (infinity: at any depth).
pub type CountSet<'a> = (&'a [[f64; 3]], f64);

/// For each set and point, the number of maps of `maps` (the maps of a C5 product, level 0, in
/// the frame of the points) that confirm it within the set's depth over baseline, counted up to
/// [`CONFIRM_MAPS`] (a point stops being tested once it has that many). Map by map, each
/// decoded, tested for every set and dropped: a set of hundreds of 20 MP photos does not hold its
/// pixels at once.
pub fn counts(
    store: &dyn ArtifactStore,
    maps: &[ContentHash],
    sets: &[CountSet],
) -> Result<Vec<Vec<u32>>, String> {
    let limited = sets.iter().any(|(_, r)| r.is_finite());
    let baseline = if limited { baselines(store, maps)? } else { vec![f64::NAN; maps.len()] };
    let found: Vec<Vec<AtomicU32>> =
        sets.iter().map(|(p, _)| p.iter().map(|_| AtomicU32::new(0)).collect()).collect();
    let vectors: Vec<Vec<Vector3<f64>>> =
        sets.iter().map(|(p, _)| p.iter().map(|p| Vector3::from(*p)).collect()).collect();
    maps.par_iter().zip(&baseline).try_for_each(|(hash, b)| -> Result<(), String> {
        let bytes = store.get(hash, &super::budget()).map_err(|e| e.to_string())?;
        let map = DepthMap::decode(hash, &bytes).map_err(|e| e.to_string())?;
        drop(bytes);
        let (view, level) = (&map.header.view, &map.levels[0]);
        let (lo, hi) = window_range(level);
        for ((points, found), (_, ratio)) in vectors.iter().zip(&found).zip(sets) {
            let below = if ratio.is_finite() { ratio * b } else { f64::INFINITY };
            count_map(view, level, (&lo, &hi), below, points, found);
        }
        Ok(())
    })?;
    Ok(found.into_iter().map(|f| f.into_iter().map(AtomicU32::into_inner).collect()).collect())
}

/// Adds one to the count of each point of `points` that the map (`view`, `level`, its window
/// range) holds at a depth below `below` (NaN: none), up to [`CONFIRM_MAPS`].
fn count_map(
    view: &DepthView,
    level: &DepthLevel,
    (lo, hi): (&[f32], &[f32]),
    below: f64,
    points: &[Vector3<f64>],
    found: &[AtomicU32],
) {
    points.par_iter().zip(found).for_each(|(p, n)| {
        if n.load(Ordering::Relaxed) >= CONFIRM_MAPS {
            return;
        }
        let Some((x, y, z)) = pixel(view, level, p) else { return };
        if z.partial_cmp(&below) != Some(std::cmp::Ordering::Less) {
            return;
        }
        let i = y * level.width as usize + x;
        if z * (1.0 + CONFIRM_REL) < f64::from(lo[i]) || z * (1.0 - CONFIRM_REL) > f64::from(hi[i]) {
            return;
        }
        if holds(level, x, y, z) {
            n.fetch_add(1, Ordering::Relaxed);
        }
    });
}

/// The baseline B of each map: the median distance from its camera centre to the centres of its
/// planned depth neighbours that have a map in `maps` (NaN with none), from the headers alone.
fn baselines(store: &dyn ArtifactStore, maps: &[ContentHash]) -> Result<Vec<f64>, String> {
    let heads: Vec<Placed> = maps
        .par_iter()
        .map(|name| {
            let head = store.head(name, &super::budget()).map_err(|e| e.to_string())?;
            let json =
                store.chunk(name, &head, MapChunks::HEADER, &super::budget()).map_err(|e| e.to_string())?;
            let h = MapChunks::header(&json).map_err(|e| format!("{name}: {e}"))?;
            Ok((h.image.image, h.view.centre(), h.neighbours.iter().map(|n| n.image).collect()))
        })
        .collect::<Result<_, String>>()?;
    Ok(baselines_of(&heads))
}

/// A map's image, its camera centre and its planned neighbours.
type Placed = (ImageId, Vector3<f64>, Vec<ImageId>);

/// [`baselines`] of the maps.
fn baselines_of(maps: &[Placed]) -> Vec<f64> {
    let centre: BTreeMap<ImageId, Vector3<f64>> = maps.iter().map(|(i, c, _)| (*i, *c)).collect();
    maps.iter()
        .map(|(_, c, neighbours)| {
            let mut d: Vec<f64> =
                neighbours.iter().filter_map(|n| centre.get(n)).map(|o| (o - c).norm()).collect();
            d.sort_by(f64::total_cmp);
            d.get(d.len() / 2).copied().unwrap_or(f64::NAN)
        })
        .collect()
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

    /// The near rule of the C8 split (pxc-uw0i): a map counts for a point only below its depth
    /// limit, so a point that one near map and a far map hold has one near map, not the two that
    /// make it near-fixed; the baseline is the median distance to the neighbours that have a map.
    #[test]
    fn near_maps_count_below_their_limit() {
        let (w, h) = (20u32, 20u32);
        let v = view(w, h);
        let mut level = DepthLevel::empty(w, h);
        level.valid.fill(true);
        level.depth.fill(8.0);
        let (lo, hi) = window_range(&level);
        let points = [v.point(9.5, 9.5, 8.0)];
        let count = |limits: &[f64]| {
            let found = [AtomicU32::new(0)];
            for below in limits {
                count_map(&v, &level, (&lo, &hi), *below, &points, &found);
            }
            found[0].load(Ordering::Relaxed)
        };
        let (near, far) = (NEAR_DEPTH_OVER_BASELINE * 4.0, NEAR_DEPTH_OVER_BASELINE * 1.0);
        assert_eq!(count(&[near, far]), 1, "a far map does not count");
        assert_eq!(count(&[near, near]), CONFIRM_MAPS);
        assert_eq!(count(&[f64::NAN, f64::INFINITY]), 1, "a map with no baseline never counts as near");
        let at = |x: f64| Vector3::new(x, 0.0, 0.0);
        let b = baselines_of(&[
            (ImageId(0), at(0.0), vec![ImageId(1), ImageId(2), ImageId(9)]),
            (ImageId(1), at(1.0), vec![ImageId(0)]),
            (ImageId(2), at(10.0), vec![ImageId(0), ImageId(1)]),
            (ImageId(3), at(5.0), vec![ImageId(9)]),
        ]);
        assert_eq!(&b[..3], &[10.0, 1.0, 10.0], "the median of those with a map (the upper of two)");
        assert!(b[3].is_nan(), "no neighbour with a map");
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
