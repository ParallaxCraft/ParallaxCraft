//! The tie-point selection (plans/fv/sparse.md §5.4 row "Tie-point limit"; D14.16): the limit
//! M per image is a minimum with a bounded surplus, and whole tracks are kept. A pure function
//! of the tracks, the weak cuts, and M, so it runs again after a track rebuild without a new
//! match (plans/fv/platform.md §5.16).
//!
//! 1. The weak-cut class: for each weak cut in its order, the tracks with observations on both
//!    sides, in the order below, up to [`PER_CUT`] per cut (tracks of an earlier cut count).
//! 2. The order inside each class: length descending, then the spread score descending, then
//!    track id ascending. The spread score is the mean distance of the observations from the
//!    centres of their images, divided by the half diagonals, in thousandths (an integer).
//! 3. The tracks are taken in class order (weak-cut class first); a track is kept only if at
//!    least one of its images has fewer than M kept tracks when it is reached. M = 0 keeps all.
//!
//! A track that is left out (a stationary candidate, sparse §5.4 row "Stationary tracks") takes
//! no part: it is in no class, counts for no image, and is not kept.
//!
//! So every image keeps at least min(M, its tracks) and no track is kept that no image needs:
//! each kept track lowers the unmet quota of an image, so for M > 0 the kept count is at most
//! Σ min(M, the tracks of the image).

/// The kernel id of the CPU selection (plans/fv/platform.md §3.6).
pub const KERNEL_ID: &str = "c2.select.limit";
/// Its version.
pub const KERNEL_VERSION: u32 = 2;
/// The stated count of tracks per weak cut.
pub const PER_CUT: usize = 1000;
/// The default tie-point limit (Proposal: 4,000).
pub const DEFAULT_LIMIT: u32 = 4000;

/// One track as the selection sees it: its image indices borrowed from one list of every track's
/// (no allocation per track).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrackInfo<'a> {
    /// Its image indices, ascending.
    pub images: &'a [u32],
    /// The spread score, thousandths.
    pub spread: u32,
}

/// The spread score of observations `(x, y, width, height)`.
pub fn spread_score(observations: &[(f32, f32, u32, u32)]) -> u32 {
    if observations.is_empty() {
        return 0;
    }
    let mut sum = 0.0f64;
    for &(x, y, w, h) in observations {
        let (cx, cy) = ((f64::from(w) - 1.0) / 2.0, (f64::from(h) - 1.0) / 2.0);
        let half = (f64::from(w).hypot(f64::from(h)) / 2.0).max(f64::MIN_POSITIVE);
        sum += (f64::from(x) - cx).hypot(f64::from(y) - cy) / half;
    }
    let mean = sum / observations.len() as f64;
    (mean * 1000.0).floor().clamp(0.0, f64::from(u32::MAX)) as u32
}

/// The selection: whether each track is kept, and whether it is of the weak-cut class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chosen {
    pub kept: Vec<bool>,
    pub weak_cut: Vec<bool>,
    /// Kept tracks per image.
    pub per_image: Vec<u32>,
    /// Tracks per image.
    pub tracks_per_image: Vec<u32>,
}

/// Selects tracks. `cut_sides[k]` lists the image indices of one side of weak cut k (ascending);
/// the images of a track's other observations are then on the other side. `left_out[t]` (empty:
/// none) takes track t out.
pub fn select(
    tracks: &[TrackInfo],
    images: usize,
    cut_sides: &[Vec<u32>],
    limit: u32,
    left_out: &[bool],
) -> Chosen {
    let out = |t: usize| left_out.get(t).copied().unwrap_or(false);
    let mut order: Vec<usize> = (0..tracks.len()).filter(|&t| !out(t)).collect();
    order.sort_by(|&i, &j| {
        let (p, q) = (&tracks[i], &tracks[j]);
        q.images.len().cmp(&p.images.len()).then(q.spread.cmp(&p.spread)).then(i.cmp(&j))
    });
    let mut weak_cut = vec![false; tracks.len()];
    for side in cut_sides {
        let mut taken = 0usize;
        for &t in &order {
            if taken >= PER_CUT {
                break;
            }
            let mut on_side = tracks[t].images.iter().map(|i| side.binary_search(i).is_ok());
            let first = on_side.next();
            let crosses = first.is_some_and(|f| on_side.any(|s| s != f));
            if crosses {
                weak_cut[t] = true;
                taken += 1;
            }
        }
    }
    let mut tracks_per_image = vec![0u32; images];
    for t in tracks.iter().enumerate().filter(|(k, _)| !out(*k)).map(|(_, t)| t) {
        for &i in t.images {
            if let Some(c) = tracks_per_image.get_mut(i as usize) {
                *c += 1;
            }
        }
    }
    let mut kept = vec![false; tracks.len()];
    let mut per_image = vec![0u32; images];
    let classes = order.iter().filter(|&&t| weak_cut[t]).chain(order.iter().filter(|&&t| !weak_cut[t]));
    for &t in classes {
        let needed = limit == 0
            || tracks[t].images.iter().any(|&i| per_image.get(i as usize).is_some_and(|c| *c < limit));
        if needed {
            kept[t] = true;
            for &i in tracks[t].images {
                if let Some(c) = per_image.get_mut(i as usize) {
                    *c += 1;
                }
            }
        }
    }
    Chosen { kept, weak_cut, per_image, tracks_per_image }
}
