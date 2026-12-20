//! Method D of the surface (plans/fv/dense.md §5.11 option D; trial T-SURF-1): histogram fusion
//! of the depth maps on an adaptive octree, regularised by second-order TGV with an L1 data term,
//! then dual marching cubes and trimming. CPU; one task per component.
//!
//! 1. **Octree** ([`tree`], [`vote::cubes`]). Each in-volume depth sample makes a cube sized from
//!    its own sample radius (larger on planes); cubes seen by fewer than `min_cameras` images are
//!    dropped; the deepest level holds `depth_quantile` of the cubes, deeper ones are lifted to
//!    it; the tree over the rest is balanced 2:1 (faces, edges and corners). Its leaves fill the
//!    work volume: small near the samples, large in the empty space around them.
//! 2. **Histograms** ([`vote`]). Every map votes in every leaf it sees: free space in front of
//!    its surface, a signed distance in a band of `sigma` sample radii around it, and behind it
//!    the inside bin for a few cells (`inside`), and deeper (`inside_seen`) in a cell that a map
//!    sees through, that nearer inside votes back (`inside_backed`) or where many maps cast them
//!    (`inside_many`).
//! 3. **Solve** ([`solve`]). TGV-L1 by a preconditioned primal-dual iteration, coarse to fine:
//!    the tree cut at every `level_step`-th level from `coarsest` to the deepest, each cut started
//!    from the one before (the first from 0), `iterations` steps each. A coarse cell that is not
//!    a leaf takes its own votes (`own_votes`; else the sum of the leaves under it); with
//!    `normalise` every voted cell weighs the same and its histogram gives the shape of its data
//!    term.
//! 4. **Surface** ([`mesh`]). The specks of the solved field joined to the surface near them
//!    ([`specks`]), dual marching cubes on `u = 0` over the leaves, then the trimming from the
//!    supported vertices and its rings.
//!
//! The result is the candidate patches of the stage: one patch per loop of a dual cell, its
//! support the most maps that voted in the band in one of its 8 leaves, at least
//! `support_floor` (1: the threshold 1 keeps every trimmed patch, as the reference does). The method is written from
//! the papers (D7, D10): Zach, Pock and Bischof 2007, Zach 2008 (histogram fusion), Bredies,
//! Kunisch and Pock 2010 (TGV), Chambolle and Pock 2011 and Pock and Chambolle 2011 (the solver
//! and its preconditioning), Schaefer and Warren 2004 (dual marching cubes), Zhou et al. 2011
//! (octrees from points).

pub mod block;
pub mod corner;
pub mod mesh;
pub mod precision;
pub mod solve;
pub mod specks;
pub mod tree;
pub mod trim;
pub mod vote;

use std::collections::BTreeMap;
use std::time::Instant;

use parallaxcraft_artifact::depth::VolumeBox;
use parallaxcraft_artifact::surface::{Candidates, CandidatesHeader, PatchRecord, VoxelCounts};
use parallaxcraft_fusion::lattice::Lattice;
use parallaxcraft_types::canonical::format_es_number;
use rayon::prelude::*;

use crate::{Cancelled, SurfaceError};
use tree::{Grid, ancestor};

/// The id and version of the method: raise it when what it computes changes (4: the maps agreeing
/// with each leaf and seeing through it, pxc-g952; 5: the interior test and the inner vertices of
/// the dual cells, and the views of a fisheye or very wide photo counted as one image by the owner
/// rule, pxc-gn4q).
pub const OCTREE_KERNEL: &str = "surface.cpu_octree/5";

/// The finest cell the octree can make in a work volume: its largest side over `2^max_depth`.
pub fn finest_cell(volume: &VolumeBox, params: &OctreeParams) -> f64 {
    root_side(volume) / f64::from(1u32 << params.max_depth.min(tree::COORD_BITS))
}

/// The side of the octree's root: the work volume's largest side.
pub fn root_side(volume: &VolumeBox) -> f64 {
    (0..3).map(|a| volume.max[a] - volume.min[a]).fold(0.0, f64::max)
}

/// The kept cubes of sorted, deduplicated `(key, image)` pairs: the keys that at least
/// `min_cameras` images made, sorted; and the count of distinct keys.
pub fn kept_cubes(pairs: &[(u64, u32)], min_cameras: u32) -> (Vec<u64>, u64) {
    let (mut kept, mut cubes) = (Vec::new(), 0u64);
    let mut i = 0;
    while i < pairs.len() {
        let mut j = i;
        while j < pairs.len() && pairs[j].0 == pairs[i].0 {
            j += 1;
        }
        cubes += 1;
        if (j - i) as u32 >= min_cameras {
            kept.push(pairs[i].0);
        }
        i = j;
    }
    (kept, cubes)
}

/// The kept cubes of each level `0..=depth`.
pub fn level_counts(kept: &[u64], depth: u32) -> Vec<u64> {
    let mut count = vec![0u64; depth as usize + 1];
    for k in kept {
        if let Some(c) = count.get_mut(tree::level_of(*k) as usize) {
            *c += 1;
        }
    }
    count
}

/// The deepest level of the octree from the kept cubes of each level (`counts`, up to `depth`, the
/// deepest level a sample asks for): where they reach `depth_quantile` of their count, the deeper
/// ones lifted to it; `depth` itself when that is not above it or is the root.
pub fn deepest_level(counts: &[u64], depth: u32, params: &OctreeParams) -> u32 {
    let total: u64 = counts.iter().sum();
    if params.depth_quantile >= 1.0 || total == 0 {
        return depth;
    }
    let need = (params.depth_quantile * total as f64).ceil() as u64;
    let mut sum = 0;
    let last = (0..=depth).find(|l| {
        sum += counts.get(*l as usize).copied().unwrap_or(0);
        sum >= need
    });
    last.filter(|l| *l < depth && *l >= 1).unwrap_or(depth)
}

/// Sorted cubes with those deeper than `level` lifted to it, sorted and deduplicated.
pub fn lifted(mut kept: Vec<u64>, level: u32) -> Vec<u64> {
    if kept.iter().any(|k| tree::level_of(*k) > level) {
        kept.par_iter_mut().for_each(|k| *k = ancestor(*k, level));
        kept.par_sort_unstable();
        kept.dedup();
    }
    kept
}

/// The threshold of method D when the step's threshold is `auto`: every patch the trimming kept
/// (their support is at least [`OctreeParams::support_floor`], 1); a higher threshold asks for that
/// many maps voting near the surface in one of its cells. Its support counts maps in the band of a cell, not
/// the views of a point, so the saved point threshold does not apply. Measured: phone-28, C8 on
/// the reference run's depth maps, lambda_data 0.1 (pxc-b7i0): threshold 3 gives 4259 parts and completeness 0.846
/// within 2 cells, 2 gives 2281 parts and 0.926, 1 gives 802 parts and 0.935 at accuracy 0.972.
pub const AUTO_THRESHOLD: u8 = 1;

/// The bins of a histogram.
pub const BINS: usize = 10;

/// The values of method D. Lengths in sample radii unless stated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OctreeParams {
    /// A sample's cube has an edge of at most this × its sample radius.
    pub cube_factor: f64,
    /// … and this many times more when the sample's 3 × 3 block lies on a plane (1: no change).
    pub plane_factor: f64,
    /// Cubes made by the samples of fewer images are dropped.
    pub min_cameras: u32,
    /// The deepest level (at most [`tree::COORD_BITS`]).
    pub max_depth: u32,
    /// The deepest level is the one where the kept cubes reach this share of their count, the
    /// deeper cubes lifted to it (1: the deepest cube's level).
    pub depth_quantile: f64,
    /// The half-width of the band.
    pub sigma: f64,
    pub front_weight: f32,
    pub behind_weight: f32,
    /// The front weight holds down to this many bands behind the surface (0: only in front).
    pub front_until: f64,
    /// Behind the band a map votes inside (the first bin, `behind_weight`) down to this many cell
    /// edges and 1.5 bands behind its surface; 0: no vote behind the band.
    pub inside: f64,
    /// In a cell that a map sees through (its surface lies further behind: it votes free space
    /// there) the maps vote inside down to this many cell edges and 1.5 bands when that is more
    /// than `inside`: contested space, where maps whose depths spread behind the surface carve it
    /// back. Elsewhere the deeper votes would only grow the inside into space no map voted on.
    pub inside_seen: f64,
    /// The deeper inside votes count also in a cell whose first bin already holds at least this
    /// much (inside votes of maps whose surface lies within `inside` edges in front of it): the
    /// inside that near votes back, not space that only the far side of a surface reaches. 0: only
    /// where a map sees through.
    pub inside_backed: f64,
    /// The deeper inside votes count also in a cell where they weigh at least this much together
    /// (many maps put the cell well behind their surface, each `behind_weight`): the inside of a
    /// surface seen from many sides, not the space beyond a far side that few maps reach. 0: off.
    pub inside_many: f64,
    /// How a map votes in a cell: 0, the pixel at most the cell's edge from the nearest-depth
    /// pyramid, the band in sample radii at level 0 and pixels above; 1, the reference rule
    /// ([`vote`]: a weight-averaged pyramid read bilinear with its pixel a quarter to a half of
    /// the cell's vote radius, the band in fine sample radii at every level).
    pub vote_rule: u32,
    /// The vote radius of a cell under the reference rule, in half edges.
    pub vote_radius: f64,
    /// Every cell of a coarse solve level that is not a leaf takes its own votes (read at its own
    /// size); off: the sum of the votes of the leaves under it.
    pub own_votes: bool,
    /// The coarsest solve level starts from 0 everywhere; off: each cell from the weighted
    /// median of its votes.
    pub start_zero: bool,
    /// The fade of a vote from a pixel larger than the cell: 0.71 pixel over the cell's
    /// circumradius from `fade[0]` (full) to `fade[1]` (none).
    pub fade: [f64; 2],
    /// A map's vote in a cell's histogram counts × (F / (p · k))^`distance_weight`, clamped to
    /// [1/8, 8], with p its pixel at the cell (the distance over the focal length), k its precision
    /// factor (how many more of its pixels it errs than the median map, from the maps' agreement:
    /// [`precision`], pxc-9nb9) and F the scene's median footprint ([`OctreeParams::footprint`]): a
    /// map that measures the place more precisely counts more. Its deeper inside votes, which
    /// `inside_many` counts as maps, keep their weight. 0: every map alike.
    pub distance_weight: f64,
    /// The precision factor of [`OctreeParams::distance_weight`] follows each map's depth: its
    /// slope over its pixel from the factors of its near and far halves ([`precision::factors`],
    /// pxc-s94y); off: one factor a map.
    pub precision_slope: bool,
    /// The largest count of a bin.
    pub saturation: f32,
    pub lambda_tv: f32,
    pub lambda_tgv: f32,
    pub lambda_data: f32,
    /// Every voted cell's counts scaled to this total, so its histogram gives the shape of its
    /// data term and not its weight; 0: the raw counts.
    pub normalise: f32,
    /// Second order (TGV); off: TV.
    pub tgv: bool,
    /// Steps per solve level.
    pub iterations: u32,
    /// The solve levels: the deepest, then every `level_step`-th level above it down to
    /// `coarsest`.
    pub level_step: u32,
    pub coarsest: u32,
    pub trim_softness: f64,
    /// The quantile of the supported vertices' levels that the trimming threshold starts from.
    pub trim_quantile: f64,
    /// The kept vertices grow by this many edge rings, shrink by twice as many and grow again:
    /// narrow gaps close, thin bridges go.
    pub trim_rings: u32,
    /// In the rings an open border of the surface counts as a dropped neighbour (it shrinks
    /// from the border too).
    pub trim_open_border: bool,
    /// The least share of supported vertices of a part of the trimmed surface (connected along
    /// its triangles), as a share of the largest part's; a part with fewer is removed. 0: every
    /// part the spread reaches stays.
    pub trim_part_support: f64,
    /// A patch's support is at least this (1: the threshold 1 keeps every trimmed patch).
    pub support_floor: u32,
    /// The trimming keeps a vertex only where the maps agree with it (after the reference's rule,
    /// DP-064): one of its two leaves has at least `agree_min` maps that agree with it, and they
    /// are at least `agree_share` of those and the maps that see through it ([`vote::Seen`]).
    /// 0 and 0: every vertex may stay.
    pub agree_min: u32,
    pub agree_share: f64,
    /// The surface of the field: 0, dual marching cubes on the leaf centres ([`mesh::dual`]); 1,
    /// primal marching cubes on the leaf corners, the reference's form ([`corner::corner`]).
    pub extraction: u32,
    /// Specks of the solved field ([`specks`]): the largest volume of a speck in finest cells (0:
    /// none is joined), how far a speck reaches for the larger component it joins (finest units),
    /// the slack of the lens between them (a share of their distance), and the signs: 1, the
    /// inside specks; 2, the free pockets too.
    pub speck_volume: f64,
    pub speck_reach: f64,
    pub speck_slack: f64,
    pub speck_sides: u32,
    /// The most leaves (about 200 bytes each while solving): none by default, the task's memory
    /// declaration is what the runner admits; a smaller limit in tests.
    pub max_cells: u64,
    /// The scene's median footprint (model units) that [`OctreeParams::distance_weight`] measures a
    /// map's pixel against: the plan's (a value of the input, not a setting); 0: no distance weight.
    pub footprint: f64,
}

impl Default for OctreeParams {
    fn default() -> Self {
        // Measured together (pxc-trop): phone-28, C8 alone on the reference run's depth maps,
        // threshold 1, against the reference mesh (area 56.68); area / accuracy and completeness
        // within 2 cells / largest part / faces. Before (pxc-p0iv): 45.02 / 0.965 / 0.934 / 0.996 /
        // 5.95 M; these values with lambda_tgv 0.025: 51.23 / 0.966 / 0.951 / 0.998 / 5.87 M (area
        // within 2 cells of the reference mesh 38.98 -> 42.16, of the reference within 2 cells of ours 38.11 ->
        // 41.42; 77 s against 95 s). The reference rule alone loses (40.86 / 0.950 / 0.899);
        // with inside votes, the data term normalised per cell and every trimmed patch kept it
        // gives 44.95 / 0.982 / 0.946 (sigma 6, inside 4.4, lambda_data 0.03); the rest below
        // trades that accuracy for area. T-SURF-1 (box, ledge, oblique plane, noise to 0.01, two
        // offsets): accurate, complete and one part on every case with these values; deeper
        // inside votes (4.4 edges), a wider band (sigma 6) or lambda_tgv 0.05 with the weak data
        // term fill the foot of the box (completeness down to 0.59).
        Self {
            cube_factor: 2.0,
            // With the rest at inside 2 (phone-28): faces 6.07 M -> 5.87 M with depth_quantile,
            // 92 s -> 79 s, area and accuracy within 0.1 % (the reference doubles the radius of
            // planar samples).
            plane_factor: 2.0,
            min_cameras: 2,
            max_depth: 19,
            // phone-28: the tree to 13 levels, solved to 12 (the reference's rule).
            depth_quantile: 0.99,
            // Our sample radius is about 1.6 times the reference's for the same pixel, so 4 of
            // ours is about its 6 (phone-28: area 50.0 / accuracy 0.975 at 4 and 49.9 / 0.975 at
            // 6 with inside 4.4; T-SURF-1 box completeness 0.85 -> 0.97 with inside 2).
            // 6 since pxc-8trs: where our maps spread in depth (rough ground, gopro-415) the maps whose
            // surface lies one to three bands behind a cell voted free space through surface that
            // the others agree on, and broke it into pieces. Measured, 4 -> 6 (5 / 7 / 8 beside):
            // gopro-415 solve block 3-3-3-1 on our maps, largest part 0.950 -> 0.977 (0.967 / 0.985 /
            // 0.989), parts 4744 -> 3831, area within 2 cells of the reference mesh 0.681 -> 0.736,
            // its vertices within 2 cells of ours 0.757 -> 0.781; on the reference's maps 0.993 ->
            // 0.997, 0.705 -> 0.734, 0.647 -> 0.667. phone-28 (C8 alone, accuracy / completeness
            // within 2 cells, by area, parts): reference maps 0.958 / 0.967, 0.833 / 0.771, 236 ->
            // 0.960 / 0.968, 0.836 / 0.774, 218; our maps 0.899 / 0.926, 0.744 / 0.714, 368 -> 0.905 /
            // 0.925, 0.746 / 0.716, 359. T-SURF-1: every case accurate, complete and one part, RMS
            // 0.07-0.42 -> 0.13-0.55 voxels; at 8 two cases come in two parts.
            // 7 since pxc-9rqr: most of what stays outside the largest part on gopro-415 at 6 (our
            // maps: 4.6 % of the faces, 0.3 % of the area) is closed blobs of 1-8 cells within 2 cells
            // of the reference mesh, where the sheet around them was voted away; the reference's
            // maps make them too (2.4 %). A wider band joins them and keeps them; a smoothed field
            // (the corner mean) or a weaker data term removes them with the surface they hold
            // (block 3-3-3-1, completeness within 2 cells 0.781 -> 0.747 / 0.723), and bounding u
            // and v changes nothing (the solve stays in the bins' range). Measured, 6 -> 7, gopro-415
            // C8 alone (accuracy / completeness within 2 cells, by area, largest part, parts, the
            // reference's cloud within 2 cells): our maps 0.785 / 0.792, 0.387 / 0.520, 0.927,
            // 22650, 0.602 -> 0.789 / 0.789, 0.391 / 0.526, 0.933, 20530, 0.600; the reference's maps
            // 0.871 / 0.778, 0.624 / 0.622, 0.963, 9622, 0.618 -> 0.873 / 0.773, 0.637 / 0.632, 0.964,
            // 9049, 0.615 (the reference mesh's finely cut detail a little less near, more of its
            // area). phone-28 level (reference maps 0.960 / 0.968, 0.836 / 0.774, 218 -> 0.960 /
            // 0.967, 0.836 / 0.774, 203; ours 0.905 / 0.925 -> 0.905 / 0.925, 359 -> 350);
            // phone-42-checker board area RMS 0.389 -> 0.381 mm, bias -0.108 -> -0.104 mm. T-SURF-1:
            // every case accurate, complete and one part, mean RMS 0.273 -> 0.287 voxels.
            sigma: 7.0,
            front_weight: 3.0,
            behind_weight: 1.0,
            // With 0 the band's half behind the surface votes at a third of the front weight, so
            // the zero level sits deeper than the samples (pxc-118o): the reference's cloud lay
            // 0.25 cells in front of our mesh on phone-28 and 0.7 on gopro-415 (on the
            // reference's maps), and the checker board's surface 0.14 mm below the board.
            // Measured (pxc-118o; C8 alone, before 0 -> after 0.5): phone-28 on the reference's
            // maps, accuracy / completeness within 2 cells 0.9553 / 0.9635 -> 0.9576 / 0.9673, the
            // reference's cloud within 2 cells of our mesh 0.942 -> 0.955; on our maps 0.9010 /
            // 0.9274 -> 0.8988 / 0.9262 (the reference mesh itself lies 0.12 cells behind its
            // cloud), the cloud 0.950 -> 0.952; checker board area bias / RMS / p95 -0.140 /
            // 0.417 / 0.711 -> -0.121 / 0.409 / 0.696 mm. 1 and 1.5 (the reference's) move the
            // board 0.01 mm further but the T-SURF-1 box loses part of its foot (completeness
            // 0.98 at 1.5, RMS 0.29 -> 0.37 at 1); at 0.5 every case is as good or better.
            front_until: 0.5,
            // Without inside votes phone-28 splits (largest part 0.74, accuracy 0.963); with the
            // rest, 2 edges give 50.59 / 0.965, 3 50.91 / 0.966, 3.5 51.23 / 0.966; 4.4 (the
            // reference's 8 R) fills the foot of the T-SURF-1 box from the cameras behind it.
            inside: 3.5,
            // pxc-j862: deeper inside votes everywhere (inside 8) gain gopro-415 but cost phone-28:
            // on both they move coarse surface (leaf levels 8-12, mostly no map agrees) forward. On
            // gopro-415 that surface lies behind the reference mesh (maps that spread in depth carve
            // it back), on phone-28 it lies where no map voted and goes past it. Counted only in cells
            // that a map sees through (contested), they keep part of the gain and nearly none of the
            // loss. Measured (area / accuracy / completeness within 2 cells by area, near-fixed
            // accuracy): phone-28 C8 alone, the reference's maps 47.51 / 0.8959 / 0.7446 / 0.9148 ->
            // 47.64 / 0.8942 / 0.7454 / 0.9144 (inside 8: 47.54 / 0.8890 / 0.7397 / 0.9101; 8 and 12
            // edges the same as 16, 32 0.8934 / 0.7461); our maps 50.24 / 0.7952 / 0.7013 / 0.8370 ->
            // 50.22 / 0.7963 / 0.7018 / 0.8384 (inside 8: 0.7895 / 0.7000). gopro-415 our maps, whole
            // C8 at 185c30da with the rule and the trimming at 0.1 replayed: 1125.6 / 0.5655 / 0.5124
            // -> 1121.8 / 0.5762 / 0.5203 (8 edges 0.5729 / 0.5182, 32 0.5715 / 0.5165; inside 8
            // everywhere 0.5846 / 0.5239). Checker board area RMS 0.3698 -> 0.3694 mm (8 edges);
            // T-SURF-1 the same as without on every case. Capping the reach in bands instead (any
            // cap from 3 to 12 bands at inside 8) does not keep phone-28.
            inside_seen: 16.0,
            // pxc-ybwq: the deeper votes in cells no map sees through, labelled by the reference mesh
            // (inside its solid = right), at 2-5 levels above the finest and within 2 edges of it:
            // where a nearer inside vote is in the first bin they are mostly right (phone-28 97 % of
            // the area, gopro-415 87 %), elsewhere phone-28's are the wrong ones (space beyond the
            // far side that no map sees). Any such vote (0.01) keeps 78 % of phone-28's right area
            // and 14 % of its wrong, 90 % / 72 % on gopro-415; 2 keeps 62 % / 3 % and 83 % / 59 %.
            // Measured (area / accuracy / completeness within 2 cells by area): gopro-415 our maps,
            // whole C8 at 185c30da with the rule, trimming 0.1 replayed, 1121.8 / 0.5762 / 0.5204
            // -> 1109.2 / 0.5829 / 0.5207 (2: 1113.2 / 0.5809 / 0.5205; 4: 1116.2 / 0.5792 / 0.5206;
            // inside 8 everywhere 0.5846 / 0.5239); phone-28 C8 alone, the reference's maps 47.64 /
            // 0.8942 / 0.7454 -> 47.66 / 0.8937 / 0.7455 (2: 0.8936 / 0.7454, 4: 0.8940 / 0.7454),
            // our maps 50.34 / 0.7956 / 0.7024 -> 50.33 / 0.7958 / 0.7023 (4: 0.7951 / 0.7024).
            // Checker (GPU) board area RMS 0.3697 -> 0.3693 mm; board truth, all 41 maps, ours
            // within 2 cells 0.8897 / 0.9007 -> 0.8899 / 0.9006. T-SURF-1 passes every case; the
            // box at offset 0 is a little rougher (RMS 0.27 / 0.29 / 0.27 -> 0.33 / 0.33 / 0.32
            // cells; 4 keeps it at 0.27 / 0.31 / 0.27 but keeps less than half of gopro-415's gain).
            // pxc-ljw9: off since `inside_many` counts nearly all it gained (gopro-415 with both
            // 0.5906 / 0.5230, `inside_many` alone 0.5898 / 0.5231) and the box foot is back.
            inside_backed: 0.0,
            // pxc-ljw9: the deeper votes that neither rule counts, labelled by the reference mesh at
            // 2-5 levels above the finest and within 2 edges of it: their number of voting maps
            // separates the sets (8 or more keep 89 % of gopro-415's area behind its completeness
            // gain and 3 % of phone-28's wrong area: the space beyond a far side few maps reach).
            // Measured (area / accuracy / completeness within 2 cells by area): gopro-415 our maps,
            // whole C8 at 185c30da with the rule, trimming 0.1 replayed, 1109.2 / 0.5829 / 0.5207
            // (`inside_backed` 0.01) -> 1102.0 / 0.5898 / 0.5231 (`inside_backed` 0; with it 0.01
            // 1100.3 / 0.5906 / 0.5230, 6: 0.5891 / 0.5224, 8: 0.5878 / 0.5221, 12: 0.5861 /
            // 0.5212; inside 8 everywhere 0.5846 / 0.5238); phone-28 C8 alone, the reference's maps
            // 47.66 / 0.8937 / 0.7455 -> 47.67 / 0.8937 / 0.7454 (with `inside_backed` 0.01: 3:
            // 0.8942 / 0.7452; 2: 0.8901 / 0.7435, the space beyond the far side fills), our maps
            // 50.33 / 0.7958 / 0.7023 -> 50.34 / 0.7954 / 0.7024 (2: 0.7921 / 0.7019). T-SURF-1:
            // the box at offset 0 back to RMS 0.271 cells (0.328 with `inside_backed` 0.01).
            inside_many: 4.0,
            vote_radius: 1.1,
            vote_rule: 1,
            own_votes: true,
            start_zero: true,
            fade: [1.3, 1.7],
            // pxc-vnaz: off. Measured (near-fixed acc/comp within 2 by area; checker board area RMS):
            // gopro-415 0.7857/0.8051 at 0, 0.8143/0.8313 at 1 (pixel form; sample radius 0.8103/
            // 0.8268); phone-28 level (0.8372/0.8798 at 0, 0.8373/0.8803 at 1); but phone-42-checker
            // board 0.3699 mm at 0, 0.3724 at 0.5, 0.3737 at 0.75, 0.3748 at 1, and the C8 checker
            // error may never get worse. pxc-vey8: the board's near maps are not more precise in mm
            // (their matching error in pixels is 2-5x the far maps'); with the weight clamped at 1
            // (far maps lowered only) the board holds (0.3695 at 1, 0.3690 at 2, phone-28 level) but
            // gopro's gain goes (0.7862/0.8050 at 1): it needs the nearest maps raised. pxc-9nb9:
            // the pixel × each map's precision factor from the maps' agreement ([`precision`]):
            // board 0.3657 at 1, 0.3638 at 1.5, 0.3629 at 2; phone-28 0.8375/0.8794 at 1,
            // 0.8365/0.8784 at 2; T-SURF-1 box rms 0.271 -> 0.251 at 1, no case worse; gopro
            // near-fixed 0.8103/0.8260 at 1 (0.7989/0.8171 at 2).
            distance_weight: 1.0,
            // pxc-s94y: the factor's slope over each map's depth, from its near and far halves (with
            // each ray's cosine in the precision model): board 0.3657 -> 0.3641 (the cosines alone
            // 0.3661); phone-28 0.8370/0.8794 -> 0.8365/0.8790; T-SURF-1 box rms 0.251 -> 0.253
            // (the cosines; no slope there); gopro near-fixed 0.8103/0.8260 -> 0.8096/0.8266 (its
            // maps' slopes are +0.41 on average, the checker's mostly -0.6 to -1).
            precision_slope: true,
            saturation: 254.0,
            lambda_tv: 1.0,
            // phone-28 with the rest at inside 2: 0.05 gives 49.38 / 0.973, 0.03 50.27 / 0.967,
            // 0.025 with lambda_data 0.04 50.68 / 0.966, 0.02 with 0.05 52.05 / 0.956; at inside
            // 3, 0.022 gives 51.39 / 0.9635.
            // Measured: phone-28, the rest as here, in the reference's own region (the rows above
            // and below are of a box turned wrongly, pxc-7l5l), detail reduction on; area of 56.68 /
            // accuracy by vertex and by area / completeness by area / faces: 0.025 52.85 / 0.953 /
            // 0.826 / 0.759 / 1.71 M; 0.03 52.19 / 0.957 / 0.833 / 0.760 / 1.54 M; 0.035 51.76 /
            // 0.959 / 0.837 / 0.760 / 1.39 M; 0.05 (the reference's) 50.96 / 0.962 / 0.841 / 0.757
            // / 1.12 M: less of the coarse surface that lies away from the reference's. From 0.035
            // on a noisy ledge of T-SURF-1 comes in two parts; at 0.03 every case is accurate,
            // complete and one part.
            lambda_tgv: 0.03,
            // Per voted cell (normalise × lambda_data; sigma 6, inside 4.4, softness 0.1): 0.1
            // gives 47.77 / 0.966, 0.05 46.00 / 0.977, 0.03 44.95 / 0.982; with the rest 0.045
            // gives 51.42 / 0.9634. T-SURF-1 fills the box's foot below about 0.04.
            lambda_data: 0.04,
            normalise: 5.0,
            tgv: true,
            iterations: 200,
            level_step: 2,
            coarsest: 6,
            // phone-28: 0.1 gives 44.95, 0.2 48.79, 0.4 56.30 at the same vertex accuracy, but
            // the area 0.4 adds is coarse surface in space no map saw, far from the reference
            // mesh (area within 2 cells of it 41.58 -> 42.10): 0.2 keeps the threshold near the
            // reference's (level 7.5 against its 8).
            // 0.1 since pxc-iq8u, the reference's value: on gopro-415 the field closes space no
            // photo saw (sheets under kept surface, no map agrees or sees through them) at coarse
            // levels, and 0.2 kept them; no solve rule tried removed them (inside 8, lambda_tgv
            // 0.05, coarsest 8: -6 % to +1.5 %). Measured (area / accuracy / completeness within 2
            // cells by area): gopro-415 our maps, the trimming replayed on the dual of a default
            // run, 1289.56 / 0.5076 / 0.5243 -> 1125.63 / 0.5708 / 0.5147 (removed 12.1 near the
            // reference mesh, 151.9 far; threshold 8.32 -> 9.36). phone-28, C8 alone: our maps
            // 53.62 / 0.7522 / 0.7076 -> 50.24 / 0.7952 / 0.7013 (threshold 7.52 -> 8.46; where
            // near maps fix the reference mesh 0.8791 -> 0.8779); the reference's maps 52.20 /
            // 0.8389 / 0.7654 -> 47.51 / 0.8959 / 0.7446 (near-fixed 0.9465 -> 0.9399).
            // phone-42-checker: board area RMS 0.3696 -> 0.3698 mm, bias -0.120 -> -0.120 mm;
            // globe area -2.1 %, its RMS 0.677 -> 0.651 mm. 0.15 keeps phone-28 the same and takes
            // only 33 of gopro-415's far area (vertex levels are half steps).
            trim_softness: 0.1,
            trim_quantile: 0.01,
            // Measured: phone-28, C8 on the reference run's depth maps (pxc-p0iv): without rings
            // the level threshold cut a thin strip of coarse cells that joined two halves of the
            // scene (largest part 0.747 of the faces, area 41.3); 3 rings join them (0.996, area
            // 45.0, completeness within 2 cells 0.931 -> 0.934, accuracy 0.966 -> 0.965); 2 rings
            // 0.995 and area 43.6. On our own maps 0.755 -> 0.996.
            trim_rings: 3,
            // Our surface is open where no map looked, so an open border shrinking with the rings
            // erodes it (T-SURF-1 ledge, noise 0.005: completeness 1.0 -> 0.73; noise 0.01: 0.98
            // -> 0); phone-28 is the same either way (largest part 0.996).
            trim_open_border: false,
            // Measured (pxc-ty6p): gopro-415, all stored solve fields meshed whole (corner
            // extraction), the parts outside the largest by their supported share: every part
            // on the reference's mesh but a few tiny ones has 0.95 or more, the real far walls
            // 0.80 to 0.93 (the largest part 0.98); below 0.5 are coarse sheets and blobs that
            // neither the reference's mesh nor its cloud holds. 0.5 drops 35.9 of 1642 area (0.02
            // of it on the reference's mesh): largest part by area 0.919 -> 0.940 (the
            // reference's 0.950).
            trim_part_support: 0.5,
            // The band of the reference rule is a few fine sample radii at every level, so coarse
            // cells near the surface have no band votes: the threshold cut 4.75 of the area
            // (phone-28, 44.95 -> 40.20). The reference keeps every trimmed face.
            support_floor: 1,
            // Measured (pxc-g952): same input, the rule (agree_min, agree_share) against none.
            // gopro-415 our maps (accuracy / completeness within 2 cells by area, area): none
            // 0.513 / 0.530 / 1289; (0, 0.1) and (0, 0.5) the same within noise; (1, 0.1) 0.573 /
            // 0.522 / 1136; (2, 0.1) 0.600 / 0.517; (3, 0.1), the reference's in-core values,
            // 0.632 / 0.507. The rim's lids have no map that sees through them (no photo sees
            // them): only the floor cuts them, and it cuts space few photos saw on small sets too:
            // phone-28 our maps completeness by area 0.708 -> 0.681 (1), 0.636 (2), 0.528 (3);
            // the checker's globe area -11.5 % (1). The shares cost nothing there (0.1, 0.3, 0.5:
            // the same mesh).
            agree_min: 0,
            agree_share: 0.1,
            extraction: 0,
            // Measured (pxc-e5tz): gopro-415, all 32 stored solve fields of a kept job joined, the
            // step over the whole field, meshed and trimmed as c08.dual, against the reference mesh
            // (its vertices within 2 cells of ours / by area, our vertices within 2 cells of it / by
            // area, parts, largest part by faces before the detail reduction). Our maps, without:
            // 0.7879 / 0.4846, 0.8191 / 0.2710, 24634, 0.9662; dropping the inside specks of 64
            // cells instead: 0.7807 / 0.4830, 0.8189 / 0.2706, 11524; joining them (reach 8): 0.7893 /
            // 0.4850, 0.8190 / 0.2717, 13775; both signs 0.7900, 9511; these values 0.7936 / 0.4860,
            // 0.8167 / 0.2717, 4966, 0.9876; reach 24 0.7954 / 0.4865, 0.8150 / 0.2712, 3248; 1024
            // cells and reach 32 0.7967, 0.8133 / 0.2700 (the walls of longer bridges cost accuracy).
            // The reference's maps: 0.7741 / 0.5458, 0.8805 / 0.3843, 10085, 0.9865 -> 0.7829 /
            // 0.5488, 0.8775 / 0.3836, 690, 0.9964 (the reference mesh: 2307 parts). The surface
            // at u = 0.1 instead (an iso level that keeps weakly carved cells): 0.7867, 23553 parts;
            // at 0.3 0.6766. The whole C8 (xtask measure c8, at 256): gopro-415 our maps largest
            // part 0.9359 -> 0.9802 (the reference mesh's 0.9844), parts 19673 -> 4236 (2307),
            // completeness within 2 cells 0.7888 -> 0.7945, accuracy by area 0.3997 -> 0.4013 but
            // by vertices 0.7917 -> 0.7845 (the detail reduction keeps the curved walls of the
            // bridges); the reference's maps 0.9644 -> 0.9937, 8839 -> 508 parts, accuracy by
            // vertices 0.8733 -> 0.8578; phone-28 accuracy 0.9613 -> 0.9597 and 0.9083 -> 0.9059.
            // On (256) by the owner's decision (pxc-hgrs, pxc-z741); the C8 step setting `specks`
            // turns it off (`speck_volume` 0).
            speck_volume: 256.0,
            speck_reach: 16.0,
            speck_slack: 0.25,
            speck_sides: 2,
            max_cells: u64::MAX,
            footprint: 0.0,
        }
    }
}

impl OctreeParams {
    pub fn check(&self) -> Result<(), String> {
        let positive =
            [self.cube_factor, self.sigma, self.fade[0], self.fade[1], self.vote_radius, self.plane_factor];
        if positive.iter().any(|v| !(v.is_finite() && *v > 0.0)) || self.fade[1] <= self.fade[0] {
            return Err("a length of method D is not finite and positive".into());
        }
        let weights = [
            self.front_weight,
            self.behind_weight,
            self.saturation,
            self.lambda_tv,
            self.lambda_tgv,
            self.lambda_data,
        ];
        if weights.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err("a weight of method D is not finite and positive".into());
        }
        if self.max_depth == 0
            || self.max_depth > tree::COORD_BITS
            || self.level_step == 0
            || self.min_cameras == 0
            || self.vote_rule > 1
            || self.extraction > 1
            || self.speck_sides > 2
        {
            return Err("a level or count of method D is out of range".into());
        }
        if !(self.depth_quantile > 0.0 && self.depth_quantile <= 1.0) {
            return Err("the depth quantile of method D is not in (0, 1]".into());
        }
        if !(0.0..1.0).contains(&self.trim_softness)
            || !(0.0..=1.0).contains(&self.trim_quantile)
            || !(0.0..=1.0).contains(&self.trim_part_support)
            || !(0.0..=1.0).contains(&self.agree_share)
        {
            return Err("a trimming value of method D is out of range".into());
        }
        let free = [
            self.front_until,
            self.inside,
            self.inside_seen,
            self.inside_backed,
            self.inside_many,
            self.distance_weight,
            self.footprint,
            f64::from(self.normalise),
            self.speck_volume,
            self.speck_reach,
            self.speck_slack,
        ];
        if free.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
            return Err("a value of method D is not finite and at least 0".into());
        }
        if self.max_cells == 0 {
            return Err("the cell limit of method D is zero".into());
        }
        Ok(())
    }

    /// Whether a leaf with `agree` maps that agree with it and `through` that see through it holds
    /// a vertex the trimming may keep ([`OctreeParams::agree_min`]).
    pub fn agrees(&self, agree: u8, through: u8) -> bool {
        let (a, t) = (f64::from(agree), f64::from(through));
        u32::from(agree) >= self.agree_min && a >= self.agree_share * (a + t)
    }

    /// Whether each leaf holds a vertex the trimming may keep ([`OctreeParams::agrees`]).
    pub fn agreed(&self, agree: &[u8], through: &[u8]) -> Vec<bool> {
        agree.iter().zip(through).map(|(a, t)| self.agrees(*a, *t)).collect()
    }

    /// These values with some changed by `key=value,…` (the names of the fields; trials).
    pub fn with_text(&self, text: &str) -> Result<Self, String> {
        let mut p = *self;
        for kv in text.split(',').map(str::trim).filter(|t| !t.is_empty()) {
            let (k, v) = kv.split_once('=').ok_or_else(|| format!("{kv}: key=value"))?;
            let bad = |_: &dyn std::fmt::Display| format!("{kv}: not a value of {k}");
            match k {
                "cube_factor" => p.cube_factor = v.parse().map_err(|e| bad(&e))?,
                "min_cameras" => p.min_cameras = v.parse().map_err(|e| bad(&e))?,
                "sigma" => p.sigma = v.parse().map_err(|e| bad(&e))?,
                "front_weight" => p.front_weight = v.parse().map_err(|e| bad(&e))?,
                "behind_weight" => p.behind_weight = v.parse().map_err(|e| bad(&e))?,
                "front_until" => p.front_until = v.parse().map_err(|e| bad(&e))?,
                "support_floor" => p.support_floor = v.parse().map_err(|e| bad(&e))?,
                "agree_min" => p.agree_min = v.parse().map_err(|e| bad(&e))?,
                "agree_share" => p.agree_share = v.parse().map_err(|e| bad(&e))?,
                "extraction" => p.extraction = v.parse().map_err(|e| bad(&e))?,
                "plane_factor" => p.plane_factor = v.parse().map_err(|e| bad(&e))?,
                "depth_quantile" => p.depth_quantile = v.parse().map_err(|e| bad(&e))?,
                "vote_rule" => p.vote_rule = v.parse().map_err(|e| bad(&e))?,
                "vote_radius" => p.vote_radius = v.parse().map_err(|e| bad(&e))?,
                "distance_weight" => p.distance_weight = v.parse().map_err(|e| bad(&e))?,
                "precision_slope" => p.precision_slope = v.parse().map_err(|e| bad(&e))?,
                "own_votes" => p.own_votes = v.parse().map_err(|e| bad(&e))?,
                "start_zero" => p.start_zero = v.parse().map_err(|e| bad(&e))?,
                "inside" => p.inside = v.parse().map_err(|e| bad(&e))?,
                "inside_seen" => p.inside_seen = v.parse().map_err(|e| bad(&e))?,
                "inside_backed" => p.inside_backed = v.parse().map_err(|e| bad(&e))?,
                "inside_many" => p.inside_many = v.parse().map_err(|e| bad(&e))?,
                "normalise" => p.normalise = v.parse().map_err(|e| bad(&e))?,
                "trim_rings" => p.trim_rings = v.parse().map_err(|e| bad(&e))?,
                "trim_open_border" => p.trim_open_border = v.parse().map_err(|e| bad(&e))?,
                "trim_part_support" => p.trim_part_support = v.parse().map_err(|e| bad(&e))?,
                "lambda_tv" => p.lambda_tv = v.parse().map_err(|e| bad(&e))?,
                "lambda_tgv" => p.lambda_tgv = v.parse().map_err(|e| bad(&e))?,
                "lambda_data" => p.lambda_data = v.parse().map_err(|e| bad(&e))?,
                "tgv" => p.tgv = v.parse().map_err(|e| bad(&e))?,
                "iterations" => p.iterations = v.parse().map_err(|e| bad(&e))?,
                "level_step" => p.level_step = v.parse().map_err(|e| bad(&e))?,
                "coarsest" => p.coarsest = v.parse().map_err(|e| bad(&e))?,
                "trim_softness" => p.trim_softness = v.parse().map_err(|e| bad(&e))?,
                "trim_quantile" => p.trim_quantile = v.parse().map_err(|e| bad(&e))?,
                "speck_volume" => p.speck_volume = v.parse().map_err(|e| bad(&e))?,
                "speck_reach" => p.speck_reach = v.parse().map_err(|e| bad(&e))?,
                "speck_slack" => p.speck_slack = v.parse().map_err(|e| bad(&e))?,
                "speck_sides" => p.speck_sides = v.parse().map_err(|e| bad(&e))?,
                _ => return Err(format!("{k}: not a value of method D")),
            }
        }
        p.check()?;
        Ok(p)
    }

    /// The values in canonical text, with the kernel.
    pub fn canonical(&self) -> BTreeMap<String, String> {
        let num = |v: f64| format_es_number(v).unwrap_or_else(|_| "NaN".into());
        let mut m = BTreeMap::new();
        m.insert("octree.kernel".into(), OCTREE_KERNEL.into());
        m.insert("octree.cube_factor".into(), num(self.cube_factor));
        m.insert("octree.min_cameras".into(), self.min_cameras.to_string());
        m.insert("octree.max_depth".into(), self.max_depth.to_string());
        m.insert("octree.sigma".into(), num(self.sigma));
        m.insert("octree.front_weight".into(), num(f64::from(self.front_weight)));
        m.insert("octree.behind_weight".into(), num(f64::from(self.behind_weight)));
        m.insert("octree.fade".into(), format!("{},{}", num(self.fade[0]), num(self.fade[1])));
        m.insert("octree.saturation".into(), num(f64::from(self.saturation)));
        m.insert("octree.lambda_tv".into(), num(f64::from(self.lambda_tv)));
        m.insert("octree.lambda_tgv".into(), num(f64::from(self.lambda_tgv)));
        m.insert("octree.lambda_data".into(), num(f64::from(self.lambda_data)));
        m.insert("octree.tgv".into(), self.tgv.to_string());
        m.insert("octree.iterations".into(), self.iterations.to_string());
        m.insert("octree.level_step".into(), self.level_step.to_string());
        m.insert("octree.coarsest".into(), self.coarsest.to_string());
        m.insert("octree.trim_softness".into(), num(self.trim_softness));
        m.insert("octree.trim_quantile".into(), num(self.trim_quantile));
        m.insert("octree.front_until".into(), num(self.front_until));
        m.insert("octree.inside".into(), num(self.inside));
        // Absent: no deeper inside votes in contested cells.
        if self.inside_seen > self.inside {
            m.insert("octree.inside_seen".into(), num(self.inside_seen));
            if self.inside_backed > 0.0 {
                m.insert("octree.inside_backed".into(), num(self.inside_backed));
            }
            if self.inside_many > 0.0 {
                m.insert("octree.inside_many".into(), num(self.inside_many));
            }
        }
        // Absent: every map's vote alike.
        if self.distance_weight > 0.0 {
            m.insert("octree.distance_weight".into(), num(self.distance_weight));
            if self.precision_slope {
                m.insert("octree.precision_slope".into(), "true".into());
            }
        }
        m.insert("octree.normalise".into(), num(f64::from(self.normalise)));
        m.insert("octree.trim_rings".into(), self.trim_rings.to_string());
        m.insert("octree.trim_open_border".into(), self.trim_open_border.to_string());
        m.insert("octree.trim_part_support".into(), num(self.trim_part_support));
        m.insert("octree.support_floor".into(), self.support_floor.to_string());
        m.insert("octree.agree_min".into(), self.agree_min.to_string());
        m.insert("octree.agree_share".into(), num(self.agree_share));
        // Absent: no speck joined (the plans made before it).
        if self.speck_volume > 0.0 && self.speck_sides > 0 {
            m.insert("octree.speck_volume".into(), num(self.speck_volume));
            m.insert("octree.speck_reach".into(), num(self.speck_reach));
            m.insert("octree.speck_slack".into(), num(self.speck_slack));
            m.insert("octree.speck_sides".into(), self.speck_sides.to_string());
        }
        // Absent: the dual extraction (the plans made before the corner extraction).
        if self.extraction != 0 {
            m.insert("octree.extraction".into(), self.extraction.to_string());
        }
        m.insert("octree.plane_factor".into(), num(self.plane_factor));
        m.insert("octree.depth_quantile".into(), num(self.depth_quantile));
        m.insert("octree.vote_rule".into(), self.vote_rule.to_string());
        m.insert("octree.vote_radius".into(), num(self.vote_radius));
        m.insert("octree.own_votes".into(), self.own_votes.to_string());
        m.insert("octree.start_zero".into(), self.start_zero.to_string());
        m
    }
}

/// What a run did: sizes and times.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    pub depth: u32,
    /// The finest cell edge, model units.
    pub cell: f64,
    pub cubes: u64,
    pub cubes_kept: u64,
    pub leaves: u64,
    pub leaves_voted: u64,
    pub solve_levels: Vec<(u32, u64)>,
    pub trim: mesh::Trim,
    pub specks: specks::Specks,
    pub seconds: BTreeMap<&'static str, f64>,
}

/// One cut of the tree that the solve works on: the leaves down to a level, and the inner nodes of
/// that level in the place of the leaves below them.
#[derive(Clone, Debug)]
pub struct Cut {
    pub level: u32,
    /// Its cells; `None`: the leaves themselves ([`Prepared::fine`]).
    grid: Option<Grid>,
    /// The cell of the cut before that holds each cell ([`NO_PARENT`]: none); empty in the first.
    pub parent: Vec<u32>,
}

/// No cell of the cut before holds the cell.
pub const NO_PARENT: u32 = u32::MAX;

/// The octree of a surface before its votes and solve: what both paths of the solve read
/// ([`Prepared::solve`] on the CPU, `gpu::octree` on the device).
#[derive(Debug)]
pub struct Prepared<'a> {
    pub maps: &'a [vote::DepthImage],
    pub params: OctreeParams,
    pub lattice: Lattice,
    /// The grid of the leaves.
    pub fine: Grid,
    /// The cuts of the solve, coarse to fine; the last is the leaves. None: no cube was kept.
    pub cuts: Vec<Cut>,
    /// Whether each leaf lies in a sample cube.
    supported: Vec<bool>,
    /// The work volume in finest units.
    box_extent: [f64; 3],
    header: CandidatesHeader,
    report: Report,
    clock: Instant,
}

/// What the votes and the solve give the surface, per leaf.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Solved {
    pub u: Vec<f32>,
    /// The maps that voted in the band, saturating.
    pub band: Vec<u8>,
    /// The maps that agree with each leaf and that see through it ([`vote::Seen`]), saturating.
    pub agree: Vec<u8>,
    pub through: Vec<u8>,
    /// The leaves with a vote.
    pub voted: u64,
    /// Whether each leaf has a vote.
    pub voted_at: Vec<bool>,
}

/// The candidate patches of method D from the maps (in the stable physical-image order), on the
/// CPU. `header` gives the frame, the work volume, the kernel and its values; the resolution and
/// the voxel counts are set here.
pub fn fuse(
    maps: &[vote::DepthImage],
    header: CandidatesHeader,
    params: &OctreeParams,
    cancel: &(dyn Fn() -> bool + Sync),
) -> Result<(Candidates, Report), SurfaceError> {
    let mut prepared = Prepared::new(maps, header, params, cancel)?;
    let solved = prepared.solve(cancel)?;
    prepared.surface(&solved, cancel)
}

impl<'a> Prepared<'a> {
    /// The octree of the maps and the cuts of its solve.
    pub fn new(
        maps: &'a [vote::DepthImage],
        header: CandidatesHeader,
        params: &OctreeParams,
        cancel: &(dyn Fn() -> bool + Sync),
    ) -> Result<Self, SurfaceError> {
        params.check().map_err(SurfaceError::Input)?;
        let mut report = Report::default();
        let clock = Instant::now();
        let volume = header.work_volume;
        let root = root_side(&volume);
        let coarse = Lattice::new(volume, root, 4).map_err(|e| SurfaceError::Input(e.to_string()))?;
        let depth = maps
            .par_iter()
            .map(|m| vote::deepest(m, &coarse, root, params.max_depth, params))
            .max()
            .unwrap_or(0)
            .max(1);
        let cell = root / f64::from(1u32 << depth);
        let lattice = Lattice::new(volume, cell, 1 << tree::COORD_BITS)
            .map_err(|e| SurfaceError::Input(e.to_string()))?;
        let extent = lattice.cubes.map(|c| c as u32);
        // The cubes, by the physical images that made them.
        let mut pairs: Vec<(u64, u32)> = maps
            .par_iter()
            .enumerate()
            .flat_map_iter(|(i, m)| vote::cubes(m, m.image(i as u32), &lattice, depth, root, extent, params))
            .collect();
        pairs.par_sort_unstable();
        pairs.dedup();
        let (kept, cubes) = kept_cubes(&pairs, params.min_cameras);
        report.cubes = cubes;
        drop(pairs);
        let last = deepest_level(&level_counts(&kept, depth), depth, params);
        let kept = lifted(kept, last);
        Self::of_cubes(maps, header, params, last, kept, None, (report, clock), cancel)
    }

    /// The octree of sorted kept cubes, at most `depth` levels deep, and the cuts of its solve
    /// ([`Prepared::new`] after its cubes; a block of [`block`] with its [`block::Region`]: the
    /// tree split down to the block's level, the leaves that meet its padded box, the maps those of
    /// that box).
    #[allow(clippy::too_many_arguments)]
    pub fn of_cubes(
        maps: &'a [vote::DepthImage],
        header: CandidatesHeader,
        params: &OctreeParams,
        depth: u32,
        kept: Vec<u64>,
        region: Option<block::Region>,
        (mut report, clock): (Report, Instant),
        cancel: &(dyn Fn() -> bool + Sync),
    ) -> Result<Self, SurfaceError> {
        params.check().map_err(SurfaceError::Input)?;
        let volume = header.work_volume;
        let sides: [f64; 3] = std::array::from_fn(|a| volume.max[a] - volume.min[a]);
        let cell = root_side(&volume) / f64::from(1u32 << depth);
        let lattice = Lattice::new(volume, cell, 1 << tree::COORD_BITS)
            .map_err(|e| SurfaceError::Input(e.to_string()))?;
        let extent = lattice.cubes.map(|c| c as u32);
        report.depth = depth;
        report.cell = cell;
        report.cubes_kept = kept.len() as u64;
        let split = region.as_ref().map(|r| r.split.as_slice()).unwrap_or_default();
        let (mut leaves, mut supported) = if kept.is_empty() {
            (vec![], vec![])
        } else {
            tree::leaves(&kept, depth, extent, split, cancel)?
        };
        drop(kept);
        if let Some((lo, hi)) = region.map(|r| r.padded) {
            let meets = |k: &u64| {
                let c = tree::corner(*k, depth);
                let size = 1u64 << (depth - tree::level_of(*k));
                (0..3).all(|a| u64::from(c[a]) < hi[a] && u64::from(c[a]) + size > lo[a])
            };
            let keep: Vec<bool> = leaves.par_iter().map(meets).collect();
            let mut i = 0;
            leaves.retain(|_| {
                i += 1;
                keep[i - 1]
            });
            let mut i = 0;
            supported.retain(|_| {
                i += 1;
                keep[i - 1]
            });
        }
        if leaves.len() as u64 > params.max_cells {
            return Err(SurfaceError::Input(format!(
                "too large: the octree has {} cells, more than the limit {} (choose a smaller work volume or a smaller depth size)",
                leaves.len(),
                params.max_cells
            )));
        }
        report.leaves = leaves.len() as u64;
        let fine = Grid::new(leaves, depth);
        let mut cuts: Vec<Cut> = Vec::new();
        if !fine.is_empty() {
            let mut levels = vec![depth];
            while let Some(l) = levels.last().copied()
                && l >= params.coarsest + params.level_step
            {
                levels.push(l - params.level_step);
            }
            for level in levels.into_iter().rev() {
                if cancel() {
                    return Err(Cancelled.into());
                }
                let grid = (level != depth).then(|| {
                    let mut keys: Vec<u64> = fine.keys.par_iter().map(|k| ancestor(*k, level)).collect();
                    keys.par_sort_unstable();
                    keys.dedup();
                    Grid::new(keys, depth)
                });
                let parent = cuts.last().map_or_else(Vec::new, |before| {
                    let held = before.grid.as_ref().unwrap_or(&fine);
                    let keys = &grid.as_ref().unwrap_or(&fine).keys;
                    let above = |k: &u64| held.get(ancestor(*k, before.level)).unwrap_or(NO_PARENT);
                    keys.par_iter().map(above).collect()
                });
                report.solve_levels.push((level, grid.as_ref().unwrap_or(&fine).len() as u64));
                cuts.push(Cut { level, grid, parent });
            }
        }
        let mut prepared = Self {
            maps,
            params: *params,
            lattice,
            fine,
            cuts,
            supported,
            box_extent: sides.map(|s| s / cell),
            header,
            report,
            clock,
        };
        prepared.lap("octree");
        Ok(prepared)
    }

    /// The grid of a cut.
    pub fn grid<'s>(&'s self, cut: &'s Cut) -> &'s Grid {
        cut.grid.as_ref().unwrap_or(&self.fine)
    }

    /// Notes the time since the last note as the part `name` of the report.
    pub fn lap(&mut self, name: &'static str) {
        self.report.seconds.insert(name, self.clock.elapsed().as_secs_f64());
        self.clock = Instant::now();
    }

    /// The votes and the solve on the CPU.
    pub fn solve(&mut self, cancel: &(dyn Fn() -> bool + Sync)) -> Result<Solved, Cancelled> {
        if self.cuts.is_empty() {
            return Ok(Solved::default());
        }
        let (maps, params) = (self.maps, self.params);
        let pyramids: Vec<vote::Pyramid> =
            maps.par_iter().map(|m| vote::Pyramid::new(m, params.vote_rule == 1)).collect();
        let votes = vote::vote(&self.fine, &self.lattice, maps, &pyramids, &params, cancel)?;
        self.lap("votes");
        let (fine, depth) = (&self.fine, self.fine.depth);
        let centres = vote::centres();
        let mut fields = solve::Fields::default();
        for (i, cut) in self.cuts.iter().enumerate() {
            let g = self.grid(cut);
            let hist = if cut.grid.is_none() {
                std::borrow::Cow::Borrowed(&votes.hist)
            } else if params.own_votes {
                // The leaves keep their votes; the inner nodes of the cut vote for themselves.
                let inner: Vec<u64> = g.keys.iter().copied().filter(|k| fine.get(*k).is_none()).collect();
                let own = vote::vote_keys(&inner, depth, &self.lattice, maps, &pyramids, &params, cancel)?;
                let mut h = vec![[0f32; BINS]; g.len()];
                let mut next = 0;
                for (c, k) in g.keys.iter().enumerate() {
                    if let Some(i) = fine.get(*k) {
                        h[c] = votes.hist[i as usize];
                    } else {
                        h[c] = own.hist[next];
                        next += 1;
                    }
                }
                std::borrow::Cow::Owned(h)
            } else {
                let mut h = vec![[0f32; BINS]; g.len()];
                for (k, v) in fine.keys.iter().zip(&votes.hist) {
                    if let Some(i) = g.get(ancestor(*k, cut.level)) {
                        let hc = &mut h[i as usize];
                        for b in 0..BINS {
                            hc[b] = (hc[b] + v[b]).min(params.saturation);
                        }
                    }
                }
                std::borrow::Cow::Owned(h)
            };
            let start = if i > 0 {
                let mut start = solve::Fields {
                    u: vec![0f32; g.len()],
                    v: vec![0f32; if params.tgv { 3 * g.len() } else { 0 }],
                };
                start.u.par_iter_mut().zip(&cut.parent).for_each(|(u, p)| {
                    if *p != NO_PARENT {
                        *u = fields.u[*p as usize];
                    }
                });
                start.v.par_chunks_mut(3).zip(&cut.parent).for_each(|(v, p)| {
                    if *p != NO_PARENT {
                        v.copy_from_slice(&fields.v[3 * *p as usize..3 * *p as usize + 3]);
                    }
                });
                start
            } else if params.start_zero {
                solve::Fields { u: vec![0f32; g.len()], v: vec![] }
            } else {
                solve::Fields { u: hist.iter().map(|h| solve::start_value(h, &centres)).collect(), v: vec![] }
            };
            fields = solve::solve(g, &hist, start, &params, cancel)?;
        }
        let voted_at: Vec<bool> = votes.hist.par_iter().map(|h| h.iter().any(|c| *c > 0.0)).collect();
        let voted = voted_at.iter().filter(|v| **v).count() as u64;
        self.lap("solve");
        Ok(Solved {
            u: fields.u,
            band: votes.band,
            agree: votes.agree,
            through: votes.through,
            voted,
            voted_at,
        })
    }

    /// The field of the leaves whose lower corner lies in `owned` (finest units; a block's
    /// share, [`block`]), and how many of them have a vote.
    pub fn field(
        &mut self,
        solved: &Solved,
        owned: block::UnitBox,
        cancel: &(dyn Fn() -> bool + Sync),
    ) -> Result<(block::Field, u64), SurfaceError> {
        let n = self.fine.len();
        if [
            solved.u.len(),
            solved.band.len(),
            solved.agree.len(),
            solved.through.len(),
            solved.voted_at.len(),
        ]
        .iter()
        .any(|len| *len != n)
        {
            return Err(SurfaceError::Input("a solved field of another size than the octree".into()));
        }
        let u = self.joined(&solved.u, cancel)?;
        let depth = self.fine.depth;
        let mut f = block::Field::default();
        let mut voted = 0;
        for (i, k) in self.fine.keys.iter().enumerate() {
            let c = tree::corner(*k, depth);
            if (0..3).all(|a| u64::from(c[a]) >= owned.0[a] && u64::from(c[a]) < owned.1[a]) {
                f.keys.push(*k);
                f.u.push(u[i]);
                f.band.push(solved.band[i]);
                f.agree.push(solved.agree[i]);
                f.through.push(solved.through[i]);
                f.supported.push(self.supported[i]);
                voted += u64::from(solved.voted_at[i]);
            }
        }
        Ok((f, voted))
    }

    /// The values of the leaves with the specks joined ([`specks`]), its time and counts in the
    /// report.
    fn joined<'u>(
        &mut self,
        u: &'u [f32],
        cancel: &(dyn Fn() -> bool + Sync),
    ) -> Result<std::borrow::Cow<'u, [f32]>, Cancelled> {
        if self.params.speck_volume <= 0.0 || self.params.speck_sides == 0 {
            return Ok(std::borrow::Cow::Borrowed(u));
        }
        let mut joined = u.to_vec();
        self.report.specks = specks::join(&self.fine, &mut joined, &self.params, cancel)?;
        self.lap("specks");
        Ok(std::borrow::Cow::Owned(joined))
    }

    /// The report so far.
    pub fn report(&self) -> &Report {
        &self.report
    }

    /// The surface of the solved field: the dual marching cubes, the trimming, the candidates.
    pub fn surface(
        mut self,
        solved: &Solved,
        cancel: &(dyn Fn() -> bool + Sync),
    ) -> Result<(Candidates, Report), SurfaceError> {
        let mut h = self.header.clone();
        h.resolution = self.report.cell;
        if self.cuts.is_empty() {
            let c = Candidates {
                header: h,
                identities: vec![],
                positions: vec![],
                patches: vec![],
                triangles: vec![],
            };
            return Ok((c, self.report));
        }
        let n = self.fine.len();
        if [solved.u.len(), solved.band.len(), solved.agree.len(), solved.through.len()]
            .iter()
            .any(|len| *len != n)
        {
            return Err(SurfaceError::Input("a solved field of another size than the octree".into()));
        }
        self.report.leaves_voted = solved.voted;
        let u = self.joined(&solved.u, cancel)?;
        let floor = self.params.support_floor;
        let extract = if self.params.extraction == 1 { corner::corner } else { mesh::dual };
        let leaves = mesh::Leaves {
            band: &solved.band,
            supported: &self.supported,
            agreed: &self.params.agreed(&solved.agree, &solved.through),
        };
        let dual = extract(&self.fine, &u, &leaves, self.box_extent, floor, None, cancel)?;
        self.lap("mesh");
        let voxels = VoxelCounts {
            known: self.report.leaves_voted,
            unknown: self.report.leaves - self.report.leaves_voted,
            ambiguous: 0,
        };
        let (c, trim) = candidates_of(dual, h, &self.lattice, &self.params, voxels)?;
        self.report.trim = trim;
        self.lap("trim");
        Ok((c, self.report))
    }
}

/// The candidate patches of a dual surface of the whole octree: the trimming, then the vertices
/// in the internal frame. `header` has the resolution set; `voxels` are the leaves voted and not.
pub fn candidates_of(
    mut dual: mesh::Dual,
    mut header: CandidatesHeader,
    lattice: &Lattice,
    params: &OctreeParams,
    voxels: VoxelCounts,
) -> Result<(Candidates, mesh::Trim), SurfaceError> {
    let trim = mesh::trim(&mut dual, params)?;
    header.rejected = 0;
    header.voxels = Some(voxels);
    Ok((candidates_of_kept(dual, header, lattice)?, trim))
}

/// The candidate patches of a dual surface that is trimmed already (or a share of one, cut by
/// [`mesh::keep_only`]): the vertices in the internal frame, the header as given.
pub fn candidates_of_kept(
    dual: mesh::Dual,
    header: CandidatesHeader,
    lattice: &Lattice,
) -> Result<Candidates, SurfaceError> {
    let mesh::Dual { vertices, patches, triangles } = dual;
    let identities: Vec<u128> = vertices.iter().map(|v| v.id).collect();
    let positions: Vec<[f64; 3]> = vertices.par_iter().map(|v| internal(lattice, v.at)).collect();
    let patches = patches
        .iter()
        .map(|p| PatchRecord {
            key: p.key,
            first: p.first,
            count: p.count,
            support: p.support,
            contradict: 0,
        })
        .collect();
    let c = Candidates { header, identities, positions, patches, triangles };
    c.check().map_err(|e| SurfaceError::Input(e.to_string()))?;
    Ok(c)
}

/// A vertex of the dual surface (finest units) in the internal frame, as the candidates hold it.
fn internal(lattice: &Lattice, at: [f64; 3]) -> [f64; 3] {
    let x = lattice.to_internal(&nalgebra::Vector3::from(at));
    [x.x, x.y, x.z]
}

/// A patch of a part with triangles that the trimming keeps, as the cut of the candidates into
/// pieces reads it (pxc-hxps): its key, the centre of its kept triangles in the internal frame
/// ([`crate::pieces::centre_of`]), their count, and its place in the part.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeptPatch {
    pub key: u64,
    pub centre: [f32; 3],
    pub faces: u32,
    pub place: u32,
}

/// The patches of a part (over `triangles` of the vertices at `at`, finest units) that keep a
/// triangle by the marks `kept` ([`mesh::trim_parts`]), in order; and the box of their kept
/// triangles' corners in the internal frame (empty: `lo` above `hi`). The kept triangles of a
/// patch are those of the candidates in the same order, so the centres are the candidates'.
pub fn kept_patches(
    at: &[[f64; 3]],
    patches: &[mesh::DualPatch],
    triangles: &[[u32; 3]],
    kept: &[bool],
    lattice: &Lattice,
) -> Result<(Vec<KeptPatch>, crate::pieces::Cell), SurfaceError> {
    let n = at.len();
    if kept.len() != n
        || triangles.iter().flatten().any(|v| *v as usize >= n)
        || patches.iter().any(|p| p.first as usize + p.count as usize > triangles.len())
    {
        return Err(SurfaceError::Input("a part's layers have other lengths".into()));
    }
    let positions: Vec<[f64; 3]> = at.par_iter().map(|a| internal(lattice, *a)).collect();
    let keep = |t: &&[u32; 3]| t.iter().all(|v| kept[*v as usize]);
    let mut bounds = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let mut out = Vec::new();
    for (place, p) in patches.iter().enumerate() {
        let run = &triangles[p.first as usize..(p.first + p.count) as usize];
        let faces = run.iter().filter(keep).count() as u32;
        if faces == 0 {
            continue;
        }
        let corners = || run.iter().filter(keep).flatten().map(|v| positions[*v as usize]);
        for q in corners() {
            for k in 0..3 {
                bounds.0[k] = bounds.0[k].min(q[k]);
                bounds.1[k] = bounds.1[k].max(q[k]);
            }
        }
        let centre = crate::pieces::centre_of(corners());
        out.push(KeptPatch { key: p.key, centre, faces, place: place as u32 });
    }
    Ok((out, bounds))
}
