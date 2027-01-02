//! The light of the photos, evened before the blend (crate document, "Colour"; pxc-za3l8).
//!
//! A lamp that moves with the camera (a cave, a torch, a flash) puts the shadow of a stone in
//! another place in each photo, and the source choice takes the best photo of a place whether it is
//! in shadow there or not. The blend hides the step at the seam, not the patch: on `gopro-415`
//! the light of the raster varied 1.4 to 1.8 times as much as the reference's between 32 and 128
//! pixels. Exposure, vignetting and the fall-off of a lamp do the same more softly. Here each photo
//! gets a smooth gain that takes its light to the light that the photos of the place agree on.
//! The choice of photos does not change.
//!
//! **Measure.** The patches of the sharpness nodes ([`crate::sharp`]) give, per photo and node, the
//! log of the mean linear colour of the same 32 × 32 output pixels ([`Measured::light`]).
//!
//! **Common light.** The median of the photos at each node would be the obvious target, but where
//! about half the photos are in shadow it flips between the two halves from node to node: the
//! trials showed blotches. A shadow's edge, though, lies at one place in few photos. So the
//! *difference* between two neighbouring nodes is taken as the median of the differences in the
//! photos that see both (Weiss 2001, the median of the gradients of a sequence), and the common
//! light is the field that has these differences in the least-squares sense, held to the median
//! light of each node with the weight [`ANCHOR`] so that it does not drift over the raster. Each
//! channel is solved on its own: a shadow is lit by other light, so its colour differs too.
//!
//! **Gain.** A photo's log gain at a node is the common light less its own, at most [`MOST`] either
//! way: a darker place holds more noise than picture, and a hard shadow narrower than a node would
//! get a bright rim. Nodes that did not measure the photo (a gap under the patch, an
//! edge of its view) take the weighted mean of those about them, [`RINGS`] rings far, and beyond
//! them the photo's mean gain. Between the nodes the gain is bilinear.
//!
//! The gain multiplies the linear colours of both sources of a pixel before the blend.
//!
//! **Measured** (the variation of light against the reference's, before and after): on two regions
//! of `gopro-415` 1.41 → 1.06 and 1.77 → 1.10 between 32 and 128 pixels, 1.18 → 0.61 and 1.11 → 0.80
//! between 128 and 512; on `phone-28` 1.12 → 1.04 and 1.08 → 1.02. The seams and the scale card
//! stayed. The colours move off those of the single photos, which the reference keeps: on `phone-28`
//! the median difference to it rose from 4 to 5 of 255.

use std::collections::{BTreeMap, HashMap};

use rayon::prelude::*;

use crate::grid::{linear_to_srgb, srgb_to_linear};
use crate::sharp::{Measured, NODE_STEP};

/// The weight that holds the common light to the median light of a node, against the differences
/// to its four neighbours (ours, pxc-za3l8: it reaches `1/sqrt(ANCHOR)` = 6 nodes, 370 output
/// pixels. Measured offline on five regions of `gopro-415`, the variation of light against the
/// reference's in the bands 32 to 128 and 128 to 512 pixels: 0.01, 0.03 and 0.1 within 0.05 of each
/// other in the first; in the second 0.1 left 1.22 on one region against 1.07; at 0.01 the band
/// above, to 1,536 pixels, drifted from 0.89 to 1.10).
pub const ANCHOR: f64 = 0.03;
/// The most that a photo's light is raised or lowered at a node, log of linear light: one stop
/// (ours, pxc-za3l8, on the same regions: 1.5 times left 1.40 on the worst region in the band 32 to
/// 128 against 1.27; 4 times gave 1.18 with bright rims about the hard shadows of bones).
pub const MOST: f64 = std::f64::consts::LN_2;
/// The rings of nodes about the measured ones that take their neighbours' gain (ours, pxc-za3l8:
/// with none the median step at the seams was 11.4 grey levels against 7.8).
pub const RINGS: usize = 3;
/// The darkest linear light that counts (ours: under a third of an 8-bit sRGB level's range at
/// black nothing tells two lights apart).
pub const DARKEST: f64 = 1e-3;
/// The side of a block of nodes that is stored and read as one (ours: a merge task's tiles).
pub const BLOCK: u32 = 16;
/// The rounds of the solver and the square of its relative residual (ours: with [`ANCHOR`] it
/// needs about a hundred rounds at any size of the raster).
const ROUNDS: usize = 2000;
const RESIDUAL: f64 = 1e-10;

/// The log gains of one photo at nodes, and its mean gain for the nodes that have none.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Gains {
    pub mean: [f32; 3],
    pub nodes: HashMap<[u32; 2], [f32; 3]>,
}

impl Gains {
    /// The linear gains at the centre of output pixel `(x, y)`.
    pub fn at(&self, x: u32, y: u32) -> [f64; 3] {
        let place = |v: u32| {
            let u = ((f64::from(v) + 0.5) / f64::from(NODE_STEP) - 0.5).max(0.0);
            (u.floor() as u32, u - u.floor())
        };
        let ((a, fx), (b, fy)) = (place(x), place(y));
        let mut sum = [0.0; 3];
        for (da, wx) in [(0, 1.0 - fx), (1, fx)] {
            for (db, wy) in [(0, 1.0 - fy), (1, fy)] {
                let g = self.nodes.get(&[a + da, b + db]).unwrap_or(&self.mean);
                for (s, g) in sum.iter_mut().zip(g) {
                    *s += wx * wy * f64::from(*g);
                }
            }
        }
        sum.map(f64::exp)
    }

    /// An sRGB colour of the photo at output pixel `(x, y)` in the common light.
    pub fn apply(&self, x: u32, y: u32, rgb: [u8; 3]) -> [u8; 3] {
        let g = self.at(x, y);
        std::array::from_fn(|k| linear_to_srgb(srgb_to_linear(rgb[k]) * g[k]))
    }
}

/// The nodes whose gains the pixels `[x0, y0, x1, y1)` read, as `[a0, b0, a1, b1]`, both ends in.
pub fn nodes_read(x0: u32, y0: u32, x1: u32, y1: u32) -> [u32; 4] {
    let lo = |v: u32| v.saturating_sub(NODE_STEP / 2) / NODE_STEP;
    let hi = |v: u32| lo(v.saturating_sub(1)) + 1;
    [lo(x0), lo(y0), hi(x1), hi(y1)]
}

/// The median of `v`, which it sorts (the mean of the middle two of an even count).
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

/// The componentwise median of colours.
fn median3(v: &[[f64; 3]]) -> [f64; 3] {
    std::array::from_fn(|k| median(&mut v.iter().map(|c| c[k]).collect::<Vec<_>>()))
}

/// Two nodes and the difference of the light from the first to the second.
type Edge = (usize, usize, [f64; 3]);
/// A node and the light of each photo there, by image id.
type Node = ([u32; 2], Vec<(u64, [f64; 3])>);
/// Nodes of one photo with its log gains there.
type NodeGains = Vec<([u32; 2], [f32; 3])>;

/// The common light of nodes: the field with the edges' differences (weight 1 each), held to the
/// nodes' `median` by [`ANCHOR`]. Conjugate gradients with the diagonal as the preconditioner, from
/// the median.
fn common(median: &[[f64; 3]], edges: &[Edge]) -> Vec<[f64; 3]> {
    let n = median.len();
    let mut diagonal = vec![ANCHOR; n];
    for &(i, j, _) in edges {
        diagonal[i] += 1.0;
        diagonal[j] += 1.0;
    }
    let solved: Vec<Vec<f64>> = (0..3)
        .into_par_iter()
        .map(|k| {
            let mut t: Vec<f64> = median.iter().map(|m| m[k]).collect();
            // The residual at the median light: the anchor's part is zero there.
            let mut r = vec![0.0; n];
            for &(i, j, d) in edges {
                let miss = d[k] - (t[j] - t[i]);
                r[j] += miss;
                r[i] -= miss;
            }
            let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
            let mut z: Vec<f64> = r.iter().zip(&diagonal).map(|(r, d)| r / d).collect();
            let mut p = z.clone();
            let mut rz = dot(&r, &z);
            let end = RESIDUAL * rz;
            let mut q = vec![0.0; n];
            for _ in 0..ROUNDS {
                if rz <= end || rz <= 0.0 {
                    break;
                }
                for (q, p) in q.iter_mut().zip(&p) {
                    *q = ANCHOR * p;
                }
                for &(i, j, _) in edges {
                    let d = p[j] - p[i];
                    q[j] += d;
                    q[i] -= d;
                }
                let step = rz / dot(&p, &q);
                for i in 0..n {
                    t[i] += step * p[i];
                    r[i] -= step * q[i];
                    z[i] = r[i] / diagonal[i];
                }
                let next = dot(&r, &z);
                let turn = next / rz;
                for (p, z) in p.iter_mut().zip(&z) {
                    *p = z + turn * *p;
                }
                rz = next;
            }
            t
        })
        .collect();
    (0..n).map(|i| std::array::from_fn(|k| solved[k][i])).collect()
}

/// The gains of the photos from their measured patches (any order), by image id.
pub fn gains(measured: &[Measured]) -> BTreeMap<u64, Gains> {
    // The nodes with their photos in image order.
    let mut nodes: BTreeMap<[u32; 2], Vec<(u64, [f64; 3])>> = BTreeMap::new();
    for m in measured {
        nodes.entry(m.node).or_default().push((m.image, m.light.map(f64::from)));
    }
    let nodes: Vec<Node> = nodes
        .into_par_iter()
        .map(|(node, mut list)| {
            list.sort_by_key(|x| x.0);
            (node, list)
        })
        .collect();
    let index: HashMap<[u32; 2], usize> = nodes.iter().enumerate().map(|(i, n)| (n.0, i)).collect();
    let medians: Vec<[f64; 3]> =
        nodes.par_iter().map(|(_, l)| median3(&l.iter().map(|x| x.1).collect::<Vec<_>>())).collect();
    let edges: Vec<Edge> = nodes
        .par_iter()
        .enumerate()
        .flat_map_iter(|(i, ([a, b], here))| {
            let (index, nodes) = (&index, &nodes);
            [[a + 1, *b], [*a, b + 1]].into_iter().filter_map(move |next| {
                let j = *index.get(&next)?;
                let there = &nodes[j].1;
                let both: Vec<[f64; 3]> = here
                    .iter()
                    .filter_map(|(image, l)| {
                        let k = there.binary_search_by_key(image, |x| x.0).ok()?;
                        Some(std::array::from_fn(|c| there[k].1[c] - l[c]))
                    })
                    .collect();
                (!both.is_empty()).then(|| (i, j, median3(&both)))
            })
        })
        .collect();
    let light = common(&medians, &edges);
    let mut per: BTreeMap<u64, NodeGains> = BTreeMap::new();
    for ((node, list), t) in nodes.iter().zip(&light) {
        for (image, l) in list {
            let g = std::array::from_fn(|k| (t[k] - l[k]).clamp(-MOST, MOST) as f32);
            per.entry(*image).or_default().push((*node, g));
        }
    }
    per.into_par_iter().map(|(image, list)| (image, filled(list))).collect()
}

/// The gains of one photo from those at its measured nodes: its mean, and [`RINGS`] rings of nodes
/// about them, each from the nodes of the rings before by the kernel (1, 2, 1) each way.
fn filled(list: NodeGains) -> Gains {
    let n = list.len().max(1) as f64;
    let mean = std::array::from_fn(|k| (list.iter().map(|x| f64::from(x.1[k])).sum::<f64>() / n) as f32);
    let mut edge: Vec<[u32; 2]> = list.iter().map(|x| x.0).collect();
    let mut nodes: HashMap<[u32; 2], [f32; 3]> = list.into_iter().collect();
    let about = |[a, b]: [u32; 2]| {
        (-1i64..=1).flat_map(move |dy| (-1i64..=1).map(move |dx| (dx, dy))).filter_map(move |(dx, dy)| {
            let at = [u32::try_from(i64::from(a) + dx).ok()?, u32::try_from(i64::from(b) + dy).ok()?];
            Some((at, f64::from((2 - dx.abs() as i32) * (2 - dy.abs() as i32))))
        })
    };
    for _ in 0..RINGS {
        let mut ring: Vec<[u32; 2]> =
            edge.iter().flat_map(|&at| about(at)).map(|x| x.0).filter(|at| !nodes.contains_key(at)).collect();
        ring.sort_unstable();
        ring.dedup();
        let values: Vec<[f32; 3]> = ring
            .iter()
            .map(|&at| {
                let (mut sum, mut weight) = ([0.0; 3], 0.0);
                for (g, w) in about(at).filter_map(|(near, w)| Some((nodes.get(&near)?, w))) {
                    weight += w;
                    for (s, g) in sum.iter_mut().zip(g) {
                        *s += w * f64::from(*g);
                    }
                }
                sum.map(|s| (s / weight) as f32)
            })
            .collect();
        nodes.extend(ring.iter().copied().zip(values));
        edge = ring;
    }
    Gains { mean, nodes }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A strip of ground under 9 photos. Each of the first `shaded` has its lamp's shadow, 0.6 of the
    /// light, over 10 nodes that start one node after those of the photo before. Photo 0 does not
    /// measure the nodes of column 5.
    fn measured(shaded: u32) -> Vec<Measured> {
        let mut out = Vec::new();
        for a in 0..24u32 {
            for b in 0..6u32 {
                for image in 0..9u64 {
                    if image == 0 && a == 5 {
                        continue;
                    }
                    let ground = 0.2 + 0.1 * f64::from(a) / 24.0;
                    let first = 6 + image as u32;
                    let shade = (image as u32) < shaded && (first..first + 10).contains(&a);
                    let light: f64 = ground * if shade { 0.6 } else { 1.0 };
                    out.push(Measured {
                        node: [a, b],
                        image,
                        size: (100, 100),
                        at: [50.0, 50.0],
                        energy: 0.0,
                        shift: None,
                        light: [light.ln() as f32; 3],
                    });
                }
            }
        }
        out
    }

    /// The largest step of the evened light of photo `image` between neighbouring nodes.
    fn steps(list: &[Measured], g: &BTreeMap<u64, Gains>, image: u64) -> f64 {
        let lit: BTreeMap<[u32; 2], f64> = list
            .iter()
            .filter(|m| m.image == image)
            .map(|m| (m.node, f64::from(m.light[0] + g[&image].nodes[&m.node][0])))
            .collect();
        let step = |at: &[u32; 2], v: &f64| {
            [[at[0] + 1, at[1]], [at[0], at[1] + 1]]
                .iter()
                .filter_map(|n| lit.get(n).map(|w| (w - v).abs()))
                .fold(0.0, f64::max)
        };
        lit.iter().map(|(at, v)| step(at, v)).fold(0.0, f64::max)
    }

    /// Guards what the correction is for: the edge of a photo's shadow (0.51 in log light) leaves that
    /// photo's colours, also where most photos are in shadow and the median of the photos itself
    /// steps by as much; the order of the measures does not matter, and a node that did not measure
    /// the photo is corrected as those about it.
    #[test]
    fn a_shadow_of_some_photos_leaves_the_light() {
        for shaded in [2, 5] {
            let mut list = measured(shaded);
            let g = gains(&list);
            for image in 0..9 {
                let most = steps(&list, &g, image);
                assert!(most < 0.13, "image {image}, {shaded} shaded: {most}");
            }
            assert!(g[&0].nodes.contains_key(&[5, 2]), "the hole of photo 0 has no gain");
            list.reverse();
            assert_eq!(g, gains(&list));
        }
    }

    /// Guards the seams' other side: the gain of a pixel does not jump between nodes, at the edge of
    /// what a photo measured or past it.
    #[test]
    fn the_gain_is_continuous() {
        let g = filled(vec![([2, 2], [0.5; 3]), ([3, 2], [-0.5; 3])]);
        let row: Vec<f64> = (0..640).map(|x| g.at(x, 170)[0].ln()).collect();
        let most = row.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f64::max);
        assert!(most <= 1.0 / f64::from(NODE_STEP) + 1e-6, "{most}");
        // Far from both nodes: the mean of the two.
        assert!((row[639]).abs() < 1e-6, "{}", row[639]);
        let [a0, b0, a1, b1] = nodes_read(0, 160, 640, 176);
        assert_eq!([a0, b0, a1, b1], [0, 2, 10, 3]);
    }
}
