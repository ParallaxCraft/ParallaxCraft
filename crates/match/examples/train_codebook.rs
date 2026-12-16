//! Trains the VLAD codebook of pair selection by similarity (plans/fv/sparse.md §5.3; the
//! committed result is `crates/match/codebook/vlad-k64.bin`, recorded in ATTRIBUTION.md).
//!
//! ```text
//! python3 -I crates/match/codebook/fetch.py crates/match/codebook/training-images.tsv <dir>
//! cargo run --release -p parallaxcraft-match --example train_codebook -- <dir> 64 20261207 \
//!     crates/match/codebook/vlad-k64.bin
//! ```
//!
//! The images are those `fetch.py` wrote and checked, read in path order. Each gets the C2
//! features of the stage (`parallaxcraft_features::extract`, 8-bit RootSIFT) at the working size
//! of the stage's default: the full image when its long side is at most [`FULL_SIDE`] pixels,
//! else half size, and at most [`PER_IMAGE`] key points, so that a large aerial image does not
//! outweigh a small one. Then k-means (Lloyd) on all descriptors: k-means++ seeds from a
//! SplitMix64 stream of the seed, assignments in f64 in a fixed order (a tie to the lower
//! centre), centre sums in f64 in descriptor order, an empty cluster re-seeded with the
//! descriptor farthest from its centre (the lowest index on a tie), until no assignment changes
//! or [`MAX_ROUNDS`] rounds. The centres are rounded to 1/256 units. The result is the same on
//! every machine and thread count; the hash it prints is the one in ATTRIBUTION.md.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::print_stdout)]

use std::path::PathBuf;

use parallaxcraft_artifact::matches::DESCRIPTOR_LEN;
use parallaxcraft_features::{DetectionSize, FeatureLimit};
use parallaxcraft_match::global::{CENTRE_SCALE, Codebook};
use parallaxcraft_types::ContentHash;
use rayon::prelude::*;

/// The longest side detected at full size; larger images are detected at half size.
const FULL_SIDE: u32 = 2048;
/// The most key points of one image.
const PER_IMAGE: u64 = 1000;
/// The most Lloyd rounds.
const MAX_ROUNDS: usize = 100;

type Point = [u8; DESCRIPTOR_LEN];

struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1) with 53 bits.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn distance2(p: &Point, c: &[f64; DESCRIPTOR_LEN]) -> f64 {
    let mut s = 0.0;
    for (a, b) in p.iter().zip(c) {
        let d = f64::from(*a) - b;
        s += d * d;
    }
    s
}

fn nearest(p: &Point, centres: &[[f64; DESCRIPTOR_LEN]]) -> (usize, f64) {
    let mut best = (0, f64::INFINITY);
    for (i, c) in centres.iter().enumerate() {
        let d = distance2(p, c);
        if d < best.1 {
            best = (i, d);
        }
    }
    best
}

fn point(p: &Point) -> [f64; DESCRIPTOR_LEN] {
    let mut c = [0.0; DESCRIPTOR_LEN];
    for (c, v) in c.iter_mut().zip(p) {
        *c = f64::from(*v);
    }
    c
}

/// k-means++ seeds: the first uniform, each next with probability proportional to the squared
/// distance to the nearest seed so far (an inverse-CDF draw over the points in index order).
fn seeds(points: &[Point], k: usize, rng: &mut SplitMix) -> Vec<[f64; DESCRIPTOR_LEN]> {
    let first = (rng.next() % points.len() as u64) as usize;
    let mut centres = vec![point(&points[first])];
    let mut d2: Vec<f64> = points.par_iter().map(|p| distance2(p, &centres[0])).collect();
    while centres.len() < k {
        let total: f64 = d2.iter().sum();
        let target = rng.unit() * total;
        let mut acc = 0.0;
        let mut pick = points.len() - 1;
        for (i, d) in d2.iter().enumerate() {
            acc += d;
            if acc > target {
                pick = i;
                break;
            }
        }
        let c = point(&points[pick]);
        d2.par_iter_mut().zip(points).for_each(|(d, p)| *d = d.min(distance2(p, &c)));
        centres.push(c);
    }
    centres
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir, k, seed, out] = args.as_slice() else {
        eprintln!("usage: train_codebook <image dir> <k> <seed> <out>");
        std::process::exit(2);
    };
    let k: usize = k.parse().expect("k");
    let seed: u64 = seed.parse().expect("seed");
    let mut files: Vec<PathBuf> = Vec::new();
    for set in std::fs::read_dir(dir).expect("image dir") {
        let set = set.expect("entry").path();
        for f in std::fs::read_dir(&set).expect("set dir") {
            let f = f.expect("entry").path();
            if f.extension().is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"))
            {
                files.push(f);
            }
        }
    }
    files.sort();
    let none = ContentHash::from_bytes([0; 32]);
    let per_image: Vec<Vec<Point>> = files
        .par_iter()
        .map(|f| {
            let bytes = std::fs::read(f).expect("read image");
            let image = parallaxcraft_image::decode(&bytes, &Default::default()).expect("decode");
            let size = if image.width.max(image.height) <= FULL_SIDE {
                DetectionSize::Full
            } else {
                DetectionSize::Half
            };
            let set = parallaxcraft_features::extract(
                &image,
                none,
                none,
                FeatureLimit::Count(PER_IMAGE),
                size,
                &|| false,
            )
            .expect("features");
            set.descriptors
        })
        .collect();
    let points: Vec<Point> = per_image.into_iter().flatten().collect();
    println!("images {} descriptors {}", files.len(), points.len());
    assert!(points.len() >= k, "fewer descriptors than centres");
    let mut rng = SplitMix(seed);
    let mut centres = seeds(&points, k, &mut rng);
    let mut assigned = vec![usize::MAX; points.len()];
    for round in 0..MAX_ROUNDS {
        let found: Vec<(usize, f64)> = points.par_iter().map(|p| nearest(p, &centres)).collect();
        let changed = found.iter().zip(&assigned).filter(|((a, _), b)| a != *b).count();
        for (a, (f, _)) in assigned.iter_mut().zip(&found) {
            *a = *f;
        }
        let mut sums = vec![[0.0f64; DESCRIPTOR_LEN]; k];
        let mut counts = vec![0u64; k];
        for (p, a) in points.iter().zip(&assigned) {
            counts[*a] += 1;
            for (s, v) in sums[*a].iter_mut().zip(p) {
                *s += f64::from(*v);
            }
        }
        let mut reseeded = 0;
        for i in 0..k {
            if counts[i] == 0 {
                // The descriptor farthest from its centre (the lowest index on a tie).
                let far = found
                    .iter()
                    .enumerate()
                    .fold((0, -1.0), |best, (j, (_, d))| if *d > best.1 { (j, *d) } else { best })
                    .0;
                sums[i] = point(&points[far]);
                counts[i] = 1;
                reseeded += 1;
            }
            let n = counts[i] as f64;
            for (c, s) in centres[i].iter_mut().zip(&sums[i]) {
                *c = s / n;
            }
        }
        println!("round {round}: {changed} changed, {reseeded} re-seeded");
        if changed == 0 && reseeded == 0 {
            break;
        }
    }
    let scale = f64::from(CENTRE_SCALE);
    let fixed: Vec<[u16; DESCRIPTOR_LEN]> = centres
        .iter()
        .map(|c| {
            let mut f = [0u16; DESCRIPTOR_LEN];
            for (f, v) in f.iter_mut().zip(c) {
                *f = (v * scale).round().clamp(0.0, 255.0 * scale) as u16;
            }
            f
        })
        .collect();
    let codebook = Codebook::new(fixed).expect("codebook");
    std::fs::write(out, codebook.to_bytes()).expect("write codebook");
    println!("codebook k={k} seed={seed} blake3={}", codebook.hash().to_hex());
}
