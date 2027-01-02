//! Tests of the feature detection (plans/fv/sparse.md §5.2, "Checks" and "Tests of this part"):
//! the mask rules, the repeatability of key points under a known rotation and a known scale
//! change, the 8-bit descriptors against the unrounded ones, and the coverage of the valid area.

use std::f32::consts::{FRAC_PI_2, TAU};

use parallaxcraft_artifact::matches::{FeatureSet, KeyPoint};
use parallaxcraft_features::check::{SAME_ANGLE, SAME_PLACE, SAME_SCALE};
use parallaxcraft_features::{
    COVERAGE_GRID, DetectionSize, FeatureError, FeatureLimit, Options, coverage, extract, extract_unrounded,
    extract_with, method, method_with,
};
use parallaxcraft_image::mask::ValidMask;
use parallaxcraft_image::{DecodedImage, Samples};
use parallaxcraft_types::ContentHash;

const HASH: ContentHash = ContentHash::from_bytes([7; 32]);
const ALL: FeatureLimit = FeatureLimit::Count(0);

/// A small fixed generator.
struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// A textured grey scene, values 0..1: a gentle gradient, Gaussian blobs of many sizes and both
/// signs (the structures the detector finds), and a little pixel noise. Blobs are splatted in
/// their own 4σ box, so the cost is small at any size.
fn scene(w: usize, h: usize, seed: u64) -> Vec<f32> {
    let mut rng = Lcg(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut v: Vec<f32> = (0..w * h).map(|i| 0.45 + 0.1 * (i % w) as f32 / w as f32).collect();
    for _ in 0..w * h / 120 {
        let (cx, cy) = (rng.unit() * w as f32, rng.unit() * h as f32);
        let s = 1.5 + 9.0 * rng.unit() * rng.unit();
        let a = (rng.unit() - 0.5) * 0.5;
        let r = (4.0 * s).ceil() as isize;
        for y in (cy as isize - r).max(0)..(cy as isize + r + 1).min(h as isize) {
            for x in (cx as isize - r).max(0)..(cx as isize + r + 1).min(w as isize) {
                let d2 = (x as f32 - cx).powi(2) + (y as f32 - cy).powi(2);
                v[y as usize * w + x as usize] += a * (-d2 / (2.0 * s * s)).exp();
            }
        }
    }
    for p in &mut v {
        *p = (*p + (rng.unit() - 0.5) * 0.02).clamp(0.0, 1.0);
    }
    v
}

/// A 16-bit grey image of values 0..1.
fn grey16(w: usize, h: usize, values: &[f32]) -> DecodedImage {
    let samples = values.iter().map(|v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16).collect();
    DecodedImage { width: w as u32, height: h as u32, bands: 1, samples: Samples::U16(samples) }
}

/// The 16-bit samples of a grey image.
fn samples(image: &DecodedImage) -> &[u16] {
    match &image.samples {
        Samples::U16(v) => v,
        Samples::U8(_) => &[],
    }
}

/// A mask from a rule (`true` = valid), through the mask's encoded form.
fn mask(w: usize, h: usize, valid: impl Fn(usize, usize) -> bool) -> ValidMask {
    let stride = w.div_ceil(8);
    let mut bits = vec![0u8; stride * h];
    for y in 0..h {
        for x in 0..w {
            if valid(x, y) {
                bits[y * stride + x / 8] |= 1 << (x % 8);
            }
        }
    }
    let mut bytes = b"PXCVALID".to_vec();
    bytes.extend_from_slice(&(w as u32).to_le_bytes());
    bytes.extend_from_slice(&(h as u32).to_le_bytes());
    bytes.extend_from_slice(&bits);
    ValidMask::decode(&bytes).unwrap()
}

/// The image with new random content in its excluded pixels only.
fn repaint_excluded(image: &DecodedImage, mask: &ValidMask, seed: u64) -> DecodedImage {
    let mut rng = Lcg(seed);
    let w = image.width as usize;
    let mut v = samples(image).to_vec();
    for (i, s) in v.iter_mut().enumerate() {
        if !mask.get((i % w) as u32, (i / w) as u32) {
            *s = (rng.unit() * 65535.0) as u16;
        }
    }
    DecodedImage { samples: Samples::U16(v), ..image.clone() }
}

fn run(image: &DecodedImage, size: DetectionSize, limit: FeatureLimit, options: &Options<'_>) -> FeatureSet {
    extract_with(image, HASH, HASH, limit, size, options, &|| false).unwrap()
}

fn on_valid_pixels(set: &FeatureSet, mask: &ValidMask) -> bool {
    set.keypoints.iter().all(|k| mask.get(k.x.round() as u32, k.y.round() as u32))
}

/// The plan's test, the features part (sparse §5.2 row "Masks"; the threshold above 128 is
/// `parallaxcraft-image`'s, tested there):
/// - (b) a mask edge across a smooth area gives no key points near it, whatever the excluded
///   pixels hold (the plain run finds their texture);
/// - (c) a change of only the excluded content changes no kept key point (position, orientation,
///   descriptor bytes: the whole set), also of key points whose descriptor support is partly
///   invalid, and at the reduced detection size 1/2 with the local contrast option and a limit
///   (the mask acts before the limit, which is filled from valid key points);
/// - (d) no kept key point's centre is on an excluded pixel;
/// - (e) an all-valid mask gives the plain result, and the masked key points that nothing joins to
///   an excluded pixel are the plain run's, bit for bit (the masked path keeps the arithmetic);
/// - (f) a mask takes only the key points within the margin: most plain ones just past it are
///   found again (pxc-0ky2: a fisheye lost the last 9° of its field beside the image circle).
///
/// Guards: background in the model; photos that overlap only near an image circle left apart.
#[test]
fn masked_pixels_never_give_observations() {
    const BESIDE: f64 = 0.7;
    // (b) A smooth area (exactly 0.5) on the left, texture on the right; the excluded rectangle
    // in the smooth area holds strong texture. At the default size 1/2.
    let size = DetectionSize::Half;
    let (w, h) = (320, 192);
    let (r0, r1) = ((40usize, 60usize), (110usize, 130usize));
    let inside = |x: usize, y: usize| x >= r0.0 && x < r1.0 && y >= r0.1 && y < r1.1;
    let values: Vec<f32> = scene(w, h, 1)
        .iter()
        .enumerate()
        .map(|(i, v)| match (inside(i % w, i / w), i % w < 200) {
            (true, _) => (0.5 + 3.0 * (v - 0.5)).clamp(0.0, 1.0),
            (false, true) => 0.5,
            (false, false) => *v,
        })
        .collect();
    let image = grey16(w, h, &values);
    let edge_mask = mask(w, h, |x, y| !inside(x, y));
    let to_rect = |k: &KeyPoint| {
        let dx = (r0.0 as f32 - k.x).max(k.x - (r1.0 - 1) as f32).max(0.0);
        let dy = (r0.1 as f32 - k.y).max(k.y - (r1.1 - 1) as f32).max(0.0);
        dx.hypot(dy)
    };
    const NEAR: f32 = 30.0;
    let plain = run(&image, size, ALL, &Options::default());
    assert!(plain.keypoints.iter().any(|k| to_rect(k) < NEAR), "the plain run finds the texture");
    let masked = run(&image, size, ALL, &Options { mask: Some(&edge_mask), local_contrast: false });
    let near: Vec<f32> = masked.keypoints.iter().map(to_rect).filter(|d| *d < NEAR).collect();
    assert!(!masked.keypoints.is_empty() && near.is_empty(), "key points at {near:?} px from the edge");
    assert_eq!(masked.header.method, method_with(size, true, false));
    // (e) An all-valid mask is no mask.
    let everything = ValidMask::all_valid(w as u32, h as u32);
    assert_eq!(run(&image, size, ALL, &Options { mask: Some(&everything), local_contrast: false }), plain);
    assert_eq!(plain.header.method, method(size));

    // (c), (d) A disc excluded from a textured scene; the same scene with other excluded content.
    let disc = |w: usize, h: usize, r: f32| {
        mask(w, h, move |x, y| (x as f32 - w as f32 / 2.0).hypot(y as f32 - h as f32 / 2.0) > r)
    };
    let (w, h) = (256, 256);
    let image = grey16(w, h, &scene(w, h, 2));
    let disc_mask = disc(w, h, 36.0);
    let other = repaint_excluded(&image, &disc_mask, 9);
    let masked = Options { mask: Some(&disc_mask), local_contrast: false };
    let unrounded = |image: &DecodedImage| {
        extract_unrounded(image, HASH, HASH, ALL, DetectionSize::Full, &masked, &|| false).unwrap()
    };
    let (a, a_unrounded) = unrounded(&image);
    let (b, b_unrounded) = unrounded(&other);
    assert!(image != other && a == b && a_unrounded == b_unrounded, "full size");
    let partly = a_unrounded.iter().filter(|u| u.invalid_support > 0.0).count();
    assert!(partly > 0, "{} key points, none with a partly invalid descriptor support", a.keypoints.len());
    assert!(on_valid_pixels(&a, &disc_mask));

    let (w2, h2) = (384, 384);
    let large = grey16(w2, h2, &scene(w2, h2, 3));
    let large_mask = disc(w2, h2, 54.0);
    let large_other = repaint_excluded(&large, &large_mask, 10);
    let options = Options { mask: Some(&large_mask), local_contrast: true };
    let limit = FeatureLimit::Count(16);
    let (c, d) = (run(&large, size, limit, &options), run(&large_other, size, limit, &options));
    assert!(c.header.detected > 16 && c.keypoints.len() == 16, "{} detected", c.header.detected);
    assert!(on_valid_pixels(&c, &large_mask));
    assert_eq!(c, d, "1/2 size, local contrast, a limit");
    assert_eq!(c.header.method, method_with(size, true, true));

    // (e) The masked key points that no filter or descriptor window joins to the disc (30 σ: the
    // blurs of a level reach 14 σ, the window 11 σ) are plain ones, bit for bit.
    let plain = extract(&image, HASH, HASH, ALL, DetectionSize::Full, &|| false).unwrap();
    let to_disc = |k: &KeyPoint| (k.x - 128.0).hypot(k.y - 128.0) - 36.0;
    let mut clean = 0;
    for (k, descriptor) in a.keypoints.iter().zip(&a.descriptors) {
        if to_disc(k) < 30.0 * k.sigma {
            continue;
        }
        clean += 1;
        let same = |(p, d): (&KeyPoint, &[u8; 128])| {
            (p.x, p.y, p.sigma, p.response, p.orientation, p.colour)
                == (k.x, k.y, k.sigma, k.response, k.orientation, k.colour)
                && d == descriptor
        };
        assert!(plain.keypoints.iter().zip(&plain.descriptors).any(same), "{k:?} is not a plain key point");
    }
    assert!(clean > 0);

    // (f) The plain key points beside the disc, past the margin, are found again.
    let beside = |k: &KeyPoint| (4.0 * k.sigma + 2.0..24.0).contains(&to_disc(k));
    let mut ring = plain.clone();
    ring.keypoints.retain(beside);
    let share = repeated(&ring, &a, |k| (k.x, k.y, k.sigma, None), 0.5);
    eprintln!("beside the mask: {} plain key points, {:.1} % found", ring.keypoints.len(), 100.0 * share);
    assert!(ring.keypoints.len() > 20 && share >= BESIDE, "{share}");

    // A mask of another size is refused.
    let wrong = ValidMask::all_valid(h as u32, w as u32 + 1);
    let options = Options { mask: Some(&wrong), local_contrast: false };
    let e = extract_with(&image, HASH, HASH, ALL, DetectionSize::Full, &options, &|| false);
    assert!(matches!(e, Err(FeatureError::MaskSize { .. })), "{e:?}");
}

/// The image turned by 90° (exact: a permutation of the pixels): pixel (x, y) goes to
/// (h − 1 − y, x), a direction θ to θ + π/2.
fn rotate(image: &DecodedImage) -> DecodedImage {
    let (w, h) = (image.width as usize, image.height as usize);
    let v = samples(image);
    let turned = (0..w * h).map(|i| (i % h, i / h)).map(|(x, y)| v[(h - 1 - x) * w + y]).collect();
    DecodedImage { width: h as u32, height: w as u32, bands: 1, samples: Samples::U16(turned) }
}

/// The share of `from`'s key points with a key point of `to` at the transformed place, scale and
/// orientation (`None`: any orientation).
fn repeated(
    from: &FeatureSet,
    to: &FeatureSet,
    place: impl Fn(&KeyPoint) -> (f32, f32, f32, Option<f32>),
    within: f32,
) -> f64 {
    let angle = |a: f32, b: f32| {
        let d = (a - b).rem_euclid(TAU);
        d.min(TAU - d)
    };
    let found = from
        .keypoints
        .iter()
        .filter(|k| {
            let (x, y, sigma, orientation) = place(k);
            to.keypoints.iter().any(|q| {
                (q.x - x).hypot(q.y - y) <= within
                    && (q.sigma - sigma).abs() <= SAME_SCALE * sigma
                    && orientation.is_none_or(|o| angle(q.orientation, o) <= SAME_ANGLE)
            })
        })
        .count();
    found as f64 / from.keypoints.len().max(1) as f64
}

/// sparse §5.2 "Checks": key points repeat under a known rotation and a known scale change. A
/// 90° turn of an image whose octave sizes are all odd is exact at every octave, so nearly all
/// key points come back at the turned place with the same scale and the turned orientation (the
/// blur passes run in the other order, so a near-tie may fall the other way). Half the size (the
/// mean of 2 × 2 blocks) finds its key points at twice the scale in the full image (place
/// 2 x + 0.5), within one full-image pixel. Guards the scale-space bookkeeping (σ, octave and
/// position factors) and the rotation covariance of the orientation.
#[test]
fn key_points_repeat_under_known_rotation_and_scale() {
    const TURNED: f64 = 0.9;
    const HALVED: f64 = 0.7;
    let (w, h) = (161, 129);
    let image = grey16(w, h, &scene(w, h, 4));
    let a = extract(&image, HASH, HASH, ALL, DetectionSize::Full, &|| false).unwrap();
    let b = extract(&rotate(&image), HASH, HASH, ALL, DetectionSize::Full, &|| false).unwrap();
    let turn = |k: &KeyPoint| ((h - 1) as f32 - k.y, k.x, k.sigma, Some((k.orientation + FRAC_PI_2) % TAU));
    let share = repeated(&a, &b, turn, SAME_PLACE);
    eprintln!(
        "turned: {} and {} key points, {:.1} % repeated",
        a.keypoints.len(),
        b.keypoints.len(),
        100.0 * share
    );
    assert!(a.keypoints.len() > 40 && share >= TURNED, "{share}");

    let (w, h) = (256, 256);
    let full = grey16(w, h, &scene(w, h, 5));
    let v = samples(&full);
    let mean = |x: usize, y: usize| {
        let s = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(dx, dy)| u32::from(v[(2 * y + dy) * w + 2 * x + dx]));
        ((s.iter().sum::<u32>() + 2) / 4) as u16
    };
    let small = DecodedImage {
        width: (w / 2) as u32,
        height: (h / 2) as u32,
        bands: 1,
        samples: Samples::U16((0..w * h / 4).map(|i| mean(i % (w / 2), i / (w / 2))).collect()),
    };
    let a = extract(&full, HASH, HASH, ALL, DetectionSize::Full, &|| false).unwrap();
    let b = extract(&small, HASH, HASH, ALL, DetectionSize::Full, &|| false).unwrap();
    let grow = |k: &KeyPoint| (2.0 * k.x + 0.5, 2.0 * k.y + 0.5, 2.0 * k.sigma, None);
    let share = repeated(&b, &a, grow, 1.0);
    eprintln!(
        "halved: {} and {} key points, {:.1} % repeated",
        b.keypoints.len(),
        a.keypoints.len(),
        100.0 * share
    );
    assert!(b.keypoints.len() > 20 && share >= HALVED, "{share}");
}

/// sparse §5.2 row "Detector and descriptor": the 8-bit descriptors keep the matches of the
/// unrounded ones, between an image and its turned copy with new pixel noise. For every pair of
/// key points the 8-bit distance ÷ q is within √128 ÷ q of the unrounded distance (rounding to
/// the nearest of q levels moves each element of a difference by at most 1 ÷ q; nothing reaches
/// the cap of 255); and of the verified matches of the unrounded descriptors (the nearest
/// neighbour at the turned place, past the ratio test), the 8-bit match is the same for at least
/// [`AGREE`]. Guards the rounding and the cap of the 8-bit form, and the claim that it loses no
/// match. (The decisions alone are not sensitive: even 16 levels, or a scale that saturates most
/// bytes, keep them on this pair.)
#[test]
fn rounded_descriptors_keep_their_matches() {
    const RATIO: f64 = 0.8;
    const AGREE: f64 = 0.98;
    let q = f64::from(parallaxcraft_features::sift::Settings::default().quantisation);
    let (w, h) = (257, 225);
    let values = scene(w, h, 6);
    let image = grey16(w, h, &values);
    let mut rng = Lcg(77);
    let noisy: Vec<f32> = values.iter().map(|v| v + (rng.unit() - 0.5) * 0.02).collect();
    let turned = rotate(&grey16(w, h, &noisy));
    let detect = |image: &DecodedImage| {
        extract_unrounded(image, HASH, HASH, ALL, DetectionSize::Full, &Options::default(), &|| false)
            .unwrap()
    };
    let ((a, af), (b, bf)) = (detect(&image), detect(&turned));
    let bound = 128f64.sqrt() / q + 1e-6;
    let mut worst = 0f64;
    // Per key point of the image: the two nearest by unrounded and by 8-bit distance.
    let mut nearest = Vec::new();
    for i in 0..a.keypoints.len() {
        let mut best = [[(f64::INFINITY, usize::MAX); 2]; 2];
        for j in 0..b.keypoints.len() {
            let float: f64 =
                af[i].descriptor.iter().zip(&bf[j].descriptor).map(|(p, q)| f64::from(p - q).powi(2)).sum();
            let bytes: f64 = a.descriptors[i]
                .iter()
                .zip(&b.descriptors[j])
                .map(|(p, q)| f64::from(p.abs_diff(*q)).powi(2))
                .sum();
            let (float, bytes) = (float.sqrt(), bytes.sqrt() / q);
            worst = worst.max((bytes - float).abs());
            for (best, d) in best.iter_mut().zip([float, bytes]) {
                if d < best[0].0 {
                    *best = [(d, j), best[0]];
                } else if d < best[1].0 {
                    best[1] = (d, j);
                }
            }
        }
        nearest.push(best.map(|[n1, n2]| (n1.0 < RATIO * n2.0).then_some(n1.1)));
    }
    assert!(worst <= bound, "an 8-bit distance is {worst} from the unrounded one (bound {bound})");
    let (mut verified, mut kept) = (0usize, 0usize);
    for (k, [by_float, by_bytes]) in a.keypoints.iter().zip(&nearest) {
        let Some(q) = by_float.map(|j| &b.keypoints[j]) else { continue };
        if (q.x - ((h - 1) as f32 - k.y)).hypot(q.y - k.x) <= SAME_PLACE {
            verified += 1;
            kept += usize::from(by_bytes == by_float);
        }
    }
    eprintln!(
        "{} key points, {verified} verified matches, {kept} kept in 8 bits; worst distance error {worst:.2e}",
        a.keypoints.len()
    );
    assert!(verified >= 20 && kept as f64 >= AGREE * verified as f64, "{kept} of {verified}");
}

/// sparse §5.2 "Checks": the coverage counts only the cells with at least half their pixels
/// valid, and of those the cells with a key point; the warning is below [`LOW_COVERAGE`]. A
/// wrong count would warn of a masked area as uncovered, or hide a real gap.
///
/// [`LOW_COVERAGE`]: parallaxcraft_features::LOW_COVERAGE
#[test]
fn coverage_counts_the_valid_cells_only() {
    let (w, h) = (80usize, 64usize);
    let g = COVERAGE_GRID as usize;
    let (cw, ch) = (w / g, h / g);
    // Columns 0..4 of cells valid; column 4 exactly half valid (counts), column 5 less than half.
    let valid = mask(w, h, |x, y| x < 4 * cw + cw / 2 || (x < 5 * cw + cw / 2 && y % 2 == 0));
    let at = |cx: usize, cy: usize| KeyPoint {
        x: (cx * cw + cw / 2) as f32,
        y: (cy * ch + ch / 2) as f32,
        sigma: 2.0,
        response: 1.0,
        orientation: 0.0,
        location: 0,
        colour: [0; 3],
    };
    // A key point in each row of cell columns 0..2, and one in the masked column 6.
    let mut points: Vec<KeyPoint> = (0..g).flat_map(|cy| (0..3).map(move |cx| at(cx, cy))).collect();
    points.push(at(6, 0));
    let c = coverage(&points, w as u32, h as u32, Some(&valid));
    assert_eq!((c.cells, c.covered), (5 * g as u32, 3 * g as u32));
    assert!(!c.low());
    let c = coverage(&points[..2 * g], w as u32, h as u32, Some(&valid));
    assert!(c.covered == 2 * g as u32 && c.low(), "{c:?}");
    let c = coverage(&points, w as u32, h as u32, None);
    assert_eq!((c.cells, c.covered), ((g * g) as u32, 3 * g as u32 + 1));
}

/// PNG and TIFF input: the grey image of detection scales by the stated bit depth, not by the
/// sample type (plans/fv/sparse.md §5.2 row "Grey image"). 12-bit data in 16-bit samples, with the
/// depth stated, gives the grey image of the same scene held in 16 full-range bits.
#[test]
fn the_grey_image_scales_by_the_stated_bit_depth() {
    use craft_image_codecs::{ChannelLayout, EncodeOptions, Format, Image};
    use parallaxcraft_image::{DecodeLimits, DecodeSettings, decode, decode_with};
    let (w, h) = (24u32, 16u32);
    let twelve: Vec<u16> = (0..w * h).map(|i| ((i * 97) % 4096) as u16).collect();
    let image = Image::from_u16(w, h, ChannelLayout::Gray, &twelve).unwrap();
    let bytes = craft_image_codecs::encode(&image, Format::Tiff, &EncodeOptions::default()).unwrap();
    let limits = DecodeLimits::default();
    let by_type = parallaxcraft_features::grey::grey(&decode(&bytes, &limits).unwrap()).unwrap();
    let stated = DecodeSettings { bit_depth: Some(12) };
    let by_depth =
        parallaxcraft_features::grey::grey(&decode_with(&bytes, &limits, &stated).unwrap()).unwrap();
    // Scaled by the sample type, 12-bit data spans 0..1/16 of the range; by the stated depth, all of it.
    let max = |g: &parallaxcraft_features::grey::GreyImage| g.data.iter().copied().fold(0.0f32, f32::max);
    assert!(max(&by_type) < 0.07, "{}", max(&by_type));
    assert!((max(&by_depth) - 1.0).abs() < 0.01, "{}", max(&by_depth));
    for (v, g) in twelve.iter().zip(&by_depth.data) {
        assert!((f32::from(*v) / 4095.0 - g).abs() < 1e-4);
    }
}
