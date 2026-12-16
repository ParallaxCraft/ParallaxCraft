//! Layer 2: feature detection and description for the match stage (C2; plans/fv/sparse.md §5.2,
//! plans/plan.md §10 MVP-C2), written from the papers (D7):
//!
//! | Part | Source |
//! | --- | --- |
//! | [`sift`]: scale space, extrema, refinement, orientation, descriptor | Lowe 2004, "Distinctive image features from scale-invariant keypoints" |
//! | [`sift`]: RootSIFT | Arandjelović, Zisserman 2012, "Three things everyone should know to improve object retrieval" |
//! | [`limit`]: an even spread of the kept points | Brown, Szeliski, Winder 2005, "Multi-image matching using multi-scale oriented patches" (the idea; the exact grid quota is ours, sparse §5.2) |
//! | [`grey`]: Rec. 601 luma | ITU-R BT.601 |
//! | [`contrast`]: the local contrast option | Zuiderveld 1994, "Contrast limited adaptive histogram equalization" (Graphics Gems IV) |
//!
//! [`extract`] is the CPU kernel `c2.features.sift`, [`extract_gpu`] its GPU variant ([`gpu`],
//! plans/speed.md §S4 "C2 features"), checked against it ([`check::CHECK`]). Both go from a
//! decoded image to the feature set of the artifact kind `c02.features`
//! ([`parallaxcraft_artifact::matches::FeatureSet`]). [`extract_with`] adds the valid pixels of
//! the stored grid (the usable source region with the photo's mask: sparse §5.2 row "Masks")
//! and the local contrast option; both run on the CPU kernel only. The region's hash is recorded
//! in the header so that a changed region gives new features (plans/fv/platform.md §5.16), and
//! the method text names a mask that acted and the option ([`method_with`]). [`coverage`] counts
//! the cells of the valid image area that have key points, for the report's low-coverage
//! warning (sparse §5.2 "Checks").

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

pub mod check;
pub mod contrast;
pub mod gpu;
pub mod grey;
pub mod limit;
pub mod sift;
mod taint;

use std::sync::atomic::AtomicBool;

use parallaxcraft_artifact::matches::{FeatureHeader, FeatureSet, KeyPoint};
use parallaxcraft_gpu::GpuError;
use parallaxcraft_gpu::runner::{PassStats, Runner};
use parallaxcraft_image::DecodedImage;
use parallaxcraft_image::mask::ValidMask;
use parallaxcraft_types::ContentHash;

use crate::grey::pixel_index;
use crate::taint::Taint;

/// The feature limit setting of an image (sparse §5.2 row "Feature limit").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeatureLimit {
    /// The default limit of the image size at this many key points per megapixel
    /// ([`limit::default_limit`]; the step default is [`limit::DEFAULT_PER_MPX`]).
    Auto(u64),
    /// At most this many key points; 0 keeps all.
    Count(u64),
}

impl FeatureLimit {
    /// The limit N of an image of this size.
    pub fn of(self, width: u32, height: u32) -> u64 {
        match self {
            FeatureLimit::Auto(per_mpx) => limit::default_limit(width, height, per_mpx),
            FeatureLimit::Count(n) => n,
        }
    }
}

/// The image size of detection (sparse §5.2 row "Image size for detection"), a step setting
/// named by the fraction of the photo side, as C5's depth size: the detector starts at the full
/// image, at a 2 × 2 mean reduction of it, repeated, or at double size for small images
/// (the reference app's five levels). Default: half size (owner 2026-12-07, pxc-gbl: measured on
/// `phone-28`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DetectionSize {
    Double,
    Full,
    #[default]
    Half,
    Quarter,
    Eighth,
}

impl DetectionSize {
    /// The sizes in the order of the setting's choices, with their names.
    pub const ALL: [(DetectionSize, &'static str); 5] = [
        (DetectionSize::Double, "2x"),
        (DetectionSize::Full, "full"),
        (DetectionSize::Half, "1/2"),
        (DetectionSize::Quarter, "1/4"),
        (DetectionSize::Eighth, "1/8"),
    ];

    /// The size of a setting text (`2x`, `full`, `1/2`, `1/4`, `1/8`).
    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.iter().find(|(_, t)| *t == text).map(|(s, _)| *s)
    }

    /// The setting text of the size.
    pub fn text(self) -> &'static str {
        Self::ALL.iter().find(|(s, _)| *s == self).map_or("full", |(_, t)| t)
    }

    /// The count of 2 × 2 reductions (−1: double size).
    pub fn reduction(self) -> i32 {
        match self {
            DetectionSize::Double => -1,
            DetectionSize::Full => 0,
            DetectionSize::Half => 1,
            DetectionSize::Quarter => 2,
            DetectionSize::Eighth => 3,
        }
    }
}

/// Features that cannot be computed.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum FeatureError {
    /// The decoded image does not have the size its samples state.
    #[error("the decoded image does not have the size of its samples")]
    Size,
    /// The mask does not have the size of the image: a mask has the size of the stored photo
    /// (sparse §5.2 row "Masks").
    #[error("the mask is {mask_width} × {mask_height} pixels, the image {width} × {height}")]
    MaskSize { mask_width: u32, mask_height: u32, width: u32, height: u32 },
    /// The local contrast option asked of the GPU variant, which has no form of it.
    #[error("the local contrast option has no GPU form: the image runs on the CPU")]
    LocalContrastOnGpu,
    /// The run was cancelled.
    #[error("cancelled")]
    Cancelled,
    /// The GPU variant gave no result (out of memory, past a limit, a lost device, a cancel).
    #[error("{0}")]
    Gpu(GpuError),
}

impl From<GpuError> for FeatureError {
    fn from(e: GpuError) -> Self {
        if e == GpuError::Cancelled { FeatureError::Cancelled } else { FeatureError::Gpu(e) }
    }
}

/// The kernel id and version of [`extract`] with the detection size, as recorded in the header
/// (`c2.features.sift/4 size=1/2`): feature sets of another size are other results.
pub fn method(size: DetectionSize) -> String {
    method_with(size, false, false)
}

/// [`method`] of a detection with its options: ` mask` when a mask acted (it excluded a pixel),
/// ` contrast=local` with the local contrast option (`c2.features.sift/4 size=1/2 mask
/// contrast=local`), so these results are never taken for plain ones. The plain text is
/// [`method`]'s.
pub fn method_with(size: DetectionSize, masked: bool, local_contrast: bool) -> String {
    format!(
        "{}/{} size={}{}{}",
        sift::KERNEL_ID,
        sift::KERNEL_VERSION,
        size.text(),
        if masked { " mask" } else { "" },
        if local_contrast { " contrast=local" } else { "" }
    )
}

/// What a detection does besides its size and limit ([`extract_with`]). The default is a plain
/// detection: every pixel valid, no local contrast option.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options<'a> {
    /// The valid pixels of the stored grid, of the image's size: the usable source region with
    /// the photo's mask (sparse §5.1 "Usable source region", §5.2 row "Masks"). Excluded pixels
    /// give no key point and no part of one; a mask that excludes no pixel acts as none.
    pub mask: Option<&'a ValidMask>,
    /// Contrast-limited adaptive histogram equalisation of the grey image before detection
    /// ([`contrast`]; sparse §5.1 row "Local contrast option").
    pub local_contrast: bool,
}

/// The features of one decoded image, detected at `size`: SIFT key points with 8-bit RootSIFT
/// descriptors in full-image pixels, at most the limit (of the full image size), spread by the
/// grid quota. `cancelled` is checked between octaves and while the
/// descriptors are made. [`extract_with`] with the default [`Options`].
pub fn extract(
    image: &DecodedImage,
    source: ContentHash,
    region: ContentHash,
    feature_limit: FeatureLimit,
    size: DetectionSize,
    cancelled: &dyn Fn() -> bool,
) -> Result<FeatureSet, FeatureError> {
    extract_with(image, source, region, feature_limit, size, &Options::default(), cancelled)
}

/// [`extract`] with a mask and the local contrast option (sparse §5.2 row "Masks"). The mask
/// acts before the limit, so the limit is filled from valid key points; the rules that drop a
/// key point are [`sift::Detector`]'s (the run with excluded pixels). A photo with no valid key
/// point gives an empty set (the stage reports it). A mask of another size than the image is
/// an error ([`FeatureError::MaskSize`]). With no mask (or one that excludes nothing) and the
/// option off, the bytes are those of [`extract`] before the options existed.
pub fn extract_with(
    image: &DecodedImage,
    source: ContentHash,
    region: ContentHash,
    feature_limit: FeatureLimit,
    size: DetectionSize,
    options: &Options<'_>,
    cancelled: &dyn Fn() -> bool,
) -> Result<FeatureSet, FeatureError> {
    let task = Task { image, source, region, feature_limit, size, options };
    task.run(false, cancelled).map(|(set, _)| set)
}

/// [`extract_with`] with, for each kept key point in order, its unrounded RootSIFT descriptor
/// (before the 8-bit rounding) and the share of invalid gradient samples in its descriptor
/// support: for the tests of the 8-bit form (sparse §5.2 row "Detector and descriptor") and of
/// the mask rules.
#[doc(hidden)]
pub fn extract_unrounded(
    image: &DecodedImage,
    source: ContentHash,
    region: ContentHash,
    feature_limit: FeatureLimit,
    size: DetectionSize,
    options: &Options<'_>,
    cancelled: &dyn Fn() -> bool,
) -> Result<(FeatureSet, Vec<sift::Unrounded>), FeatureError> {
    let task = Task { image, source, region, feature_limit, size, options };
    task.run(true, cancelled)
}

/// The mask that acts in a detection of `image`: `None` without one or when it excludes no
/// pixel; an error when it is not of the image's size.
fn acting_mask<'m>(
    mask: Option<&'m ValidMask>,
    image: &DecodedImage,
) -> Result<Option<&'m ValidMask>, FeatureError> {
    let (w, h) = (image.width, image.height);
    match mask {
        Some(m) if (m.width(), m.height()) != (w, h) => {
            let (mask_width, mask_height) = (m.width(), m.height());
            Err(FeatureError::MaskSize { mask_width, mask_height, width: w, height: h })
        }
        Some(m) if m.valid_count() == u64::from(w) * u64::from(h) => Ok(None),
        other => Ok(other),
    }
}

/// The inputs of one CPU detection.
struct Task<'a> {
    image: &'a DecodedImage,
    source: ContentHash,
    region: ContentHash,
    feature_limit: FeatureLimit,
    size: DetectionSize,
    options: &'a Options<'a>,
}

impl Task<'_> {
    fn run(
        &self,
        unrounded: bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(FeatureSet, Vec<sift::Unrounded>), FeatureError> {
        let image = self.image;
        let (w, h) = (image.width, image.height);
        let excluded = acting_mask(self.options.mask, image)?
            .map(|m| Taint::from_fn(w as usize, h as usize, |x, y| !m.get(x as u32, y as u32)));
        let detect = tracing::info_span!("detect").entered();
        let mut grey_image = grey::grey(image)?;
        if self.options.local_contrast {
            contrast::equalise(&mut grey_image, excluded.as_ref());
        }
        let settings = sift::Settings { reduction: self.size.reduction(), ..sift::Settings::default() };
        let detector =
            sift::Detector::run_with(&grey_image, &settings, excluded.as_ref(), unrounded, cancelled)
                .ok_or(FeatureError::Cancelled)?;
        drop(grey_image);
        drop(detect);
        let detected = detector.candidates().len() as u64;
        let n = self.feature_limit.of(w, h);
        let points: Vec<(f32, f32, f32)> =
            detector.candidates().iter().map(|c| (c.point.x, c.point.y, c.point.response)).collect();
        let kept = limit::select(&points, w, h, n);
        let colour = |x: f32, y: f32| grey::colour_at(image, x, y);
        let unrounded: Vec<sift::Unrounded> = if unrounded {
            kept.iter().map(|&id| detector.unrounded(id)).collect::<Option<_>>().ok_or(FeatureError::Size)?
        } else {
            Vec::new()
        };
        let describe = tracing::info_span!("describe", kept = kept.len()).entered();
        let (keypoints, descriptors, locations) = detector.keep(&kept, &colour).ok_or(FeatureError::Size)?;
        drop(describe);
        let set = FeatureSet {
            header: FeatureHeader {
                source: self.source,
                region: self.region,
                width: w,
                height: h,
                method: method_with(self.size, excluded.is_some(), self.options.local_contrast),
                limit: n,
                detected,
                locations,
            },
            keypoints,
            descriptors,
        };
        Ok((set, unrounded))
    }
}

/// The cells of the coverage grid along each side of the image ([`coverage`]).
pub const COVERAGE_GRID: u32 = 8;
/// The report warns of low coverage when fewer than this share of the counted cells have a key
/// point ([`Coverage::low`]; Proposal).
pub const LOW_COVERAGE: f64 = 0.5;

/// How much of the valid image area has key points (sparse §5.2 "Checks": low coverage of an
/// image gives a warning that the user can see).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Coverage {
    /// The cells of the grid that count: at least half their pixels valid.
    pub cells: u32,
    /// Of those, the cells with at least one key point.
    pub covered: u32,
}

impl Coverage {
    /// Whether the report warns: fewer than [`LOW_COVERAGE`] of the counted cells covered. An
    /// image with no counted cell gives no warning here (the report of a photo with no valid key
    /// point covers it).
    pub fn low(&self) -> bool {
        self.cells > 0 && f64::from(self.covered) < LOW_COVERAGE * f64::from(self.cells)
    }
}

/// The coverage of key points (full-image pixels) over a `width` × `height` image on a grid of
/// [`COVERAGE_GRID`] × [`COVERAGE_GRID`] cells (pixel x of a w-pixel side in cell ⌊x · G ÷ w⌋). A
/// cell counts when at least half its pixels are valid (`mask`, of the image's size; none: all
/// valid); a key point is in the cell of the pixel under its centre.
pub fn coverage(keypoints: &[KeyPoint], width: u32, height: u32, mask: Option<&ValidMask>) -> Coverage {
    let g = COVERAGE_GRID as usize;
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 {
        return Coverage::default();
    }
    let cell = |v: usize, n: usize| v * g / n;
    let side = |n: usize| {
        let mut counts = vec![0u64; g];
        for v in 0..n {
            counts[cell(v, n)] += 1;
        }
        counts
    };
    let (columns, rows) = (side(w), side(h));
    let pixels = |c: usize| columns[c % g] * rows[c / g];
    let valid: Vec<u64> = match mask {
        None => (0..g * g).map(pixels).collect(),
        Some(m) => {
            let mut valid = vec![0u64; g * g];
            for y in 0..h {
                let row = cell(y, h) * g;
                for x in 0..w {
                    valid[row + cell(x, w)] += u64::from(m.get(x as u32, y as u32));
                }
            }
            valid
        }
    };
    let mut has = vec![false; g * g];
    for k in keypoints {
        has[cell(pixel_index(k.y, h), h) * g + cell(pixel_index(k.x, w), w)] = true;
    }
    let counted: Vec<bool> = (0..g * g).map(|c| pixels(c) > 0 && 2 * valid[c] >= pixels(c)).collect();
    let cells = counted.iter().filter(|c| **c).count() as u32;
    let covered = counted.iter().zip(&has).filter(|(c, k)| **c && **k).count() as u32;
    Coverage { cells, covered }
}

/// [`extract`] on the GPU ([`gpu`]): the same detector on the device, the limit on the CPU
/// before the descriptors, so descriptors are made for the kept key points only. The per-item
/// kernels run in passes of `pass_items` items ([`gpu::PASS_ITEMS`] by default); `cancel` is
/// checked between passes. `staged`: the image's samples staged before the hold
/// ([`gpu::stage`]), else they are written through the queue. Gives the feature set and the GPU
/// pass loop's totals. A mask acts as
/// in [`extract_with`] (its taint carried through the scale space on the device). The local
/// contrast option has no GPU form: an image with it runs on the CPU ([`extract_with`]), and
/// here it is refused ([`FeatureError::LocalContrastOnGpu`]), so it is never ignored.
#[allow(clippy::too_many_arguments)]
pub fn extract_gpu(
    runner: &Runner,
    image: &DecodedImage,
    staged: Option<gpu::Staged>,
    source: ContentHash,
    region: ContentHash,
    feature_limit: FeatureLimit,
    size: DetectionSize,
    options: &Options<'_>,
    pass_items: u64,
    cancel: &AtomicBool,
) -> Result<(FeatureSet, PassStats), FeatureError> {
    if options.local_contrast {
        return Err(FeatureError::LocalContrastOnGpu);
    }
    let excluded = acting_mask(options.mask, image)?;
    let detect = tracing::info_span!("detect", gpu = true).entered();
    let bands = grey::bands(image)?;
    let settings = sift::Settings { reduction: size.reduction(), ..sift::Settings::default() };
    let detected = gpu::Detected::run(runner, image, staged, excluded, bands, &settings, pass_items, cancel)?;
    drop(detect);
    let points: Vec<(f32, f32, f32)> = detected.points().map(|p| (p.x, p.y, p.response)).collect();
    let n = feature_limit.of(image.width, image.height);
    let kept = limit::select(&points, image.width, image.height, n);
    let describe = tracing::info_span!("describe", gpu = true, kept = kept.len()).entered();
    let (candidates, stats) = detected.describe(&settings, &kept)?;
    let colour = |x: f32, y: f32| grey::colour_at(image, x, y);
    let (keypoints, descriptors, locations) =
        sift::Detector::from_candidates(candidates).keep(&kept, &colour).ok_or(FeatureError::Size)?;
    drop(describe);
    let set = FeatureSet {
        header: FeatureHeader {
            source,
            region,
            width: image.width,
            height: image.height,
            method: method_with(size, excluded.is_some(), false),
            limit: n,
            detected: points.len() as u64,
            locations,
        },
        keypoints,
        descriptors,
    };
    Ok((set, stats))
}
