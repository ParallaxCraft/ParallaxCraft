//! The storage estimate of the depth layers (plans/fv/jobs.md §4.12 "Preflight", the depth
//! count; row M4-10: the full estimate of the selected variant until early release is measured).
//! The preflight of the dense stages adds it to the storage of the project root: pass A and the
//! filtered layer in variant A, pass A, pass B and the filtered layer in variant A+B.
//!
//! - The count sums the pixels of every planned depth view, the virtual views of a fisheye photo
//!   each with its own pixels (their overlap counted twice, D19), never one map per photo.
//! - It assumes no compression gain: the bytes of each layer's schema as stored uncompressed
//!   (`parallaxcraft_artifact::depth`), every sample valid, with the coarse levels of an estimate
//!   counted as a full pyramid (at most a third more than level 0) and those of a filtered map
//!   (depth alone) at most a third of its pixels. On `phone-28` at 1/2 (pxc-mg9v, main 3b5c991f,
//!   28 views of 3.05 MP) the estimates stored 3.73 bytes a pixel against 14.67 counted and the
//!   filtered maps 0.80 against 6.67 (13.33 before the count followed the schema versions 4 to 7
//!   of the filtered map): a third of the estimates' samples is valid and LZ4 and the tiles'
//!   residual coding pack the rest.
//! - It is the full estimate: early release frees pass A (and pass B) during the stage, but until
//!   that is measured the peak is taken as all layers at once.
//! - Before the view plan exists, [`provisional_view_pixels`] gives the pixels of one view per
//!   photo at the chosen size: a provisional value, checked again at stage planning.

use super::c05_depth::StagePlan;

/// The bytes of one pixel of a pass A or pass B estimate as stored: depth (`f32`), normal (two
/// `i16`), inlier bit set (`u16`), validity and view mask (one bit each), rounded up.
pub const ESTIMATE_PIXEL_BYTES: u64 = 11;
/// The bits of one pixel of level 0 of a filtered map as stored with no coding gain, every sample
/// valid: depth (the top 24 bits of a positive `f32`, a residual below `2^24`; a block of 64 values
/// at most 3 + 64 × 3 bytes, 24.4 bits a value), confidence (a residual of 9 bits, 9.4 with its
/// block's header), normal (two components of [`parallaxcraft_artifact::depth::NORMAL_BITS`]), the
/// view mask (one bit), and the tile's index and runs (0.05 bits for a tile of 4096 samples):
/// 44.8 bits, rounded up. A map with samples that are not valid stores fewer: a run of its
/// validity costs at most 13.4 bits, less than the 43.8 of the sample it stands for.
pub const MAP_PIXEL_BITS: u64 = 45;
/// The bits of one pixel of a coarser level of a filtered map: its depth alone (24.4 bits with its
/// block's header) and its tile's index and runs, rounded up.
pub const MAP_COARSE_PIXEL_BITS: u64 = 25;

/// The depth variant: which layers a run makes (the step setting `variant`; its words `a` and
/// `a_b`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DepthVariant {
    /// Pass A and the filter.
    #[default]
    #[serde(rename = "a")]
    A,
    /// Pass A, pass B and the filter.
    #[serde(rename = "a_b")]
    AB,
}

impl DepthVariant {
    /// The setting word.
    pub fn text(self) -> &'static str {
        self.method().text()
    }

    /// The variant of a setting word.
    pub fn parse(text: &str) -> Option<Self> {
        match parallaxcraft_mvs::Variant::parse(text)? {
            parallaxcraft_mvs::Variant::A => Some(DepthVariant::A),
            parallaxcraft_mvs::Variant::AB => Some(DepthVariant::AB),
        }
    }

    /// The method's variant.
    pub fn method(self) -> parallaxcraft_mvs::Variant {
        match self {
            DepthVariant::A => parallaxcraft_mvs::Variant::A,
            DepthVariant::AB => parallaxcraft_mvs::Variant::AB,
        }
    }

    /// The estimation layer the filter of the variant reads.
    pub fn layer(self) -> &'static str {
        match self {
            DepthVariant::A => "pass A",
            DepthVariant::AB => "pass B",
        }
    }

    pub(crate) fn is_a(&self) -> bool {
        *self == DepthVariant::A
    }
}

/// The bytes of each depth layer of a run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DepthStorage {
    pub pass_a: u64,
    pub pass_b: u64,
    pub filtered: u64,
}

impl DepthStorage {
    /// The layers of `variant` for views of these pixel counts.
    pub fn of(view_pixels: impl IntoIterator<Item = u64>, variant: DepthVariant) -> Self {
        let pixels: u64 = view_pixels.into_iter().fold(0, u64::saturating_add);
        // Level 0 and the pyramid above it: at most a third more.
        let pyramid = |bytes: u64| bytes.saturating_add(bytes.div_ceil(3));
        let estimate = pyramid(pixels.saturating_mul(ESTIMATE_PIXEL_BYTES));
        let bytes = |pixels: u64, bits: u64| pixels.saturating_mul(bits).div_ceil(8);
        Self {
            pass_a: estimate,
            pass_b: if variant == DepthVariant::AB { estimate } else { 0 },
            filtered: bytes(pixels, MAP_PIXEL_BITS)
                .saturating_add(bytes(pixels.div_ceil(3), MAP_COARSE_PIXEL_BITS)),
        }
    }

    /// The layers of `variant` for the views of a frozen stage plan.
    pub fn of_plan(plan: &StagePlan, variant: DepthVariant) -> Self {
        let pixels = plan.plan.views.iter().map(|v| u64::from(v.view.width) * u64::from(v.view.height));
        Self::of(pixels, variant)
    }

    /// The full estimate: every layer at once.
    pub fn total(&self) -> u64 {
        self.pass_a.saturating_add(self.pass_b).saturating_add(self.filtered)
    }
}

/// The pixels of one view of a photo of `width` × `height` at size level `level` (the side
/// halved `level` times, rounded up): the provisional count before the view plan exists.
pub fn provisional_view_pixels(width: u32, height: u32, level: u32) -> u64 {
    let side = |s: u32| u64::from(s).div_ceil(1u64 << level.min(31));
    side(width) * side(height)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The layers follow the variant (no pass B bytes in variant A, as many as pass A in A+B),
    /// and virtual views count each with its own pixels: three views of a fisheye photo count
    /// three times their pixels, not the photo's once. A wrong count lets a run start that the
    /// disk cannot hold.
    #[test]
    fn the_layers_follow_the_variant_and_count_every_view() {
        let a = DepthStorage::of([100, 100, 100], DepthVariant::A);
        let ab = DepthStorage::of([100, 100, 100], DepthVariant::AB);
        assert_eq!(a.pass_b, 0);
        assert_eq!(ab.pass_b, ab.pass_a);
        assert!(a.pass_a >= 300 * ESTIMATE_PIXEL_BYTES && a.pass_a <= 400 * ESTIMATE_PIXEL_BYTES);
        assert_eq!(ab.total() - a.total(), a.pass_a);
        let schema = (300 * MAP_PIXEL_BITS + 100 * MAP_COARSE_PIXEL_BITS) / 8;
        assert!(a.filtered >= schema && a.filtered <= schema + 2, "{}", a.filtered);
        assert_eq!(provisional_view_pixels(4032, 3024, 1), 2016 * 1512);
        assert_eq!(provisional_view_pixels(37, 29, 2), 10 * 8);
    }
}
