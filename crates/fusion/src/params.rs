//! The computation inputs of the point fusion kernel: the density setting and every start
//! value, with its source. A value here is a versioned input: a change of one changes
//! [`FusionParams::canonical`], and so the task keys; a change of a rule is a new [`KERNEL`]
//! version. The crate document lists the values with their reasons.

use std::collections::BTreeMap;

use parallaxcraft_types::canonical::format_es_number;

/// The id and version of the point fusion kernel: raise it when what it computes, or its
/// checks, change.
pub const KERNEL: &str = "fusion.cpu_points/7";

/// The smallest and largest density setting, percent.
pub const DENSITY_RANGE: (u32, u32) = (1, 400);
/// The default density (ours, D14.4): the cell is the mean axial footprint of the samples.
pub const DEFAULT_DENSITY: u32 = 100;
/// The most neighbours of one map in the second depth filter: every overlapping view of a set
/// of a hundred photos, a bounded cost per map in a larger one.
pub const DEFAULT_REFILTER_NEIGHBOURS: u32 = 100;
/// The largest cap on the images that check a cloud point (the support count is a `u8`).
pub const MAX_CHECK_IMAGES: u32 = 255;

/// The settings and start values of the point fusion. Lengths are in cells (the cloud cell
/// size), angles in degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FusionParams {
    /// The density, percent: the cell is the footprint ÷ √(density/100) (DP-035).
    pub density: u32,
    /// A sample joins a group when it lies within this distance of the seed's tangent plane,
    /// and the seed within it of the sample's (a bounded plane residual).
    pub group_plane: f64,
    /// A sample joins a group when its normal is within this angle of the seed's.
    pub group_normal_deg: f64,
    /// A sample gives nothing to a cell whose trilinear weight is below this.
    pub min_trilinear: f64,
    /// The radius of a cloud point in the support test: the tolerance of the geometric
    /// evidence test at the cloud's resolution.
    pub support_radius: f64,
    /// Two groups are compatible for thinning only when each lies within this distance of the
    /// other's tangent plane.
    pub thin_band: f64,
    /// ... and their offset along the surface is at most this (the sampling footprint).
    pub thin_tangent: f64,
    /// ... and their normals are within this angle.
    pub thin_normal_deg: f64,
    /// The rounds of the thinning (2 to [`crate::lattice::HALO`]): each round decides the groups
    /// whose compatible groups of higher priority are decided, so more rounds follow longer
    /// chains of them; two rounds are the winners and their direct removals.
    pub thin_rounds: u32,
    /// The most valid samples that one fusion task holds (about 32 bytes each).
    pub max_samples: u64,
    /// The most cells along one axis of the work volume.
    pub max_cells_per_axis: u64,
    /// Colour the points (step 5). Off (the C6 step setting `colours = off`): the photos are
    /// not read and the points have no colour.
    pub colours: bool,
    /// The most physical images that check one cloud point (the C6 step setting
    /// `max_check_images`, 1 to 255; `None`: no cap, every image of the group). Under a cap a
    /// group keeps the images with the largest sample weight (trilinear weight × hole weight
    /// of the image's sample nearest to the node; ties: the lower image index). Only those are
    /// tested and give colour, so the support count is at most the cap.
    pub max_check_images: Option<u32>,
    /// The radius of a cloud point in the evidence test of the consensus position (step 6): its
    /// window along the ray is the depth stage's agreement factor × this.
    pub refine_radius: f64,
    /// A lookup whose sample radius is above this × its spread holds a neighbour across a depth
    /// edge: it gives no term to the consensus position.
    pub refine_edge_ratio: f64,
    /// The second depth filter ([`crate::refilter`]; on, and off only through the C6 stage's
    /// internal control `refilter` for measuring, never a setting): every map checked again
    /// against its neighbours before the fusion.
    pub refilter: bool,
    /// The most neighbours of one map in the second depth filter.
    pub refilter_neighbours: u32,
    /// The see-through vote (step 7; on, and off only through the C6 stage's internal control
    /// `see_through` for measuring, never a setting): a point that too many images look past is
    /// dropped.
    pub see_through: bool,
    /// An image agrees with a point when its depth there is within this many of its pixel
    /// footprints of the point's.
    pub see_agree: f64,
    /// An image sees through a point when its depth there is more than this many footprints
    /// behind the point.
    pub see_behind: f64,
    /// A point that images see through stays only when those that agree are more than this × them.
    pub see_ratio: f64,
    /// A point that at least this many images agree with stays, whatever the images that see
    /// through it: the vote guards against a few images that agree on a wrong depth.
    pub see_keep: u32,
    /// A point of one image's group that at least this many images agree with, more than
    /// [`Self::see_ratio`] × those that see through it, counts as supported by two: a surface
    /// that its images see a little apart falls into groups of one image even where many of them
    /// agree on its depth.
    pub see_support: u32,
    /// How the vote measures the gap between a point and an image's depth: along the point's
    /// normal (`Normal`, the method) or along the image's depth axis (`Depth`, the first rule,
    /// kept for trials only). In footprints either way.
    pub see_gap: SeeGap,
    /// Under [`SeeGap::Normal`], the least cosine between a ray and the point's normal that the
    /// gap takes: a ray along the surface still sees a gap of this × its depth gap.
    pub see_cos_floor: f64,
}

/// How the see-through vote measures the gap between a point and an image's depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeeGap {
    /// The distance along the point's normal: an image that sees the surface at a slant reads
    /// a small offset of the point from its surface as a long gap along its ray, and would see
    /// through a point that lies on the surface.
    Normal,
    /// The depth gap along the image's axis, as the vote was first written.
    Depth,
}

impl SeeGap {
    /// The setting's text.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Depth => "depth",
        }
    }

    /// The setting from its text.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "normal" => Some(Self::Normal),
            "depth" => Some(Self::Depth),
            _ => None,
        }
    }
}

impl Default for FusionParams {
    fn default() -> Self {
        Self {
            density: DEFAULT_DENSITY,
            group_plane: 1.5,
            group_normal_deg: 30.0,
            min_trilinear: 0.01,
            support_radius: 1.0,
            thin_band: 1.5,
            thin_tangent: 0.75,
            thin_normal_deg: 45.0,
            thin_rounds: crate::lattice::HALO as u32,
            max_samples: 120_000_000,
            max_cells_per_axis: 1 << 20,
            colours: true,
            max_check_images: None,
            refine_radius: 2.5,
            refine_edge_ratio: 1.5,
            refilter: true,
            refilter_neighbours: DEFAULT_REFILTER_NEIGHBOURS,
            see_through: true,
            see_agree: 1.5,
            see_behind: 1.5,
            see_ratio: 3.0,
            see_keep: 16,
            see_support: 10,
            see_gap: SeeGap::Normal,
            see_cos_floor: 0.1,
        }
    }
}

impl FusionParams {
    /// The default start values with a density setting.
    pub fn with_density(density: u32) -> Self {
        Self { density, ..Self::default() }
    }

    /// The checks of the values.
    pub fn check(&self) -> Result<(), String> {
        if !(DENSITY_RANGE.0..=DENSITY_RANGE.1).contains(&self.density) {
            return Err(format!(
                "the density {} is not in {} to {}",
                self.density, DENSITY_RANGE.0, DENSITY_RANGE.1
            ));
        }
        let positive =
            [self.group_plane, self.support_radius, self.thin_band, self.thin_tangent, self.refine_radius];
        if positive.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err("a tolerance is not finite and positive".into());
        }
        let angles = [self.group_normal_deg, self.thin_normal_deg];
        if angles.iter().any(|a| !(a.is_finite() && *a > 0.0 && *a < 90.0)) {
            return Err("an angle is not in (0°, 90°)".into());
        }
        if !(self.refine_edge_ratio.is_finite() && self.refine_edge_ratio >= 1.0) {
            return Err("the edge ratio of the consensus position is not finite and at least 1".into());
        }
        if !(self.min_trilinear.is_finite() && (0.0..1.0).contains(&self.min_trilinear)) {
            return Err("the least trilinear weight is not in [0, 1)".into());
        }
        if !(2..=crate::lattice::HALO as u32).contains(&self.thin_rounds) {
            return Err(format!(
                "the thinning rounds {} are not in 2 to {}",
                self.thin_rounds,
                crate::lattice::HALO
            ));
        }
        if self.max_check_images.is_some_and(|m| !(1..=MAX_CHECK_IMAGES).contains(&m)) {
            return Err(format!(
                "the cap on the images that check a point is not in 1 to {MAX_CHECK_IMAGES}"
            ));
        }
        if self.refilter_neighbours == 0 {
            return Err("the second depth filter has no neighbours".into());
        }
        let see = [self.see_agree, self.see_behind, self.see_ratio];
        if see.iter().any(|v| !(v.is_finite() && *v > 0.0)) || self.see_behind < self.see_agree {
            return Err("the see-through vote needs positive values, behind at least agree".into());
        }
        if self.see_keep < 2 || self.see_support < 2 {
            return Err(
                "the see-through vote keeps or supports a point only when at least 2 images agree".into()
            );
        }
        if !(self.see_cos_floor.is_finite() && self.see_cos_floor > 0.0 && self.see_cos_floor <= 1.0) {
            return Err("the least cosine of the see-through vote is not in (0, 1]".into());
        }
        if self.max_samples == 0 || self.max_cells_per_axis == 0 {
            return Err("a resource limit is zero".into());
        }
        Ok(())
    }

    /// The parameters in canonical text, the form that keys and headers hold: every value
    /// written out, with the kernel. `colours` is written only when off, and
    /// `max_check_images` only when set, so a cloud made with the defaults keeps the keys it
    /// had before the settings existed.
    pub fn canonical(&self) -> BTreeMap<String, String> {
        let num = |v: f64| format_es_number(v).unwrap_or_else(|_| "NaN".into());
        let mut m = BTreeMap::new();
        m.insert("kernel".into(), KERNEL.into());
        m.insert("density".into(), self.density.to_string());
        m.insert("group_plane".into(), num(self.group_plane));
        m.insert("group_normal_deg".into(), num(self.group_normal_deg));
        m.insert("min_trilinear".into(), num(self.min_trilinear));
        m.insert("support_radius".into(), num(self.support_radius));
        m.insert("thin_band".into(), num(self.thin_band));
        m.insert("thin_tangent".into(), num(self.thin_tangent));
        m.insert("thin_normal_deg".into(), num(self.thin_normal_deg));
        m.insert("thin_rounds".into(), self.thin_rounds.to_string());
        m.insert("refine_radius".into(), num(self.refine_radius));
        m.insert("refine_edge_ratio".into(), num(self.refine_edge_ratio));
        m.insert("max_samples".into(), self.max_samples.to_string());
        m.insert("max_cells_per_axis".into(), self.max_cells_per_axis.to_string());
        if !self.colours {
            m.insert("colours".into(), "off".into());
        }
        if let Some(cap) = self.max_check_images {
            m.insert("max_check_images".into(), cap.to_string());
        }
        if self.refilter {
            m.insert("refilter".into(), "on".into());
            m.insert("refilter_neighbours".into(), self.refilter_neighbours.to_string());
        }
        if self.see_through {
            m.insert("see_through".into(), "on".into());
            m.insert("see_agree".into(), num(self.see_agree));
            m.insert("see_behind".into(), num(self.see_behind));
            m.insert("see_ratio".into(), num(self.see_ratio));
            m.insert("see_keep".into(), self.see_keep.to_string());
            m.insert("see_support".into(), self.see_support.to_string());
            m.insert("see_gap".into(), self.see_gap.as_str().into());
            if self.see_gap == SeeGap::Normal {
                m.insert("see_cos_floor".into(), num(self.see_cos_floor));
            }
        }
        m
    }
}
