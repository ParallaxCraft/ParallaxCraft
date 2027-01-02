//! Fixture manifests (plans/plan.md §8.7 rule 1; plans/fv/evaluation.md §8.3 "Manifest
//! fields"): one small committed file per fixture, `tests/fixtures/<name>.toml`. There are no
//! other sheets.
//!
//! A manifest keeps three things apart: the reconstruction inputs (`[input]`, the only part the
//! pipeline gets), the independent truth (`[truth]`), and the reference comparison artifacts
//! (`comparison`). Truth and comparison paths may not lie inside the input folder, so the
//! pipeline view cannot hold them.
//!
//! Thresholds are committed here before the run they judge (rule 2). A measure with no entry in
//! `thresholds` has no bar (D23) and is reported, never passed.

use std::collections::BTreeMap;
use std::path::{Component, Path};

use serde::{Deserialize, Serialize};

/// The manifest schema this reader knows.
pub const MANIFEST_SCHEMA: u32 = 1;

/// The folder of the manifests, relative to the repository root.
pub const MANIFEST_DIR: &str = "tests/fixtures";

/// A fixture manifest.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub schema: u32,
    /// The fixture name; the same as the file stem.
    pub name: String,
    /// The fixture folder, relative to the repository root; for a downloaded set, to the
    /// datasets folder ([`crate::fixture::datasets_dir`]).
    pub root: String,
    pub licence: String,
    /// Where the data comes from and which tool made it (also in `ATTRIBUTION.md`).
    pub origin: String,
    /// Whether the fixture was used to choose a method, setting, or default (plan §8.7 rule 2):
    /// after such use its checks are acceptance checks, not held-out checks.
    pub used_for_tuning: bool,
    /// A public set that is not committed: `xtask/datasets.py` fetches it. Its checksum list
    /// lies beside the manifests.
    #[serde(default)]
    pub download: Option<Download>,
    /// What the truth of a downloaded set can and cannot carry, per measure, written before
    /// any run of ours (E §8.4).
    #[serde(default)]
    pub qualification: Vec<Qualification>,
    pub checksums: Checksums,
    pub input: Input,
    /// The start values that the metadata of the inputs gives, when they are known to differ
    /// from the truth.
    #[serde(default)]
    pub start: Option<Start>,
    pub truth: TruthSpec,
    /// The datum the gates verify and the permitted fit. None when the fixture has no truth.
    #[serde(default)]
    pub alignment: Option<AlignmentSpec>,
    /// The fixed rules of the dense and surface measure (E §8.4 "Dense and surface"). None when
    /// the fixture has no geometry truth.
    #[serde(default)]
    pub geometry: Option<GeometrySpec>,
    /// The fixed rules of the depth measure (E §8.4 "Depth maps"); its evaluation volume is that
    /// of `geometry`. None when the fixture has no depth truth.
    #[serde(default)]
    pub depth: Option<DepthSpec>,
    /// The fixed evaluation grid and rules of the plan-view orthomosaic measure (E §8.4
    /// "Plan-view orthomosaic"). None when the fixture has no plan-view truth.
    #[serde(default)]
    pub orthomosaic: Option<OrthoSpec>,
    /// The fixed rules of the orientation measure (E §8.4 "Orientation"): the expected outcome and
    /// components, the tie rule, the held-out observations. None: one expected component of
    /// every eligible image, a valid outcome, no held-out observations.
    #[serde(default)]
    pub orientation: Option<OrientationSpec>,
    /// The fixed rules of the camera-model measure (E §8.4 "Calibration"). None when the
    /// fixture has no calibration target.
    #[serde(default)]
    pub camera_model: Option<CameraModelSpec>,
    /// The processing profiles that have thresholds of their own (E §8.4: a run is judged only
    /// by the thresholds of its own profile). The shipped defaults are the profile `default`,
    /// always there, never listed.
    #[serde(default, rename = "profile")]
    pub profiles: Vec<Profile>,
    /// Reference comparison artifacts (for example the reference app's products), relative to `root`:
    /// for the evaluator only, and comparison values only, never truth.
    #[serde(default)]
    pub comparison: Vec<String>,
    /// Functional conditions of a gate, frozen here before the run (for example the C3
    /// condition on `phone-28`, plans/fv/evaluation.md §8.3).
    #[serde(default)]
    pub conditions: Vec<Condition>,
    /// Thresholds by measure value id (`<case>.<value>`), committed before the run.
    #[serde(default)]
    pub thresholds: BTreeMap<String, Threshold>,
    pub budget: Budget,
}

/// Where a public set comes from: files below `base`, or members of the split zip `parts`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Download {
    pub version: String,
    /// The page of the source.
    pub page: String,
    /// The size of the fetched files, for the free-space check.
    pub bytes: u64,
    #[serde(default)]
    pub base: Option<String>,
    #[serde(default)]
    pub parts: Vec<String>,
    /// The folder of the set inside the zip.
    #[serde(default)]
    pub member_prefix: Option<String>,
    /// Zip members that are never pinned.
    #[serde(default)]
    pub skip_suffixes: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Qualification {
    pub measure: String,
    pub state: Qualified,
    /// The truth files and how the evaluation domain comes from them.
    pub truth: String,
    /// The largest truth uncertainty the claim allows, with its unit and meaning.
    pub max_uncertainty: String,
    pub note: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Qualified {
    Qualified,
    NotQualified,
    /// Not decided: the note says what is missing. Not a gate until it is.
    Open,
}

/// The checksum list of the fixture.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Checksums {
    /// The list file, relative to `root`, in the `sha256sum` form (`<hex>  <path>`).
    pub file: String,
    pub algorithm: HashAlgorithm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HashAlgorithm {
    Sha256,
    Blake3,
}

/// The reconstruction inputs: what the pipeline gets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    /// The input folder, relative to `root`.
    pub photos: String,
    /// The exact image variant.
    pub variant: String,
    /// The usable source region: a folder of masks relative to `root`, or none (the whole
    /// image).
    #[serde(default)]
    pub masks: Option<String>,
    /// The name of a photo's mask in `masks`, with `{filename}` (the photo's file name without
    /// its extension); none: [`crate::nightly::FIXTURE_MASK_PATTERN`], the synthetic scenes' name.
    #[serde(default)]
    pub mask_pattern: Option<String>,
    /// The sensor setup the user gives: the camera model of the set's one sensor (`frame` or
    /// `fisheye`), set by a `set_sensor` step before the computation; none: the model ingest
    /// gives it.
    #[serde(default)]
    pub camera_model: Option<String>,
    /// Files in the input folder (relative to it) that are not eligible images, with the
    /// reason. Every other image file of the checksum list under the input folder is eligible.
    #[serde(default)]
    pub not_eligible: Vec<NotEligible>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NotEligible {
    pub path: String,
    pub reason: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Start {
    /// The focal length in pixels that the metadata gives.
    pub focal_px_from_metadata: f64,
    pub note: String,
}

/// The truth of the fixture, for the evaluator only.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TruthSpec {
    pub provenance: Provenance,
    /// What the truth can show (plan §8.7 rule 6).
    pub uncertainty: String,
    /// The truth file, relative to `root`.
    #[serde(default)]
    pub file: Option<String>,
    #[serde(default)]
    pub format: Option<TruthFormat>,
    /// `marker,photo,u,v` in the convention of `format`.
    #[serde(default)]
    pub marker_projections: Option<String>,
    /// `marker_a,marker_b,distance_m`.
    #[serde(default)]
    pub scale_bars: Option<String>,
    /// Units, coordinate frame, and the images and regions covered; required of a downloaded
    /// set with truth.
    #[serde(default)]
    pub units: Option<String>,
    #[serde(default)]
    pub frame: Option<String>,
    #[serde(default)]
    pub coverage: Option<String>,
}

/// How the truth was obtained (plan §8.7 rule 1). Rendered-scene accuracy and independent
/// physical accuracy are separate claims.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Provenance {
    Analytic,
    Rendered,
    Physical,
    Reconstructed,
    /// No truth: completion and resource use only, never metric accuracy.
    None,
}

/// The form of a truth file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TruthFormat {
    /// `synthetic-ring24`: a camera list with `center` and the camera-to-world `R` whose
    /// columns are right, down, forward; pixel (0, 0) is the corner of the first pixel.
    Ring24,
    /// The other frozen sets: cameras by label with `local`, `right`, `up`, `forward`; targets
    /// with `local`; pixel (0, 0) is the corner of the first pixel.
    LocalAxes,
    /// Our own generator: already in the conventions of plan §3.8 ([`crate::truth::SynthTruth`]).
    Synth,
    /// A checkerboard of known geometry and its corners measured in the photos
    /// ([`crate::board::BoardCorners`]): no camera truth.
    Checkerboard,
    /// BlendedMVS: `cams/*_cam.txt` and rendered PFM depth maps (the truth `file` is their folder).
    BlendedMvs,
    /// A survey: a scan point cloud and control point coordinates. No reader yet (M4-09).
    SurveyScan,
}

/// The datum that the gate verifies and the permitted fit (plan §8.7 rule 4).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AlignmentSpec {
    pub datum: Datum,
    pub fit: FitFamily,
    /// The required anchor cameras: a missing one fails the alignment; another missing camera
    /// only lowers the oriented share (E §8.4).
    #[serde(default)]
    pub anchors: Vec<String>,
    /// The fit fails when σ2 + d·σ3 of the rotation sum is below this (E §8.4).
    pub conditioning_limit: f64,
    /// The fewest fixed alignment cameras.
    pub min_cameras: usize,
}

/// The fixed rules of the dense and surface measure ([`crate::surface`]), in the evaluation
/// frame (the truth world frame, its units).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeometrySpec {
    /// The evaluation volume: an axis-aligned box.
    pub volume_min: [f64; 3],
    pub volume_max: [f64; 3],
    /// The distance of accuracy and completeness.
    pub distance: f64,
    /// Samples per unit area, of the result and of the truth: their spacing is at most a quarter
    /// of the distance.
    pub density: f64,
    pub seed: u64,
    /// The truth cameras of eligible images that must see a truth sample for it to be in the
    /// known surface.
    pub min_views: usize,
    /// The cell side of the grid that reduces a point cloud to one point per occupied cell (E
    /// §8.4: at most a quarter of the smaller of the distance and the smallest error the measure
    /// must show). None: no cloud measure.
    #[serde(default)]
    pub cloud_cell: Option<f64>,
    /// A corner of that grid; default `volume_min`.
    #[serde(default)]
    pub cloud_origin: Option<[f64; 3]>,
}

/// The fixed rules of the depth measure ([`crate::depth`]), in the evaluation frame. The
/// evaluation views are the truth cameras of the eligible images at `level` of their photos.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DepthSpec {
    /// The evaluation level: the pixel grid of each view is its photo's at `1/2^level`.
    pub level: u32,
    /// The relative depth jump past which two adjacent samples are not joined (set before the
    /// run, never from the error against truth).
    pub jump: f64,
    /// The relative error limit of a correct depth.
    pub error_limit: f64,
    /// The uncertainty of the known surface: known empty space ends this far (in z of the view)
    /// in front of it.
    pub margin: f64,
    /// The required regions, each judged by its own thresholds (`depth.<name>.<value>`).
    #[serde(default, rename = "region")]
    pub regions: Vec<DepthRegion>,
}

/// A required region of the depth measure: the evaluation pixels whose ray makes a field angle
/// with the camera axis in `[min_deg, max_deg)` (the outer field of a fisheye: from 90°) and,
/// with `bounds` (the lower and upper corner of a box in the evaluation frame), whose known
/// surface point lies in that box (a thin part of the scene).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DepthRegion {
    pub name: String,
    #[serde(default)]
    pub min_deg: f64,
    #[serde(default = "full_turn")]
    pub max_deg: f64,
    #[serde(default)]
    pub bounds: Option<[[f64; 3]; 2]>,
}

fn full_turn() -> f64 {
    180.0
}

/// The fixed evaluation grid and rules of the plan-view orthomosaic measure ([`crate::ortho`]),
/// in the evaluation frame (the truth world frame, its units). The projection is straight down
/// the world z axis; the raster columns go along +x and its rows along −y, as the product's own
/// raster goes along its model axes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrthoSpec {
    /// The world (x, y) of the outer corner of the first pixel (its upper left).
    pub corner: [f64; 2],
    /// The pixel spacing, in world units.
    pub pixel: f64,
    pub width: u32,
    pub height: u32,
    /// Point samples along each side of a pixel of the ideal image (its value is their mean).
    pub supersample: u32,
    /// The truth cameras of eligible images that must see a point (in the image, not hidden by
    /// the scene) for its pixel to be valid truth.
    pub min_views: usize,
    /// The colour signal that both images are compared in.
    pub signal: Signal,
    /// How our mosaic is sampled at the mapped pixel centres.
    pub resampling: Resampling,
    /// Tile side, in evaluation pixels.
    pub tile: u32,
    /// The search window: offsets from −window to +window pixels along each axis.
    pub window: i32,
    /// The minimum share of a tile's eligible truth pixels with an observed output pixel.
    pub min_share: f64,
    /// The minimum standard deviation of the ideal signal on a tile's eligible truth pixels.
    pub min_texture: f64,
    /// A second correlation peak within this of the best makes a tile ambiguous.
    pub ambiguity: f64,
    /// The tile-shift tolerance of the correct-tile share, in evaluation pixels.
    pub tolerance: f64,
    /// The largest angle, in degrees, between the projection direction of our mosaic and the
    /// mapped direction; a larger one fails the measure.
    pub angular_tolerance_deg: f64,
}

/// A colour signal of the comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Signal {
    /// 0.299 R + 0.587 G + 0.114 B of the stored values (0 to 1).
    Luma601,
}

/// A resampling rule of the mosaic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Resampling {
    /// Bilinear on the four nearest pixel centres; all four must be observed.
    Bilinear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Datum {
    /// Fully free: one similarity fit.
    Free,
    /// Only the scale is fixed: a rigid fit.
    ScaleFixed,
    /// Fixed in the evaluation frame: no fit.
    Fixed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitFamily {
    Similarity,
    Rigid,
    None,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Condition {
    pub id: String,
    /// The stage package (`c03`).
    pub stage: String,
    pub text: String,
}

/// The expected outcome of a run (plans/fv/evaluation.md §8.3 "Hard-case manifests").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// A valid reconstruction of the expected components.
    #[default]
    Valid,
    /// The stated components recovered, the unresolved part reported.
    Partial,
    /// No 3D reconstruction with translation (a rotation-only result or a refusal).
    Refusal,
    /// The camera model of the run does not project the lens: an orientation that says so, or a
    /// refusal (plans/fv/sparse.md §5.1 "Frame or fisheye for wide lenses").
    UnfitModel,
}

/// The fixed rules of the orientation measure ([`crate::orientation`]).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrientationSpec {
    #[serde(default)]
    pub outcome: Outcome,
    /// The expected components, by image label (the photo's file stem); empty: one component
    /// of every eligible image.
    #[serde(default)]
    pub components: Vec<Vec<String>>,
    #[serde(default)]
    pub tie_rule: crate::orientation::TieRule,
    /// The calibration terms that the fixture does not make observable (`f`, `cx`, …): no
    /// focal error where `f` is one, and a run may not report them as estimated.
    #[serde(default)]
    pub unobservable_terms: Vec<String>,
    #[serde(default)]
    pub heldout: Option<HeldOutSpec>,
}

/// Where the held-out observations come from: known points and their true pixels in a grid
/// of each eligible camera, from the image centre to the edge of its usable region.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeldOutSpec {
    pub source: HeldOutSource,
    /// Columns and rows of the pixel grid of each camera.
    pub grid: [u32; 2],
    /// The noise of the true pixels, in pixels (0: exact).
    pub noise_px: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeldOutSource {
    /// The rays of the grid pixels meet the analytic scene of the truth file.
    AnalyticScene,
    /// The grid pixels lifted by the truth depth maps (z along the camera axis).
    DepthMaps,
}

/// The fixed rules of the camera-model measure ([`crate::camera_model`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraModelSpec {
    /// The spacing of the fixed source pixels, in pixels.
    pub grid_px: f64,
    /// The terms with one definition in both models that the fixture makes observable
    /// (`f`, `cx`, `cy`).
    pub observable: Vec<String>,
    #[serde(default)]
    pub regions: Vec<crate::camera_model::PixelRegion>,
    /// The valid region of an estimate of the other model family (a frame model of a wide
    /// fisheye lens), as a radius around the image centre in pixels: where that family can
    /// represent the true lens. Set from the true lens, never from an estimate; `None`: the whole
    /// usable source region.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub other_family_radius_px: Option<f64>,
}

/// A processing profile: the step parameters that differ from the shipped defaults.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub name: String,
    /// What the profile is for.
    pub note: String,
    /// Step parameters by step kind (`match`, `orient`), merged over the step's own.
    pub steps: BTreeMap<String, toml::Table>,
}

/// The name of the shipped default profile.
pub const DEFAULT_PROFILE: &str = "default";

/// The threshold id of value `name` of case `case` in `profile`: `<case>.<name>` for the
/// default profile, `<case>@<profile>.<name>` for another.
pub fn threshold_id(case: &str, profile: &str, name: &str) -> String {
    if profile == DEFAULT_PROFILE { format!("{case}.{name}") } else { format!("{case}@{profile}.{name}") }
}

/// A bar: a value passes when it is at most `max` or at least `min`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Threshold {
    #[serde(default)]
    pub max: Option<f64>,
    #[serde(default)]
    pub min: Option<f64>,
    /// Where the number comes from (a target of plans/fv/evaluation.md §8.4, a gate of plan
    /// §8.10).
    pub source: String,
}

/// The run budget (plan §8.6 rule 4).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    pub machine: String,
    pub hours: f64,
}

/// A manifest that cannot be used.
#[derive(Debug, thiserror::Error)]
pub enum ManifestError {
    #[error("{path}: {source}")]
    Io { path: String, source: std::io::Error },
    #[error("{path}: {message}")]
    Parse { path: String, message: String },
    #[error("{name}: {message}")]
    Invalid { name: String, message: String },
}

impl Manifest {
    /// Parses and checks a manifest. `stem` is the file stem it was read from.
    pub fn parse(text: &str, stem: &str) -> Result<Self, ManifestError> {
        let manifest: Manifest = toml::from_str(text).map_err(|e| ManifestError::Parse {
            path: format!("{stem}.toml"),
            message: e.message().to_string(),
        })?;
        manifest.check(stem)?;
        Ok(manifest)
    }

    fn invalid(&self, message: impl Into<String>) -> ManifestError {
        ManifestError::Invalid { name: self.name.clone(), message: message.into() }
    }

    fn check(&self, stem: &str) -> Result<(), ManifestError> {
        if self.schema != MANIFEST_SCHEMA {
            return Err(self.invalid(format!("schema {} (this reader knows {MANIFEST_SCHEMA})", self.schema)));
        }
        if self.name != stem {
            return Err(self.invalid(format!("the name differs from the file name {stem}.toml")));
        }
        let mut paths = vec![("root", self.root.as_str()), ("input.photos", self.input.photos.as_str())];
        paths.push(("checksums.file", &self.checksums.file));
        paths.extend(self.input.masks.as_deref().map(|p| ("input.masks", p)));
        let truth = self.truth_paths();
        paths.extend(truth.iter().map(|p| ("truth", *p)));
        paths.extend(self.comparison.iter().map(|p| ("comparison", p.as_str())));
        paths.extend(self.input.not_eligible.iter().map(|n| ("input.not_eligible", n.path.as_str())));
        for (field, path) in paths {
            if !is_plain_relative(path) {
                return Err(self.invalid(format!("{field} = {path:?} is not a plain relative path")));
            }
        }
        // The pipeline view is the input folder: no truth and no comparison artifact in it.
        let photos = Path::new(&self.input.photos);
        for path in truth.iter().copied().chain(self.comparison.iter().map(String::as_str)) {
            if Path::new(path).starts_with(photos) || photos.starts_with(path) {
                return Err(self
                    .invalid(format!("{path} is inside the input folder: truth would reach the pipeline")));
            }
        }
        match (self.truth.provenance, &self.truth.file, &self.truth.format) {
            (Provenance::None, None, None) => {}
            (Provenance::None, _, _) => return Err(self.invalid("provenance none with a truth file")),
            (_, Some(_), Some(_)) => {}
            _ => return Err(self.invalid("truth needs both a file and a format")),
        }
        if let Some(d) = &self.download {
            if d.base.is_some() != d.parts.is_empty() {
                return Err(self.invalid("a download needs either base or parts"));
            }
            let stated = [&self.truth.units, &self.truth.frame, &self.truth.coverage];
            if self.truth.provenance != Provenance::None
                && (stated.iter().any(|s| s.is_none()) || self.qualification.is_empty())
            {
                return Err(self.invalid(
                    "a downloaded set with truth needs its units, frame, coverage and qualification",
                ));
            }
        }
        if let Some(a) = &self.alignment {
            let consistent = matches!(
                (a.datum, a.fit),
                (Datum::Free, FitFamily::Similarity)
                    | (Datum::ScaleFixed, FitFamily::Rigid)
                    | (Datum::Fixed, FitFamily::None)
            );
            if !consistent {
                return Err(self.invalid(format!("datum {:?} does not permit the fit {:?}", a.datum, a.fit)));
            }
            if !(a.conditioning_limit.is_finite() && a.conditioning_limit > 0.0) || a.min_cameras < 2 {
                return Err(
                    self.invalid("alignment needs a positive conditioning limit and at least 2 cameras")
                );
            }
            if self.truth.provenance == Provenance::None {
                return Err(self.invalid("an alignment needs truth"));
            }
        }
        for (id, t) in &self.thresholds {
            let finite = |v: Option<f64>| v.is_none_or(f64::is_finite);
            if (t.max.is_none() && t.min.is_none()) || !finite(t.max) || !finite(t.min) {
                return Err(self.invalid(format!("threshold {id} needs a finite max or min")));
            }
            // A threshold of a named profile needs that profile: else no run ever meets it.
            if let Some(profile) =
                id.split_once('@').and_then(|(_, rest)| rest.split_once('.')).map(|(p, _)| p)
                && !self.profiles.iter().any(|p| p.name == profile)
            {
                return Err(
                    self.invalid(format!("threshold {id} names the profile {profile}, which is not listed"))
                );
            }
        }
        let mut names = std::collections::BTreeSet::new();
        for p in &self.profiles {
            if p.name == DEFAULT_PROFILE || p.name.contains(['.', '@']) || !names.insert(p.name.as_str()) {
                return Err(self.invalid(format!("profile {:?}: a second or reserved name", p.name)));
            }
        }
        if let Some(o) = &self.orientation {
            let mut seen = std::collections::BTreeSet::new();
            if o.components.iter().flatten().any(|l| !seen.insert(l.as_str())) {
                return Err(self.invalid("an image in two expected components"));
            }
            if o.heldout
                .as_ref()
                .is_some_and(|h| h.grid[0] < 2 || h.grid[1] < 2 || h.noise_px.is_nan() || h.noise_px < 0.0)
            {
                return Err(
                    self.invalid("held-out observations need a grid of at least 2 × 2 and a noise ≥ 0")
                );
            }
        }
        if let Some(c) = &self.camera_model
            && !(c.grid_px.is_finite()
                && c.grid_px >= 1.0
                && c.other_family_radius_px.is_none_or(|r| r.is_finite() && r > c.grid_px))
        {
            return Err(self.invalid(
                "camera_model needs a grid spacing of at least one pixel, and a valid radius above it",
            ));
        }
        if let Some(o) = &self.orthomosaic {
            let positive = |v: f64| v.is_finite() && v > 0.0;
            let usable = o.corner.iter().all(|v| v.is_finite())
                && positive(o.pixel)
                && o.width > 0
                && o.height > 0
                && o.supersample > 0
                && o.min_views > 0
                && o.tile > 0
                && o.window > 0
                && (0.0..=1.0).contains(&o.min_share)
                && o.min_texture >= 0.0
                && o.ambiguity >= 0.0
                && positive(o.tolerance)
                && f64::from(o.window) > o.tolerance
                && positive(o.angular_tolerance_deg);
            if !usable {
                return Err(self.invalid(
                    "orthomosaic needs a finite grid, positive sizes, a share in 0..1, and a window wider than the tolerance",
                ));
            }
            if self.truth.provenance != Provenance::Rendered || self.alignment.is_none() {
                return Err(self.invalid("an orthomosaic measure needs a rendered truth and an alignment"));
            }
        }
        if !(self.budget.hours.is_finite() && self.budget.hours > 0.0) {
            return Err(self.invalid("the budget needs positive hours"));
        }
        Ok(())
    }

    /// The truth files, relative to `root`.
    pub fn truth_paths(&self) -> Vec<&str> {
        [&self.truth.file, &self.truth.marker_projections, &self.truth.scale_bars]
            .into_iter()
            .filter_map(|p| p.as_deref())
            .collect()
    }
}

/// A relative path with only normal components (no `..`, no root, no `.`).
fn is_plain_relative(path: &str) -> bool {
    let p = Path::new(path);
    !path.is_empty() && !path.contains('\\') && p.components().all(|c| matches!(c, Component::Normal(_)))
}

/// Reads every manifest of `<repo>/tests/fixtures`, in name order.
pub fn load_all(repo: &Path) -> Result<Vec<Manifest>, ManifestError> {
    let dir = repo.join(MANIFEST_DIR);
    let io = |e: std::io::Error| ManifestError::Io { path: dir.display().to_string(), source: e };
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .map_err(io)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "toml"))
        .collect();
    names.sort();
    names.iter().map(|p| load(p)).collect()
}

/// Reads one manifest file.
pub fn load(path: &Path) -> Result<Manifest, ManifestError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| ManifestError::Io { path: path.display().to_string(), source: e })?;
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
    Manifest::parse(&text, stem)
}

/// Reads the manifest `<repo>/tests/fixtures/<name>.toml`.
pub fn load_named(repo: &Path, name: &str) -> Result<Manifest, ManifestError> {
    load(&repo.join(MANIFEST_DIR).join(format!("{name}.toml")))
}
