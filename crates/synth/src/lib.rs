#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! Synthetic scenes with exact truth, v1 (plans/fv/evaluation.md §8.3; row M1-11, generator
//! part). A dev crate, run through `cargo xtask synth`; no production crate depends on it.
//!
//! The scenes are listed in [`catalog`]: the object, plane, aerial and corridor families, the
//! hard cases, the fisheye fixtures with the full-field case (D19), and the lens cases of the
//! calibration-recovery target, each with frame or central fisheye cameras. Each scene folder
//! holds:
//!
//! | Path | What |
//! | --- | --- |
//! | `photos/<camera>.jpg` | The rendered photos, baseline JPEG; Exif focal tags by the scene's start rule ([`exif`], [`StartRule`]) |
//! | `masks/<camera>.png` | The usable source region (8-bit grey, 255 usable), when part of a photo is not usable: the moving backdrop, the border of a fisheye image |
//! | `reference/positions.csv` | Camera positions with noise and bias, when the scene states them (aerial): a reconstruction input |
//! | `depth/<camera>.depth` | z along the camera axis per pixel ([`render::Render::depth_file`]) |
//! | `truth.json` | Cameras (pose, model, calibration, size), targets and their analytic pixels, in the conventions of plan §3.8 ([`parallaxcraft_eval::truth::SynthTruth`]) |
//! | `scale_bars.csv` | Known lengths between targets (the ruler), when the scene has them |
//! | `B3SUMS` | BLAKE3 of every other file, in the `b3sum` form: the fixture's checksum list |
//! | `manifest.toml` | The generator manifest: generator version, parameters, seed, the statement ([`statement::Statement`]) and the same hashes |
//!
//! Truth comes from the scene description ([`scene::Scene`]), never from the renderer: the
//! target pixels and the statement's projections use the stated equations of
//! [`parallaxcraft_eval::analytic`], so a projection error of the renderer or of the camera
//! crate shows (`control_points_are_at_their_analytic_pixels`).
//!
//! **Statements before results** (plan §8.7 rule 2): each scene's manifest states its expected
//! outcome, its useful pairs and components, the observable and unobservable quantities of a
//! hard case, and the required regions of the fisheye full-field case. The generator checks each
//! statement once at the truth and refuses to write a scene whose statement does not hold; no
//! run result ever changes it.
//!
//! **A fixture is its pinned files and hashes, not a seed:** the same seed gives the same files
//! on one platform and build, and the manifest records the hashes, so a changed output is a
//! changed manifest. Pixels of the wgpu path ([`gpu`]) differ by device, so fixtures are written
//! by the CPU path.

pub mod catalog;
pub mod corner;
pub mod exif;
pub mod gate;
pub mod gpu;
pub mod observe;
pub mod render;
pub mod scene;
pub mod statement;
pub mod texture;

use std::collections::BTreeMap;
use std::path::Path;

use nalgebra::Vector3;
use parallaxcraft_camera::{Camera, FisheyeCamera};
use parallaxcraft_eval::analytic;
use parallaxcraft_eval::manifest::{
    AlignmentSpec, Budget, CameraModelSpec, Checksums, Datum, DepthSpec, FitFamily, GeometrySpec,
    HashAlgorithm, HeldOutSource, HeldOutSpec, Input, Manifest, OrientationSpec, Outcome, Provenance, Start,
    TruthFormat, TruthSpec,
};
use parallaxcraft_eval::truth::{SYNTH_CONVENTION, SynthCamera, SynthTargetPixel, SynthTruth};
use parallaxcraft_types::Pose;
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerm, FrameTerms};
use serde::{Deserialize, Serialize};
use statement::Status;

pub use catalog::SceneKind;
pub use render::Effects;
pub use scene::Scene;
pub use statement::Statement;

/// The generator version: a change of the scenes, the renderer, or the output format changes
/// it (and the hashes).
pub const GENERATOR_VERSION: &str = "parallaxcraft-synth/1";

/// The checksum list of a scene folder.
pub const CHECKSUM_FILE: &str = "B3SUMS";

/// How far the best frame model may be from a fisheye lens, in pixels, inside the region where a
/// frame estimate of that lens is judged: the distortion-field bar of plans/fv/evaluation.md §8.4
/// "Calibration". Further out no frame model could meet that bar.
const FRAME_FIT_PX: f64 = 0.3;

/// The JPEG quality of the photos.
pub const JPEG_QUALITY: u8 = 92;

/// The lens of a camera: its model, its terms at the image size of the shot, and the stated
/// maximum field angle of a fisheye lens.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lens {
    #[serde(default)]
    pub model: CameraModelKind,
    pub terms: FrameTerms,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_field_angle_deg: Option<f64>,
}

impl Lens {
    /// An ideal pinhole lens.
    pub fn pinhole(f: f64) -> Self {
        Self { model: CameraModelKind::Frame, terms: FrameTerms::pinhole(f), max_field_angle_deg: None }
    }

    /// A frame lens with these terms.
    pub fn frame(terms: FrameTerms) -> Self {
        Self { model: CameraModelKind::Frame, terms, max_field_angle_deg: None }
    }

    /// A fisheye lens with these terms and maximum field angle (degrees).
    pub fn fisheye(terms: FrameTerms, max_field_angle_deg: f64) -> Self {
        Self { model: CameraModelKind::Fisheye, terms, max_field_angle_deg: Some(max_field_angle_deg) }
    }

    /// The checked camera of the production crate at `width` × `height` (the renderer's rays).
    pub fn camera(&self, width: u32, height: u32) -> Result<Camera, SynthError> {
        Ok(match self.model {
            CameraModelKind::Frame => Camera::new(CameraModelKind::Frame, width, height, self.terms)?,
            CameraModelKind::Fisheye => Camera::Fisheye(FisheyeCamera::new(
                width,
                height,
                self.terms,
                self.max_field_angle_deg.unwrap_or(120.0).to_radians(),
            )?),
        })
    }

    /// The valid region of a frame model of this lens, a fisheye, as a radius in pixels around
    /// the centre of a `width` × `height` image: the largest one over which the best frame model
    /// (f, k1, k2, k3 by least squares over the area) is within [`FRAME_FIT_PX`] of the lens
    /// everywhere. `None` for a frame lens, and when the whole image is within it.
    pub fn frame_radius(&self, width: u32, height: u32) -> Option<f64> {
        if self.model == CameraModelKind::Frame {
            return None;
        }
        let corner = 0.5 * f64::from(width - 1).hypot(f64::from(height - 1));
        let FrameTerms { f, k1, k2, k3, k4, .. } = self.terms;
        let radial = |r2: f64| 1.0 + r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * k4)));
        // The image radius and the tangent of the field angle, every half degree short of 90°.
        let samples: Vec<(f64, f64)> = (1..180)
            .map(|i| (f64::from(i) * 0.5).to_radians())
            .map(|a| (f * a * radial(a * a), a.tan()))
            .take_while(|s| s.0 <= corner)
            .collect();
        let fits = |n: usize| {
            // The terms f, f k1, f k2, f k3 of the tangent over its largest value.
            let largest = samples[n - 1].1;
            let row = |t: f64| {
                let t = t / largest;
                nalgebra::Vector4::new(t, t.powi(3), t.powi(5), t.powi(7))
            };
            let (mut a, mut b) = (nalgebra::Matrix4::zeros(), nalgebra::Vector4::zeros());
            for (r, t) in &samples[..n] {
                // Each ring weighs its radius (the area of a ring of equal width).
                a += row(*t) * row(*t).transpose() * *r;
                b += row(*t) * (r * r);
            }
            let Some(c) = a.cholesky().map(|a| a.solve(&b)) else { return false };
            samples[..n].iter().all(|(r, t)| (row(*t).dot(&c) - r).abs() <= FRAME_FIT_PX)
        };
        let n = (5..=samples.len()).rev().find(|n| fits(*n))?;
        (n < samples.len()).then(|| samples[n - 1].0)
    }

    /// The model of the independent equations.
    pub fn analytic(&self) -> analytic::Model {
        match self.model {
            CameraModelKind::Frame => analytic::Model::Frame,
            CameraModelKind::Fisheye => {
                analytic::Model::Fisheye { max_theta: self.max_field_angle_deg.unwrap_or(120.0).to_radians() }
            }
        }
    }
}

/// One photo of a scene: its camera label, pose (world to camera), image size and lens. Most
/// scenes give every shot the scene's size and lens; the swapped and cropped lens case does not.
#[derive(Clone, Debug, PartialEq)]
pub struct Shot {
    pub label: String,
    pub pose: Pose,
    pub width: u32,
    pub height: u32,
    pub lens: Lens,
    /// The camera group of the scene's statement (0 for a scene of one group).
    pub group: u8,
}

impl Shot {
    /// The pixel of a world point by the stated equations, `None` behind the camera, past the
    /// stated field angle, or outside the raster.
    pub fn analytic_pixel(&self, x: &Vector3<f64>) -> Option<[f64; 2]> {
        let p = self.pose.scene_to_camera(x);
        let pixel =
            analytic::pixel(self.lens.analytic(), &self.lens.terms.to_array(), self.width, self.height, &p)?;
        let inside = (-0.5..f64::from(self.width) - 0.5).contains(&pixel[0])
            && (-0.5..f64::from(self.height) - 0.5).contains(&pixel[1]);
        // A frame point needs Z > 0 (the equations check it); a fisheye point needs a ray.
        inside.then_some(pixel)
    }
}

/// How the start focal length of a run comes about (plans/fv/evaluation.md §8.3 "Lens and
/// calibration cases"): never a truth value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "rule", deny_unknown_fields)]
pub enum StartRule {
    /// True Exif focal tags.
    #[default]
    Exif,
    /// Exif focal tags of `factor` times the true focal length (a wrong start).
    ExifScaled { factor: f64 },
    /// No Exif block, as from a video frame.
    NoMetadata,
}

/// Whether a scene is for development studies (thresholds are confirmed on it) or for
/// acceptance runs (plan §8.7 rules 1 to 3: the two are apart).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    #[default]
    Acceptance,
    Development,
}

/// The parameters of a generated scene.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneSpec {
    /// The scene's name: its folder and the prefix of its camera labels.
    pub name: String,
    pub kind: SceneKind,
    pub seed: u64,
    pub width: u32,
    pub height: u32,
    pub lens: Lens,
    pub cameras: usize,
    /// Samples per pixel along each axis.
    pub samples: u32,
    #[serde(default)]
    pub start: StartRule,
    #[serde(default)]
    pub effects: Effects,
    #[serde(default)]
    pub role: Role,
}

impl SceneSpec {
    /// The tiny scene of `kind` as the catalog lists it.
    pub fn tiny(kind: SceneKind) -> Self {
        catalog::spec(kind)
    }
}

/// The generator manifest, `manifest.toml`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeneratorManifest {
    pub generator: String,
    pub spec: SceneSpec,
    pub statement: Statement,
    /// The evaluation volume and distance of the depth and cloud measures, when the scene is only
    /// boxes on the ground plane inside that volume ([`dense_truth`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dense: Option<DenseTruth>,
    /// BLAKE3 of every file of the scene folder but the manifest, by path.
    pub files: BTreeMap<String, String>,
}

/// Where a scene has the analytic truth of the depth and cloud measures (bead pxc-wk92).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DenseTruth {
    /// The evaluation volume: inside it the scene is only its boxes and the plane z = 0.
    pub volume_min: [f64; 3],
    pub volume_max: [f64; 3],
    /// The distance of the cloud measure: one pixel at depth size 1/8 at the median camera
    /// distance from the volume's centre (8·d/f).
    pub distance: f64,
}

/// The dense truth of a scene ([`DenseTruth`]): a scene with no room, tube, water or terrain,
/// whose ground is the plane z = 0, and whose backdrop (if any) lies outside the volume. The
/// volume spans the bounded ground (else the cameras' ground positions with their height around
/// them) and reaches from just below the ground to just above the highest box.
pub fn dense_truth(scene: &Scene, shots: &[Shot]) -> Option<DenseTruth> {
    let scene::Ground::Plane { half } = scene.ground else { return None };
    if scene.room.is_some() || scene.tube.is_some() || !scene.water.is_empty() || shots.is_empty() {
        return None;
    }
    let centres: Vec<Vector3<f64>> = shots.iter().map(|s| s.pose.centre()).collect();
    let h = half
        .unwrap_or_else(|| centres.iter().map(|c| c.x.abs().max(c.y.abs()) + c.z.abs()).fold(0.0, f64::max));
    if scene.backdrop.as_ref().is_some_and(|b| h * std::f64::consts::SQRT_2 >= b.radius) {
        return None;
    }
    let top = scene.boxes.iter().map(|b| b.max.z).fold(0.0, f64::max);
    let centre = Vector3::new(0.0, 0.0, top / 2.0);
    let mut d: Vec<f64> = shots.iter().map(|s| (s.pose.centre() - centre).norm() / s.lens.terms.f).collect();
    d.sort_by(f64::total_cmp);
    let distance = 8.0 * d[d.len() / 2];
    if !(distance.is_finite() && distance > 0.0) {
        return None;
    }
    Some(DenseTruth { volume_min: [-h, -h, -distance], volume_max: [h, h, top + 2.0 * distance], distance })
}

/// A scene that could not be made.
#[derive(Debug, thiserror::Error)]
pub enum SynthError {
    #[error("the scene parameters are not valid: {0}")]
    Spec(String),
    #[error(transparent)]
    Calibration(#[from] parallaxcraft_camera::CalibrationError),
    #[error("{path}: {source}")]
    Io { path: String, source: std::io::Error },
    #[error("encoding: {0}")]
    Encode(String),
    /// The scene's statement does not hold at the truth: the scene is not written.
    #[error("the statement of {scene} does not hold at the truth: {reason}")]
    Statement { scene: String, reason: String },
}

/// Renders the scene of `spec` into the folder `out` (made if missing) and returns its
/// generator manifest. The statement is checked before anything is written.
pub fn generate(spec: &SceneSpec, out: &Path) -> Result<GeneratorManifest, SynthError> {
    let valid = spec.width > 0
        && spec.height > 0
        && spec.width <= 4096
        && spec.height <= 4096
        && spec.lens.terms.f.is_finite()
        && spec.lens.terms.f > 0.0
        && (1..=999).contains(&spec.cameras)
        && (1..=8).contains(&spec.samples)
        && !spec.name.is_empty()
        && spec.name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    if !valid {
        return Err(SynthError::Spec(format!("{spec:?}")));
    }
    let built = catalog::build(spec)?;
    let statement = statement::check(spec, &built)?;
    let scene = &built.scene;
    let mut files: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut truth = SynthTruth {
        convention: SYNTH_CONVENTION.into(),
        units: "m".into(),
        width: spec.width,
        height: spec.height,
        cameras: Vec::new(),
        targets: scene.targets.iter().map(|t| (t.label.clone(), t.centre.into())).collect(),
        target_pixels: Vec::new(),
        boxes: Vec::new(),
        ground_z: None,
    };
    let dense = dense_truth(scene, &built.shots);
    if dense.is_some() {
        truth.boxes = scene.boxes.iter().map(|b| [b.min.into(), b.max.into()]).collect();
        truth.ground_z = Some(0.0);
    }
    for (index, shot) in built.shots.iter().enumerate() {
        let camera = shot.lens.camera(shot.width, shot.height)?;
        let mut view = render::render(scene, &camera, &shot.pose, index as u32, spec.samples);
        view.apply(&spec.effects, texture::hash32(texture::fold(spec.seed) ^ index as u32));
        let app1 = match spec.start {
            StartRule::Exif => Some(exif::app1(shot.width, shot.height, shot.lens.terms.f)),
            StartRule::ExifScaled { factor } => {
                Some(exif::app1(shot.width, shot.height, shot.lens.terms.f * factor))
            }
            StartRule::NoMetadata => None,
        };
        let segments: Vec<(u8, Vec<u8>)> = app1.into_iter().map(|a| (0xE1, a)).collect();
        let jpeg = craft_jpeg::encode_baseline(
            &view.rgb8(),
            shot.width as usize,
            shot.height as usize,
            3,
            JPEG_QUALITY,
            craft_jpeg::ChromaSubsampling::S444,
            &segments,
        )
        .map_err(|e| SynthError::Encode(e.to_string()))?;
        let label = &shot.label;
        let photo = format!("{label}.jpg");
        let depth = format!("depth/{label}.depth");
        files.insert(format!("photos/{photo}"), jpeg);
        files.insert(depth.clone(), view.depth_file());
        if view.usable.iter().any(|u| !u) {
            let grey: Vec<u8> = view.usable.iter().map(|&u| if u { 255 } else { 0 }).collect();
            let mut png = Vec::new();
            craft_png::write_8bit(&mut png, shot.width, shot.height, craft_png::Layout::Gray, &grey)
                .map_err(|e| SynthError::Encode(e.to_string()))?;
            files.insert(format!("masks/{label}.png"), png);
        }
        for t in &scene.targets {
            if let Some(pixel) = target_pixel(scene, shot, &camera, &t.centre) {
                truth.target_pixels.push(SynthTargetPixel {
                    target: t.label.clone(),
                    camera: label.clone(),
                    pixel,
                });
            }
        }
        let own_size = (shot.width, shot.height) != (spec.width, spec.height);
        truth.cameras.push(SynthCamera {
            label: label.clone(),
            photo,
            depth,
            pose: shot.pose,
            terms: shot.lens.terms,
            model: shot.lens.model,
            max_field_angle_deg: shot.lens.max_field_angle_deg,
            size: own_size.then_some([shot.width, shot.height]),
        });
    }
    let json = serde_json::to_string_pretty(&truth).map_err(|e| SynthError::Encode(e.to_string()))?;
    files.insert("truth.json".into(), (json + "\n").into_bytes());
    if !scene.scale_bars.is_empty() {
        let mut csv = String::from("marker_a,marker_b,distance_m\n");
        for (a, b, d) in &scene.scale_bars {
            csv.push_str(&format!("{a},{b},{d}\n"));
        }
        files.insert("scale_bars.csv".into(), csv.into_bytes());
    }
    if let Some(positions) = &built.positions {
        files.insert("reference/positions.csv".into(), positions.clone().into_bytes());
    }

    let hashes: BTreeMap<String, String> =
        files.iter().map(|(path, bytes)| (path.clone(), blake3::hash(bytes).to_hex().to_string())).collect();
    let list: String = hashes.iter().map(|(path, hash)| format!("{hash}  {path}\n")).collect();
    files.insert(CHECKSUM_FILE.into(), list.into_bytes());
    let manifest = GeneratorManifest {
        generator: GENERATOR_VERSION.into(),
        spec: spec.clone(),
        statement,
        dense,
        files: hashes,
    };
    let text = toml::to_string(&manifest).map_err(|e| SynthError::Encode(e.to_string()))?;
    files.insert("manifest.toml".into(), text.into_bytes());
    for (path, bytes) in &files {
        let target = out.join(path);
        let io = |e: std::io::Error| SynthError::Io { path: target.display().to_string(), source: e };
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(io)?;
        }
        std::fs::write(&target, bytes).map_err(io)?;
    }
    Ok(manifest)
}

/// The analytic pixel of a target in a shot, when the target is in front, inside the raster and
/// the valid region, and not hidden by another surface.
fn target_pixel(scene: &Scene, shot: &Shot, camera: &Camera, x: &Vector3<f64>) -> Option<[f64; 2]> {
    let pixel = shot.analytic_pixel(x)?;
    let p = shot.pose.scene_to_camera(x);
    let in_region = camera.model_radius(&p).is_some_and(|r| r <= camera.valid_radius());
    (in_region && observe::unoccluded(scene, &shot.pose.centre(), x)).then_some(pixel)
}

impl GeneratorManifest {
    /// The fixture manifest of this scene in the folder `root` (relative to the folder the
    /// caller opens it from), so that the evaluator reads it like any fixture: masks, scale
    /// bars and the start focal length of a wrong-start case included.
    pub fn fixture(&self, name: &str, root: &str) -> Manifest {
        let mut m = fixture_manifest(name, root);
        let has = |prefix: &str| self.files.keys().any(|k| k.starts_with(prefix));
        if has("masks/") {
            m.input.masks = Some("masks".into());
        }
        // The user sets the fisheye model for a fisheye lens (plans/fv/evaluation.md §8.4
        // Calibration): ingest cannot tell it from the synthetic Exif.
        if self.spec.lens.model == parallaxcraft_types::sensor::CameraModelKind::Fisheye {
            m.input.camera_model = Some("fisheye".into());
        }
        if has("scale_bars.csv") {
            m.truth.scale_bars = Some("scale_bars.csv".into());
        }
        m.used_for_tuning = self.spec.role == Role::Development;
        m.orientation = Some(self.orientation_spec());
        m.camera_model = Some(self.camera_model_spec());
        if let Some(d) = &self.dense {
            // As the frozen fixtures: samples a quarter of the distance apart, a known truth
            // sample seen by two cameras, the cloud grid a quarter of the distance; the depth
            // views at full size, joined below a 5 % jump, correct within 0.5 %, known empty space
            // ending the distance in front of the surface.
            m.geometry = Some(GeometrySpec {
                volume_min: d.volume_min,
                volume_max: d.volume_max,
                distance: d.distance,
                density: 16.0 / (d.distance * d.distance),
                seed: 1,
                min_views: 2,
                cloud_cell: Some(d.distance / 4.0),
                cloud_origin: None,
            });
            m.depth = Some(DepthSpec {
                level: 0,
                jump: 0.05,
                error_limit: 0.005,
                margin: d.distance,
                regions: Vec::new(),
            });
        }
        if let StartRule::ExifScaled { factor } = self.spec.start {
            m.start = Some(Start {
                focal_px_from_metadata: self.spec.lens.terms.f * factor,
                note: format!("the Exif focal length is {factor} times the true one: the stated wrong start"),
            });
        }
        m
    }

    /// The calibration terms that the scene's observations do not fix, by the statement.
    fn unobservable_terms(&self) -> Vec<String> {
        let names: Vec<&str> = FrameTerm::ALL.iter().map(|t| t.name()).collect();
        let stated =
            self.statement.observability.as_ref().map(|o| o.unobservable.as_slice()).unwrap_or_default();
        stated.iter().filter(|t| names.contains(&t.as_str())).cloned().collect()
    }

    /// The orientation rules of the scene: its stated outcome and components, the terms its
    /// observations do not fix, and held-out observations from its truth depth maps.
    fn orientation_spec(&self) -> OrientationSpec {
        let outcome = match self.statement.outcome.status {
            Status::Valid => Outcome::Valid,
            Status::Partial => Outcome::Partial,
            Status::Refusal => Outcome::Refusal,
        };
        OrientationSpec {
            outcome,
            components: self.statement.components.clone(),
            tie_rule: Default::default(),
            unobservable_terms: self.unobservable_terms(),
            heldout: Some(HeldOutSpec { source: HeldOutSource::DepthMaps, grid: [9, 7], noise_px: 0.0 }),
        }
    }

    /// The camera-model rules of the scene: rays every 8 pixels, and the free terms that its
    /// observations fix (the default free set where the statement has none).
    fn camera_model_spec(&self) -> CameraModelSpec {
        let unobservable = self.unobservable_terms();
        let free: Vec<String> = match &self.statement.observability {
            Some(o) => o.free.clone(),
            None => statement::DEFAULT_FREE.iter().map(|t| t.name().to_string()).collect(),
        };
        CameraModelSpec {
            grid_px: 8.0,
            observable: free.into_iter().filter(|t| !unobservable.contains(t)).collect(),
            regions: Vec::new(),
            other_family_radius_px: self.spec.lens.frame_radius(self.spec.width, self.spec.height),
        }
    }
}

/// The fixture manifest of a generated scene in the folder `root` (relative to the folder the
/// caller opens it from), so that the evaluator reads it like any fixture.
pub fn fixture_manifest(name: &str, root: &str) -> Manifest {
    Manifest {
        schema: parallaxcraft_eval::manifest::MANIFEST_SCHEMA,
        name: name.into(),
        root: root.into(),
        licence: "MIT OR Apache-2.0 (our own work, generated by parallaxcraft-synth)".into(),
        origin: format!("{GENERATOR_VERSION}, parameters and seed in manifest.toml"),
        used_for_tuning: false,
        download: None,
        qualification: Vec::new(),
        checksums: Checksums { file: CHECKSUM_FILE.into(), algorithm: HashAlgorithm::Blake3 },
        input: Input {
            photos: "photos".into(),
            variant: format!("baseline JPEG, quality {JPEG_QUALITY}, 4:4:4, as generated"),
            masks: None,
            mask_pattern: None,
            camera_model: None,
            not_eligible: Vec::new(),
        },
        start: None,
        truth: TruthSpec {
            provenance: Provenance::Rendered,
            uncertainty:
                "exact scene description; poses exact in f64; target pixels from the stated equations".into(),
            file: Some("truth.json".into()),
            format: Some(TruthFormat::Synth),
            marker_projections: None,
            scale_bars: None,
            units: None,
            frame: None,
            coverage: None,
        },
        alignment: Some(AlignmentSpec {
            datum: Datum::Free,
            fit: FitFamily::Similarity,
            anchors: Vec::new(),
            conditioning_limit: 1e-3,
            min_cameras: 3,
        }),
        comparison: Vec::new(),
        conditions: Vec::new(),
        thresholds: BTreeMap::new(),
        budget: Budget { machine: "any".into(), hours: 0.1 },
        geometry: None,
        depth: None,
        orthomosaic: None,
        orientation: None,
        camera_model: None,
        profiles: Vec::new(),
    }
}
