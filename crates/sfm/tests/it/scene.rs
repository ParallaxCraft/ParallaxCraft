//! Tiny analytic scenes: known cameras and points, projected observations, tracks, and
//! verified pairs with their true relative pose (the C2 records, made in the test, MVP-C3 §7).

use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{Matrix3, UnitQuaternion, Vector2, Vector3};
use parallaxcraft_camera::{Camera, CameraModel, Projection};
use parallaxcraft_geometry::sample::Sampler;
use parallaxcraft_sfm::{
    ImageIn, ObsIn, PairIn, Point, Recon, SensorIn, SensorStart, SfmInput, SupportKind, TrackIn,
};
use parallaxcraft_types::Pose;
use parallaxcraft_types::sensor::{CameraModelKind, FrameTermStates, FrameTerms};

pub fn uniform(s: &mut Sampler, lo: f64, hi: f64) -> f64 {
    lo + (hi - lo) * (s.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

pub fn gauss(s: &mut Sampler) -> f64 {
    (0..12).map(|_| uniform(s, 0.0, 1.0)).sum::<f64>() - 6.0
}

/// A camera at `centre` whose z axis points at `target` (plans/plan.md §3.8: x right, y down,
/// z forward; scene to camera).
pub fn look_at(centre: Vector3<f64>, target: Vector3<f64>) -> Pose {
    let z = (target - centre).normalize();
    let a = if z.y.abs() < 0.9 { Vector3::y() } else { Vector3::x() };
    let x = a.cross(&z).normalize();
    let y = z.cross(&x);
    let r = Matrix3::from_rows(&[x.transpose(), y.transpose(), z.transpose()]);
    Pose::from_centre(UnitQuaternion::from_matrix(&r), &centre)
}

/// The pose of b relative to a (`x_b = R x_a + t`) with |t| = 1; `None` for a pure rotation.
pub fn relative(a: &Pose, b: &Pose) -> Option<Pose> {
    let r = b.rotation * a.rotation.inverse();
    let t = b.translation - r * a.translation;
    let n = t.norm();
    (n > 1e-9).then(|| Pose { rotation: r, translation: t / n })
}

/// A box of points about `centre`.
pub fn cloud(s: &mut Sampler, n: usize, centre: Vector3<f64>, half: Vector3<f64>) -> Vec<Vector3<f64>> {
    (0..n)
        .map(|_| {
            centre
                + Vector3::new(
                    uniform(s, -half.x, half.x),
                    uniform(s, -half.y, half.y),
                    uniform(s, -half.z, half.z),
                )
        })
        .collect()
}

/// `n` cameras on an arc of radius 10 about `centre`, 0.3 rad apart, looking at it.
pub fn arc(n: usize, centre: Vector3<f64>) -> Vec<Pose> {
    (0..n)
        .map(|i| {
            let a = 0.3 * i as f64 - 0.15 * n as f64;
            let c = centre + Vector3::new(10.0 * a.sin(), 0.4 * (i % 3) as f64, -10.0 * a.cos());
            look_at(c, centre)
        })
        .collect()
}

/// The pixel of `x` in a camera at `pose`, if it is in the raster.
pub fn in_raster(camera: &Camera, pose: &Pose, x: &Vector3<f64>) -> Option<Vector2<f64>> {
    match camera.project(&pose.scene_to_camera(x)) {
        Projection::InRaster(px) => Some(px),
        _ => None,
    }
}

/// A scene: one sensor (frame model), images 1..=n (the local id is the place + 1), track
/// `k + 1` for point `k`.
pub struct Scene {
    pub poses: Vec<Pose>,
    pub truth: FrameTerms,
    pub start: FrameTerms,
    pub states: FrameTermStates,
    pub points: Vec<Vector3<f64>>,
    pub noise: f64,
    pub scale: f64,
    pub seed: u64,
    pub width: u32,
    pub height: u32,
    pub min_shared: usize,
    pub model: CameraModelKind,
}

impl Scene {
    /// `n` cameras on an arc about the origin; points in a box. Truth f 700, k1 −0.04; the
    /// start f is 740 (a wrong metadata value) with k1 0.
    pub fn ring(n: usize, points: usize, seed: u64) -> Self {
        let mut s = Sampler::new(seed);
        let truth = FrameTerms { f: 700.0, k1: -0.04, ..FrameTerms::default() };
        Self {
            poses: arc(n, Vector3::zeros()),
            truth,
            start: FrameTerms { f: 740.0, ..FrameTerms::default() },
            states: FrameTermStates::default(),
            points: cloud(&mut s, points, Vector3::zeros(), Vector3::new(3.0, 2.5, 2.0)),
            // Fine features (σ = 0.3 × 0.6 px), so that the few points of a tiny scene determine
            // f and k1 to well under a pixel of image position.
            noise: 0.12,
            scale: 0.6,
            seed,
            width: 800,
            height: 600,
            min_shared: 20,
            model: CameraModelKind::Frame,
        }
    }

    pub fn camera(&self) -> Camera {
        Camera::new(self.model, self.width, self.height, self.truth).expect("a valid test camera")
    }

    /// The true pixel of point `x` in image place `i`, if it is in the raster.
    pub fn project(&self, i: usize, x: &Vector3<f64>) -> Option<Vector2<f64>> {
        in_raster(&self.camera(), &self.poses[i], x)
    }

    /// Tracks with noisy observations, every track with two or more.
    pub fn tracks(&self) -> Vec<TrackIn> {
        let mut s = Sampler::new(self.seed ^ 0x5555);
        // One camera for all projections: making one searches its valid region.
        let camera = self.camera();
        let mut tracks = Vec::new();
        for (k, x) in self.points.iter().enumerate() {
            let mut obs = Vec::new();
            for (i, pose) in self.poses.iter().enumerate() {
                if let Some(px) = in_raster(&camera, pose, x) {
                    let n = Vector2::new(gauss(&mut s), gauss(&mut s)) * self.noise;
                    obs.push(ObsIn {
                        image: i as u32 + 1,
                        location: k as u32,
                        pixel: [px.x + n.x, px.y + n.y],
                        scale: self.scale,
                        added: false,
                    });
                }
            }
            if obs.len() >= 2 {
                tracks.push(TrackIn { id: k as u32 + 1, selected: true, obs, stationary: false });
            }
        }
        tracks
    }

    /// Verified pairs from the tracks: those that share `min_shared` tracks, with the true
    /// relative pose (a pure rotation has none).
    pub fn pairs(&self, tracks: &[TrackIn]) -> Vec<PairIn> {
        let mut shared: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for t in tracks {
            let images: BTreeSet<u32> = t.obs.iter().map(|o| o.image).collect();
            for &a in &images {
                for &b in images.range(a + 1..) {
                    *shared.entry((a, b)).or_default() += 1;
                }
            }
        }
        shared
            .into_iter()
            .filter(|(_, n)| *n as usize >= self.min_shared)
            .map(|((a, b), n)| {
                let rel = relative(&self.poses[a as usize - 1], &self.poses[b as usize - 1]);
                let (kind, hypotheses) = match rel {
                    Some(r) => (SupportKind::General, vec![r]),
                    None => (SupportKind::Rotation, vec![]),
                };
                PairIn { a, b, kind, inliers: n, hypotheses }
            })
            .collect()
    }

    /// The input records from given tracks.
    pub fn input_with(&self, tracks: Vec<TrackIn>) -> SfmInput {
        let pairs = self.pairs(&tracks);
        SfmInput {
            sensors: vec![SensorIn {
                model: self.model,
                width: self.width,
                height: self.height,
                terms: self.start,
                states: self.states,
                start: SensorStart::Usable,
            }],
            images: (0..self.poses.len()).map(|i| ImageIn { id: i as u32 + 1, sensor: 0 }).collect(),
            tracks,
            pairs,
            links: vec![],
            waiting: vec![],
            loop_pairs: vec![],
            base: None,
        }
    }

    pub fn input(&self) -> SfmInput {
        self.input_with(self.tracks())
    }

    /// A reconstruction state at the truth in the world frame (for the end sequence alone):
    /// the given images in one component, the start calibration, every track of the input
    /// with all its observations of these images active.
    pub fn state(&self, input: &SfmInput, images: &[u32]) -> Recon {
        let set: BTreeSet<u32> = images.iter().copied().collect();
        let mut points = BTreeMap::new();
        for t in &input.tracks {
            let active: BTreeSet<u32> = t.obs.iter().map(|o| o.image).filter(|i| set.contains(i)).collect();
            if active.len() >= 2 {
                points.insert((t.id, 0), Point { x: self.points[t.id as usize - 1], active, on: true });
            }
        }
        Recon {
            cameras: BTreeMap::from([(
                0,
                Camera::new(self.model, self.width, self.height, self.start).expect("a valid start camera"),
            )]),
            poses: images.iter().map(|&i| (i, self.poses[i as usize - 1])).collect(),
            component_of: images.iter().map(|&i| (i, 0)).collect(),
            references: vec![images[0]],
            points,
            principal: BTreeMap::new(),
            focal: BTreeMap::new(),
        }
    }
}
