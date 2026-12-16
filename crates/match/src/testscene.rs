//! A two-view synthetic scene for the tests of verification and guided matching: random points
//! in front of two frame cameras, key points at their projections with sub-pixel noise, and
//! descriptors that are distinct, or shared by twins (a repeated texture that the ratio test of
//! the descriptor search cannot tell apart). The location id of a point is its index in both
//! sets, so a true correspondence has `location_a == location_b`.

use nalgebra::{Rotation3, Vector3};
use parallaxcraft_artifact::matches::{
    DESCRIPTOR_LEN, FeatureHeader, FeatureSet, KeyPoint, StartCalibration,
};
use parallaxcraft_camera::Camera;
use parallaxcraft_geometry::sample::Sampler;
use parallaxcraft_types::ContentHash;
use parallaxcraft_types::sensor::FrameTerms;

pub const WIDTH: u32 = 1600;
pub const HEIGHT: u32 = 1200;
pub const F: f64 = 1200.0;

/// The start of a camera of the scene with focal length `f`.
pub fn start(f: f64) -> StartCalibration {
    StartCalibration {
        model: Default::default(),
        width: WIDTH,
        height: HEIGHT,
        terms: FrameTerms::pinhole(f),
    }
}

/// The two feature sets: `n` points, of which the first `twins` (an even count) share their
/// descriptor with their neighbour (points 2k and 2k + 1); the second camera a little turned and
/// moved sideways.
pub fn pair(n: usize, twins: usize, seed: u64) -> (FeatureSet, FeatureSet) {
    moved(n, twins, seed, Rotation3::from_axis_angle(&Vector3::y_axis(), 0.08), Vector3::new(-1.0, 0.05, 0.1))
}

/// [`pair`] with the second camera at `x_b = rotation · x_a + t`.
pub fn moved(
    n: usize,
    twins: usize,
    seed: u64,
    rotation: Rotation3<f64>,
    t: Vector3<f64>,
) -> (FeatureSet, FeatureSet) {
    moved_with(n, twins, seed, F, rotation, t)
}

/// [`moved`] with the focal length `f` of both cameras.
pub fn moved_with(
    n: usize,
    twins: usize,
    seed: u64,
    f: f64,
    rotation: Rotation3<f64>,
    t: Vector3<f64>,
) -> (FeatureSet, FeatureSet) {
    let camera = Camera::new(Default::default(), WIDTH, HEIGHT, FrameTerms::pinhole(f)).ok();
    let Some(camera) = camera else { return (empty(), empty()) };
    let mut rng = Sampler::new(seed);
    let mut unit = move || rng.below(1 << 24) as f64 / f64::from(1 << 24);
    let mut views: [Vec<([f64; 2], [u8; DESCRIPTOR_LEN])>; 2] = [Vec::new(), Vec::new()];
    let mut base = [0u8; DESCRIPTOR_LEN];
    while views[0].len() < n {
        let p = Vector3::new(10.0 * unit() - 5.0, 8.0 * unit() - 4.0, 10.0 + 10.0 * unit());
        let q = rotation * p + t;
        let (Some(pa), Some(pb)) = (camera.project_with_derivatives(&p), camera.project_with_derivatives(&q))
        else {
            continue;
        };
        let inside = |v: &nalgebra::Vector2<f64>| {
            v.x > 2.0 && v.y > 2.0 && v.x < f64::from(WIDTH) - 3.0 && v.y < f64::from(HEIGHT) - 3.0
        };
        if !inside(&pa.pixel) || !inside(&pb.pixel) {
            continue;
        }
        let k = views[0].len();
        // A twin shares the base of the point before it; every other point has its own.
        if k >= twins || k % 2 == 0 {
            for d in &mut base {
                *d = (unit() * 40.0) as u8;
            }
        }
        for (view, pixel) in views.iter_mut().zip([pa.pixel, pb.pixel]) {
            let mut d = base;
            for v in &mut d {
                *v = v.saturating_add((unit() * 3.0) as u8);
            }
            let noisy = [pixel.x + 0.5 * unit() - 0.25, pixel.y + 0.5 * unit() - 0.25];
            view.push((noisy, d));
        }
    }
    let [a, b] = views.map(set);
    (a, b)
}

fn empty() -> FeatureSet {
    set(Vec::new())
}

fn set(points: Vec<([f64; 2], [u8; DESCRIPTOR_LEN])>) -> FeatureSet {
    let n = points.len() as u32;
    FeatureSet {
        header: FeatureHeader {
            source: ContentHash::from_bytes([1; 32]),
            region: ContentHash::from_bytes([2; 32]),
            width: WIDTH,
            height: HEIGHT,
            method: "test".into(),
            limit: 0,
            detected: u64::from(n),
            locations: n,
        },
        keypoints: points
            .iter()
            .enumerate()
            .map(|(k, (p, _))| KeyPoint {
                x: p[0] as f32,
                y: p[1] as f32,
                sigma: 2.0,
                response: 1.0,
                orientation: 0.0,
                location: k as u32,
                colour: [0; 3],
            })
            .collect(),
        descriptors: points.into_iter().map(|(_, d)| d).collect(),
    }
}

/// The view of a feature set of the scene through `camera`.
pub fn view<'a>(camera: &'a Camera, s: &'a FeatureSet) -> crate::verify::View<'a> {
    crate::verify::View { camera: Some(camera), points: &s.keypoints, width: WIDTH, height: HEIGHT }
}
