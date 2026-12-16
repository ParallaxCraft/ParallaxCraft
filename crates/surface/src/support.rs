//! The support of a candidate patch (dense §5.11 "Support of a candidate patch"), counted per
//! physical image with the geometric evidence test of the depth stage
//! ([`parallaxcraft_mvs::filter::evidence`]; there is no second lookup).
//!
//! The samples of a patch are its vertices and the centre of each triangle; its normal is the
//! area-weighted normal of its triangles (towards positive distance). An image supports the
//! patch when it gives support at more than half of all samples (samples with occlusion or no
//! evidence stay in the count) and see-through or incompatible at none; with see-through or
//! incompatible at any sample it contradicts. A patch passes the geometric rule when at least
//! [`MIN_SUPPORT`] images support it and more support it than contradict it (occlusion and no
//! evidence are not in this ratio). The tolerance of the test is the voxel size (the radius of
//! a patch sample) and the measured sample radius: the distances along the ray agree within the
//! depth stage's agreement factor × the larger of the two.

use nalgebra::Vector3;
use parallaxcraft_mvs::DepthParams;
use parallaxcraft_mvs::filter::{Evidence, SampleMap, evidence};

/// The least number of supporting physical images of a candidate patch (Proposal of dense
/// §5.11; T-SURF-0 compares 2 and 3).
pub const MIN_SUPPORT: u32 = 2;

/// The samples of one patch, in the internal frame.
#[derive(Clone, Debug, PartialEq)]
pub struct PatchSamples {
    pub points: Vec<Vector3<f64>>,
    /// Unit normal towards positive distance.
    pub normal: Vector3<f64>,
    /// The centre and radius of a sphere that holds the points.
    pub centre: Vector3<f64>,
    pub radius: f64,
}

impl PatchSamples {
    /// The samples of a patch from its triangles (vertex positions in the internal frame).
    /// None when the patch has no area.
    pub fn new(triangles: &[[Vector3<f64>; 3]], vertices: &[Vector3<f64>]) -> Option<Self> {
        let mut normal = Vector3::zeros();
        let mut points = vertices.to_vec();
        for t in triangles {
            normal += (t[1] - t[0]).cross(&(t[2] - t[0]));
            points.push((t[0] + t[1] + t[2]) / 3.0);
        }
        let len = normal.norm();
        if !(len > 0.0 && len.is_finite()) {
            return None;
        }
        let centre = points.iter().sum::<Vector3<f64>>() / points.len() as f64;
        let radius = points.iter().map(|p| (p - centre).norm()).fold(0.0, f64::max);
        Some(Self { points, normal: normal / len, centre, radius })
    }
}

/// The images that support and contradict a patch, before saturation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub support: u32,
    pub contradict: u32,
}

impl Tally {
    /// The geometric rule of "enough support".
    pub fn passes(&self) -> bool {
        self.support >= MIN_SUPPORT && self.support > self.contradict
    }
}

/// The outcome of one image for one patch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageVote {
    Supports,
    Contradicts,
    Neither,
}

/// Tests one patch against the filtered map of one physical image (its owner view).
pub fn vote(samples: &PatchSamples, map: &SampleMap, radius: f64, params: &DepthParams) -> ImageVote {
    let pose = &map.view.pose;
    let normal = pose.rotation * samples.normal;
    let (mut support, mut contra) = (0usize, 0usize);
    for p in &samples.points {
        let q = pose.scene_to_camera(p);
        match evidence(map, &q, Some(&normal), radius, None, params).0 {
            Evidence::Support => support += 1,
            Evidence::SeeThrough | Evidence::Incompatible => contra += 1,
            Evidence::Occluded | Evidence::NoEvidence => {}
        }
    }
    if contra > 0 {
        ImageVote::Contradicts
    } else if 2 * support > samples.points.len() {
        ImageVote::Supports
    } else {
        ImageVote::Neither
    }
}

/// Adds the votes of one physical image to the tallies of the patches.
pub fn count(
    samples: &[Option<PatchSamples>],
    tallies: &mut [Tally],
    map: &SampleMap,
    radius: f64,
    params: &DepthParams,
) {
    for (s, t) in samples.iter().zip(tallies.iter_mut()) {
        let Some(s) = s else { continue };
        match vote(s, map, radius, params) {
            ImageVote::Supports => t.support += 1,
            ImageVote::Contradicts => t.contradict += 1,
            ImageVote::Neither => {}
        }
    }
}
