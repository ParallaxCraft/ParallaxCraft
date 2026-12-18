//! The base of a continued orientation as the engine reads it (plans/fv/sparse.md §5.5
//! "Continuing an orientation"): [`base_in`] makes [`BaseIn`] from the published components of
//! the base, once the plan task of the stage has decided which cameras are kept, which images
//! are targets, and which tracks are changed (by observation identity, which the engine does not
//! see). Own code.

use std::collections::{BTreeMap, BTreeSet};

use nalgebra::Vector2;
use parallaxcraft_types::Pose;

use crate::input::{BaseCamera, BaseComponentIn, BaseIn, BasePoint, SfmInput};
use crate::model::cell_bit;
use crate::pose_bits;

/// A published component of the base, on the tracks of the continued input.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BasePublished {
    /// The local id of the component in the base product.
    pub id: u32,
    /// The gauge reference image.
    pub reference: u32,
    /// Its cameras: image, pose, own principal-point offset, own focal-length offset.
    pub cameras: Vec<(u32, Pose, [f64; 2], f64)>,
    /// Its tie points on the tracks of the continued input: track id, position, support images.
    /// A base point whose track the input does not hold is left out.
    pub points: Vec<(u32, [f64; 3], Vec<u32>)>,
}

/// The base input of a continued run: the kept cameras of each component (`kept`), with their
/// support on the kept points (the points of the tracks that are not `changed`) counted and
/// placed in a 4 × 4 grid of the image; the base points of the changed tracks as start values;
/// the targets; and the sensors whose terms are held (`sensors`, whose [`crate::SensorIn::terms`]
/// the caller set to the base calibration). A component with no kept camera is left out.
pub fn base_in(
    input: &SfmInput,
    published: &[BasePublished],
    kept: &BTreeSet<u32>,
    targets: &BTreeSet<u32>,
    changed: &BTreeSet<u32>,
    sensors: &BTreeSet<usize>,
) -> BaseIn {
    let track_at: BTreeMap<u32, usize> = input.tracks.iter().enumerate().map(|(k, t)| (t.id, k)).collect();
    let sensor_of: BTreeMap<u32, usize> = input.images.iter().map(|i| (i.id, i.sensor)).collect();
    let pixel = |track: u32, image: u32| {
        let t = &input.tracks[*track_at.get(&track)?];
        t.obs.iter().find(|o| o.image == image).map(|o| Vector2::new(o.pixel[0], o.pixel[1]))
    };
    let mut components = Vec::new();
    for c in published {
        let mut support: BTreeMap<u32, (u32, u16)> = BTreeMap::new();
        let mut changed_points = Vec::new();
        for (track, x, images) in &c.points {
            if changed.contains(track) {
                changed_points.push(BasePoint { track: *track, x: *x, support: images.clone() });
                continue;
            }
            for &i in images.iter().filter(|i| kept.contains(i)) {
                let s = sensor_of.get(&i).and_then(|s| input.sensors.get(*s));
                let cell = match (pixel(*track, i), s) {
                    (Some(p), Some(s)) => cell_bit(&p, s.width, s.height),
                    _ => 0,
                };
                let e = support.entry(i).or_default();
                e.0 += 1;
                e.1 |= cell;
            }
        }
        let cameras: Vec<BaseCamera> = c
            .cameras
            .iter()
            .filter(|(i, ..)| kept.contains(i))
            .map(|(i, pose, principal, focal)| {
                let (n, cells) = support.get(i).copied().unwrap_or_default();
                BaseCamera {
                    image: *i,
                    pose: pose_bits(pose),
                    principal: *principal,
                    focal: *focal,
                    kept_support: n,
                    kept_cells: cells,
                }
            })
            .collect();
        if cameras.is_empty() {
            continue;
        }
        changed_points.sort_by_key(|p| p.track);
        components.push(BaseComponentIn {
            id: c.id,
            reference: Some(c.reference).filter(|r| kept.contains(r)),
            cameras,
            changed: changed_points,
        });
    }
    BaseIn {
        components,
        targets: targets.iter().copied().collect(),
        changed: changed.iter().copied().collect(),
        sensors: sensors.iter().copied().collect(),
    }
}
