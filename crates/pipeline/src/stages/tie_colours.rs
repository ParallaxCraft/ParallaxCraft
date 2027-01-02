//! The colour of the tie points of an orientation (plans/fv/sparse.md §5.2 "Key point record":
//! "a stated mean of its observations' colours", FE-053): the one function behind the point
//! export (C11) and the 3D view, for every other writer of tie points too.

use std::collections::BTreeMap;

use parallaxcraft_artifact::orientation::Component;
use parallaxcraft_store::ArtifactStore;
use parallaxcraft_types::ImageId;
use rayon::prelude::*;

use super::c02_match::read_points;
use super::export_set::wrong_input;
use crate::task::TaskFailure;

/// The cameras whose key points are read side by side before their colours are added up: it
/// bounds the colours held at once, and a cancel is seen between two batches.
const CAMERA_BATCH: usize = 64;

/// The colour of each tie point of `component`, in its order: the mean, rounded, of the key
/// point colours (encoded 8-bit RGB) of its support observations. Each is found by the location
/// that the point states for it ([`TiePoint::locations`]) in the feature set of its camera
/// ([`Camera::features`]). The product's own observations are the one source: the matches
/// product's track of the same id lacks those of a joined track, a loop or link match, an attached
/// image and the track extension, and may hold another observation in the same image (pxc-lhdp).
///
/// `check` is called between the reads; its error stops them (a cancel). A tie point whose support
/// has no location each, or is in an image that is no camera with features here, is a wrong input.
///
/// [`TiePoint::locations`]: parallaxcraft_artifact::orientation::TiePoint::locations
/// [`Camera::features`]: parallaxcraft_artifact::orientation::Camera::features
pub fn tie_point_colours(
    store: &dyn ArtifactStore,
    component: &Component,
    check: impl FnMut() -> Result<(), TaskFailure>,
) -> Result<Vec<[u8; 3]>, TaskFailure> {
    mean_colours(component, check, |camera| {
        let c = &component.cameras[camera];
        let features =
            c.features.ok_or_else(|| wrong_input(format!("image {} names no features", c.image)))?;
        let mut colours = Vec::new();
        // The key points are in the order of their locations; those of one location share it.
        for k in &read_points(store, &features)?.keypoints {
            if k.location as usize == colours.len() {
                colours.push(k.colour);
            }
        }
        Ok(colours)
    })
}

/// [`tie_point_colours`] with the colour of each location of camera `i` of the component from
/// `colours_of(i)`, asked once a camera that a tie point has in its support.
fn mean_colours(
    component: &Component,
    mut check: impl FnMut() -> Result<(), TaskFailure>,
    colours_of: impl Fn(usize) -> Result<Vec<[u8; 3]>, TaskFailure> + Sync,
) -> Result<Vec<[u8; 3]>, TaskFailure> {
    let points = &component.points;
    let index: BTreeMap<ImageId, usize> =
        component.cameras.iter().enumerate().map(|(i, c)| (c.image, i)).collect();
    // The observations by camera, each the index of its point and its location.
    let mut seen: Vec<Vec<(u32, u32)>> = vec![Vec::new(); component.cameras.len()];
    for (i, p) in points.iter().enumerate() {
        if p.support.is_empty() || p.locations.len() != p.support.len() {
            return Err(wrong_input(format!(
                "tie point {} has {} support images and {} locations",
                p.track,
                p.support.len(),
                p.locations.len()
            )));
        }
        let i = u32::try_from(i).map_err(|_| wrong_input("more tie points than an index holds"))?;
        for (image, &location) in p.support.iter().zip(&p.locations) {
            let &at = index.get(image).ok_or_else(|| {
                wrong_input(format!("tie point {}: image {image} is no camera of its component", p.track))
            })?;
            seen[at].push((i, location));
        }
    }
    let used: Vec<usize> = (0..seen.len()).filter(|c| !seen[*c].is_empty()).collect();
    let mut sums = vec![[0u32; 3]; points.len()];
    for batch in used.chunks(CAMERA_BATCH) {
        check()?;
        let read: Vec<Vec<[u8; 3]>> = batch
            .par_iter()
            .map(|&camera| {
                let colours = colours_of(camera)?;
                let colour = |&(_, location): &(u32, u32)| {
                    colours.get(location as usize).copied().ok_or_else(|| {
                        let image = component.cameras[camera].image;
                        wrong_input(format!("image {image} has no key point location {location}"))
                    })
                };
                seen[camera].iter().map(colour).collect()
            })
            .collect::<Result<_, TaskFailure>>()?;
        for (&camera, colours) in batch.iter().zip(&read) {
            for (&(point, _), colour) in seen[camera].iter().zip(colours) {
                for (s, v) in sums[point as usize].iter_mut().zip(colour) {
                    *s += u32::from(*v);
                }
            }
        }
    }
    Ok(points
        .iter()
        .zip(sums)
        .map(|(p, sum)| {
            let n = p.support.len() as u32;
            sum.map(|s| ((s + n / 2) / n) as u8)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use parallaxcraft_artifact::orientation::{Camera, TiePoint};
    use parallaxcraft_types::{ContentHash, FrameStatus, LocalId, Pose, SensorId};

    use super::*;

    fn tie_point(track: u32, support: &[u64], locations: &[u32]) -> TiePoint {
        TiePoint {
            track,
            x: [0.0; 3],
            support: support.iter().map(|&i| ImageId(i)).collect(),
            solved: vec![],
            max_error_px: 0.0,
            max_error_normalised: 0.0,
            angle_deg: 0.0,
            mean_scale: 0.0,
            uncertainty_ratio: None,
            uncertainty_capped: false,
            locations: locations.to_vec(),
            others: vec![],
            added: vec![],
        }
    }

    fn component(points: Vec<TiePoint>) -> Component {
        let camera = |id: u64| Camera {
            image: ImageId(id),
            content: ContentHash::from_bytes([0; 32]),
            sensor: SensorId(1),
            width: 1,
            height: 1,
            pose: Pose::identity(),
            principal: [0.0, 0.0],
            focal: 0.0,
            features: None,
        };
        Component {
            id: LocalId(0),
            frame: FrameStatus::ScaleNotKnown,
            reference: ImageId(10),
            scale_image: None,
            settled: true,
            cameras: vec![camera(10), camera(20), camera(30)],
            calibrations: vec![],
            points,
            continued: None,
        }
    }

    /// The colour of a tie point is the rounded mean over its support observations only, each
    /// found by the location that the point states for it in its own camera, not through the
    /// matches track of its id (pxc-lhdp); a location shared by points gives each its colour. A
    /// support without a location each, an image that is no camera of the component, or a
    /// location the image does not have is refused, never a made-up colour.
    #[test]
    fn tie_point_colour_is_the_mean_of_its_own_support_observations() {
        // The colours of the locations of camera 10, 20 and 30.
        let locations =
            [vec![[0, 0, 7], [10, 0, 255]], vec![[11, 1, 254], [1, 1, 7]], vec![[2, 0, 7], [200, 200, 200]]];
        let colours =
            |points: Vec<TiePoint>| mean_colours(&component(points), || Ok(()), |c| Ok(locations[c].clone()));
        let joined = tie_point(1, &[10, 20, 30], &[0, 0, 1]);
        let plain = tie_point(0, &[20], &[1]);
        let made = tie_point(5, &[10, 30], &[1, 1]);
        assert_eq!(colours(vec![joined, plain, made]).unwrap(), [[70, 67, 154], [1, 1, 7], [105, 100, 228]]);
        assert!(colours(vec![tie_point(0, &[20], &[])]).is_err());
        assert!(colours(vec![tie_point(0, &[40], &[0])]).is_err());
        assert!(colours(vec![tie_point(0, &[20], &[2])]).is_err());
    }
}
