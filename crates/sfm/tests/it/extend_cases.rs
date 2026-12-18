//! The track extension with known poses (plans/fv/sparse.md §5.5 "Track extension with known
//! poses"; pxc-kpa8) on a forward walk whose skip-2 pairs found no match: every track has two
//! views, the key points of a third image are there.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use nalgebra::{Vector2, Vector3};
use parallaxcraft_geometry::sample::Sampler;
use parallaxcraft_geometry::triangulation::midpoint;
use parallaxcraft_sfm::extend::{DESCRIPTOR_LEN, ImageKeys, Key, KeySource, extend};
use parallaxcraft_sfm::model::scene_ray;
use parallaxcraft_sfm::{ObsIn, Params, PointRecord, ReconRecord, TrackIn};
use parallaxcraft_types::Pose;
use parallaxcraft_types::sensor::FrameTerms;

use crate::scene::{Scene, gauss, look_at, uniform};

struct Keys(HashMap<u32, ImageKeys>);

impl KeySource for Keys {
    fn keys(&self, image: u32) -> Result<Option<ImageKeys>, String> {
        Ok(self.0.get(&image).cloned())
    }
}

fn descriptor(s: &mut Sampler, base: Option<&[u8; DESCRIPTOR_LEN]>) -> [u8; DESCRIPTOR_LEN] {
    let mut d = [0u8; DESCRIPTOR_LEN];
    for (k, v) in d.iter_mut().enumerate() {
        *v = match base {
            Some(b) => (f64::from(b[k]) + uniform(s, -12.0, 12.0)).clamp(0.0, 255.0) as u8,
            None => uniform(s, 0.0, 64.0) as u8,
        };
    }
    d
}

/// A walk of 8 images 1 m apart along +z down a corridor of textured walls. Each point has a
/// track in one pair of consecutive images only (the skip-2 pairs matched nothing). The key
/// points of an image: every visible point at its true pixel with 0.2 px of noise, its descriptor
/// near the point's own, but a sixth of the points are not detected in some images and have a
/// random key point 1.5 px from where they should be instead, and 150 random key points.
#[test]
fn a_walk_whose_skip_two_pairs_failed_gets_three_view_tracks_within_a_pixel() {
    let mut s = Sampler::new(41);
    let poses: Vec<Pose> = (0..8)
        .map(|i| {
            let c = Vector3::new(0.0, 0.0, f64::from(i));
            look_at(c, c + Vector3::z())
        })
        .collect();
    let mut points = Vec::new();
    for _ in 0..600 {
        let side = if uniform(&mut s, 0.0, 1.0) < 0.5 { -2.0 } else { 2.0 };
        points.push(Vector3::new(side, uniform(&mut s, -1.5, 1.5), uniform(&mut s, 2.0, 30.0)));
    }
    let terms = FrameTerms { f: 400.0, ..FrameTerms::default() };
    let scene =
        Scene { poses, points, truth: terms, start: terms, noise: 0.0, scale: 1.0, ..Scene::ring(8, 0, 41) };
    let camera = scene.camera();
    let bases: Vec<[u8; DESCRIPTOR_LEN]> = scene.points.iter().map(|_| descriptor(&mut s, None)).collect();
    let angles: Vec<f32> = scene.points.iter().map(|_| uniform(&mut s, -3.0, 3.0) as f32).collect();

    let mut keys: HashMap<u32, ImageKeys> = HashMap::new();
    let mut seen: BTreeMap<(usize, u32), Key> = BTreeMap::new();
    let mut moved = 0;
    for i in 0..scene.poses.len() {
        let image = i as u32 + 1;
        let mut k = ImageKeys::default();
        let push = |k: &mut ImageKeys, pixel: Vector2<f64>, sigma: f64, orientation: f32, d| {
            let key = Key {
                pixel: [pixel.x as f32, pixel.y as f32],
                sigma: sigma as f32,
                orientation,
                location: k.keys.len() as u32,
            };
            k.keys.push(key);
            k.descriptors.push(d);
            key
        };
        for (p, x) in scene.points.iter().enumerate() {
            let Some(px) = scene.project(i, x) else { continue };
            let depth = scene.poses[i].scene_to_camera(x).z;
            let sigma = 20.0 / depth;
            if p % 6 == i % 6 && i > 0 {
                // Not detected here: a key point of something else 1.5 px away.
                let off = Vector2::new(1.5 * f64::from(angles[p]).cos(), 1.5 * f64::from(angles[p]).sin());
                let d = descriptor(&mut s, None);
                push(&mut k, px + off, sigma, angles[p], d);
                moved += 1;
                continue;
            }
            let n = Vector2::new(gauss(&mut s), gauss(&mut s)) * 0.2;
            let d = descriptor(&mut s, Some(&bases[p]));
            let key = push(&mut k, px + n, sigma, angles[p], d);
            seen.insert((p, image), key);
        }
        for _ in 0..150 {
            let px = Vector2::new(
                uniform(&mut s, 0.0, f64::from(scene.width) - 1.0),
                uniform(&mut s, 0.0, f64::from(scene.height) - 1.0),
            );
            let d = descriptor(&mut s, None);
            push(&mut k, px, uniform(&mut s, 1.0, 6.0), uniform(&mut s, -3.0, 3.0) as f32, d);
        }
        keys.insert(image, k);
    }
    assert!(moved > 40);

    // One track per point, in one pair of consecutive images that detect it (drawn).
    let mut tracks = Vec::new();
    for p in 0..scene.points.len() {
        let pairs: Vec<u32> = (1..scene.poses.len() as u32)
            .filter(|&a| seen.contains_key(&(p, a)) && seen.contains_key(&(p, a + 1)))
            .collect();
        if pairs.is_empty() {
            continue;
        }
        let a = pairs[(uniform(&mut s, 0.0, pairs.len() as f64) as usize).min(pairs.len() - 1)];
        let obs = [a, a + 1]
            .iter()
            .map(|&i| {
                let k = seen[&(p, i)];
                ObsIn {
                    image: i,
                    pixel: [f64::from(k.pixel[0]), f64::from(k.pixel[1])],
                    scale: f64::from(k.sigma),
                    location: k.location,
                    added: false,
                }
            })
            .collect();
        tracks.push(TrackIn { id: p as u32 + 1, selected: true, obs, stationary: false });
    }
    let mut input = scene.input_with(tracks);
    input.pairs.retain(|q| q.b == q.a + 1);
    assert!(input.tracks.iter().all(|t| t.obs.len() == 2));

    // The part: the true poses, each point triangulated from its two observations.
    let mut part_points = Vec::new();
    for t in &input.tracks {
        let rays: Vec<_> = t
            .obs
            .iter()
            .filter_map(|o| {
                scene_ray(&scene.poses[o.image as usize - 1], &camera, &Vector2::new(o.pixel[0], o.pixel[1]))
            })
            .collect();
        let Some(x) = midpoint(&rays[0], &rays[1]) else { continue };
        part_points.push(PointRecord {
            track: t.id,
            component: 0,
            x: [x.x, x.y, x.z],
            active: t.obs.iter().map(|o| o.image).collect(),
            on: true,
        });
    }
    let images: Vec<u32> = (1..=scene.poses.len() as u32).collect();
    let part = ReconRecord {
        images: images.clone(),
        sensors: vec![(0, terms)],
        poses: images.iter().map(|&i| (i, scene.poses[i as usize - 1])).collect(),
        reference: Some(1),
        points: part_points,
        principal: vec![],
        focal: vec![],
        start: None,
        not_oriented: vec![],
        growth: None,
        earlier: vec![],
        base: vec![],
        base_links: vec![],
    };

    let (extended, record) = extend(&input, &Params::default(), &[part], &Keys(keys)).unwrap();
    let extended = extended.expect("the extension adds observations");
    // Three-view tracks over the triples of the walk.
    let mut triples: BTreeSet<u32> = BTreeSet::new();
    let mut added = 0;
    for t in &extended.tracks {
        let x = scene.points[t.id as usize - 1];
        let images: Vec<u32> = t.obs.iter().map(|o| o.image).collect();
        for w in images.windows(3).filter(|w| w[2] == w[0] + 2) {
            triples.insert(w[0]);
        }
        for o in t.obs.iter().filter(|o| o.added) {
            added += 1;
            let truth = scene.project(o.image as usize - 1, &x).unwrap();
            let e = (Vector2::new(o.pixel[0], o.pixel[1]) - truth).norm();
            assert!(e <= 1.0, "track {} in image {}: {e:.2} px from the truth", t.id, o.image);
        }
    }
    assert_eq!(added, record.added);
    assert_eq!(triples, (1..=6).collect(), "every triple of the walk has a three-view track");
    // Most points with a detection in a third image are found: at least half of the tracks grow.
    assert!(
        record.tracks * 2 > extended.tracks.len() as u64,
        "{record:?} of {} tracks",
        extended.tracks.len()
    );
}
