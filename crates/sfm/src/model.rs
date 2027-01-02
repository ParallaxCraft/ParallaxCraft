//! The reconstruction state and the steps that growth and the end sequence share: rays,
//! points, filters, pose validity, and the adjustment problem built from the state.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use nalgebra::{Matrix3, UnitQuaternion, Vector2, Vector3};
use parallaxcraft_ba::lm::residuals;
use parallaxcraft_ba::{CameraBlock, Loss, LossKind, Observation, Problem, SensorBlock};
use parallaxcraft_camera::{Camera, CameraModel};
use parallaxcraft_geometry::essential;
use parallaxcraft_geometry::observation::{RayObservation, RayPair, skew};
use parallaxcraft_geometry::triangulation::{SceneRay, best_pair, midpoint, triangulation_angle};
use parallaxcraft_types::Pose;
use parallaxcraft_types::sensor::{FrameTerm, FrameTerms, TermState};
use rayon::prelude::*;

use crate::input::{PairIn, SensorStart, SfmInput, SupportKind};
use crate::params::Params;

/// A triangulated track.
#[derive(Clone, Debug, PartialEq)]
pub struct Point {
    pub x: Vector3<f64>,
    /// The oriented images whose observation is active.
    pub active: BTreeSet<u32>,
    /// A refused point is switched off, not deleted (it can return at the next step).
    pub on: bool,
}

/// The key of a point: the id of its track, and the component (the index in
/// [`Recon::references`]) of the images that see it. A track with observations in two
/// components of one state has a point in each, each from its own component's observations
/// (plans/fv/sparse.md §5.5 "Components": each component has its own frame).
pub type PointKey = (u32, usize);

/// The state of one or more components that are reconstructed or adjusted together.
#[derive(Clone, Debug, PartialEq)]
pub struct Recon {
    /// The calibration copy of each sensor in use.
    pub cameras: BTreeMap<usize, Camera>,
    pub poses: BTreeMap<u32, Pose>,
    pub component_of: BTreeMap<u32, usize>,
    /// The gauge reference image of each component.
    pub references: Vec<u32>,
    /// (Track id, component) → point.
    pub points: BTreeMap<PointKey, Point>,
    /// The principal-point offset of an image whose principal point is its own (the step
    /// setting [`Params::principal_point_per_image`]): pixels added to its sensor's cx, cy.
    /// Absent: zero, the sensor's principal point.
    pub principal: BTreeMap<u32, Vector2<f64>>,
    /// The focal-length offset of an image whose focal length is its own (the step setting
    /// [`Params::focal_length_per_image`]): pixels added to its sensor's f. Absent: zero, the
    /// sensor's focal length.
    pub focal: BTreeMap<u32, f64>,
}

/// Indices of the input, built once.
#[derive(Debug)]
pub struct Ctx<'a> {
    pub input: &'a SfmInput,
    pub params: &'a Params,
    pub image_sensor: BTreeMap<u32, usize>,
    /// Image → (track index, observation index) of the selected tracks.
    pub image_obs: BTreeMap<u32, Vec<(usize, usize)>>,
    pub track_index: BTreeMap<u32, usize>,
    /// Track index → image → observation index.
    pub track_obs: Vec<BTreeMap<u32, usize>>,
    /// What a continued run holds of its base ([`crate::BaseIn`]; empty for a new start, and
    /// after [`Ctx::without_base`]).
    pub hold: Hold,
    /// The hybrid engine ([`crate::params::Engine::Hybrid`]): the averaged rotation of each image
    /// of the component that grows, with its component of the averaging
    /// ([`crate::global::hybrid_rotations`]); a new pose of such an image starts from it. Empty
    /// for the other engines.
    pub rotations: BTreeMap<u32, (usize, UnitQuaternion<f64>)>,
}

/// What a continued state holds of its base (plans/fv/sparse.md §5.5 "Continuing an
/// orientation"): its growth always, its end sequence under `base` = `keep`.
#[derive(Clone, Debug, Default)]
pub struct Hold {
    /// The kept cameras: their poses (and principal-point offsets) are never variables.
    pub cameras: BTreeSet<u32>,
    /// By track index, whether the state holds the track (a changed track); `None`: every track.
    pub scope: Option<Vec<bool>>,
    /// The sensors whose terms the base calibrated: never free.
    pub sensors: BTreeSet<usize>,
    /// The support of each kept camera on kept points, outside the state: count, and cells of a
    /// 4 × 4 grid.
    pub kept_support: BTreeMap<u32, (usize, u16)>,
    /// The changed tracks (ids) on which each kept camera was a support image of the base.
    pub base_support: BTreeMap<u32, Vec<u32>>,
    /// The base component (index in [`crate::BaseIn::components`]) of each kept camera: the
    /// kept cameras of one base component are joined through their kept points, outside the
    /// state.
    pub base_of: BTreeMap<u32, usize>,
}

impl Hold {
    /// Whether the state is a continued one that holds a base.
    pub fn any(&self) -> bool {
        self.scope.is_some()
    }
}

impl<'a> Ctx<'a> {
    /// The context of a state; a continued input ([`SfmInput::base`]) holds its base.
    pub fn new(input: &'a SfmInput, params: &'a Params) -> Self {
        let image_sensor: BTreeMap<u32, usize> = input.images.iter().map(|i| (i.id, i.sensor)).collect();
        let mut image_obs: BTreeMap<u32, Vec<(usize, usize)>> = BTreeMap::new();
        let mut track_index = BTreeMap::new();
        let mut track_obs = Vec::with_capacity(input.tracks.len());
        for (ti, t) in input.tracks.iter().enumerate() {
            track_index.insert(t.id, ti);
            let mut by_image = BTreeMap::new();
            for (oi, o) in t.obs.iter().enumerate() {
                let finite = o.pixel.iter().all(|v| v.is_finite()) && o.scale.is_finite() && o.scale > 0.0;
                if !t.selected || !finite || !image_sensor.contains_key(&o.image) {
                    continue;
                }
                if by_image.insert(o.image, oi).is_none() {
                    image_obs.entry(o.image).or_default().push((ti, oi));
                }
            }
            track_obs.push(by_image);
        }
        let mut hold = Hold::default();
        if let Some(base) = &input.base {
            let changed: BTreeSet<u32> = base.changed.iter().copied().collect();
            hold.scope = Some(input.tracks.iter().map(|t| changed.contains(&t.id)).collect());
            hold.sensors = base.sensors.iter().copied().collect();
            for (n, c) in base.components.iter().enumerate() {
                for k in &c.cameras {
                    hold.base_of.insert(k.image, n);
                    hold.cameras.insert(k.image);
                    hold.kept_support.insert(k.image, (k.kept_support as usize, k.kept_cells));
                }
                for p in &c.changed {
                    for &i in &p.support {
                        hold.base_support.entry(i).or_default().push(p.track);
                    }
                }
            }
        }
        Self {
            input,
            params,
            image_sensor,
            image_obs,
            track_index,
            track_obs,
            hold,
            rotations: BTreeMap::new(),
        }
    }

    /// The same context with the hybrid engine's rotations ([`Ctx::rotations`]).
    pub fn with_rotations(&self, rotations: BTreeMap<u32, (usize, UnitQuaternion<f64>)>) -> Self {
        Self {
            input: self.input,
            params: self.params,
            image_sensor: self.image_sensor.clone(),
            image_obs: self.image_obs.clone(),
            track_index: self.track_index.clone(),
            track_obs: self.track_obs.clone(),
            hold: self.hold.clone(),
            rotations,
        }
    }

    /// The same input with nothing held: the ordinary end sequence of `base` = `adjust`, where
    /// the base gives start values only.
    pub fn without_base(mut self) -> Self {
        self.hold = Hold::default();
        self
    }

    /// Whether the state holds a track (by index): every track, but in a continued state only
    /// the changed ones.
    pub fn in_scope(&self, track: usize) -> bool {
        self.hold.scope.as_ref().is_none_or(|s| s.get(track).copied().unwrap_or(false))
    }

    /// Whether an image is a kept camera of a continued state.
    pub fn held(&self, image: u32) -> bool {
        self.hold.cameras.contains(&image)
    }

    /// The sensor index of an image, when its start is usable.
    pub fn usable_sensor(&self, image: u32) -> Option<usize> {
        let s = *self.image_sensor.get(&image)?;
        matches!(self.input.sensors.get(s)?.start, SensorStart::Usable).then_some(s)
    }

    pub fn pixel(&self, track: usize, image: u32) -> Option<Vector2<f64>> {
        let oi = *self.track_obs[track].get(&image)?;
        let p = self.input.tracks[track].obs[oi].pixel;
        Some(Vector2::new(p[0], p[1]))
    }

    /// The standard deviation of an observation: tie accuracy × feature scale.
    pub fn sigma(&self, track: usize, image: u32) -> f64 {
        let scale = self.track_obs[track]
            .get(&image)
            .map(|&oi| self.input.tracks[track].obs[oi].scale)
            .unwrap_or(1.0);
        self.params.tie_accuracy * scale
    }

    pub fn feature_scale(&self, track: usize, image: u32) -> f64 {
        self.track_obs[track].get(&image).map(|&oi| self.input.tracks[track].obs[oi].scale).unwrap_or(1.0)
    }

    /// The image-size cap of a reprojection error, pixels.
    pub fn cap_px(&self, sensor: usize) -> f64 {
        let s = &self.input.sensors[sensor];
        self.params.reprojection_cap_share * 0.5 * (f64::from(s.width) + f64::from(s.height))
    }

    /// The saved-free terms of a sensor (free, or free from a given start).
    pub fn saved_free(&self, sensor: usize) -> Vec<FrameTerm> {
        // A sensor that a kept base calibrated has its terms held at the base's values.
        if self.hold.sensors.contains(&sensor) {
            return vec![];
        }
        self.stated_free(sensor)
    }

    /// The terms whose saved state is free, held base or not.
    pub fn stated_free(&self, sensor: usize) -> Vec<FrameTerm> {
        let states = &self.input.sensors[sensor].states;
        FrameTerm::ALL
            .iter()
            .copied()
            .filter(|t| matches!(states.get(*t), TermState::Free | TermState::FreeFromGivenStart))
            .collect()
    }
}

/// The unit ray of a pixel in the camera frame.
pub fn camera_ray(camera: &Camera, pixel: &Vector2<f64>) -> Option<Vector3<f64>> {
    camera.back_project(pixel).ok().map(|r| r.direction.into_inner())
}

/// The ray of a pixel in the scene frame.
pub fn scene_ray(pose: &Pose, camera: &Camera, pixel: &Vector2<f64>) -> Option<SceneRay> {
    let d = camera_ray(camera, pixel)?;
    Some(SceneRay {
        origin: pose.centre(),
        direction: pose.direction_to_scene(&nalgebra::Unit::new_unchecked(d)),
    })
}

/// The pixel error of a point in an image, when it has a valid projection.
pub fn pixel_error(pose: &Pose, camera: &Camera, x: &Vector3<f64>, pixel: &Vector2<f64>) -> Option<f64> {
    camera.project(&pose.scene_to_camera(x)).valid_pixel().map(|p| (p - pixel).norm())
}

impl Recon {
    /// The principal-point offsets in their stored form.
    pub fn principal_record(&self) -> Vec<(u32, [f64; 2])> {
        self.principal.iter().map(|(i, d)| (*i, [d.x, d.y])).collect()
    }

    /// The principal-point offsets from their stored form.
    pub fn principal_from(record: &[(u32, [f64; 2])]) -> BTreeMap<u32, Vector2<f64>> {
        record.iter().map(|(i, d)| (*i, Vector2::new(d[0], d[1]))).collect()
    }

    /// The focal-length offsets in their stored form.
    pub fn focal_record(&self) -> Vec<(u32, f64)> {
        self.focal.iter().map(|(i, d)| (*i, *d)).collect()
    }

    /// The focal-length offsets from their stored form.
    pub fn focal_from(record: &[(u32, f64)]) -> BTreeMap<u32, f64> {
        record.iter().copied().collect()
    }

    /// The calibration of an image: its sensor's copy, with the image's own principal-point
    /// and focal-length offsets when it has them.
    pub fn camera_of(&self, ctx: &Ctx<'_>, image: u32) -> Option<Camera> {
        let camera = self.cameras.get(ctx.image_sensor.get(&image)?)?;
        let d = self.principal.get(&image).copied().unwrap_or_else(Vector2::zeros);
        let f = self.focal.get(&image).copied().unwrap_or(0.0);
        if d == Vector2::zeros() && f == 0.0 {
            return Some(*camera);
        }
        let t = camera.terms();
        camera.with_terms(FrameTerms { f: t.f + f, cx: t.cx + d.x, cy: t.cy + d.y, ..*t }).ok()
    }

    /// The key of the point of a track that an image sees: the one of the image's component.
    /// An image with no pose yet is one that growth tries, and growth has one component, 0.
    pub fn key_of(&self, track: u32, image: u32) -> PointKey {
        (track, self.component_of.get(&image).copied().unwrap_or(0))
    }

    /// The point of a track in the component of an image ([`Recon::key_of`]).
    pub fn point_of(&self, track: u32, image: u32) -> Option<&Point> {
        self.points.get(&self.key_of(track, image))
    }

    /// The length of the reconstruction: the largest distance between oriented camera centres,
    /// or the median distance of the points from the centroid of the centres when that is
    /// larger (a few start cameras close together do not make the length small).
    pub fn length(&self) -> f64 {
        let c: Vec<Vector3<f64>> = self.poses.values().map(|p| p.centre()).collect();
        let mut m = 0.0f64;
        for i in 0..c.len() {
            for j in i + 1..c.len() {
                m = m.max((c[i] - c[j]).norm());
            }
        }
        if !c.is_empty() {
            let centroid = c.iter().sum::<Vector3<f64>>() / c.len() as f64;
            let mut d: Vec<f64> =
                self.points.values().filter(|p| p.on).map(|p| (p.x - centroid).norm()).collect();
            if !d.is_empty() {
                d.sort_by(f64::total_cmp);
                m = m.max(d[d.len() / 2]);
            }
        }
        m
    }

    /// The active observations of an image.
    pub fn active_count(&self, ctx: &Ctx<'_>, image: u32) -> usize {
        ctx.image_obs.get(&image).map_or(0, |v| {
            v.iter()
                .filter(|(ti, _)| {
                    let id = ctx.input.tracks[*ti].id;
                    self.point_of(id, image).is_some_and(|p| p.on && p.active.contains(&image))
                })
                .count()
        })
    }

    /// The pose-validity rule after filtering: N_min active observations, spread over the
    /// image (the single-solution part is tested when the pose is made).
    pub fn pose_valid(&self, ctx: &Ctx<'_>, image: u32) -> Result<(), &'static str> {
        let Some(&s) = ctx.image_sensor.get(&image) else { return Err("no_sensor") };
        let mut pixels = Vec::new();
        for &(ti, _) in ctx.image_obs.get(&image).map_or(&[][..], |v| v.as_slice()) {
            let id = ctx.input.tracks[ti].id;
            if self.point_of(id, image).is_some_and(|p| p.on && p.active.contains(&image))
                && let Some(px) = ctx.pixel(ti, image)
            {
                pixels.push(px);
            }
        }
        // A kept camera's support on the kept points, outside the state, counts too.
        let (kept, kept_cells) = ctx.hold.kept_support.get(&image).copied().unwrap_or((0, 0));
        if pixels.len() + kept < ctx.params.min_pose_inliers {
            return Err("too_few_inliers");
        }
        let sensor = &ctx.input.sensors[s];
        let cells = pixels.iter().fold(kept_cells, |c, p| c | cell_bit(p, sensor.width, sensor.height));
        if (cells.count_ones() as usize) < ctx.params.pose_spread_cells {
            return Err("poor_inlier_spread");
        }
        Ok(())
    }

    /// The images of `images` whose pose fails [`Recon::pose_valid`], with the reason, in the
    /// order of `images` (each tested on its own, on the threads of the task).
    pub fn invalid_poses(&self, ctx: &Ctx<'_>, images: &[u32]) -> Vec<(u32, &'static str)> {
        images.par_iter().filter_map(|&i| self.pose_valid(ctx, i).err().map(|e| (i, e))).collect()
    }

    /// Whether a verified pair agrees with the poses `a` and `b` of its two images: at least
    /// [`Params::pair_agreement_share`] of the tracks that both images see lies within the
    /// absolute-pose threshold of the epipolar geometry of the two poses. It asks every shared
    /// track, also those with no point or with the observation rejected: a wrong pose keeps the
    /// few that fit it and rejects the rest, so the points of the state cannot show it. `None`: a
    /// pair that says nothing (a pure rotation, fewer shared tracks than N_min, one centre).
    pub fn pair_agrees(&self, ctx: &Ctx<'_>, pair: &PairIn, a: &Pose, b: &Pose) -> Option<bool> {
        let p = ctx.params;
        if pair.kind == SupportKind::Rotation || pair.a == pair.b || p.pair_agreement_share <= 0.0 {
            return None;
        }
        let (ca, cb) = (self.camera_of(ctx, pair.a)?, self.camera_of(ctx, pair.b)?);
        let size = |image: &u32| {
            let s = ctx.input.sensors.get(*ctx.image_sensor.get(image)?)?;
            Some(0.5 * (f64::from(s.width) + f64::from(s.height)))
        };
        let tau = p.pose_threshold_share * 0.5 * (size(&pair.a)? + size(&pair.b)?);
        let rotation = b.rotation * a.rotation.inverse();
        let t = (b.translation - rotation * a.translation).try_normalize(0.0)?;
        let e = skew(&t) * rotation.to_rotation_matrix().into_inner();
        let observe = |camera: &Camera, px: &Vector2<f64>| {
            let ray = camera_ray(camera, px)?;
            RayObservation::new(ray, &camera.project_with_derivatives(&ray)?.d_point)
        };
        let both: Vec<usize> = ctx
            .image_obs
            .get(&pair.a)?
            .iter()
            .map(|(ti, _)| *ti)
            .filter(|ti| ctx.track_obs[*ti].contains_key(&pair.b))
            .collect();
        let read = both.len().min(p.pair_agreement_tracks.max(p.min_pose_inliers));
        let (mut shared, mut near) = (0usize, 0usize);
        for ti in (0..read).map(|k| both[k * both.len() / read]) {
            let Some(pb) = ctx.pixel(ti, pair.b) else { continue };
            let Some(pa) = ctx.pixel(ti, pair.a) else { continue };
            let (Some(a), Some(b)) = (observe(&ca, &pa), observe(&cb, &pb)) else { continue };
            shared += 1;
            near += usize::from(essential::epipolar_error(&e, &RayPair { a, b }).is_some_and(|d| d <= tau));
        }
        (shared >= p.min_pose_inliers).then_some(near as f64 >= p.pair_agreement_share * shared as f64)
    }

    /// The sensors whose calibration growth trusts enough to ask the pairs: those with
    /// [`Params::k2_from_images`] oriented images. With fewer the focal length can still be far
    /// off, and then it bends every pose: on a development set of a shoe (pxc-kqne6) the block of
    /// three had an f 50 % too long, its pairs refuted ten of ten right images, and the set came
    /// out in two parts.
    pub fn trusted_sensors(&self, ctx: &Ctx<'_>) -> BTreeSet<usize> {
        let mut oriented: BTreeMap<usize, usize> = BTreeMap::new();
        for s in self.poses.keys().filter_map(|i| ctx.image_sensor.get(i)) {
            *oriented.entry(*s).or_default() += 1;
        }
        oriented.into_iter().filter(|(_, n)| *n >= ctx.params.k2_from_images).map(|(s, _)| s).collect()
    }

    /// The verified pairs that refute a pose of `image`, which has none in the state yet, and
    /// those asked (its pairs with the oriented images that say something), when more refute it
    /// than agree. Growth has one component.
    pub fn pairs_refute(
        &self,
        ctx: &Ctx<'_>,
        pairs: &[&PairIn],
        image: u32,
        pose: &Pose,
    ) -> Option<(usize, usize)> {
        let asked: Vec<bool> = pairs
            .iter()
            .filter_map(|pair| {
                if pair.a == image {
                    self.pair_agrees(ctx, pair, pose, self.poses.get(&pair.b)?)
                } else {
                    self.pair_agrees(ctx, pair, self.poses.get(&pair.a)?, pose)
                }
            })
            .collect();
        let against = asked.iter().filter(|agrees| !**agrees).count();
        (2 * against > asked.len()).then_some((against, asked.len()))
    }

    /// The groups of images whose poses are refuted by their verified pairs with the rest of their
    /// component ([`opposed_groups`]), one image or more each: wrong images agree with each other
    /// when one of them brought the others in, so votes counted for each image alone leave them
    /// (pxc-kqne6: five wrong cameras of a bowl). Kept cameras stay. With `sensors` only the pairs
    /// between images of these sensors are asked.
    pub fn refuted_groups(&self, ctx: &Ctx<'_>, sensors: Option<&BTreeSet<usize>>) -> Vec<RefutedGroup> {
        let of =
            |image: &u32| sensors.is_none_or(|t| ctx.image_sensor.get(image).is_some_and(|s| t.contains(s)));
        let asked: Vec<(usize, (u32, u32, bool))> = ctx
            .input
            .pairs
            .par_iter()
            .filter_map(|pair| {
                let component = self.component_of.get(&pair.a)?;
                if component != self.component_of.get(&pair.b)? || !of(&pair.a) || !of(&pair.b) {
                    return None;
                }
                let agrees =
                    self.pair_agrees(ctx, pair, self.poses.get(&pair.a)?, self.poses.get(&pair.b)?)?;
                Some((*component, (pair.a, pair.b, agrees)))
            })
            .collect();
        let refuted: BTreeSet<usize> = asked.iter().filter(|(_, v)| !v.2).map(|(c, _)| *c).collect();
        let mut out = Vec::new();
        for component in refuted {
            let votes: Vec<_> = asked.iter().filter(|(c, _)| *c == component).map(|(_, v)| *v).collect();
            out.extend(
                opposed_groups(&votes, |i| ctx.held(i))
                    .into_iter()
                    .map(|(images, against, asked)| RefutedGroup { component, images, against, asked }),
            );
        }
        out
    }

    /// Triangulates a track from its observations in the oriented images of one component, but
    /// those of `out` ((track id, image)), refines it by reprojection through the full camera
    /// model under `loss` (a robust loss from `prior` when given, see [`Recon::refine_point`]),
    /// and refits without observations above the cap. `None` when the rules of a new point are
    /// not met.
    pub fn triangulate(
        &self,
        ctx: &Ctx<'_>,
        track: usize,
        component: usize,
        loss: &Loss,
        prior: Option<Vector3<f64>>,
        out: &BTreeSet<(u32, u32)>,
    ) -> Option<Point> {
        let id = ctx.input.tracks[track].id;
        let mut obs: Vec<(u32, Vector2<f64>)> = ctx.track_obs[track]
            .keys()
            .filter(|i| self.poses.contains_key(i) && self.component_of.get(i) == Some(&component))
            .filter(|i| !out.contains(&(id, **i)))
            .filter_map(|&i| Some((i, ctx.pixel(track, i)?)))
            .collect();
        for _ in 0..3 {
            if obs.len() < 2 {
                return None;
            }
            let rays: Vec<SceneRay> = obs
                .iter()
                .filter_map(|(i, px)| scene_ray(self.poses.get(i)?, &self.camera_of(ctx, *i)?, px))
                .collect();
            if rays.len() != obs.len() {
                return None;
            }
            let (a, b, angle) = best_pair(&rays)?;
            if angle < ctx.params.point_min_angle_deg.to_radians() {
                return None;
            }
            let x0 = midpoint(&rays[a], &rays[b])?;
            let x = self.refine_point(ctx, track, &obs, x0, loss, prior)?;
            // Reject the worst observation above the cap and refit from the rest.
            let mut worst: Option<(usize, f64)> = None;
            for (k, (i, px)) in obs.iter().enumerate() {
                let s = *ctx.image_sensor.get(i)?;
                let e = pixel_error(self.poses.get(i)?, &self.camera_of(ctx, *i)?, &x, px)
                    .unwrap_or(f64::INFINITY);
                if e > ctx.cap_px(s) && worst.is_none_or(|(_, w)| e > w) {
                    worst = Some((k, e));
                }
            }
            match worst {
                Some((k, _)) => {
                    obs.remove(k);
                }
                None => {
                    let active: BTreeSet<u32> = obs.iter().map(|(i, _)| *i).collect();
                    return Some(Point { x, active, on: true });
                }
            }
        }
        None
    }

    /// Whether one scene point explains every observation of a track in the oriented images of
    /// this state, each within `limit(image)` pixels (sparse §5.4 "Stationary tracks"): a finite
    /// point from the best-conditioned pair of its rays refined by reprojection, else a point at
    /// a great distance in the mean direction of its rays. `None` when fewer than two of its
    /// observations are in oriented images.
    pub fn explains_track(&self, ctx: &Ctx<'_>, track: usize, limit: &dyn Fn(u32) -> f64) -> Option<bool> {
        let obs: Vec<(u32, Vector2<f64>)> = ctx.track_obs[track]
            .keys()
            .filter(|i| self.poses.contains_key(i))
            .filter_map(|&i| Some((i, ctx.pixel(track, i)?)))
            .collect();
        if obs.len() < 2 {
            return None;
        }
        let rays: Vec<SceneRay> = obs
            .iter()
            .filter_map(|(i, px)| scene_ray(self.poses.get(i)?, &self.camera_of(ctx, *i)?, px))
            .collect();
        if rays.len() != obs.len() {
            return Some(false);
        }
        let fits = |camera_point: &dyn Fn(&Pose) -> Vector3<f64>| {
            obs.iter().all(|(i, px)| {
                let (Some(pose), Some(camera)) = (self.poses.get(i), self.camera_of(ctx, *i)) else {
                    return false;
                };
                camera
                    .project(&camera_point(pose))
                    .valid_pixel()
                    .is_some_and(|p| (p - px).norm() <= limit(*i))
            })
        };
        if let Some((a, b, _)) = best_pair(&rays)
            && let Some(x0) = midpoint(&rays[a], &rays[b])
            && let Some(x) = self.refine_point_under(ctx, track, &obs, x0, &Loss::LEAST_SQUARES)
            && fits(&|pose: &Pose| pose.scene_to_camera(&x))
        {
            return Some(true);
        }
        // A point at a great distance: only the rotations of the cameras move it in the images.
        let Some(d) =
            rays.iter().map(|r| r.direction.into_inner()).sum::<Vector3<f64>>().try_normalize(1e-12)
        else {
            return Some(false);
        };
        Some(fits(&|pose: &Pose| pose.rotation * d))
    }

    /// Gauss–Newton on one point with its cameras fixed, under `loss`; every observation keeps
    /// a valid projection. Least squares starts from `x0`. A robust loss starts from `prior`, the
    /// point the last solve gave, else from the least-squares point: Cauchy is not convex, and a
    /// start pulled toward an observation that the solve rejected can find another minimum than
    /// the solve's, where that observation passes the filter again.
    fn refine_point(
        &self,
        ctx: &Ctx<'_>,
        track: usize,
        obs: &[(u32, Vector2<f64>)],
        x0: Vector3<f64>,
        loss: &Loss,
        prior: Option<Vector3<f64>>,
    ) -> Option<Vector3<f64>> {
        if loss.kind != LossKind::LeastSquares
            && let Some(x) = prior.and_then(|p| self.refine_point_under(ctx, track, obs, p, loss))
        {
            return Some(x);
        }
        let x = self.refine_point_under(ctx, track, obs, x0, &Loss::LEAST_SQUARES)?;
        if loss.kind == LossKind::LeastSquares {
            return Some(x);
        }
        self.refine_point_under(ctx, track, obs, x, loss)
    }

    /// [`Recon::refine_point`] under one loss: each observation reweighted as a whole with
    /// `ρ′(s)` of its whitened residual, as in the adjustment (Gauss–Newton on the exact
    /// gradient, so the step descends the robust cost).
    fn refine_point_under(
        &self,
        ctx: &Ctx<'_>,
        track: usize,
        obs: &[(u32, Vector2<f64>)],
        x0: Vector3<f64>,
        loss: &Loss,
    ) -> Option<Vector3<f64>> {
        let cost_at = |x: &Vector3<f64>| -> Option<f64> {
            let mut c = 0.0;
            for (i, px) in obs {
                let e = pixel_error(self.poses.get(i)?, &self.camera_of(ctx, *i)?, x, px)?;
                let s = ctx.sigma(track, *i);
                c += loss.weigh((e / s).powi(2)).0;
            }
            Some(c)
        };
        let mut x = x0;
        let mut cost = cost_at(&x)?;
        for _ in 0..15 {
            let mut h = Matrix3::zeros();
            let mut g = Vector3::zeros();
            for (i, px) in obs {
                let pose = self.poses.get(i)?;
                let cam = self.camera_of(ctx, *i)?;
                let d = cam.project_with_derivatives(&pose.scene_to_camera(&x))?;
                let s = ctx.sigma(track, *i);
                let j = d.d_point * pose.rotation.to_rotation_matrix().into_inner() / s;
                let r = (d.pixel - px) / s;
                let (_, root) = loss.weigh(r.norm_squared());
                let (j, r) = (j * root, r * root);
                h += j.transpose() * j;
                g += j.transpose() * r;
            }
            let step = h.cholesky()?.solve(&(-g));
            let mut alpha = 1.0;
            let mut moved = false;
            for _ in 0..8 {
                let trial = x + step * alpha;
                if let Some(c) = cost_at(&trial)
                    && c < cost
                {
                    let small = cost - c <= 1e-12 * cost;
                    x = trial;
                    cost = c;
                    moved = !small;
                    break;
                }
                alpha *= 0.5;
            }
            if !moved {
                break;
            }
        }
        x.iter().all(|v| v.is_finite()).then_some(x)
    }

    /// The points of `tracks` ((track index, component)) that the rules of a new point allow, in
    /// the order of `tracks`: each triangulated on its own ([`Recon::triangulate`]; under a
    /// robust loss from the point the state has), side by side on the threads of the task, then
    /// the two-view rule. That rule: once three or more images are oriented, the two images of a
    /// point seen by no other must also share a point that a third image sees, a point of the
    /// state or, with `growing` (the caller adds the points to the state), one earlier in the
    /// list.
    pub fn new_points(
        &self,
        ctx: &Ctx<'_>,
        tracks: &[(usize, usize)],
        loss: &Loss,
        out: &BTreeSet<(u32, u32)>,
        growing: bool,
    ) -> Vec<(PointKey, Point)> {
        self.new_points_refused(ctx, tracks, loss, out, growing, &mut Vec::new())
    }

    /// [`Recon::new_points`]; the tracks of `tracks` that triangulation refused
    /// ([`Recon::triangulate`] gave none; not those that the two-view rule refused) are added to
    /// `refused`, in their order.
    pub fn new_points_refused(
        &self,
        ctx: &Ctx<'_>,
        tracks: &[(usize, usize)],
        loss: &Loss,
        out: &BTreeSet<(u32, u32)>,
        growing: bool,
        refused: &mut Vec<(usize, usize)>,
    ) -> Vec<(PointKey, Point)> {
        // A continued state holds only its changed tracks (a kept track keeps the base's point).
        let scoped: Vec<(usize, usize)>;
        let tracks = if ctx.hold.any() {
            scoped = tracks.iter().copied().filter(|(ti, _)| ctx.in_scope(*ti)).collect();
            &scoped[..]
        } else {
            tracks
        };
        let key = |&(ti, c): &(usize, usize)| (ctx.input.tracks[ti].id, c);
        let found: Vec<Option<Point>> = tracks
            .par_iter()
            .with_min_len(64)
            .map(|t| {
                let prior = self.points.get(&key(t)).filter(|p| p.on).map(|p| p.x);
                self.triangulate(ctx, t.0, t.1, loss, prior, out)
            })
            .collect();
        // The pairs that the rule asks about, and whether a third image sees a point of each.
        let pair = |p: &Point| match (p.active.first(), p.active.last()) {
            (Some(&a), Some(&b)) if p.active.len() == 2 => Some((a, b)),
            _ => None,
        };
        let free = self.poses.len() < 3;
        let mut third: BTreeMap<(u32, u32), bool> = if free {
            BTreeMap::new()
        } else {
            found.iter().flatten().filter_map(pair).map(|ab| (ab, false)).collect()
        };
        for p in self.points.values().filter(|p| p.on) {
            see_pairs(&mut third, &p.active);
        }
        // The image pairs of a loop that its joint decision checked ([`crate::loops`]).
        for pair in &ctx.input.loop_pairs {
            if let Some(seen) = third.get_mut(pair) {
                *seen = true;
            }
        }
        let mut points = Vec::new();
        for (t, p) in tracks.iter().zip(found) {
            let Some(p) = p else {
                refused.push(*t);
                continue;
            };
            if !free && pair(&p).is_some_and(|ab| third.get(&ab) != Some(&true)) {
                continue;
            }
            if growing {
                see_pairs(&mut third, &p.active);
            }
            points.push((key(t), p));
        }
        points
    }

    /// The largest triangulation angle of a point over its active observations.
    pub fn point_angle(&self, ctx: &Ctx<'_>, key: PointKey) -> Option<f64> {
        let p = self.points.get(&key)?;
        self.angle_over(ctx, key, &p.active)
    }

    /// The largest triangulation angle of a point over the observations of `images` (a point
    /// of this reconstruction; none when it is not one).
    pub fn angle_over<'i>(
        &self,
        ctx: &Ctx<'_>,
        key: PointKey,
        images: impl IntoIterator<Item = &'i u32>,
    ) -> Option<f64> {
        self.points.get(&key)?;
        let ti = *ctx.track_index.get(&key.0)?;
        let rays: Vec<SceneRay> = images
            .into_iter()
            .filter_map(|i| scene_ray(self.poses.get(i)?, &self.camera_of(ctx, *i)?, &ctx.pixel(ti, *i)?))
            .collect();
        let mut best = 0.0f64;
        for i in 0..rays.len() {
            for j in i + 1..rays.len() {
                best = best.max(triangulation_angle(&rays[i].direction, &rays[j].direction));
            }
        }
        Some(best)
    }

    /// Switches off points with fewer than two active observations.
    pub fn prune_points(&mut self) -> usize {
        self.prune_short(2)
    }

    /// Switches off points with fewer than `min` active observations (at least two).
    pub fn prune_short(&mut self, min: usize) -> usize {
        let min = min.max(2);
        let mut n = 0;
        for p in self.points.values_mut() {
            if p.on && p.active.len() < min {
                p.on = false;
                n += 1;
            }
        }
        n
    }

    /// Refines again, cameras fixed, under `loss`, the given points from their active
    /// observations; a point whose refit fails is switched off. After a rejection the rest of a
    /// track no longer carries the pull of the rejected observation: a rejection test that
    /// does not refit judges the rest at a point that the next solve moves, so an observation
    /// passes the test before the solve and fails it after, and the observation set never
    /// settles (phone-28, pxc-2yf2).
    pub fn refit(&mut self, ctx: &Ctx<'_>, points: &BTreeSet<PointKey>, loss: &Loss) {
        let points: Vec<PointKey> = points.iter().copied().collect();
        let fitted: Vec<Option<Option<Vector3<f64>>>> = points
            .par_iter()
            .with_min_len(64)
            .map(|id| {
                let ti = *ctx.track_index.get(&id.0)?;
                let p = self.points.get(id).filter(|p| p.on && p.active.len() >= 2)?;
                let obs: Option<Vec<(u32, Vector2<f64>)>> =
                    p.active.iter().map(|&i| Some((i, ctx.pixel(ti, i)?))).collect();
                Some(obs.and_then(|obs| self.refine_point(ctx, ti, &obs, p.x, loss, Some(p.x))))
            })
            .collect();
        for (id, x) in points.into_iter().zip(fitted) {
            let Some(x) = x else { continue };
            if let Some(p) = self.points.get_mut(&id) {
                match x {
                    Some(x) => p.x = x,
                    None => p.on = false,
                }
            }
        }
    }

    /// The points among `keys` that fail the angle rule of a point with the observations they
    /// still have: no two of their rays meet at [`Params::point_min_angle_deg`] or more (the rule
    /// of [`Recon::triangulate`]). A rejection can leave a point with rays that do not determine
    /// its depth (sparse §5.5 "End": the point rules counted with only the observations that
    /// pass the final checks).
    pub fn below_angle(&self, ctx: &Ctx<'_>, keys: &BTreeSet<PointKey>) -> Vec<PointKey> {
        let min = ctx.params.point_min_angle_deg.to_radians();
        let keys: Vec<PointKey> = keys.iter().copied().collect();
        keys.into_par_iter()
            .with_min_len(256)
            .filter(|k| {
                let Some(p) = self.points.get(k).filter(|p| p.on) else { return false };
                let Some(&ti) = ctx.track_index.get(&k.0) else { return false };
                let rays: Option<Vec<SceneRay>> = p
                    .active
                    .iter()
                    .map(|&i| scene_ray(self.poses.get(&i)?, &self.camera_of(ctx, i)?, &ctx.pixel(ti, i)?))
                    .collect();
                rays.and_then(|r| best_pair(&r)).is_none_or(|(_, _, angle)| angle < min)
            })
            .collect()
    }

    /// Removes an image: its pose and its observations.
    pub fn remove_image(&mut self, image: u32) {
        self.poses.remove(&image);
        self.principal.remove(&image);
        self.focal.remove(&image);
        self.component_of.remove(&image);
        for p in self.points.values_mut() {
            p.active.remove(&image);
        }
    }
}

/// Images of one component that their verified pairs with the rest of it refute
/// ([`Recon::refuted_groups`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefutedGroup {
    pub component: usize,
    pub images: BTreeSet<u32>,
    /// The pairs with the rest of the component that refute the group, and those asked.
    pub against: usize,
    pub asked: usize,
}

impl RefutedGroup {
    /// The reason of an image that leaves with the group.
    pub fn reason(&self) -> String {
        format!("refuted_by_pairs ({} of {})", self.against, self.asked)
    }
}

/// The groups of images that stand against the rest by the votes of their pairs (image, image,
/// whether the pair agrees with the two poses), each with the pairs to the rest that refute it
/// and those asked. Every image starts as a group; the two groups with the largest surplus of
/// agreeing pairs over refuting ones between them join, until no two have a surplus. The largest
/// group (the one of the `held` images, when there are any) is the rest, and takes the groups
/// that its own pairs do not refute: no vote says nothing. Greedy joining of this kind is the usual
/// answer to correlation clustering (Bansal, Blum, Chawla 2004), whose exact form is NP-hard.
/// Ties go to the lower images, so the result does not depend on the order of the votes.
fn opposed_groups(
    votes: &[(u32, u32, bool)],
    held: impl Fn(u32) -> bool,
) -> Vec<(BTreeSet<u32>, usize, usize)> {
    let mut all = VoteGroups::default();
    for &(a, b, agrees) in votes {
        for (i, j) in [(a, b), (b, a)] {
            all.images.entry(i).or_default().insert(i);
            let n = all.between.entry(i).or_default().entry(j).or_default();
            *(if agrees { &mut n.0 } else { &mut n.1 }) += 1;
        }
    }
    let kept: Vec<u32> = all.images.keys().copied().filter(|i| held(*i)).collect();
    for i in kept.iter().skip(1) {
        all.join(kept[0], *i);
    }
    let mut queue: BinaryHeap<(i64, Reverse<u32>, Reverse<u32>)> = BinaryHeap::new();
    for &a in all.images.keys() {
        queue.extend(
            all.surpluses(a).filter(|(c, s)| *c > a && *s > 0).map(|(c, s)| (s, Reverse(a), Reverse(c))),
        );
    }
    while let Some((s, Reverse(a), Reverse(b))) = queue.pop() {
        // An entry from before one of the two groups changed: the join pushed the new one.
        if all.surplus(a, b) != Some(s) {
            continue;
        }
        all.join(a, b);
        queue.extend(
            all.surpluses(a).filter(|(_, s)| *s > 0).map(|(c, s)| (s, Reverse(a.min(c)), Reverse(a.max(c)))),
        );
    }
    let Some(mut rest) = all
        .images
        .iter()
        .max_by_key(|(i, g)| (kept.first().is_some_and(|k| g.contains(k)), g.len(), Reverse(**i)))
        .map(|(i, _)| *i)
    else {
        return Vec::new();
    };
    while let Some(other) = all
        .images
        .keys()
        .copied()
        .filter(|i| *i != rest)
        .map(|i| (all.surplus(rest, i).unwrap_or(0), Reverse(i)))
        .max()
        .filter(|(s, _)| *s >= 0)
        .map(|(_, Reverse(i))| i)
    {
        all.join(rest, other);
        rest = rest.min(other);
    }
    let votes_of_rest = all.between.remove(&rest).unwrap_or_default();
    all.images.remove(&rest);
    all.images
        .into_iter()
        .map(|(i, images)| {
            let (with, against) = votes_of_rest.get(&i).copied().unwrap_or_default();
            (images, against, with + against)
        })
        .collect()
}

/// The state of [`opposed_groups`]: groups of images, each under its lowest image, and the
/// agreeing and refuting pairs between two groups, kept in both directions.
#[derive(Default)]
struct VoteGroups {
    images: BTreeMap<u32, BTreeSet<u32>>,
    between: BTreeMap<u32, BTreeMap<u32, (usize, usize)>>,
}

impl VoteGroups {
    /// The agreeing pairs of `a` with each group it has pairs with, less the refuting ones.
    fn surpluses(&self, a: u32) -> impl Iterator<Item = (u32, i64)> + '_ {
        self.between
            .get(&a)
            .into_iter()
            .flatten()
            .map(|(c, (with, against))| (*c, *with as i64 - *against as i64))
    }

    /// The same for the groups `a` and `b`; `None` without a pair between them.
    fn surplus(&self, a: u32, b: u32) -> Option<i64> {
        self.between.get(&a)?.get(&b).map(|(with, against)| *with as i64 - *against as i64)
    }

    /// Joins the groups `a` and `b` under the lower of the two.
    fn join(&mut self, a: u32, b: u32) {
        let (a, b) = (a.min(b), a.max(b));
        if let Some(moved) = self.images.remove(&b) {
            self.images.entry(a).or_default().extend(moved);
        }
        for (c, n) in self.between.remove(&b).unwrap_or_default() {
            if let Some(m) = self.between.get_mut(&c) {
                m.remove(&b);
            }
            if c == a {
                continue;
            }
            for (i, j) in [(a, c), (c, a)] {
                let sum = self.between.entry(i).or_default().entry(j).or_default();
                *sum = (sum.0 + n.0, sum.1 + n.1);
            }
        }
    }
}

/// Marks the pairs of `third` whose two images are both of `active`, the images of a point that
/// three or more see. By the pairs of the point or by those of `third`, whichever are fewer, so
/// a long track costs no square of its length.
fn see_pairs(third: &mut BTreeMap<(u32, u32), bool>, active: &BTreeSet<u32>) {
    let n = active.len();
    if n < 3 {
        return;
    }
    if n * (n - 1) / 2 <= third.len() {
        for (k, &a) in active.iter().enumerate() {
            for &b in active.iter().skip(k + 1) {
                if let Some(seen) = third.get_mut(&(a, b)) {
                    *seen = true;
                }
            }
        }
    } else {
        for ((a, b), seen) in third.iter_mut().filter(|(_, seen)| !**seen) {
            *seen = active.contains(a) && active.contains(b);
        }
    }
}

/// The cell of a pixel in a 4 × 4 grid of the image, as one bit of sixteen.
pub fn cell_bit(p: &Vector2<f64>, width: u32, height: u32) -> u16 {
    let cx = (((p.x + 0.5) / f64::from(width)) * 4.0).floor().clamp(0.0, 3.0) as u16;
    let cy = (((p.y + 0.5) / f64::from(height)) * 4.0).floor().clamp(0.0, 3.0) as u16;
    1 << (4 * cy + cx)
}

/// The cells of a 4 × 4 grid of the image that hold at least one pixel.
pub fn spread_cells(pixels: &[Vector2<f64>], width: u32, height: u32) -> usize {
    pixels.iter().fold(0u16, |cells, p| cells | cell_bit(p, width, height)).count_ones() as usize
}

/// The adjustment problem built from a state, with the maps back.
#[derive(Clone, Debug)]
pub struct Built {
    pub problem: Problem,
    pub images: Vec<u32>,
    /// The key of each point of the problem.
    pub tracks: Vec<PointKey>,
    pub sensors: Vec<usize>,
    /// (track id, image) of each observation.
    pub keys: Vec<(u32, u32)>,
    /// The sensors whose images' principal-point offsets are free in place of their cx, cy,
    /// each with every oriented image of the state that it has.
    pub per_image: BTreeMap<usize, Vec<u32>>,
}

/// Builds the problem: the free images (all when `None`), the fixed oriented images that see
/// their points, the points seen by a free image (all switched-on points when `None`), and
/// the given free terms per sensor. A kept camera of a continued state ([`Ctx::held`]) is never
/// free; with `None` the points that only kept cameras see are in the problem too.
pub fn build(
    ctx: &Ctx<'_>,
    recon: &Recon,
    free_images: Option<&BTreeSet<u32>>,
    free_terms: &BTreeMap<usize, Vec<FrameTerm>>,
) -> Built {
    let is_free = |i: u32| !ctx.held(i) && free_images.is_none_or(|f| f.contains(&i));
    // The points of the problem in point order, and the images that see them (a set: the same
    // on any number of threads).
    let points: Vec<(&PointKey, &Point)> = recon.points.iter().collect();
    let point_ids: Vec<PointKey> = points
        .par_iter()
        .with_min_len(1024)
        .filter(|(_, p)| {
            p.on && p.active.len() >= 2 && (free_images.is_none() || p.active.iter().any(|&i| is_free(i)))
        })
        .map(|(id, _)| **id)
        .collect();
    let mut camera_set: BTreeSet<u32> = point_ids
        .par_iter()
        .with_min_len(1024)
        .fold(BTreeSet::new, |mut set, id| {
            set.extend(recon.points[id].active.iter().copied());
            set
        })
        .reduce(BTreeSet::new, |mut a, b| {
            a.extend(b);
            a
        });
    if let Some(f) = free_images {
        camera_set.extend(f.iter().filter(|i| recon.poses.contains_key(i)));
    }
    // Order: per component, its reference first, then by image id. The problem numbers the
    // components that have a camera densely (a removed component leaves no gap, which would
    // be a component with no gauge).
    let mut images: Vec<u32> = Vec::new();
    let mut slot_of_component: BTreeMap<usize, usize> = BTreeMap::new();
    for (c, r) in recon.references.iter().enumerate() {
        let before = images.len();
        if camera_set.contains(r) {
            images.push(*r);
        }
        images.extend(camera_set.iter().copied().filter(|i| i != r && recon.component_of.get(i) == Some(&c)));
        if images.len() > before {
            let next = slot_of_component.len();
            slot_of_component.insert(c, next);
        }
    }
    let sensors: Vec<usize> = recon.cameras.keys().copied().collect();
    let sensor_slot: BTreeMap<usize, usize> = sensors.iter().enumerate().map(|(k, s)| (*s, k)).collect();
    let image_slot: BTreeMap<u32, usize> = images.iter().enumerate().map(|(k, i)| (*i, k)).collect();
    let mut problem = Problem { sensors: vec![], cameras: vec![], points: vec![], observations: vec![] };
    // A principal point per image: where a solve frees the sensor's cx and cy, it frees each
    // free image's offset instead and holds the sensor's two terms (the two together have a
    // null direction); write_back moves the mean offset into the sensor's terms, but not into
    // a sensor whose terms a kept base holds (sparse §5.5 "`base` = `keep`").
    let mut per_image: BTreeSet<usize> = BTreeSet::new();
    // A focal length per image: where a solve frees (or a held base saved free) the sensor's f,
    // it frees each free image's offset too, under its prior about the sensor's f (the prior
    // leaves no null direction, so the sensor's f stays free).
    let mut focal_per_image: BTreeSet<usize> = BTreeSet::new();
    for s in &sensors {
        let camera = recon.cameras[s];
        let mut free = free_terms.get(s).cloned().unwrap_or_default();
        // A held base sensor whose cx and cy are saved free: the offsets of this run's images
        // are free, the sensor's terms held.
        let free_or_held = |t: FrameTerm| {
            free.contains(&t) || (ctx.hold.sensors.contains(s) && ctx.stated_free(*s).contains(&t))
        };
        if ctx.params.focal_length_per_image && free_or_held(FrameTerm::F) {
            focal_per_image.insert(*s);
        }
        if ctx.params.principal_point_per_image && free_or_held(FrameTerm::Cx) && free_or_held(FrameTerm::Cy)
        {
            free.retain(|t| !matches!(t, FrameTerm::Cx | FrameTerm::Cy));
            per_image.insert(*s);
        }
        problem.sensors.push(SensorBlock { camera, free });
    }
    for i in &images {
        let s = ctx.image_sensor.get(i).copied();
        let sensor = s.and_then(|s| sensor_slot.get(&s)).copied().unwrap_or(0);
        problem.cameras.push(CameraBlock {
            pose: recon.poses[i],
            sensor,
            fixed: !is_free(*i),
            component: recon.component_of.get(i).and_then(|c| slot_of_component.get(c)).copied().unwrap_or(0),
            principal: recon.principal.get(i).copied().unwrap_or_else(Vector2::zeros),
            principal_free: is_free(*i) && s.is_some_and(|s| per_image.contains(&s)),
            focal: recon.focal.get(i).copied().unwrap_or(0.0),
            focal_prior: s
                .filter(|s| is_free(*i) && focal_per_image.contains(s))
                .and_then(|s| Some(ctx.params.focal_length_prior * recon.cameras.get(&s)?.terms().f)),
        });
    }
    // The observations of each point on its own (on the threads of the task), then numbered in
    // point order.
    type Seen = (PointKey, Vector3<f64>, Vec<(u32, usize, Vector2<f64>, f64)>);
    let seen: Vec<Seen> = point_ids
        .par_iter()
        .with_min_len(256)
        .filter_map(|&id| {
            let ti = *ctx.track_index.get(&id.0)?;
            let p = &recon.points[&id];
            let obs: Vec<_> = p
                .active
                .iter()
                .filter_map(|&i| Some((i, *image_slot.get(&i)?, ctx.pixel(ti, i)?, ctx.sigma(ti, i))))
                .collect();
            (!obs.is_empty()).then_some((id, p.x, obs))
        })
        .collect();
    let mut keys = Vec::with_capacity(seen.iter().map(|s| s.2.len()).sum());
    let mut tracks = Vec::with_capacity(seen.len());
    problem.observations.reserve(keys.capacity());
    for (id, x, obs) in seen {
        let slot = problem.points.len();
        for (i, camera, pixel, sigma) in obs {
            problem.observations.push(Observation { camera, point: slot, pixel, sigma });
            keys.push((id.0, i));
        }
        problem.points.push(x);
        tracks.push(id);
    }
    let per_image = per_image
        .into_iter()
        .filter(|s| !ctx.hold.sensors.contains(s))
        .map(|s| (s, recon.poses.keys().copied().filter(|i| ctx.image_sensor.get(i) == Some(&s)).collect()))
        .collect();
    Built { problem, images, tracks, sensors, keys, per_image }
}

/// Writes a solved problem back into the state. The principal-point offsets of a sensor
/// whose offsets were free are centred: their mean moves into the sensor's cx, cy, which
/// changes no projection (the sensor's principal point is then the mean of its images').
pub fn write_back(recon: &mut Recon, built: &Built) {
    for (k, i) in built.images.iter().enumerate() {
        let cam = &built.problem.cameras[k];
        if !cam.fixed {
            recon.poses.insert(*i, cam.pose);
            if cam.principal_free {
                recon.principal.insert(*i, cam.principal);
            }
            if cam.focal_free().is_some() {
                recon.focal.insert(*i, cam.focal);
            }
        }
    }
    for (k, s) in built.sensors.iter().enumerate() {
        recon.cameras.insert(*s, built.problem.sensors[k].camera);
    }
    for (s, images) in &built.per_image {
        centre_principal(recon, images, *s);
    }
    for (k, id) in built.tracks.iter().enumerate() {
        if let Some(p) = recon.points.get_mut(id) {
            p.x = built.problem.points[k];
        }
    }
}

/// Moves the mean principal-point offset of the oriented images of sensor `s` into the
/// sensor's cx, cy; every oriented image of the sensor keeps its principal point.
fn centre_principal(recon: &mut Recon, images: &[u32], s: usize) {
    if images.is_empty() {
        return;
    }
    let offset = |recon: &Recon, i: &u32| recon.principal.get(i).copied().unwrap_or_else(Vector2::zeros);
    let mean = images.iter().map(|i| offset(recon, i)).sum::<Vector2<f64>>() / images.len() as f64;
    let Some(camera) = recon.cameras.get(&s) else { return };
    let t = *camera.terms();
    let Ok(centred) = camera.with_terms(FrameTerms { cx: t.cx + mean.x, cy: t.cy + mean.y, ..t }) else {
        return;
    };
    recon.cameras.insert(s, centred);
    for i in images {
        let d = offset(recon, i) - mean;
        recon.principal.insert(*i, d);
    }
}

/// The rejections of one check, by the limit that rejected them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Rejected {
    /// The rejected (track id, image) keys of the built problem.
    pub keys: Vec<(u32, u32)>,
    /// Above the normalised limit; above the image-size cap (an observation above both counts
    /// in both); with no valid projection.
    pub normalised: u64,
    pub cap: u64,
    pub invalid: u64,
}

/// The outlier rule (plans/fv/sparse.md §5.6 "Robust loss and outliers"): a projection is
/// rejected when its normalised residual (pixel length over its standard deviation) is above
/// k × the RMS of the normalised residuals (the RMS never below 1), or when its pixel residual
/// is above the image-size cap. The two limits are tested apart, each in its own unit.
pub fn outliers_by_limit(ctx: &Ctx<'_>, built: &Built) -> Rejected {
    outliers_by_limit_held(ctx, built, &|_| false)
}

/// [`outliers_by_limit`] where an observation for which `held` is true, one that passed the check
/// of the round before, is rejected by the normalised limit and by the image-size cap only above
/// (1 + [`crate::Params::outlier_band`]) × each (the end sequence's check, plans/fv/sparse.md
/// §5.5 "End"). The RMS of the limit is the same for every observation. The cap has the band
/// too: at the cap alone two or three observations a round crossed it by a little after each
/// solve, and the end sequence after the track extension on fullframe-2047 rejected 2, 3, 2, 3
/// in its rounds 4 to 7 with none over the normalised limit, and did not settle (pxc-codz).
pub fn outliers_by_limit_held(
    ctx: &Ctx<'_>,
    built: &Built,
    held: &(dyn Fn(&(u32, u32)) -> bool + Sync),
) -> Rejected {
    let res = residuals(&built.problem);
    let norm: Vec<Option<(f64, f64)>> = res
        .par_iter()
        .zip(built.problem.observations.par_iter())
        .with_min_len(1024)
        .map(|(r, o)| r.map(|r| (r.norm() / o.sigma, r.norm())))
        .collect();
    // The RMS sums in observation order.
    let valid: Vec<f64> = norm.iter().flatten().map(|(n, _)| *n).collect();
    let rms = if valid.is_empty() {
        1.0
    } else {
        (valid.iter().map(|v| v * v).sum::<f64>() / valid.len() as f64).sqrt()
    };
    let limit = ctx.params.outlier_k * rms.max(1.0);
    let widen = 1.0 + ctx.params.outlier_band.max(0.0);
    let held_limit = limit * widen;
    // Each observation's test on its own (on the threads of the task), counted in order.
    let over: Vec<Option<(bool, bool)>> = norm
        .par_iter()
        .zip(built.keys.par_iter())
        .with_min_len(1024)
        .map(|(n, key)| {
            let sensor = ctx.image_sensor.get(&key.1).copied().unwrap_or(0);
            let (limit, cap) = if held(key) {
                (held_limit, ctx.cap_px(sensor) * widen)
            } else {
                (limit, ctx.cap_px(sensor))
            };
            n.map(|(normalised, px)| (normalised > limit, px > cap))
        })
        .collect();
    let mut out = Rejected::default();
    for (k, o) in over.iter().enumerate() {
        let (over_norm, over_cap) = match o {
            None => {
                out.invalid += 1;
                (true, false)
            }
            Some((over_norm, over_cap)) => {
                out.normalised += u64::from(*over_norm);
                out.cap += u64::from(*over_cap);
                (*over_norm, *over_cap)
            }
        };
        if over_norm || over_cap {
            out.keys.push(built.keys[k]);
        }
    }
    out
}

/// The rejected keys of [`outliers_by_limit`].
pub fn outliers(ctx: &Ctx<'_>, built: &Built) -> Vec<(u32, u32)> {
    outliers_by_limit(ctx, built).keys
}

/// Applies rejected keys to the state.
pub fn reject(recon: &mut Recon, keys: &[(u32, u32)]) {
    for (track, image) in keys {
        let key = recon.key_of(*track, *image);
        if let Some(p) = recon.points.get_mut(&key) {
            p.active.remove(image);
        }
    }
}

/// A fingerprint of values (FNV-1a over their bits), for the input identity of a retry.
pub fn fingerprint(values: impl IntoIterator<Item = u64>) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for v in values {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::opposed_groups;
    use std::collections::BTreeSet;

    /// The votes of ten images: 0-6 agree with each other, and so do 7-9, which one wrong image
    /// brought in. Images `i` and `i + 1` of the two groups refute each other.
    fn votes() -> Vec<(u32, u32, bool)> {
        let inside = |lo: u32, hi: u32| (lo..hi).flat_map(move |a| (a + 1..hi).map(move |b| (a, b, true)));
        inside(0, 7).chain(inside(7, 10)).chain([(5, 7, false), (6, 8, false), (4, 9, false)]).collect()
    }

    /// Wrong images that agree with each other leave together: each of 7-9 has two pairs that
    /// agree and one that refutes it, so its own count would keep it.
    #[test]
    fn wrong_images_that_agree_with_each_other_leave_together() {
        let out = opposed_groups(&votes(), |_| false);
        assert_eq!(out, vec![(BTreeSet::from([7, 8, 9]), 3, 3)]);
        // Kept cameras are the rest, however few they are.
        let out = opposed_groups(&votes(), |i| i == 8);
        assert_eq!(out, vec![((0..7).collect(), 3, 3)]);
    }

    /// Two groups without more refuting pairs than agreeing ones between them are one.
    #[test]
    fn a_tie_or_no_vote_refutes_nothing() {
        let mut even = votes();
        even.extend([(0, 7, true), (1, 8, true), (2, 9, true)]);
        assert!(opposed_groups(&even, |_| false).is_empty());
        let apart: Vec<_> = votes().into_iter().filter(|v| v.2).collect();
        assert!(opposed_groups(&apart, |_| false).is_empty());
    }
}
