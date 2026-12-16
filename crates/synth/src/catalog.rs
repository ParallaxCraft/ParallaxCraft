//! The scenes of synth v1 (plans/fv/evaluation.md §8.3; row M1-11): every scene that the M1
//! tests name, with its geometry, its capture and its authored statement. [`catalog`] lists the
//! acceptance scenes and [`development`] their development copies (other seeds, apart; plan
//! §8.7). All are tiny (10 to 30 images of at most 0.3 MP), rendered in seconds on the CPU.
//!
//! | Scene | Family | Purpose |
//! | --- | --- | --- |
//! | `object` | object | rings at two heights and a free path around boxes on a table, a ruler with three targets, a moving backdrop masked out |
//! | `plane` | object | the analytic plane `z = 0` with five targets, a near-nadir block |
//! | `aerial` | aerial | terrain with buildings and a lake, crossing nadir and oblique lines, positions with noise and bias, ground targets |
//! | `corridor` | underground | a rough tube along a loop whose two legs pass 0.6 m apart, a lamp on the camera, survey stations |
//! | `hard-pure-rotation` | hard | one camera centre: no 3D reconstruction with translation |
//! | `hard-plane-nadir` | hard | a plane under parallel nadir views at one height: f, cx, cy, k1, p1 and p2 are not observable (the dome effect); with the calibration held, everything is |
//! | `hard-plane-oblique` | hard | the same plane under convergent oblique views: every term observable |
//! | `hard-repeated` | hard | a texture with a known period of 0.4 m under a nadir block |
//! | `hard-line` | hard | two groups that share only points on one rod: the link is refused |
//! | `hard-distortion` | hard | strong non-uniform distortion |
//! | `hard-weak-link` | hard | two rich groups joined by a few points: two components |
//! | `hard-critical-link` | hard | two rich groups joined across a cut by one true link: one component |
//! | `hard-end-split` | hard | two groups joined only through one bridge image whose points cover two cells of its grid: the end sequence removes it, two components |
//! | `fisheye-ring` | fisheye | a room with an object, fisheye cameras of mixed orientations, targets past 90° |
//! | `fisheye-rotation` | fisheye | fisheye pure rotation |
//! | `fisheye-full-field` | fisheye | D19: the connection and a required region exist only through the outer field; a region below the requested confidence covered by two virtual views of one image |
//! | `lens-*` | lens | the lens and calibration cases of the calibration-recovery target |

use nalgebra::Vector3;
use parallaxcraft_types::Pose;
use parallaxcraft_types::sensor::FrameTerms;
use serde::{Deserialize, Serialize};

use crate::scene::{
    Aabb, Backdrop, Ground, Lighting, Piece, Scene, Target, Tube, Water, Wave, look_at, look_at_rolled,
    terrain_height,
};
use crate::statement::{Authored, EndRule, FullFieldSpec, Graph, LinkRule, Outcome, RegionSpec, Status};
use crate::texture::{Texture, TextureKind, fold};
use crate::{Effects, Lens, Role, SceneSpec, Shot, StartRule, SynthError};

/// The layout of a scene: its geometry and capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SceneKind {
    Object,
    Plane,
    Aerial,
    Corridor,
    PureRotation,
    PlaneNadir,
    PlaneOblique,
    RepeatedTexture,
    LineSubmodels,
    StrongDistortion,
    WeakLink,
    CriticalLink,
    /// Two groups joined only through a bridge image that fails the pose-validity rule.
    EndSplit,
    FisheyeRing,
    FisheyeRotation,
    FisheyeFullField,
    /// A ring around the object for a lens case: the lens and the start rule come from the spec.
    LensRing,
    /// One camera whose images are partly turned by 90° (width and height swapped) and partly
    /// cropped.
    LensSwappedCropped,
}

/// A scene made from its spec: geometry, shots, the authored statement, and the reference
/// positions file of a scene that has one.
#[derive(Clone, Debug)]
pub struct Built {
    pub scene: Scene,
    pub shots: Vec<Shot>,
    pub authored: Authored,
    pub positions: Option<String>,
}

fn base(name: &str, kind: SceneKind, width: u32, height: u32, lens: Lens, cameras: usize) -> SceneSpec {
    SceneSpec {
        name: name.into(),
        kind,
        seed: 7,
        width,
        height,
        lens,
        cameras,
        samples: 2,
        start: StartRule::Exif,
        effects: Effects::default(),
        role: Role::Acceptance,
    }
}

fn terms(f: f64, set: impl FnOnce(&mut FrameTerms)) -> FrameTerms {
    let mut t = FrameTerms::pinhole(f);
    set(&mut t);
    t
}

/// The corner of a 480 × 360 image is 300 px from the centre; at f = 420 px its normalised
/// radius is 300/420, and a k2 moves it by `f · k2 · r⁵`: 12 px.
pub const K2_12PX: f64 =
    12.0 / (420.0 * 0.714_285_714_285_714_3 * 0.510_204_081_632_653 * 0.510_204_081_632_653);

/// The spec of each lens case.
fn lens_cases() -> Vec<SceneSpec> {
    let ring = |name: &str, lens: Lens, start: StartRule| SceneSpec {
        start,
        ..base(name, SceneKind::LensRing, 480, 360, lens, 14)
    };
    let mild = terms(420.0, |t| {
        t.k1 = -0.06;
        t.k2 = 0.02;
    });
    vec![
        ring("lens-none", Lens::pinhole(420.0), StartRule::Exif),
        ring("lens-k2", Lens::frame(terms(420.0, |t| t.k2 = K2_12PX)), StartRule::Exif),
        ring(
            "lens-pp",
            Lens::frame(terms(420.0, |t| {
                t.cy = 18.0;
                t.k1 = -0.05;
            })),
            StartRule::Exif,
        ),
        ring("lens-f-minus15", Lens::frame(mild), StartRule::ExifScaled { factor: 0.85 }),
        ring("lens-f-plus13", Lens::frame(mild), StartRule::ExifScaled { factor: 1.13 }),
        ring("lens-f-plus30", Lens::frame(mild), StartRule::ExifScaled { factor: 1.30 }),
        // The corner ray is 65° off the axis; the image corner lies 240 px inside its pinhole
        // position (0.8 of the half diagonal, as 3,000 px at 27 MP).
        ring(
            "lens-wide-frame",
            Lens::frame(terms(252.0, |t| {
                t.k1 = -0.15;
                t.k2 = 0.011_57;
            })),
            StartRule::Exif,
        ),
        ring("lens-wide-fisheye", Lens::fisheye(terms(283.0, |t| t.k1 = -0.05), 80.0), StartRule::Exif),
        ring("lens-no-metadata", Lens::frame(terms(420.0, |t| t.k1 = -0.05)), StartRule::NoMetadata),
        base(
            "lens-swapped-cropped",
            SceneKind::LensSwappedCropped,
            480,
            360,
            Lens::frame(terms(420.0, |t| {
                t.k1 = -0.06;
                t.cx = 4.0;
                t.cy = -3.0;
            })),
            14,
        ),
    ]
}

/// The acceptance scenes, in catalog order.
pub fn catalog() -> Vec<SceneSpec> {
    let fisheye_room = Lens::fisheye(terms(100.0, |t| t.k1 = 0.01), 100.0);
    let mut out = vec![
        base("object", SceneKind::Object, 600, 450, Lens::pinhole(520.0), 24),
        base("plane", SceneKind::Plane, 600, 450, Lens::pinhole(520.0), 12),
        base("aerial", SceneKind::Aerial, 480, 360, Lens::pinhole(400.0), 23),
        base("corridor", SceneKind::Corridor, 480, 360, Lens::pinhole(230.0), 28),
        base(
            "hard-pure-rotation",
            SceneKind::PureRotation,
            400,
            300,
            Lens::frame(terms(330.0, |t| t.k1 = -0.05)),
            12,
        ),
        base("hard-plane-nadir", SceneKind::PlaneNadir, 400, 300, Lens::pinhole(330.0), 12),
        base(
            "hard-plane-oblique",
            SceneKind::PlaneOblique,
            400,
            300,
            Lens::frame(terms(330.0, |t| t.k1 = -0.05)),
            12,
        ),
        base("hard-repeated", SceneKind::RepeatedTexture, 400, 300, Lens::pinhole(330.0), 12),
        base("hard-line", SceneKind::LineSubmodels, 400, 300, Lens::pinhole(430.0), 12),
        base(
            "hard-distortion",
            SceneKind::StrongDistortion,
            480,
            360,
            Lens::frame(terms(380.0, |t| {
                t.k1 = -0.28;
                t.k2 = 0.09;
                t.p1 = 0.0015;
                t.p2 = -0.001;
            })),
            14,
        ),
        base("hard-weak-link", SceneKind::WeakLink, 400, 300, Lens::pinhole(330.0), 18),
        base("hard-critical-link", SceneKind::CriticalLink, 400, 300, Lens::pinhole(330.0), 18),
        base("hard-end-split", SceneKind::EndSplit, 400, 300, Lens::pinhole(330.0), 17),
        base("fisheye-ring", SceneKind::FisheyeRing, 480, 360, fisheye_room, 14),
        base("fisheye-rotation", SceneKind::FisheyeRotation, 480, 360, fisheye_room, 10),
        base(
            "fisheye-full-field",
            SceneKind::FisheyeFullField,
            480,
            360,
            Lens::fisheye(terms(91.0, |t| t.k1 = 0.005), 110.0),
            10,
        ),
    ];
    out.extend(lens_cases());
    out
}

/// The development copies: every family's thresholds are confirmed on development scenes
/// (M1-11; the hard and fisheye cases too, since each has tolerances of its own), with other
/// seeds, never used for acceptance.
pub fn development() -> Vec<SceneSpec> {
    catalog()
        .into_iter()
        .map(|s| SceneSpec {
            name: format!("dev-{}", s.name),
            seed: s.seed + 1000,
            role: Role::Development,
            ..s
        })
        .collect()
}

/// The catalog's first scene of `kind`.
pub fn spec(kind: SceneKind) -> SceneSpec {
    catalog()
        .into_iter()
        .find(|s| s.kind == kind)
        .unwrap_or_else(|| base("object", SceneKind::Object, 600, 450, Lens::pinhole(520.0), 24))
}

/// SplitMix64 (Steele, Lea, Flood 2014): the seeded jitter of the captures.
#[derive(Debug)]
pub struct SplitMix(pub u64);

impl SplitMix {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A value in [0, 1).
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A value in [−1, 1).
    pub fn signed(&mut self) -> f64 {
        2.0 * self.unit() - 1.0
    }

    /// A near-normal value (the sum of four uniform values), unit variance.
    pub fn normal(&mut self) -> f64 {
        ((0..4).map(|_| self.unit()).sum::<f64>() - 2.0) * 3f64.sqrt()
    }
}

fn v(x: f64, y: f64, z: f64) -> Vector3<f64> {
    Vector3::new(x, y, z)
}

fn aabb(min: [f64; 3], max: [f64; 3], tint: [f64; 3]) -> Aabb {
    Aabb { min: min.into(), max: max.into(), tint }
}

fn target(label: &str, centre: Vector3<f64>, normal: Vector3<f64>, radius: f64) -> Target {
    Target { label: label.into(), centre, normal, radius }
}

fn texture(seed: u64, cell: f64) -> Texture {
    Texture { kind: TextureKind::Value, cell, seed: fold(seed) }
}

/// The boxes of the v0 object (a stack with no symmetry), moved by `(dx, dy)`.
fn object_boxes(dx: f64, dy: f64) -> Vec<Aabb> {
    let b = |min: [f64; 3], max: [f64; 3], tint| {
        aabb([min[0] + dx, min[1] + dy, min[2]], [max[0] + dx, max[1] + dy, max[2]], tint)
    };
    vec![
        b([-0.20, -0.12, 0.0], [0.02, 0.10, 0.18], [0.75, 0.3, 0.25]),
        b([0.06, -0.08, 0.0], [0.18, 0.04, 0.09], [0.3, 0.55, 0.75]),
        b([-0.10, 0.12, 0.0], [0.00, 0.20, 0.26], [0.4, 0.7, 0.35]),
        b([-0.15, -0.08, 0.18], [-0.05, 0.02, 0.24], [0.85, 0.75, 0.3]),
    ]
}

/// The v0 table scene: boxes on a 1.2 m table with four targets.
fn table(seed: u64) -> Scene {
    let mut s = Scene::empty(texture(seed, 0.02));
    s.ground = Ground::Plane { half: Some(0.6) };
    s.ground_tint = [0.62, 0.48, 0.33];
    s.boxes = object_boxes(0.0, 0.0);
    let up = Vector3::z();
    s.targets = vec![
        target("T1", v(-0.35, -0.30, 0.0), up, 0.025),
        target("T2", v(0.32, -0.28, 0.0), up, 0.025),
        target("T3", v(0.30, 0.33, 0.0), up, 0.025),
        target("T4", v(-0.28, 0.35, 0.0), up, 0.025),
    ];
    s
}

/// A room seen from inside with textured walls.
fn room(seed: u64, min: [f64; 3], max: [f64; 3], cell: f64) -> Scene {
    let mut s = Scene::empty(texture(seed, cell));
    s.room = Some(aabb(min, max, [0.62, 0.58, 0.52]));
    s.wall_texture = texture(seed ^ 0x5bd1, cell);
    s
}

fn shot(spec: &SceneSpec, i: usize, pose: Pose, group: u8) -> Shot {
    Shot {
        label: format!("{}_{i:03}", prefix(&spec.name)),
        pose,
        width: spec.width,
        height: spec.height,
        lens: spec.lens,
        group,
    }
}

/// The label prefix of a scene's cameras: its name without dashes.
fn prefix(name: &str) -> String {
    name.replace('-', "")
}

/// A ring of `n` cameras around `aim` at `radius` and `height`, the angles jittered.
fn ring(
    rng: &mut SplitMix,
    n: usize,
    centre: [f64; 2],
    radius: f64,
    height: f64,
    aim: Vector3<f64>,
    phase: f64,
) -> Vec<Pose> {
    (0..n)
        .map(|i| {
            let a = phase + std::f64::consts::TAU * (i as f64 + 0.3 * rng.unit()) / n as f64;
            let r = radius * (1.0 + 0.08 * rng.signed());
            let c = v(centre[0] + r * a.cos(), centre[1] + r * a.sin(), height + 0.04 * rng.signed());
            look_at(&c, &(aim + v(0.03 * rng.signed(), 0.03 * rng.signed(), 0.0)))
        })
        .collect()
}

/// The scene and shots of `spec`, with the authored statement.
pub fn build(spec: &SceneSpec) -> Result<Built, SynthError> {
    let mut rng = SplitMix(spec.seed ^ 0xc0ffee);
    let seed = spec.seed;
    let n = spec.cameras;
    let mut positions = None;
    let poses_to_shots = |poses: Vec<Pose>, group: &dyn Fn(usize) -> u8| -> Vec<Shot> {
        poses.into_iter().enumerate().map(|(i, p)| shot(spec, i, p, group(i))).collect()
    };
    let (scene, shots, authored) = match spec.kind {
        SceneKind::Object => {
            let mut s = table(seed);
            s.boxes.push(aabb([-0.40, -0.53, 0.0], [0.40, -0.49, 0.012], [0.9, 0.88, 0.8]));
            let up = Vector3::z();
            for (label, x) in [("R1", -0.35), ("R2", 0.0), ("R3", 0.35)] {
                s.targets.push(target(label, v(x, -0.51, 0.012), up, 0.012));
            }
            s.scale_bars = vec![
                ("R1".into(), "R2".into(), 0.35),
                ("R2".into(), "R3".into(), 0.35),
                ("R1".into(), "R3".into(), 0.70),
            ];
            s.backdrop = Some(Backdrop { radius: 2.5, low: -1.5, high: 2.5 });
            s.wall_texture = texture(seed ^ 0x77, 0.08);
            let aim = v(0.0, 0.0, 0.08);
            let rings = n.saturating_sub(4);
            let mut poses = ring(&mut rng, rings / 2, [0.0, 0.0], 0.9, 0.45, aim, 0.0);
            poses.extend(ring(&mut rng, rings - rings / 2, [0.0, 0.0], 0.75, 0.78, aim, 0.3));
            // A free path: a walk with changing height, distance and roll.
            for k in 0..(n - rings) {
                let a = 0.4 + 0.55 * k as f64;
                let r = 0.6 + 0.12 * k as f64;
                let c = v(r * a.cos(), r * a.sin(), 0.3 + 0.17 * k as f64);
                let roll = if k % 2 == 0 { 0.3 } else { -0.25 };
                poses.push(look_at_rolled(
                    &c,
                    &(aim + v(0.08 * rng.signed(), 0.08 * rng.signed(), 0.0)),
                    roll,
                ));
            }
            let mut a = Authored::valid(
                "orientation, scale (the ruler: R1, R2, R3, 0.35 m apart), masks (the backdrop changes in every photo), surface, texture",
            );
            a.grid = 48;
            (s, poses_to_shots(poses, &|_| 0), a)
        }
        SceneKind::Plane => {
            let mut s = Scene::empty(texture(seed, 0.025));
            s.ground = Ground::Plane { half: None };
            s.ground_tint = [0.55, 0.6, 0.45];
            let up = Vector3::z();
            for (label, x, y) in [
                ("P1", -0.55, -0.45),
                ("P2", 0.6, -0.4),
                ("P3", 0.5, 0.55),
                ("P4", -0.45, 0.5),
                ("P5", 0.1, 0.05),
            ] {
                s.targets.push(target(label, v(x, y, 0.0), up, 0.03));
            }
            let columns = n.div_ceil(3).max(1);
            let poses = (0..n)
                .map(|i| {
                    let (row, column) = (i / columns, i % columns);
                    let x = -0.45 + 0.9 * column as f64 / (columns.max(2) - 1) as f64 + 0.05 * rng.unit();
                    let y = -0.35 + 0.35 * row as f64 + 0.05 * rng.unit();
                    let c = v(x, y, 1.5 + 0.1 * rng.unit());
                    look_at(&c, &v(x * 0.6 + 0.1 * rng.unit(), y * 0.6 + 0.1 * rng.unit(), 0.0))
                })
                .collect();
            (
                s,
                poses_to_shots(poses, &|_| 0),
                Authored::valid(
                    "the analytic plane: depth, height field and plan-view orthomosaic against an exact surface",
                ),
            )
        }
        SceneKind::Aerial => {
            let (s, poses, csv) = aerial(spec, &mut rng);
            positions = Some(csv);
            let mut a = Authored::valid(
                "pair selection by position, control and check points, height field: terrain with buildings and a \
                 textureless lake, crossing nadir and oblique lines, positions with noise and bias",
            );
            a.false_connections.push("a tie point on the lake (it has no texture)".into());
            a.notes.push(
                "reference/positions.csv: camera centres with noise (σ 0.5 m in x and y, 1 m in z) and a bias of \
                 (1.5, −0.8, 2.5) m: a reconstruction input, never truth"
                    .into(),
            );
            (s, poses_to_shots(poses, &|_| 0), a)
        }
        SceneKind::Corridor => {
            let (s, poses) = corridor(spec, &mut rng);
            let mut a = Authored::valid(
                "chain strength, loop closure, exposure under a lamp with falloff, and false bridges: a rough tube \
                 along a loop whose two legs pass 0.6 m apart",
            );
            a.false_connections
                .push("a surface or a tie across the rock between the two legs (0.6 m)".into());
            a.notes.push("the loop closes between the first and the last cameras: their useful pairs are the loop pairs".into());
            (s, poses_to_shots(poses, &|_| 0), a)
        }
        SceneKind::PureRotation | SceneKind::FisheyeRotation => {
            let fisheye = spec.kind == SceneKind::FisheyeRotation;
            let s = room(seed, [-3.0, -2.5, -1.2], [3.0, 2.5, 1.8], 0.06);
            let c = v(0.3, -0.2, 0.1);
            let poses = (0..n)
                .map(|i| {
                    let yaw = std::f64::consts::TAU * i as f64 / n as f64 + 0.05 * rng.signed();
                    let pitch: f64 = if i % 2 == 0 { 0.26 } else { -0.26 } * if fisheye { 1.6 } else { 1.0 };
                    let roll = if fisheye && i % 3 == 0 { std::f64::consts::FRAC_PI_2 } else { 0.0 };
                    let d = v(yaw.cos() * pitch.cos(), yaw.sin() * pitch.cos(), pitch.sin());
                    look_at_rolled(&c, &(c + d), roll)
                })
                .collect();
            let mut a =
                Authored::valid("pure rotation: one camera centre, the honest result has no translation");
            a.outcome = Outcome {
                status: Status::Refusal,
                text:
                    "no 3D reconstruction with translation: the camera rotations and the calibration only (a \
                       rotation-only result), or a refusal"
                        .into(),
            };
            a.unobservable = Some(vec!["structure", "translation"]);
            (s, poses_to_shots(poses, &|_| 0), a)
        }
        SceneKind::PlaneNadir | SceneKind::PlaneOblique | SceneKind::RepeatedTexture => {
            let repeated = spec.kind == SceneKind::RepeatedTexture;
            let mut s = Scene::empty(if repeated {
                Texture { kind: TextureKind::Repeated { period_cells: 8 }, cell: 0.05, seed: fold(seed) }
            } else {
                texture(seed, 0.025)
            });
            s.ground = Ground::Plane { half: None };
            s.ground_tint = [0.55, 0.6, 0.45];
            let poses: Vec<Pose> = match spec.kind {
                SceneKind::PlaneNadir => (0..n)
                    .map(|i| {
                        let c = v(-0.45 + 0.3 * (i % 4) as f64, -0.3 + 0.3 * (i / 4) as f64, 1.5);
                        look_at(&c, &(c - Vector3::z()))
                    })
                    .collect(),
                SceneKind::PlaneOblique => (0..n)
                    .map(|i| {
                        let a = std::f64::consts::TAU * i as f64 / n as f64;
                        let c = v(1.2 * a.cos(), 1.2 * a.sin(), 1.0 + 0.6 * rng.unit());
                        let roll = [0.0, 0.4, -0.4][i % 3];
                        look_at_rolled(&c, &v(0.15 * rng.signed(), 0.15 * rng.signed(), 0.0), roll)
                    })
                    .collect(),
                _ => (0..n)
                    .map(|i| {
                        let c = v(
                            -0.225 + 0.15 * (i % 4) as f64,
                            -0.15 + 0.15 * (i / 4) as f64,
                            1.0 + 0.1 * rng.signed(),
                        );
                        let aim = c - Vector3::z() + v(0.08 * rng.signed(), 0.08 * rng.signed(), 0.0);
                        look_at(&c, &aim)
                    })
                    .collect(),
            };
            let a = match spec.kind {
                SceneKind::PlaneNadir => {
                    let mut a = Authored::valid(
                        "a single plane under parallel nadir views at one height: views that do not fix f (the \
                         field-of-view search)",
                    );
                    a.outcome.text = "a valid reconstruction with the terms that the capture does not fix (f, cx, cy, \
                                      k1, p1, p2) held at their start values and not reported as estimated; with them \
                                      free the block bends into a dome"
                        .into();
                    a.unobservable =
                        Some(vec!["cx", "cy", "f", "k1", "p1", "p2", "rotation", "structure", "translation"]);
                    a.unobservable_held = Some(Vec::new());
                    a
                }
                SceneKind::PlaneOblique => {
                    let mut a = Authored::valid(
                        "a single plane under convergent oblique views: the capture fixes the calibration",
                    );
                    a.unobservable = Some(Vec::new());
                    a
                }
                _ => {
                    let mut a = Authored::valid(
                        "repeated texture with a known period of 0.4 m: a layout shifted by one period has normal tie \
                         residuals (SB-149, AV-005)",
                    );
                    a.outcome.text =
                        "a valid reconstruction whose layout matches the truth after the similarity fit; \
                                      the low reprojection error is no evidence"
                            .into();
                    a.false_connections
                        .push("a camera displaced by a whole period (0.4 m) against its neighbours".into());
                    a
                }
            };
            (s, poses_to_shots(poses, &|_| 0), a)
        }
        SceneKind::LineSubmodels => line_submodels(spec, &mut rng),
        SceneKind::StrongDistortion => {
            let s = table(seed);
            let aim = v(0.0, 0.0, 0.08);
            let mut poses = ring(&mut rng, n / 2, [0.0, 0.0], 0.8, 0.45, aim, 0.0);
            poses.extend(ring(&mut rng, n - n / 2, [0.0, 0.0], 0.65, 0.75, aim, 0.4));
            let mut a = Authored::valid(
                "strong non-uniform distortion (k1 −0.28, k2 0.09, p1, p2) under a fundamental-matrix fit: true matches \
                 at the image edge are kept",
            );
            a.unobservable = Some(Vec::new());
            (s, poses_to_shots(poses, &|_| 0), a)
        }
        SceneKind::WeakLink | SceneKind::CriticalLink => two_groups(spec, &mut rng),
        SceneKind::EndSplit => end_split(spec, &mut rng),
        SceneKind::FisheyeRing => {
            let mut s = room(seed, [-2.0, -2.0, -0.8], [2.0, 2.0, 1.6], 0.05);
            s.boxes.push(aabb([-0.6, -0.6, -0.8], [0.6, 0.6, 0.0], [0.62, 0.48, 0.33]));
            s.boxes.extend(object_boxes(0.0, 0.0));
            let up = Vector3::z();
            s.targets = vec![
                target("T1", v(-0.35, -0.30, 0.0), up, 0.03),
                target("T2", v(0.32, -0.28, 0.0), up, 0.03),
                target("W1", v(1.999, 0.4, 0.6), -Vector3::x(), 0.06),
                target("W2", v(-1.999, -0.3, 0.6), Vector3::x(), 0.06),
                target("W3", v(0.2, 1.999, 0.7), -Vector3::y(), 0.06),
                target("W4", v(-0.5, -1.999, 0.5), Vector3::y(), 0.06),
            ];
            let aim = v(0.0, 0.0, 0.08);
            let mut poses = Vec::new();
            for i in 0..n {
                let a = std::f64::consts::TAU * (i as f64 + 0.3 * rng.unit()) / n as f64;
                let c = v(1.2 * a.cos(), 1.2 * a.sin(), 0.5 + 0.1 * rng.signed());
                let pose = match i % 4 {
                    0 => look_at(&c, &aim),
                    1 => look_at_rolled(&c, &aim, std::f64::consts::FRAC_PI_2),
                    2 => look_at(&c, &(c + v(-a.sin(), a.cos(), 0.3))),
                    _ => look_at_rolled(&c, &(c + v(0.2 * a.cos(), 0.2 * a.sin(), 1.0)), 0.7),
                };
                poses.push(pose);
            }
            let mut a = Authored::valid(
                "fisheye: wide off-axis observations and targets past 90°, known rays, parallax, mixed orientations \
                 (rolled, sideways, upwards)",
            );
            a.unobservable = Some(Vec::new());
            (s, poses_to_shots(poses, &|_| 0), a)
        }
        SceneKind::FisheyeFullField => full_field(spec, &mut rng),
        SceneKind::LensRing | SceneKind::LensSwappedCropped => {
            let s = table(seed);
            let aim = v(0.0, 0.0, 0.08);
            let mut poses = ring(&mut rng, n / 2, [0.0, 0.0], 0.85, 0.45, aim, 0.0);
            poses.extend(ring(&mut rng, n - n / 2, [0.0, 0.0], 0.7, 0.8, aim, 0.4));
            // Every third camera turned by 90° about its axis: the principal point and the
            // tangential terms are then not tied to one image direction.
            for (i, p) in poses.iter_mut().enumerate() {
                if i % 3 == 2 {
                    let c = p.centre();
                    *p = look_at_rolled(&c, &aim, std::f64::consts::FRAC_PI_2);
                }
            }
            let mut shots = poses_to_shots(poses, &|_| 0);
            let mut a = Authored::valid(
                "a lens case of the calibration-recovery target: the start is the normal start of a run, never a truth value",
            );
            if spec.kind == SceneKind::LensSwappedCropped {
                swap_and_crop(&mut shots);
                a.purpose = "one camera whose images are partly turned by 90° (width and height swapped) and partly cropped \
                             to 400 × 300 at (30, 40): each image states its own size and terms"
                    .into();
            } else {
                a.unobservable = Some(Vec::new());
            }
            (s, shots, a)
        }
    };
    Ok(Built { scene, shots, authored, positions })
}

/// Shots 8 to 10 become the sensor turned by 90° (360 × 480), shots 11 and up a 400 × 300
/// window at (30, 40) of the sensor.
fn swap_and_crop(shots: &mut [Shot]) {
    for (i, s) in shots.iter_mut().enumerate() {
        let t = s.lens.terms;
        if (8..11).contains(&i) {
            // The camera frame turned by +90° about its axis: X' = −Y, Y' = X. The pixel of the
            // turned image is (H − 1 − v, u); the terms follow: cx' = −cy, cy' = cx,
            // p1' = −p2, p2' = p1.
            let m = nalgebra::Matrix3::new(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
            let r = m * s.pose.rotation.to_rotation_matrix().into_inner();
            let rotation = nalgebra::UnitQuaternion::from_rotation_matrix(
                &nalgebra::Rotation3::from_matrix_unchecked(r),
            );
            s.pose = Pose::from_centre(rotation, &s.pose.centre());
            s.lens.terms = FrameTerms { cx: -t.cy, cy: t.cx, p1: -t.p2, p2: t.p1, ..t };
            (s.width, s.height) = (s.height, s.width);
        } else if i >= 11 {
            let (w, h) = (f64::from(s.width), f64::from(s.height));
            let (cw, ch) = (400.0, 300.0);
            // The absolute principal point moves by the window's corner.
            let px = w / 2.0 - 0.5 + t.cx - 30.0;
            let py = h / 2.0 - 0.5 + t.cy - 40.0;
            s.lens.terms = FrameTerms { cx: px - (cw / 2.0 - 0.5), cy: py - (ch / 2.0 - 0.5), ..t };
            (s.width, s.height) = (400, 300);
        }
    }
}

fn aerial(spec: &SceneSpec, rng: &mut SplitMix) -> (Scene, Vec<Pose>, String) {
    let seed = spec.seed;
    let mut s = Scene::empty(texture(seed, 0.6));
    let waves = vec![
        Wave { amplitude: 1.6, k: [0.11, 0.04], phase: 0.3 },
        Wave { amplitude: 1.1, k: [-0.05, 0.13], phase: 1.2 },
        Wave { amplitude: 0.6, k: [0.21, -0.17], phase: 2.0 },
        Wave { amplitude: 0.35, k: [0.31, 0.27], phase: 0.7 },
    ];
    let h = |x: f64, y: f64| terrain_height(&waves, x, y);
    s.ground_tint = [0.5, 0.52, 0.38];
    for (i, (x, y, w, d, height)) in [
        (-20.0, 10.0, 8.0, 6.0, 9.0),
        (-8.0, -18.0, 10.0, 7.0, 6.0),
        (5.0, 6.0, 7.0, 9.0, 14.0),
        (18.0, -8.0, 9.0, 6.0, 8.0),
        (22.0, 20.0, 6.0, 6.0, 11.0),
        (-25.0, -22.0, 8.0, 8.0, 7.0),
    ]
    .into_iter()
    .enumerate()
    {
        let top = h(x, y) + height;
        let tint = [[0.7, 0.62, 0.55], [0.6, 0.6, 0.62], [0.72, 0.5, 0.42]][i % 3];
        s.boxes.push(aabb([x - w / 2.0, y - d / 2.0, -5.0], [x + w / 2.0, y + d / 2.0, top], tint));
    }
    s.water = vec![Water { centre: [12.0, -27.0], radius: 9.0, level: h(12.0, -27.0) + 0.2 }];
    for (i, (x, y)) in
        [(-30.0, -30.0), (30.0, -32.0), (31.0, 30.0), (-31.0, 29.0), (0.0, -2.0), (-12.0, 22.0)]
            .into_iter()
            .enumerate()
    {
        let (mut hx, mut hy) = (0.0, 0.0);
        for w in &waves {
            let c = w.amplitude * (w.k[0] * x + w.k[1] * y + w.phase).cos();
            hx += c * w.k[0];
            hy += c * w.k[1];
        }
        s.targets.push(target(&format!("G{}", i + 1), v(x, y, h(x, y)), v(-hx, -hy, 1.0).normalize(), 0.5));
    }
    s.ground = Ground::Terrain { half: 45.0, waves };
    let mut poses = Vec::new();
    for line in 0..3 {
        for k in 0..5 {
            let c = v(
                -24.0 + 12.0 * k as f64 + rng.signed(),
                -15.0 + 15.0 * line as f64 + rng.signed(),
                60.0 + 2.0 * rng.signed(),
            );
            poses.push(look_at(&c, &(c - Vector3::z())));
        }
    }
    for (line, (x, tilt)) in [(-10.0, 1.0), (10.0, -1.0)].into_iter().enumerate() {
        for k in 0..4 {
            let c = v(x + rng.signed(), -24.0 + 16.0 * k as f64 + rng.signed(), 50.0 + 2.0 * rng.signed());
            let aim = c + v(tilt * 50.0 * 30f64.to_radians().tan(), 0.0, -50.0);
            let _ = line;
            poses.push(look_at(&c, &aim));
        }
    }
    poses.truncate(spec.cameras);
    let bias = v(1.5, -0.8, 2.5);
    let mut csv = String::from("label,x,y,z,sigma_xy,sigma_z\n");
    for (i, p) in poses.iter().enumerate() {
        let c = p.centre() + bias + v(0.5 * rng.normal(), 0.5 * rng.normal(), rng.normal());
        csv.push_str(&format!("{}_{i:03},{:.4},{:.4},{:.4},0.5,1.0\n", prefix(&spec.name), c.x, c.y, c.z));
    }
    (s, poses, csv)
}

fn corridor(spec: &SceneSpec, rng: &mut SplitMix) -> (Scene, Vec<Pose>) {
    use std::f64::consts::{FRAC_PI_2, PI};
    let seed = spec.seed;
    let mut s = Scene::empty(texture(seed, 0.1));
    let tube = Tube {
        pieces: vec![
            Piece::Segment { a: [-7.0, -1.3], b: [7.0, -1.3] },
            Piece::Arc { centre: [7.0, 0.0], radius: 1.3, start: -FRAC_PI_2, sweep: PI },
            Piece::Segment { a: [7.0, 1.3], b: [-7.0, 1.3] },
            Piece::Arc { centre: [-7.0, 0.0], radius: 1.3, start: FRAC_PI_2, sweep: PI },
        ],
        radius: 1.0,
        rough: 0.08,
        rough_cell: 0.35,
        rough_seed: fold(seed ^ 0xa11e),
    };
    s.wall_texture = Texture { kind: TextureKind::Rock, cell: 0.12, seed: fold(seed ^ 0x40c) };
    s.wall_tint = [0.66, 0.6, 0.52];
    s.lighting = Lighting::Lamp { range: 2.5 };
    // Survey stations on the outer wall, 0.3 m above the centre line.
    let length = tube.length();
    for k in 0..6 {
        let (p, t) = tube.along(length * (k as f64 + 0.25) / 6.0);
        let outward = {
            let side = v(t.y, -t.x, 0.0);
            // The outer wall is away from the loop's centre (the origin).
            if side.dot(&v(p.x, p.y, 0.0)) >= 0.0 { side } else { -side }
        };
        let start = p + v(0.0, 0.0, 0.3);
        let (mut lo, mut hi) = (0.0, 2.0);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if tube.field(&(start + outward * mid)) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let centre = start + outward * (0.5 * (lo + hi));
        s.targets.push(target(&format!("S{}", k + 1), centre, -outward, 0.05));
    }
    // Stations along the walk: each piece gets cameras by its share of the camera count, the
    // turns (π · 1.3 m) as densely as one per 30° so that neighbours keep their overlap.
    let n = spec.cameras;
    let per_arc = (n / 6).max(1);
    let per_leg = (n - 2 * per_arc) / 2;
    let mut along: Vec<f64> = Vec::new();
    let mut start = 0.0;
    for (k, piece) in tube.pieces.iter().enumerate() {
        let l = match piece {
            Piece::Segment { a, b } => (b[0] - a[0]).hypot(b[1] - a[1]),
            Piece::Arc { radius, sweep, .. } => radius * sweep.abs(),
        };
        let count = if k % 2 == 0 {
            per_leg + (n - 2 * per_arc - 2 * per_leg) * usize::from(k == 0)
        } else {
            per_arc
        };
        for j in 0..count {
            along.push(start + l * (j as f64 + 0.5 + 0.2 * rng.signed()) / count as f64);
        }
        start += l;
    }
    let poses = along
        .iter()
        .enumerate()
        .map(|(i, &s_along)| {
            let (p, t) = tube.along(s_along);
            let side = v(t.y, -t.x, 0.0);
            let c = p + side * (0.2 * rng.signed()) + v(0.0, 0.0, 0.1 * rng.signed());
            let yaw: f64 = if i % 2 == 0 { 0.15 } else { -0.15 };
            let d = t * yaw.cos() + side * yaw.sin() + v(0.0, 0.0, 0.08 * rng.signed());
            look_at(&c, &(c + d))
        })
        .collect();
    s.tube = Some(tube);
    (s, poses)
}

/// Two groups that share only points on one rod (`hard-line`).
fn line_submodels(spec: &SceneSpec, rng: &mut SplitMix) -> (Scene, Vec<Shot>, Authored) {
    let seed = spec.seed;
    let mut s = Scene::empty(texture(seed, 0.02));
    s.boxes = vec![
        aabb([-1.4, -0.7, -0.02], [-0.4, 0.7, 0.0], [0.62, 0.55, 0.42]),
        aabb([0.4, -0.7, -0.02], [1.4, 0.7, 0.0], [0.5, 0.58, 0.62]),
        aabb([-0.01, -0.7, 0.0], [0.01, 0.7, 0.02], [0.85, 0.8, 0.7]),
    ];
    let n = spec.cameras;
    let mut shots = Vec::new();
    for i in 0..n {
        let group = u8::from(i >= n / 2);
        let sign = if group == 0 { -1.0 } else { 1.0 };
        let k = (i % (n / 2)) as f64;
        // Each group sees its own tile and the rod (x = 0), never the other tile (|x| ≥ 0.4).
        let c = v(sign * (0.75 + 0.05 * rng.signed()), -0.45 + 0.18 * k, 0.75 + 0.1 * rng.unit());
        let aim = v(sign * (0.35 + 0.03 * rng.signed()), c.y * 0.6, 0.0);
        let roll = [0.0, 0.2, -0.2][i % 3];
        shots.push(shot(spec, i, look_at_rolled(&c, &aim, roll), group));
    }
    let mut a = Authored::valid(
        "two sub-models that share only points on one line (a rod 2 cm thick; the check takes its points on its axis): the link is refused",
    );
    a.outcome = Outcome {
        status: Status::Partial,
        text: "two components, one per group, each valid; the relative pose of the groups is reported as not fixed \
               (a rotation about the rod); a merged result is a false connection"
            .into(),
    };
    a.components_by_group = true;
    // The rod's points make useful pairs across the groups: pair selection must find them, and
    // the reconstruction must still refuse the link.
    a.graph = Graph::Connected;
    a.grid = 64;
    a.link = Some(LinkRule {
        useful_pairs: (0, usize::MAX),
        points: (20, usize::MAX),
        line: Some((2, v(0.0, -0.7, 0.01), v(0.0, 0.7, 0.01))),
    });
    a.unobservable = Some(vec!["link", "rotation", "structure", "translation"]);
    a.false_connections.push("one component holding both groups".into());
    (s, shots, a)
}

/// Two rich groups around two objects on a long table, joined by a few points (`WeakLink`) or
/// across a cut by one true link (`CriticalLink`).
fn two_groups(spec: &SceneSpec, rng: &mut SplitMix) -> (Scene, Vec<Shot>, Authored) {
    let seed = spec.seed;
    let critical = spec.kind == SceneKind::CriticalLink;
    let mut s = Scene::empty(texture(seed, 0.02));
    s.boxes = vec![aabb([-2.6, -0.8, -0.05], [2.6, 0.8, 0.0], [0.62, 0.48, 0.33])];
    s.boxes.extend(object_boxes(-1.5, 0.0));
    s.boxes.extend(object_boxes(1.5, 0.0));
    let per = (spec.cameras - 2) / 2;
    let mut shots = Vec::new();
    for (group, x) in [(0u8, -1.5), (1u8, 1.5)] {
        for p in ring(rng, per, [x, 0.0], 0.5, 1.1, v(x, 0.0, 0.1), 0.0) {
            let i = shots.len();
            shots.push(shot(spec, i, p, group));
        }
    }
    // The link: one nadir camera of each group over the middle of the table, its footprint
    // 1.1 m wide in x: from its group's ring (which sees to |x| = 0.64) to past the middle. The
    // critical link's two footprints overlap by 0.4 m; the weak link's touch in a corner.
    let (half, dy) = if critical { (0.2, 0.0) } else { (0.02, 0.75) };
    for (group, sign) in [(0u8, -1.0), (1u8, 1.0)] {
        let c = v(sign * (0.545 - half), if group == 1 { dy } else { 0.0 }, 0.9);
        let i = shots.len();
        shots.push(shot(spec, i, look_at(&c, &(c - Vector3::z())), group));
    }
    let mut a = Authored::valid("");
    a.grid = 48;
    if critical {
        a.purpose = "two rich groups joined across a cut by one true critical link (M1-06): fit and check on disjoint tracks pass".into();
        a.link = Some(LinkRule { useful_pairs: (1, 2), points: (60, usize::MAX), line: None });
    } else {
        a.purpose = "two rich groups joined by a few tracks: too few for a fit and a check".into();
        a.outcome = Outcome {
            status: Status::Partial,
            text: "two components, one per group, each valid; the relative similarity of the groups is reported as \
                   unresolved"
                .into(),
        };
        a.components_by_group = true;
        a.graph = Graph::GroupsApart;
        a.link = Some(LinkRule { useful_pairs: (0, 0), points: (1, 15), line: None });
        a.false_connections.push("one component holding both groups".into());
    }
    (s, shots, a)
}

/// Two groups that the end sequence separates (plans/fv/sparse.md §5.5 "End"): two tiles with
/// nothing between them, a ring over each, and one nadir bridge image over the gap that sees
/// one corner of each tile, each inside one cell of the 4 × 4 grid of its image (top left,
/// bottom right). Its useful pairs join the groups; its points cover two cells, fewer than the
/// spread of the pose-validity rule of "Adding images", so the end rules remove it, its points
/// lose their second image, and the groups part.
fn end_split(spec: &SceneSpec, rng: &mut SplitMix) -> (Scene, Vec<Shot>, Authored) {
    let height = 1.5;
    // The bridge looks straight down from above the origin, image x along +x and image top
    // along +y: pixel (px, py) lies over (px − w/2, h/2 − py) · height / f.
    let (w, h, f) = (f64::from(spec.width), f64::from(spec.height), spec.lens.terms.f);
    let corner = |px: f64, py: f64| ((px * w - w / 2.0) * height / f, (h / 2.0 - py * h) * height / f);
    // The corners at 23 % of the width and of the height from the image's top-left and
    // bottom-right corners: inside the cells 0 and 15 (the cell edge is at 25 %).
    let (ax, ay) = corner(0.23, 0.23);
    let (bx, by) = corner(0.77, 0.77);
    let mut s = Scene::empty(texture(spec.seed, 0.02));
    s.boxes = vec![
        aabb([ax - 1.1, ay, -0.05], [ax, ay + 1.1, 0.0], [0.62, 0.48, 0.33]),
        aabb([bx, by - 1.1, -0.05], [bx + 1.1, by, 0.0], [0.5, 0.58, 0.62]),
    ];
    let per = (spec.cameras - 1) / 2;
    let mut shots = Vec::new();
    for (group, (x, y)) in [(0u8, (ax - 0.55, ay + 0.55)), (1u8, (bx + 0.55, by - 0.55))] {
        for p in ring(rng, per, [x, y], 0.45, 1.1, v(x, y, 0.0), 0.0) {
            let i = shots.len();
            shots.push(shot(spec, i, p, group));
        }
    }
    let bridge = shots.len();
    let c = v(0.0, 0.0, height);
    shots.push(shot(spec, bridge, look_at(&c, &(c - Vector3::z())), 2));
    let mut a = Authored::valid(
        "two groups joined only through one bridge image whose shared points cover two cells of its 4 × 4 grid: the \
         pose-validity rule removes it at the end, and the groups part",
    );
    a.outcome = Outcome {
        status: Status::Partial,
        text: "two components, one per group, each valid; the bridge image not oriented (poor inlier spread); a merged \
               result is a false connection"
            .into(),
    };
    a.end =
        Some(EndRule { removed: vec![(bridge, "poor_inlier_spread")], min_pose_points: 15, spread_cells: 3 });
    a.false_connections.push("one component holding both groups, or the bridge image oriented".into());
    a.notes.push(
        "a growth rule relative to the best inlier count admits the bridge (it has more than 15 points); the absolute \
         pose-validity rule of the end removes it"
            .into(),
    );
    (s, shots, a)
}

/// The fisheye full-field case (D19): two clusters looking away from each other along a room;
/// the side walls between them are seen only past 70° from the axes.
fn full_field(spec: &SceneSpec, rng: &mut SplitMix) -> (Scene, Vec<Shot>, Authored) {
    use std::f64::consts::FRAC_PI_2;
    let mut s = room(spec.seed, [-3.5, -2.0, -1.2], [3.5, 2.0, 1.6], 0.04);
    // A pillar whose −y face only two cameras see.
    s.boxes.push(aabb([-2.4, 1.0, -1.2], [-2.0, 1.4, 1.6], [0.7, 0.62, 0.5]));
    let n = spec.cameras;
    let mut shots = Vec::new();
    for i in 0..n {
        let group = u8::from(i >= n / 2);
        let sign = if group == 0 { -1.0 } else { 1.0 };
        let k = i % (n / 2);
        // Group 0: the first two cameras see the pillar's −y face (the first at 45° from its
        // axis, on the boundary of two virtual views), the others are past that face's plane.
        let y = if group == 0 { [-0.775, -0.65, 1.5, 1.2, 1.7][k] } else { [0.0, 0.6, 1.5, -0.3, 0.9][k] };
        let c = v(sign * (0.45 + 0.08 * k as f64), y, if i == 0 { 0.0 } else { 0.05 * rng.signed() });
        let yaw = if i == 0 { 0.0 } else { 0.12 * rng.signed() };
        let pitch = if i == 0 { 0.0 } else { 0.06 * rng.signed() };
        let d = v(sign * yaw.cos(), yaw.sin(), pitch);
        let roll = [0.0, FRAC_PI_2, 0.4, -FRAC_PI_2, -0.3][k];
        shots.push(shot(spec, i, look_at_rolled(&c, &(c + d), roll), group));
    }
    let mut a = Authored::valid(
        "the fisheye full-field case (D19): the required connection and a required region exist only through \
         observations past 70°; a region below the requested confidence is covered by two virtual views of one image",
    );
    a.outcome.text =
        "a valid reconstruction of every camera in one component; a method that works only in the central \
                      field (below 70°) fails the connection and the required region"
            .into();
    a.grid = 64;
    a.min_shared = 10;
    a.full_field = Some(FullFieldSpec {
        outer_deg: 70.0,
        min_link_points: 40,
        max_central_link_points: 0,
        required: vec![RegionSpec {
            name: "north-wall-middle".into(),
            products: vec!["depth".into(), "cloud".into(), "surface".into(), "texture".into()],
            corner: v(-0.25, 2.0, -0.4),
            u: v(0.5, 0.0, 0.0),
            v: v(0.0, 0.0, 0.8),
            normal: -Vector3::y(),
        }],
        confidence_region: RegionSpec {
            name: "pillar-face".into(),
            products: vec!["cloud".into()],
            corner: v(-2.3, 1.0, 0.1),
            u: v(0.15, 0.0, 0.0),
            v: v(0.0, 0.0, 0.15),
            normal: -Vector3::y(),
        },
        confidence: 3,
        overlap_shot: 0,
        overlap_deg: 3.0,
    });
    a.notes.push(
        "the unfiltered cloud must have samples on the pillar face with a support of two physical images, the filtered \
         cloud (confidence 3) none; the virtual views of one image never add support"
            .into(),
    );
    (s, shots, a)
}
