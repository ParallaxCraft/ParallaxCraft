//! The scene description: geometry, surface colour, control targets and lighting. Everything is
//! exact: a hit is an analytic intersection (planes, boxes, cylinders, discs) or a bracketed
//! root of a stated implicit function (terrain, tube), so the depth truth is the scene itself.
//!
//! Surfaces: a ground (a plane, bounded or not, or a terrain `z = h(x, y)` that is a sum of
//! stated waves), boxes seen from outside, a room (a box seen from inside), a tube (the union
//! of round tubes along segments and arcs of a centre line, its radius roughened by value
//! noise), water discs (flat, with no texture), and a backdrop (a cylinder around the scene,
//! seen from inside, whose texture changes with every photo: the moving background of the
//! mask cases). Targets are painted discs (a black disc in a white ring) on any surface.

use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector3};
use parallaxcraft_types::Pose;

use crate::texture::{Texture, hash32};

/// An axis-aligned box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: Vector3<f64>,
    pub max: Vector3<f64>,
    /// The base colour of its texture (sRGB-encoded, 0 to 1).
    pub tint: [f64; 3],
}

/// A circular control target painted on a surface: a black disc of radius `radius` in a white
/// ring to [`TARGET_RING`] `radius`, measured from `centre` in space, on the surface whose
/// normal at `centre` is `normal`.
#[derive(Clone, Debug, PartialEq)]
pub struct Target {
    pub label: String,
    pub centre: Vector3<f64>,
    pub normal: Vector3<f64>,
    pub radius: f64,
}

/// The ratio of the white ring's outer radius to the black disc's radius.
pub const TARGET_RING: f64 = 1.6;

/// One wave of a terrain: `amplitude · sin(k · (x, y) + phase)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wave {
    pub amplitude: f64,
    pub k: [f64; 2],
    pub phase: f64,
}

/// The ground of a scene.
#[derive(Clone, Debug, PartialEq)]
pub enum Ground {
    None,
    /// The plane `z = 0`, bounded by `half` in x and y, or unbounded.
    Plane {
        half: Option<f64>,
    },
    /// `z = Σ waves`, bounded by `half` in x and y.
    Terrain {
        half: f64,
        waves: Vec<Wave>,
    },
}

/// A piece of the centre line of a tube, in the plane `z = 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Piece {
    Segment {
        a: [f64; 2],
        b: [f64; 2],
    },
    /// The arc of the circle (`centre`, `radius`) from the angle `start` over `sweep` radians
    /// (counter-clockwise when positive).
    Arc {
        centre: [f64; 2],
        radius: f64,
        start: f64,
        sweep: f64,
    },
}

/// A tube: the points nearer to the centre line than its radius, the radius roughened by
/// value noise of amplitude `rough` and lattice spacing `rough_cell`.
#[derive(Clone, Debug, PartialEq)]
pub struct Tube {
    pub pieces: Vec<Piece>,
    pub radius: f64,
    pub rough: f64,
    pub rough_cell: f64,
    pub rough_seed: u32,
}

/// A flat water disc: a surface with no texture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Water {
    pub centre: [f64; 2],
    pub radius: f64,
    pub level: f64,
}

/// A cylinder around the z axis seen from inside, `z` in `[low, high]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Backdrop {
    pub radius: f64,
    pub low: f64,
    pub high: f64,
}

/// How surfaces are lit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lighting {
    /// A fixed direction (towards the light) and a constant ambient part.
    Sun,
    /// A lamp at the camera with a falloff `1 / (1 + (d / range)²)`: the underground cases.
    Lamp { range: f64 },
}

/// Which surface a ray hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surface {
    Ground,
    Box(usize),
    Room,
    Tube,
    Water,
    Backdrop,
}

/// What a ray hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub distance: f64,
    pub point: Vector3<f64>,
    /// The unit normal, facing the ray's origin.
    pub normal: Vector3<f64>,
    pub surface: Surface,
}

/// A scene.
#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    pub ground: Ground,
    pub ground_tint: [f64; 3],
    pub boxes: Vec<Aabb>,
    pub room: Option<Aabb>,
    pub tube: Option<Tube>,
    pub water: Vec<Water>,
    pub backdrop: Option<Backdrop>,
    pub targets: Vec<Target>,
    /// The texture of the ground and the boxes.
    pub texture: Texture,
    /// The texture of the room, the tube and the backdrop.
    pub wall_texture: Texture,
    pub wall_tint: [f64; 3],
    pub lighting: Lighting,
    /// Known distances between targets (the ruler): label, label, distance.
    pub scale_bars: Vec<(String, String, f64)>,
}

/// The colour of empty space (no surface).
pub const BACKGROUND: [f64; 3] = [0.55, 0.6, 0.65];

/// The colour outside the valid region of a camera (the black border of a fisheye image).
pub const OUTSIDE: [f64; 3] = [0.0, 0.0, 0.0];

/// The colour of water.
pub const WATER_TINT: [f64; 3] = [0.18, 0.3, 0.36];

/// The light direction of the sun (towards the light), normalised on use.
pub const SUN: [f64; 3] = [0.3, -0.4, 0.866];

/// The iteration limits of the implicit surfaces.
pub const MARCH_STEPS: u32 = 512;
pub const BISECT_STEPS: u32 = 40;

/// The longest ray, in scene units.
pub const FAR: f64 = 1.0e4;

impl Scene {
    /// An empty scene with the given texture: no surface.
    pub fn empty(texture: Texture) -> Self {
        Scene {
            ground: Ground::None,
            ground_tint: [0.6, 0.55, 0.45],
            boxes: Vec::new(),
            room: None,
            tube: None,
            water: Vec::new(),
            backdrop: None,
            targets: Vec::new(),
            texture,
            wall_texture: texture,
            wall_tint: [0.62, 0.58, 0.52],
            lighting: Lighting::Sun,
            scale_bars: Vec::new(),
        }
    }

    /// The nearest surface along the ray `origin + s·direction`, `s > 0` (`direction` unit).
    pub fn trace(&self, origin: &Vector3<f64>, direction: &Vector3<f64>) -> Option<Hit> {
        let mut best: Option<Hit> = None;
        let mut keep = |hit: Option<Hit>| {
            if let Some(hit) = hit
                && hit.distance > 0.0
                && best.is_none_or(|b| hit.distance < b.distance)
            {
                best = Some(hit);
            }
        };
        match &self.ground {
            Ground::None => {}
            Ground::Plane { half } => keep(plane_z(origin, direction, 0.0).and_then(|(s, point)| {
                half.is_none_or(|h| point.x.abs() <= h && point.y.abs() <= h).then_some(Hit {
                    distance: s,
                    point,
                    normal: Vector3::z() * -direction.z.signum(),
                    surface: Surface::Ground,
                })
            })),
            Ground::Terrain { half, waves } => keep(terrain(origin, direction, *half, waves)),
        }
        for (i, b) in self.boxes.iter().enumerate() {
            keep(slab(b, origin, direction).map(|mut h| {
                h.surface = Surface::Box(i);
                h
            }));
        }
        if let Some(room) = &self.room {
            keep(inside_box(room, origin, direction));
        }
        if let Some(tube) = &self.tube {
            keep(tube.trace(origin, direction));
        }
        for w in &self.water {
            keep(plane_z(origin, direction, w.level).and_then(|(s, point)| {
                ((point.x - w.centre[0]).hypot(point.y - w.centre[1]) <= w.radius).then_some(Hit {
                    distance: s,
                    point,
                    normal: Vector3::z() * -direction.z.signum(),
                    surface: Surface::Water,
                })
            }));
        }
        if let Some(b) = &self.backdrop {
            keep(backdrop(b, origin, direction));
        }
        best
    }

    /// The shaded colour of a hit seen from `eye` in the photo `shot` (sRGB-encoded, 0 to 1):
    /// targets, texture, lighting.
    pub fn shade(&self, hit: &Hit, eye: &Vector3<f64>, shot: u32) -> [f64; 3] {
        for t in &self.targets {
            let d = hit.point - t.centre;
            let r = d.norm();
            if r < t.radius * TARGET_RING && d.dot(&t.normal).abs() < 0.25 * t.radius {
                return if r < t.radius { [0.02, 0.02, 0.02] } else { [0.96, 0.96, 0.96] };
            }
        }
        let (tint, n) = match hit.surface {
            Surface::Ground => (self.ground_tint, self.texture.value(&hit.point)),
            Surface::Box(i) => {
                (self.boxes.get(i).map_or(self.ground_tint, |b| b.tint), self.texture.value(&hit.point))
            }
            Surface::Room | Surface::Tube => (self.wall_tint, self.wall_texture.value(&hit.point)),
            Surface::Water => (WATER_TINT, 0.5),
            Surface::Backdrop => {
                let moving = Texture {
                    seed: hash32(self.wall_texture.seed ^ shot.wrapping_mul(0x9e37_79b9)),
                    ..self.wall_texture
                };
                (self.wall_tint, moving.value(&hit.point))
            }
        };
        let light = match self.lighting {
            Lighting::Sun => 0.45 + 0.55 * hit.normal.dot(&Vector3::from(SUN).normalize()).max(0.0),
            Lighting::Lamp { range } => {
                let to_eye = eye - hit.point;
                let d = to_eye.norm();
                let facing = if d > 0.0 { hit.normal.dot(&(to_eye / d)).max(0.0) } else { 1.0 };
                0.08 + 1.1 * facing / (1.0 + (d / range).powi(2))
            }
        };
        let shade = (0.35 + 0.9 * n) * light;
        tint.map(|c| (c * shade).clamp(0.0, 1.0))
    }
}

impl Tube {
    /// The distance of `p` to the centre line.
    pub fn line_distance(&self, p: &Vector3<f64>) -> f64 {
        self.pieces.iter().map(|piece| piece_distance(piece, p)).fold(f64::INFINITY, f64::min)
    }

    /// The local radius at `p`.
    pub fn radius_at(&self, p: &Vector3<f64>) -> f64 {
        let n = crate::texture::value_noise(self.rough_seed, &(p / self.rough_cell), 0);
        self.radius + self.rough * (2.0 * n - 1.0)
    }

    /// The implicit function: negative inside the tube.
    pub fn field(&self, p: &Vector3<f64>) -> f64 {
        self.line_distance(p) - self.radius_at(p)
    }

    /// A bound of the slope of [`Tube::field`]: the distance is 1-Lipschitz, the smooth value
    /// noise at most 1.5·√3 per lattice cell.
    pub fn lipschitz(&self) -> f64 {
        1.0 + 2.0 * self.rough * 1.5 * 3f64.sqrt() / self.rough_cell
    }

    /// The wall seen from a point inside the tube (none from outside).
    pub fn trace(&self, origin: &Vector3<f64>, direction: &Vector3<f64>) -> Option<Hit> {
        let f0 = self.field(origin);
        if f0 >= 0.0 {
            return None;
        }
        let lip = self.lipschitz();
        let (mut s, mut f) = (0.0, f0);
        for _ in 0..MARCH_STEPS {
            let step = (-f / lip).max(2e-4);
            let next = s + step;
            let fn_ = self.field(&(origin + direction * next));
            if fn_ >= 0.0 {
                // Bracketed: inside at s, outside at next.
                let (mut lo, mut hi) = (s, next);
                for _ in 0..BISECT_STEPS {
                    let mid = 0.5 * (lo + hi);
                    if self.field(&(origin + direction * mid)) < 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let distance = 0.5 * (lo + hi);
                let point = origin + direction * distance;
                let normal = self.gradient(&point);
                let normal = if normal.dot(direction) > 0.0 { -normal } else { normal };
                return Some(Hit { distance, point, normal, surface: Surface::Tube });
            }
            s = next;
            f = fn_;
            if s > FAR {
                break;
            }
        }
        None
    }

    fn gradient(&self, p: &Vector3<f64>) -> Vector3<f64> {
        let h = 1e-5;
        let g = Vector3::new(
            self.field(&(p + Vector3::x() * h)) - self.field(&(p - Vector3::x() * h)),
            self.field(&(p + Vector3::y() * h)) - self.field(&(p - Vector3::y() * h)),
            self.field(&(p + Vector3::z() * h)) - self.field(&(p - Vector3::z() * h)),
        );
        let n = g.norm();
        if n > 0.0 { g / n } else { Vector3::z() }
    }

    /// The point of the centre line at the arc length `s` along the pieces (wrapped), with its
    /// unit tangent.
    pub fn along(&self, s: f64) -> (Vector3<f64>, Vector3<f64>) {
        let total: f64 = self.pieces.iter().map(piece_length).sum();
        let mut s = s.rem_euclid(total.max(1e-12));
        for piece in &self.pieces {
            let l = piece_length(piece);
            if s <= l {
                return piece_at(piece, s);
            }
            s -= l;
        }
        self.pieces.last().map_or((Vector3::zeros(), Vector3::x()), |p| piece_at(p, piece_length(p)))
    }

    /// The length of the centre line.
    pub fn length(&self) -> f64 {
        self.pieces.iter().map(piece_length).sum()
    }
}

fn piece_length(piece: &Piece) -> f64 {
    match piece {
        Piece::Segment { a, b } => (b[0] - a[0]).hypot(b[1] - a[1]),
        Piece::Arc { radius, sweep, .. } => radius * sweep.abs(),
    }
}

fn piece_at(piece: &Piece, s: f64) -> (Vector3<f64>, Vector3<f64>) {
    match *piece {
        Piece::Segment { a, b } => {
            let d = Vector3::new(b[0] - a[0], b[1] - a[1], 0.0);
            let l = d.norm().max(1e-12);
            (Vector3::new(a[0], a[1], 0.0) + d * (s / l), d / l)
        }
        Piece::Arc { centre, radius, start, sweep } => {
            let a = start + sweep.signum() * s / radius;
            let p = Vector3::new(centre[0] + radius * a.cos(), centre[1] + radius * a.sin(), 0.0);
            let t = Vector3::new(-a.sin(), a.cos(), 0.0) * sweep.signum();
            (p, t)
        }
    }
}

/// The distance of `p` to a piece of a centre line in the plane `z = 0`.
pub fn piece_distance(piece: &Piece, p: &Vector3<f64>) -> f64 {
    match *piece {
        Piece::Segment { a, b } => {
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let l2 = dx * dx + dy * dy;
            let t =
                if l2 > 0.0 { (((p.x - a[0]) * dx + (p.y - a[1]) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
            let (qx, qy) = (a[0] + t * dx, a[1] + t * dy);
            Vector3::new(p.x - qx, p.y - qy, p.z).norm()
        }
        Piece::Arc { centre, radius, start, sweep } => {
            let (qx, qy) = (p.x - centre[0], p.y - centre[1]);
            let angle = qy.atan2(qx);
            // The angle measured from the start in the direction of the sweep, in [0, 2π).
            let along = ((angle - start) * sweep.signum()).rem_euclid(std::f64::consts::TAU);
            if along <= sweep.abs() {
                let rho = qx.hypot(qy);
                (rho - radius).hypot(p.z)
            } else {
                let end = |a: f64| {
                    Vector3::new(p.x - centre[0] - radius * a.cos(), p.y - centre[1] - radius * a.sin(), p.z)
                        .norm()
                };
                end(start).min(end(start + sweep))
            }
        }
    }
}

/// The pose of a camera at `centre` looking at `aim`, with world z up in the image (y down):
/// the rows of the world-to-camera rotation are right, down, forward.
pub fn look_at(centre: &Vector3<f64>, aim: &Vector3<f64>) -> Pose {
    look_at_rolled(centre, aim, 0.0)
}

/// [`look_at`], then turned by `roll` radians about the viewing axis.
pub fn look_at_rolled(centre: &Vector3<f64>, aim: &Vector3<f64>, roll: f64) -> Pose {
    let forward = (aim - centre).normalize();
    let mut right = forward.cross(&Vector3::z());
    if right.norm() < 1e-6 {
        // Straight down or up: image top towards +y.
        right = Vector3::x();
    }
    let right = right.normalize();
    let down = forward.cross(&right);
    let (c, s) = (roll.cos(), roll.sin());
    let (right, down) = (right * c + down * s, down * c - right * s);
    let m = Matrix3::from_rows(&[right.transpose(), down.transpose(), forward.transpose()]);
    let rotation = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(m));
    Pose::from_centre(rotation, centre)
}

/// The ray and the plane `z = level`: the distance and the point.
fn plane_z(origin: &Vector3<f64>, direction: &Vector3<f64>, level: f64) -> Option<(f64, Vector3<f64>)> {
    if direction.z.abs() < 1e-12 {
        return None;
    }
    let s = (level - origin.z) / direction.z;
    (s > 0.0).then(|| (s, origin + direction * s))
}

/// The height of a terrain.
pub fn terrain_height(waves: &[Wave], x: f64, y: f64) -> f64 {
    waves.iter().map(|w| w.amplitude * (w.k[0] * x + w.k[1] * y + w.phase).sin()).sum()
}

/// The ray and a terrain: march on `g(s) = z(s) − h(x(s), y(s))` with steps that cannot pass a
/// root (the slope of `g` is at most `|d_z| + L·|d_xy|`), then bisect the bracket.
fn terrain(origin: &Vector3<f64>, direction: &Vector3<f64>, half: f64, waves: &[Wave]) -> Option<Hit> {
    let lip: f64 = waves.iter().map(|w| w.amplitude.abs() * w.k[0].hypot(w.k[1])).sum();
    let top: f64 = waves.iter().map(|w| w.amplitude.abs()).sum();
    let g = |s: f64| {
        let p = origin + direction * s;
        p.z - terrain_height(waves, p.x, p.y)
    };
    // The slab |x|, |y| ≤ half and |z| ≤ top bounds the search.
    let (mut near, mut far) = (0.0f64, FAR);
    for i in 0..3 {
        let bound = if i < 2 { half } else { top + 1e-9 };
        if direction[i].abs() < 1e-15 {
            if origin[i].abs() > bound {
                return None;
            }
            continue;
        }
        let t1 = (-bound - origin[i]) / direction[i];
        let t2 = (bound - origin[i]) / direction[i];
        near = near.max(t1.min(t2));
        far = far.min(t1.max(t2));
    }
    if near > far {
        return None;
    }
    let slope = direction.z.abs() + lip * direction.x.hypot(direction.y);
    let mut s = near;
    let mut gs = g(s);
    if gs <= 0.0 {
        return None; // starts below the terrain
    }
    for _ in 0..(MARCH_STEPS * 8) {
        let next = (s + (gs / slope).max(1e-4)).min(far);
        let gn = g(next);
        if gn <= 0.0 {
            let (mut lo, mut hi) = (s, next);
            for _ in 0..BISECT_STEPS {
                let mid = 0.5 * (lo + hi);
                if g(mid) > 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let distance = 0.5 * (lo + hi);
            let point = origin + direction * distance;
            let (mut hx, mut hy) = (0.0, 0.0);
            for w in waves {
                let c = w.amplitude * (w.k[0] * point.x + w.k[1] * point.y + w.phase).cos();
                hx += c * w.k[0];
                hy += c * w.k[1];
            }
            let normal = Vector3::new(-hx, -hy, 1.0).normalize();
            return Some(Hit { distance, point, normal, surface: Surface::Ground });
        }
        if next >= far {
            return None;
        }
        s = next;
        gs = gn;
    }
    None
}

/// Ray and box by the slab method, from outside; the normal of the face entered.
fn slab(b: &Aabb, origin: &Vector3<f64>, direction: &Vector3<f64>) -> Option<Hit> {
    let mut near = f64::NEG_INFINITY;
    let mut far = f64::INFINITY;
    let mut axis = 0;
    for i in 0..3 {
        if direction[i].abs() < 1e-15 {
            if origin[i] < b.min[i] || origin[i] > b.max[i] {
                return None;
            }
            continue;
        }
        let t1 = (b.min[i] - origin[i]) / direction[i];
        let t2 = (b.max[i] - origin[i]) / direction[i];
        let (lo, hi) = if t1 < t2 { (t1, t2) } else { (t2, t1) };
        if lo > near {
            near = lo;
            axis = i;
        }
        far = far.min(hi);
    }
    if near > far || near <= 0.0 {
        return None;
    }
    let mut normal = Vector3::zeros();
    normal[axis] = -direction[axis].signum();
    Some(Hit { distance: near, point: origin + direction * near, normal, surface: Surface::Box(0) })
}

/// A box seen from inside: the face where the ray leaves it.
fn inside_box(b: &Aabb, origin: &Vector3<f64>, direction: &Vector3<f64>) -> Option<Hit> {
    if (0..3).any(|i| origin[i] <= b.min[i] || origin[i] >= b.max[i]) {
        return None;
    }
    let mut far = f64::INFINITY;
    let mut axis = 0;
    for i in 0..3 {
        if direction[i].abs() < 1e-15 {
            continue;
        }
        let bound = if direction[i] > 0.0 { b.max[i] } else { b.min[i] };
        let t = (bound - origin[i]) / direction[i];
        if t < far {
            far = t;
            axis = i;
        }
    }
    if !far.is_finite() {
        return None;
    }
    let mut normal = Vector3::zeros();
    normal[axis] = -direction[axis].signum();
    Some(Hit { distance: far, point: origin + direction * far, normal, surface: Surface::Room })
}

/// A vertical cylinder around the z axis seen from inside.
fn backdrop(b: &Backdrop, origin: &Vector3<f64>, direction: &Vector3<f64>) -> Option<Hit> {
    let (a, bq) = (
        direction.x * direction.x + direction.y * direction.y,
        origin.x * direction.x + origin.y * direction.y,
    );
    let c = origin.x * origin.x + origin.y * origin.y - b.radius * b.radius;
    if a < 1e-15 || c >= 0.0 {
        return None;
    }
    let s = (-bq + (bq * bq - a * c).sqrt()) / a;
    let point = origin + direction * s;
    if point.z < b.low || point.z > b.high {
        return None;
    }
    let normal = Vector3::new(-point.x, -point.y, 0.0).normalize();
    Some(Hit { distance: s, point, normal, surface: Surface::Backdrop })
}
