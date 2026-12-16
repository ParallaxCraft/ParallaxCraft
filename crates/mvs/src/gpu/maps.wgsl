// Depth maps on the device and the tests that read them (parallaxcraft-mvs, gpu/mod.rs
// `MapSet`): the samples, the sample radius, the continuity rule, the local-plane lookup and the
// geometric evidence test of `parallaxcraft_mvs::filter` (`SampleMap`, `continuous`, `lookup`,
// `evidence`), in f32 in each map's view frame. Shared by every kernel that reads depth maps (the
// C5 filter here; C6 and C8 put this file before their own WGSL): it declares bind group 1.
//
// A map texel is (depth bits, normal code); its validity is a texture of its own (rule 2 of
// plans/speed.md §S3), which holds the sample's confidence (at least 1) where the set was made
// with confidences. Each map has its view and a linear map from the query frame of the kernel
// (the reference camera for the C5 filter, the voxel offsets of a tile for C8):
// x_map = R·x_query + t. Only a window of the view's pixels is on the device (the whole view
// for C5): a pixel outside it has no sample.

struct MapView {
    view: vec4<f32>,     // fx, fy, skew, cx
    view2: vec4<f32>,    // cy, 0, 0, 0
    r0: vec4<f32>,       // rows of R, w: t
    r1: vec4<f32>,
    r2: vec4<f32>,
    size: vec4<u32>,     // width, height, 1 when the map is there, its layer
    window: vec4<i32>,   // the pixels on the device: x0, y0, width, height
}

struct MapRules {
    a: vec4<f32>,        // cos of the largest incidence, continuity, cos of the continuity normal angle, radius cap
    b: vec4<f32>,        // agreement, cos of the normal agreement, 0, 0
}

@group(1) @binding(0) var<storage, read> maps: array<MapView>;
@group(1) @binding(1) var map_data: texture_2d_array<u32>;
@group(1) @binding(2) var map_valid: texture_2d_array<u32>;
@group(1) @binding(3) var<uniform> rules: MapRules;

const NO_EVIDENCE: u32 = 0u;
const OCCLUDED: u32 = 1u;
const SEE_THROUGH: u32 = 2u;
const AGREE: u32 = 3u;   // the distances agree; the caller tells support from incompatible

fn map_ray(m: u32, u: f32, v: f32) -> vec3<f32> {
    let mv = maps[m];
    let y = (v - mv.view2.x) / mv.view.y;
    let x = (u - mv.view.w - mv.view.z * y) / mv.view.x;
    return vec3<f32>(x, y, 1.0);
}

// `depth::decode_normal`.
fn decode_normal(code: u32) -> vec3<f32> {
    let cx = bitcast<i32>(code << 16u) >> 16u;
    let cy = bitcast<i32>(code) >> 16u;
    var x = f32(max(cx, -32767)) / 32767.0;
    var y = f32(max(cy, -32767)) / 32767.0;
    let z = 1.0 - abs(x) - abs(y);
    if (z < 0.0) {
        let ox = x;
        let oy = y;
        x = (1.0 - abs(oy)) * select(1.0, -1.0, ox < 0.0);
        y = (1.0 - abs(ox)) * select(1.0, -1.0, oy < 0.0);
    }
    return normalize(vec3<f32>(x, y, z));
}

struct MapSample {
    ok: bool,
    point: vec3<f32>,
    normal: vec3<f32>,
}

// Whether pixel (x, y) of map m is on the device (inside its window, which lies in the view).
fn inside_map(m: u32, x: i32, y: i32) -> bool {
    let w = maps[m].window;
    return x >= w.x && y >= w.y && x < w.x + w.z && y < w.y + w.w;
}

// The value of the validity texture at pixel (x, y) of map m, inside the map: 0 where the
// sample is not valid, else its confidence (at least 1), or 1 in a set made without confidences.
fn map_mark(m: u32, x: i32, y: i32) -> u32 {
    let w = maps[m].window;
    return textureLoad(map_valid, vec2<i32>(x - w.x, y - w.y), i32(maps[m].size.w), 0).x;
}

// Sample (x, y) of map m, inside the map.
fn map_sample(m: u32, x: i32, y: i32) -> MapSample {
    var s = MapSample(false, vec3<f32>(0.0), vec3<f32>(0.0));
    if (map_mark(m, x, y) == 0u) {
        return s;
    }
    let w = maps[m].window;
    let t = textureLoad(map_data, vec2<i32>(x - w.x, y - w.y), i32(maps[m].size.w), 0);
    s.ok = true;
    s.point = map_ray(m, f32(x), f32(y)) * bitcast<f32>(t.x);
    s.normal = decode_normal(t.y);
    return s;
}

// The sample radius (`SampleMap::new`): the 3D spacing to the adjacent valid samples, at least one
// lateral footprint and at most the radius cap of them.
fn spacing(m: u32, x: i32, y: i32, point: vec3<f32>, r: f32) -> f32 {
    if (!inside_map(m, x, y)) {
        return r;
    }
    let a = map_sample(m, x, y);
    if (!a.ok) {
        return r;
    }
    return max(r, length(a.point - point));
}

fn map_radius(m: u32, x: i32, y: i32, point: vec3<f32>) -> f32 {
    let footprint = point.z / sqrt(maps[m].view.x * maps[m].view.y);
    var r = footprint;
    r = spacing(m, x + 1, y, point, r);
    r = spacing(m, x - 1, y, point, r);
    r = spacing(m, x, y + 1, point, r);
    r = spacing(m, x, y - 1, point, r);
    return min(r, rules.a.w * footprint);
}

// The spacing to an adjacent sample folded into the largest (x) and the second largest (y).
fn spacings(m: u32, x: i32, y: i32, point: vec3<f32>, r: vec2<f32>) -> vec2<f32> {
    if (!inside_map(m, x, y)) {
        return r;
    }
    let a = map_sample(m, x, y);
    if (!a.ok) {
        return r;
    }
    let s = length(a.point - point);
    return vec2<f32>(max(r.x, s), max(r.y, min(s, r.x)));
}

// The sample radius and the spread (`SampleMap::new`): the largest and the second largest spacing
// to the adjacent valid samples, each at least one lateral footprint and at most the radius cap.
fn map_radii(m: u32, x: i32, y: i32, point: vec3<f32>) -> vec2<f32> {
    let footprint = point.z / sqrt(maps[m].view.x * maps[m].view.y);
    var r = vec2<f32>(footprint, 0.0);
    r = spacings(m, x + 1, y, point, r);
    r = spacings(m, x - 1, y, point, r);
    r = spacings(m, x, y + 1, point, r);
    r = spacings(m, x, y - 1, point, r);
    return min(max(r, vec2<f32>(footprint)), vec2<f32>(rules.a.w * footprint));
}

// The continuity rule (`filter::continuous`) of two valid samples with their radii.
fn map_continuous(a: MapSample, ra: f32, b: MapSample, rb: f32) -> bool {
    let tol = rules.a.y * max(ra, rb);
    let d = b.point - a.point;
    return abs(dot(a.normal, d)) <= tol && abs(dot(b.normal, d)) <= tol && dot(a.normal, b.normal) >= rules.a.z;
}

// Rust's f64::round: half away from zero.
fn map_round(v: f32) -> i32 {
    let f = floor(v);
    let frac = v - f;
    if (frac > 0.5 || (frac == 0.5 && v > 0.0)) {
        return i32(f) + 1;
    }
    return i32(f);
}

struct Measured {
    ok: bool,
    point: vec3<f32>,
    normal: vec3<f32>,
    radius: f32,
    spread: f32,
}

// The local-plane lookup (`filter::lookup`) of pixel (u, v) of map m.
fn map_lookup(m: u32, u: f32, v: f32) -> Measured {
    var out = Measured(false, vec3<f32>(0.0), vec3<f32>(0.0), 0.0, 0.0);
    let w = f32(maps[m].size.x);
    let h = f32(maps[m].size.y);
    if (!(u >= -0.5 && v >= -0.5 && u < w - 0.5 && v < h - 0.5)) {
        return out;
    }
    let ox = map_round(u);
    let oy = map_round(v);
    if (!inside_map(m, ox, oy)) {
        return out;
    }
    let owner = map_sample(m, ox, oy);
    if (!owner.ok) {
        return out;
    }
    let owner_rr = map_radii(m, ox, oy, owner.point);
    let owner_r = owner_rr.x;
    let d = map_ray(m, u, v);
    let dn = normalize(d);
    let x0 = floor(u);
    let y0 = floor(v);
    let fx = u - x0;
    let fy = v - y0;
    var sum_w = 0.0;
    var z = 0.0;
    var normal = vec3<f32>(0.0);
    var radius = 0.0;
    var spread = 0.0;
    for (var k = 0; k < 4; k++) {
        let dx = k & 1;
        let dy = k >> 1u;
        let wx = select(1.0 - fx, fx, dx == 1);
        let wy = select(1.0 - fy, fy, dy == 1);
        var wk = wx * wy;
        let cx = i32(x0) + dx;
        let cy = i32(y0) + dy;
        if (!inside_map(m, cx, cy)) {
            continue;
        }
        let is_owner = cx == ox && cy == oy;
        var c = owner;
        var rr = owner_rr;
        if (!is_owner) {
            c = map_sample(m, cx, cy);
            if (!c.ok) {
                continue;
            }
            rr = map_radii(m, cx, cy, c.point);
            let rc = rr.x;
            if (!map_continuous(owner, owner_r, c, rc)) {
                continue;
            }
        }
        // The incidence test first: then the denominator is well away from zero.
        if (abs(dot(c.normal, dn)) < rules.a.x) {
            if (is_owner) {
                return out;
            }
            continue;
        }
        let t = dot(c.normal, c.point) / dot(c.normal, d);
        if (!(t > 0.0)) {
            if (is_owner) {
                return out;
            }
            continue;
        }
        if (is_owner) {
            wk = max(wk, 1e-12);
        }
        sum_w += wk;
        z += wk * t;
        normal += wk * c.normal;
        radius = max(radius, rr.x);
        spread = max(spread, rr.y);
    }
    if (!(sum_w > 0.0) || !(length(normal) > 0.0)) {
        return out;
    }
    out.ok = true;
    out.point = d * (z / sum_w);
    out.normal = normalize(normal);
    out.radius = radius;
    out.spread = spread;
    return out;
}

struct Evidence {
    kind: u32,
    // The normals agree (with AGREE); the caller adds the reprojection test.
    normal_ok: bool,
    measured: Measured,
}

// The distance and normal parts of the geometric evidence test (`filter::evidence`): `point` and
// `normal` in the frame of map m, `radius` the sample radius of the point.
fn map_evidence(m: u32, point: vec3<f32>, normal: vec3<f32>, radius: f32) -> Evidence {
    var e = Evidence(NO_EVIDENCE, false, Measured(false, vec3<f32>(0.0), vec3<f32>(0.0), 0.0, 0.0));
    if (!(point.z > 0.0)) {
        return e;
    }
    let mv = maps[m];
    let px = point.x / point.z;
    let py = point.y / point.z;
    let u = mv.view.w + mv.view.x * px + mv.view.z * py;
    let v = mv.view2.x + mv.view.y * py;
    let measured = map_lookup(m, u, v);
    if (!measured.ok) {
        return e;
    }
    e.measured = measured;
    let dq = length(point);
    let dm = length(measured.point);
    let tol = rules.b.x * max(radius, measured.radius);
    if (dm < dq - tol) {
        e.kind =OCCLUDED;
    } else if (dm > dq + tol) {
        e.kind =SEE_THROUGH;
    } else {
        e.kind =AGREE;
        e.normal_ok = dot(normal, measured.normal) >= rules.b.y;
    }
    return e;
}
