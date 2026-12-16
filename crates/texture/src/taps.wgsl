// texture.vertex_colour v2: the texel rays of the colour pass made and decided on the device
// (crates/texture/src/taps.rs, whose functions mirror these line by line: a change of one is
// made in the other). `texel_rays` makes the four texel rays of each vertex of a batch that its segment
// does not find hidden; `visibility.rays` walks their first hits; `decide` gives each vertex its
// word and lists the undecided texels with their answer words.

struct Params {
    // The texel rays' origin relative to the index centre, and the vertices of the batch.
    origin: vec3<f32>,
    count: u32,
    // The rows of the image's rotation (camera to scene).
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    // The bound of a direction made here (rays.rs "A direction made on the device").
    dir_err: f32,
    // The first fin of the hiding index.
    fins: u32,
    // The entries the list holds.
    capacity: u32,
    // The first vertex of this pass.
    base: u32,
    // The size of the table.
    width: u32,
    height: u32,
    pad0: u32,
    pad1: u32,
}

// The camera's ray table: x, y, z of each pixel's direction (bits; NaN: no ray).
@group(0) @binding(0) var table: texture_2d_array<u32>;
// Two words of four a vertex: the position relative to the index centre and the tolerance; the
// reach distance, the CPU's slack, the corner and the texel mask.
@group(0) @binding(1) var<storage, read> vertices: array<vec4<u32>>;
// The segments' answers, two words a vertex.
@group(0) @binding(2) var<storage, read> segments: array<u32>;
// The texel rays, four a vertex: the direction and the end of the range.
@group(0) @binding(3) var<storage, read_write> beams: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> params: Params;
// The texel rays as `decide` reads them, their first-hit answers (six words each), the vertices'
// words, the list's count and its entries (the texel, then the six answer words).
@group(0) @binding(5) var<storage, read> beams_in: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> firsts: array<u32>;
@group(0) @binding(7) var<storage, read_write> words: array<u32>;
@group(0) @binding(8) var<storage, read_write> listed_count: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> listed: array<u32>;

const U: f32 = 0x1p-23f;
const ETA: f32 = 0x1p-100f;
const SLACK: f32 = 0x1p-40f;
const MIN_DIR: f32 = 0x1p-40f;
const MAX_COORD: f32 = 0x1p30f;
const MAX_LENGTH: f32 = 0x1p31f;
const ABSENT: f32 = -1.0;
const OUTSIDE: f32 = -2.0;
const REACH_SLACK: f32 = 1.0001;
const MAX_F32: f32 = 0x1.fffffep+127f;
const FAR: u32 = 0u;
const NEAR: u32 = 1u;
const LISTED: u32 = 2u;
const UNLISTED: u32 = 3u;
const PRESENT: u32 = 4u;
const MISS: u32 = 1u;
const HIT: u32 = 2u;
const HIDDEN: u32 = 2u;
const AMONG: u32 = 4u;

fn vmax(v: vec3<f32>) -> f32 {
    let a = abs(v);
    return max(a.x, max(a.y, a.z));
}

fn vsum(v: vec3<f32>) -> f32 {
    let a = abs(v);
    return a.x + a.y + a.z;
}

fn gt(x: f32, y: f32) -> bool {
    return x - y > (2.0 * U) * (abs(x) + abs(y));
}

fn texel_beam(t: vec3<f32>, distance: f32) -> vec4<f32> {
    let d = vec3<f32>(dot(params.row0.xyz, t), dot(params.row1.xyz, t), dot(params.row2.xyz, t));
    let dn = vmax(d);
    let len = sqrt(dot(d, d)) * (1.0 - 16.0 * U) - 2.0 * params.dir_err;
    let t1 = distance * REACH_SLACK / select(1.0, len, len > 0.0);
    let ok = len > 0.0
        && dn >= MIN_DIR
        && dn <= MAX_COORD
        && params.dir_err * 1024.0 <= dn
        && t1 > 0.0
        && t1 <= MAX_F32
        && t1 * dn <= MAX_LENGTH;
    return vec4<f32>(d, select(OUTSIDE, t1, ok));
}

@compute @workgroup_size(64)
fn texel_rays(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.count {
        return;
    }
    let i = params.base + id.x;
    let a = vertices[2u * i];
    let b = vertices[2u * i + 1u];
    let hidden = (segments[2u * i] & 0xffu) == HIDDEN;
    let distance = bitcast<f32>(b.x);
    for (var c = 0u; c < 4u; c++) {
        var beam = vec4<f32>(0.0, 0.0, 0.0, ABSENT);
        let x = (b.z & 0xffffu) - 1u + (c & 1u);
        let y = (b.z >> 16u) - 1u + (c >> 1u);
        if !hidden && (b.w & (1u << c)) != 0u && x < params.width && y < params.height {
            // A pixel with no ray holds NaN: told by its bits (a compiler may take t == t as true).
            let raw = textureLoad(table, vec2<u32>(x, y), 0, 0).xyz;
            let exp = vec3<u32>(0x7f800000u);
            if !any((raw & exp) == exp) {
                beam = texel_beam(bitcast<vec3<f32>>(raw), distance);
            }
        }
        beams[4u * i + c] = beam;
    }
}

fn near(d: vec3<f32>, p: vec3<f32>, tol: f32, slack: f32, lo: f32, hi: f32) -> u32 {
    if !(lo >= 0.0 && lo <= hi && hi <= MAX_F32) {
        return LISTED;
    }
    let o = params.origin;
    let m = 0.5 * (lo + hi);
    let w = o + d * m - p;
    let c = sqrt(dot(w, w));
    let epsw = 3.51 * U * (vmax(o) + vmax(d) * m + vmax(p)) + 1.01 * params.dir_err * m + ETA;
    let len = sqrt(dot(d, d)) * (1.0 + 16.0 * U) + 2.0 * params.dir_err;
    let half = (hi - lo) * 0.5 * (1.0 + 2.0 * U) + 2.0 * U * hi;
    let reach = len * half * (1.0 + 4.0 * U);
    let e = 1.75 * epsw + 16.0 * U * c + slack + 1.01 * SLACK * (vsum(d) * hi + c) + ETA;
    if gt(tol * (1.0 - 4.0 * U), c + reach + e) {
        return NEAR;
    }
    if gt(c - reach - e, tol * (1.0 + 4.0 * U)) {
        return FAR;
    }
    return LISTED;
}

fn texel_state(k: u32, d: vec3<f32>, p: vec3<f32>, tol: f32, slack: f32) -> u32 {
    let w0 = firsts[6u * k];
    let lo = bitcast<f32>(firsts[6u * k + 2u]);
    let hi = bitcast<f32>(firsts[6u * k + 3u]);
    let kind = w0 & 0xffu;
    if kind == MISS {
        return FAR;
    }
    if kind == HIT {
        if !(lo > 0.0) {
            return LISTED;
        }
        if firsts[6u * k + 1u] >= params.fins {
            return FAR;
        }
        return near(d, p, tol, slack, lo, hi);
    }
    if kind == AMONG {
        let count = w0 >> 8u;
        if !(lo > 0.0 && hi <= MAX_F32) {
            return LISTED;
        }
        let s = near(d, p, tol, slack, lo, hi);
        if s == FAR {
            return FAR;
        }
        let faces = vec3<u32>(firsts[6u * k + 1u], firsts[6u * k + 4u], firsts[6u * k + 5u]);
        var fin = false;
        for (var j = 0u; j < count && j < 3u; j++) {
            fin = fin || faces[j] >= params.fins;
        }
        if s == NEAR && !fin {
            return NEAR;
        }
        return LISTED;
    }
    return LISTED;
}

@compute @workgroup_size(64)
fn decide(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.count {
        return;
    }
    let i = params.base + id.x;
    let a = vertices[2u * i];
    let b = vertices[2u * i + 1u];
    let p = bitcast<vec3<f32>>(a.xyz);
    let tol = bitcast<f32>(a.w);
    let slack = bitcast<f32>(b.y);
    var word = segments[2u * i] & 0xfu;
    for (var c = 0u; c < 4u; c++) {
        let k = 4u * i + c;
        let beam = beams_in[k];
        if beam.w == ABSENT {
            continue;
        }
        var state = texel_state(k, beam.xyz, p, tol, slack);
        if state == LISTED {
            let at = atomicAdd(&listed_count[0], 1u);
            if at < params.capacity {
                listed[7u * at] = k;
                for (var j = 0u; j < 6u; j++) {
                    listed[7u * at + 1u + j] = firsts[6u * k + j];
                }
            } else {
                state = UNLISTED;
            }
        }
        word |= (PRESENT | state) << (4u + 4u * c);
    }
    words[i] = word;
}
