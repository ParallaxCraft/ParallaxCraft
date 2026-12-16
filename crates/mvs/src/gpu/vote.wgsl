// The sum vote of the C5 filter on the GPU (parallaxcraft-mvs, gpu/vote.rs; plans/speed.md §S4 "C5
// depth maps", M4-03). The CPU kernel is crate::vote, whose module text is the method; this file is
// its device form in f32, the geometry relative to the reference camera (rule 1 of plans/speed.md
// §S3). Three entries, run in this order on one reference image:
//
// - `samples`, per pixel of each reference level: the sample radius (step 1), and the occlusion
//   sums set to 0.
// - `occlude`, per pixel of each level of each neighbour (the dispatch's z is the neighbour):
//   step 4, the integer occlusion votes into the 2 x 2 pixels of every reference level. Integer
//   sums: the order of the atomic adds changes nothing (rule 3).
// - `vote`, per pixel of each reference level: steps 2, 3, 5 and 7 with the rule of
//   `SumVote::average` (the vote at the mean depth by default). Out: the depth the pixel keeps (0
//   where not kept) and a word of its confidence (bits 0-7) and its class (bits 8-10: 0 not
//   estimated, 1 deleted by its sum, 2 kept, 3 kept with a sum of at least 200). The islands
//   (step 6) and the stored levels are made on the host from these.
//
// The levels of the maps are three texture arrays, one per level (the map size, 1/2 and 1/4 of
// it): layer 0 the reference's, layer 1 + j planned neighbour j's. A texel is (depth bits, normal
// code); a pixel without a depth has depth bits 0, a value no valid depth has (rule 2: depths are
// positive). A neighbour image has one view here: an image of several views runs the CPU kernel.
//
// **One neighbour at a time** (params.rule.w = 1; the filter's smaller GPU variant, pxc-mg9v):
// the arrays hold two layers, the reference and the neighbour of the pass (`pc.neighbour`), and a
// tally of each reference pixel stays on the device between the neighbours, as the CPU's
// `vote_by_image` keeps it: the sum of its ballots without the occlusion, a word of its supports
// (bits 0-15), its neighbours with no depth (bits 16-23) and whether the vote at its own depth
// leaves it open (bit 31), and the sum and the weight of its mean. The entries, in this order:
// `start` (as `samples`, and the tallies set to their start); per neighbour in plan order
// `occlude` (z = 1, the neighbour of the pass) and `at_own` (its ballot at the pixel's depth and its
// part of the mean); with the vote at the mean depth `reopen`, then per neighbour `at_mean`; last
// `decide`, which writes what `vote` writes. Each pixel takes the same steps on the same numbers
// (`ballot` and `mean_term` are the bodies of the loops of `ballots` and `mean_depth`); its mean
// gathers in plan order as in `mean_depth`, and its integer sums in any order. So the two forms
// differ only where the device's compiler rounds them differently: on the RTX 4090 and on lavapipe
// they give the same bytes (the scenes of the check row, phone-28's filter at 1/2 and full size).
// Its pixel
// buffers hold one reference level each (params.offset all 0), bound per level, so `occlude` votes
// on one reference level a pass (`pc.onto`): the map size's buffers of a 27 MP map fit a binding
// of the baseline, where the three levels in one buffer do not.

struct Cam {
    f: vec4<f32>,        // fx, fy, skew, cx
    c: vec4<f32>,        // cy, sqrt(fx fy), 0, 0
}

struct Neighbour {
    to0: vec4<f32>,      // rows of R and t: x_neighbour = R x_reference + t
    to1: vec4<f32>,
    to2: vec4<f32>,
    back0: vec4<f32>,    // rows of R' and t': x_reference = R' x_neighbour + t'
    back1: vec4<f32>,
    back2: vec4<f32>,
    cam: Cam,            // the camera of level 0
    size: vec4<u32>,     // width and height of level 0, its levels (0: absent), 0
    size12: vec4<u32>,   // width and height of levels 1 and 2
}

struct Params {
    cam: Cam,            // the reference camera at level 0
    size: vec4<u32>,     // width and height of reference level 0, its levels, the planned neighbours
    size12: vec4<u32>,   // width and height of reference levels 1 and 2
    offset: vec4<u32>,   // the first pixel of each reference level in the pixel buffers, 0
    tolerance: vec4<f32>, // the vote's, the mean's, the vote's at the mean depth, the radius cap
    w0: vec4<i32>,       // support (inlier, other), intersects (inlier, other)
    w1: vec4<i32>,       // short (inlier, other), no depth (inlier, other)
    w2: vec4<i32>,       // occlusion (inlier, other), keep, own least
    rule: vec4<u32>,     // empty least, average (0 off, 1 kept, 2 first), radius (0 larger, 1 smaller), one neighbour at a time (1)
}

struct Pass {
    row0: u32,
    rows: u32,
    level: u32,          // the level of the rows: the reference's (samples, vote), the neighbours' (occlusion)
    neighbour: u32,      // one neighbour at a time: the neighbour of the pass; else 0
    onto: u32,           // one neighbour at a time: the reference level that `occlude` votes on; else ALL_LEVELS
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<uniform> pc: Pass;
@group(0) @binding(2) var<storage, read> nbs: array<Neighbour>;
@group(0) @binding(3) var lv0: texture_2d_array<u32>;
@group(0) @binding(4) var lv1: texture_2d_array<u32>;
@group(0) @binding(5) var lv2: texture_2d_array<u32>;
@group(0) @binding(6) var<storage, read_write> radius: array<f32>;
@group(0) @binding(7) var<storage, read> inliers: array<u32>;
@group(0) @binding(8) var<storage, read_write> occlusion: array<atomic<i32>>;
@group(0) @binding(9) var<storage, read_write> out_depth: array<f32>;
@group(0) @binding(10) var<storage, read_write> out_word: array<u32>;
@group(0) @binding(11) var<storage, read_write> tally_sum: array<i32>;
@group(0) @binding(12) var<storage, read_write> tally_word: array<u32>;
@group(0) @binding(13) var<storage, read_write> mean_sum: array<f32>;
@group(0) @binding(14) var<storage, read_write> mean_weight: array<f32>;

const AVERAGE_OFF: u32 = 0u;
const AVERAGE_KEPT: u32 = 1u;
const AVERAGE_FIRST: u32 = 2u;
const NOT_ESTIMATED: u32 = 0u;
const DELETED: u32 = 1u;
const KEPT: u32 = 2u;
const GOOD: u32 = 3u;
// The tally word: the supports (bits 0-15), the neighbours with no depth (from bit 16), open.
const EMPTY_SHIFT: u32 = 16u;
const SUPPORTS: u32 = 0xffffu;
const EMPTY: u32 = 0xff0000u;
const OPEN: u32 = 0x80000000u;
const ALL_LEVELS: u32 = 0xffffffffu;

// The layer of planned neighbour j in the level arrays: 1 + j, or 1 when they hold one neighbour
// at a time.
fn layer_of(j: u32) -> u32 {
    return select(j + 1u, 1u, params.rule.w == 1u);
}

// The texel of pixel (x, y) of `layer` on level m (inside the layer's level).
fn texel(m: u32, layer: u32, x: i32, y: i32) -> vec2<u32> {
    switch m {
        case 0u: {
            return textureLoad(lv0, vec2<i32>(x, y), i32(layer), 0).xy;
        }
        case 1u: {
            return textureLoad(lv1, vec2<i32>(x, y), i32(layer), 0).xy;
        }
        default: {
            return textureLoad(lv2, vec2<i32>(x, y), i32(layer), 0).xy;
        }
    }
}

// The depth of pixel (x, y) of `layer` on level m of size `size`, 0 where it has none or the pixel
// is outside the level.
fn depth_at(m: u32, layer: u32, size: vec2<u32>, x: i32, y: i32) -> f32 {
    if (x < 0 || y < 0 || x >= i32(size.x) || y >= i32(size.y)) {
        return 0.0;
    }
    return bitcast<f32>(texel(m, layer, x, y).x);
}

// `DepthView::at_level`: the camera of level m of a level-0 camera.
fn at_level(c: Cam, m: u32) -> Cam {
    let s = f32(1u << m);
    return Cam(
        vec4<f32>(c.f.x / s, c.f.y / s, c.f.z / s, (c.f.w + 0.5) / s - 0.5),
        vec4<f32>((c.c.x + 0.5) / s - 0.5, c.c.y / s, 0.0, 0.0),
    );
}

// `DepthView::ray`.
fn ray(c: Cam, u: f32, v: f32) -> vec3<f32> {
    let y = (v - c.c.x) / c.f.y;
    let x = (u - c.f.w - c.f.z * y) / c.f.x;
    return vec3<f32>(x, y, 1.0);
}

// `DepthView::project` of a point in front of the camera (the caller tests z > 0).
fn project(c: Cam, p: vec3<f32>) -> vec2<f32> {
    let x = p.x / p.z;
    let y = p.y / p.z;
    return vec2<f32>(c.f.w + c.f.x * x + c.f.z * y, c.c.x + c.f.y * y);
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

// The larger of `far` and the squared 3D distance of point p to side pixel (x, y), where it has a
// depth.
fn side(m: u32, layer: u32, c: Cam, size: vec2<u32>, x: i32, y: i32, p: vec3<f32>, far: f32) -> f32 {
    let d = depth_at(m, layer, size, x, y);
    if (d <= 0.0) {
        return far;
    }
    let e = ray(c, f32(x), f32(y)) * d - p;
    return max(far, dot(e, e));
}

// `Level::sample_radius`: of the valid pixel (x, y) at depth z of `layer` on level m (camera `c`,
// size `size`), the largest 3D distance to its valid side pixels, at least one lateral footprint and
// at most the cap of them.
fn sample_radius(m: u32, layer: u32, c: Cam, size: vec2<u32>, x: i32, y: i32, z: f32) -> f32 {
    let p = ray(c, f32(x), f32(y)) * z;
    let footprint = z / c.c.y;
    var far = 0.0;
    far = side(m, layer, c, size, x + 1, y, p, far);
    far = side(m, layer, c, size, x - 1, y, p, far);
    far = side(m, layer, c, size, x, y + 1, p, far);
    far = side(m, layer, c, size, x, y - 1, p, far);
    return min(max(sqrt(far), footprint), params.tolerance.w * footprint);
}

fn reference_size(l: u32) -> vec2<u32> {
    switch l {
        case 0u: {
            return params.size.xy;
        }
        case 1u: {
            return params.size12.xy;
        }
        default: {
            return params.size12.zw;
        }
    }
}

fn neighbour_size(j: u32, m: u32) -> vec2<u32> {
    switch m {
        case 0u: {
            return nbs[j].size.xy;
        }
        case 1u: {
            return nbs[j].size12.xy;
        }
        default: {
            return nbs[j].size12.zw;
        }
    }
}

fn to_neighbour(j: u32, p: vec3<f32>) -> vec3<f32> {
    let n = nbs[j];
    let q = vec4<f32>(p, 1.0);
    return vec3<f32>(dot(n.to0, q), dot(n.to1, q), dot(n.to2, q));
}

fn from_neighbour(j: u32, p: vec3<f32>) -> vec3<f32> {
    let n = nbs[j];
    let q = vec4<f32>(p, 1.0);
    return vec3<f32>(dot(n.back0, q), dot(n.back1, q), dot(n.back2, q));
}

// The radius of a neighbour scaled to the reference level in the tolerance (`VoteRadius::of`).
fn radius_of(own: f32, theirs: f32) -> f32 {
    return select(max(own, theirs), min(own, theirs), params.rule.z == 1u);
}

// The pixel of reference level `pc.level` of an invocation: its place in the pixel buffers, or
// none (x = 0xffffffff) outside the level and the pass.
fn reference_pixel(id: vec3<u32>) -> vec3<u32> {
    let l = pc.level;
    let size = reference_size(l);
    let x = id.x;
    let y = pc.row0 + id.y;
    if (x >= size.x || id.y >= pc.rows || y >= size.y) {
        return vec3<u32>(0xffffffffu, 0u, 0u);
    }
    return vec3<u32>(x, y, params.offset[l] + y * size.x + x);
}

// Step 1 of pixel (x, y) of reference level l, its place i: its radius, and its occlusion sum set
// to 0.
fn sample(l: u32, x: u32, y: u32, i: u32) {
    let size = reference_size(l);
    atomicStore(&occlusion[i], 0);
    let z = depth_at(l, 0u, size, i32(x), i32(y));
    var r = 0.0;
    if (z > 0.0) {
        r = sample_radius(l, 0u, at_level(params.cam, l), size, i32(x), i32(y), z);
    }
    radius[i] = r;
}

@compute @workgroup_size(8, 8, 1)
fn samples(@builtin(global_invocation_id) id: vec3<u32>) {
    let q = reference_pixel(id);
    if (q.x == 0xffffffffu) {
        return;
    }
    sample(pc.level, q.x, q.y, q.z);
}

// Step 4 for pixel (x, y) of level `pc.level` of neighbour z of the dispatch (from the neighbour
// of the pass).
@compute @workgroup_size(8, 8, 1)
fn occlude(@builtin(global_invocation_id) id: vec3<u32>) {
    let j = id.z + pc.neighbour;
    let m = pc.level;
    if (j >= params.size.w || m >= nbs[j].size.z) {
        return;
    }
    let size = neighbour_size(j, m);
    let qx = i32(id.x);
    let qy = i32(pc.row0 + id.y);
    if (id.x >= size.x || id.y >= pc.rows || qy >= i32(size.y)) {
        return;
    }
    let d = depth_at(m, layer_of(j), size, qx, qy);
    if (d <= 0.0) {
        return;
    }
    let c = at_level(nbs[j].cam, m);
    let p = from_neighbour(j, ray(c, f32(qx), f32(qy)) * d);
    if (!(p.z > 0.0)) {
        return;
    }
    let uv = project(params.cam, p);
    let tolerance = params.tolerance.x;
    let footprint = d / c.c.y;
    let most = params.tolerance.w * footprint;
    let least = min(footprint, most);
    // The neighbour's radius, made only for a test that the bounds leave open.
    var rq = -1.0;
    let bit = 1u << j;
    for (var l = 0u; l < params.size.z; l++) {
        if (pc.onto != ALL_LEVELS && l != pc.onto) {
            continue;
        }
        let s = f32(1u << l);
        let rs = reference_size(l);
        let x = (uv.x + 0.5) / s - 0.5;
        let y = (uv.y + 0.5) / s - 0.5;
        if (!(x >= -1.0 && y >= -1.0 && x < f32(rs.x) && y < f32(rs.y))) {
            continue;
        }
        let bx = i32(floor(x));
        let by = i32(floor(y));
        for (var k = 0u; k < 4u; k++) {
            let px = bx + i32(k & 1u);
            let py = by + i32(k >> 1u);
            if (px < 0 || py < 0 || px >= i32(rs.x) || py >= i32(rs.y)) {
                continue;
            }
            let i = params.offset[l] + u32(py) * rs.x + u32(px);
            // A pixel that is not valid has depth 0, never behind the point.
            let dp = depth_at(l, 0u, rs, px, py);
            let rp = radius[i];
            if (dp <= p.z + tolerance * max(rp, least)) {
                continue;
            }
            var behind = dp > p.z + tolerance * max(rp, most);
            if (!behind) {
                if (rq < 0.0) {
                    rq = sample_radius(m, layer_of(j), c, size, qx, qy, d);
                }
                behind = dp > p.z + tolerance * max(rp, rq);
            }
            if (behind) {
                let w = select(params.w2.y, params.w2.x, (inliers[i] & bit) != 0u);
                atomicAdd(&occlusion[i], w);
            }
        }
    }
}

// The level-0 pixel position of a neighbour, and the first level of it, from its finest down,
// with a depth there (`ballot`, `measured`).
struct Found {
    ok: bool,
    m: u32,
    k: vec2<i32>,
    d: f32,
}

fn lookup(j: u32, uv: vec2<f32>) -> Found {
    var f = Found(false, 0u, vec2<i32>(0), 0.0);
    for (var m = 0u; m < nbs[j].size.z; m++) {
        let s = f32(1u << m);
        let size = neighbour_size(j, m);
        let x = (uv.x + 0.5) / s;
        let y = (uv.y + 0.5) / s;
        if (!(x >= 0.0 && y >= 0.0 && x < f32(size.x) && y < f32(size.y))) {
            continue;
        }
        let k = vec2<i32>(i32(x), i32(y));
        let d = depth_at(m, layer_of(j), size, k.x, k.y);
        if (d > 0.0) {
            f = Found(true, m, k, d);
            break;
        }
    }
    return f;
}

struct Ballots {
    sum: i32,
    supports: u32,
    empty: u32,
}

// The ballot of one neighbour (steps 2 and 3): what it adds to the sum, and whether it supports
// the point (`SUPPORT`) or has no depth at its place (`NO_DEPTH`); 0 otherwise, also where it casts
// none (the point behind it or outside its raster).
struct Ballot {
    add: i32,
    kind: u32,
}

const SUPPORT: u32 = 1u;
const NO_DEPTH: u32 = 2u;

// Steps 2 and 3 of neighbour j on the point p (reference frame) of a pixel of reference level l
// with sample radius `own` and inlier bits `inl`, at tolerance `tolerance`.
fn ballot(j: u32, p: vec3<f32>, l: u32, own: f32, inl: u32, tolerance: f32) -> Ballot {
    let none = Ballot(0, 0u);
    let pj = to_neighbour(j, p);
    if (!(pj.z > 0.0)) {
        return none;
    }
    let cam = nbs[j].cam;
    let uv = project(cam, pj);
    let w0 = f32(nbs[j].size.x);
    let h0 = f32(nbs[j].size.y);
    if (!(uv.x >= -0.5 && uv.y >= -0.5 && uv.x < w0 - 0.5 && uv.y < h0 - 0.5)) {
        return none;
    }
    let inlier = (inl & (1u << j)) != 0u;
    let f = lookup(j, uv);
    if (!f.ok) {
        return Ballot(select(params.w1.w, params.w1.z, inlier), NO_DEPTH);
    }
    let c = at_level(cam, f.m);
    // A neighbour radius of its level m, scaled to level l.
    let scale = exp2(f32(l) - f32(f.m));
    let footprint = f.d / c.c.y;
    let most_r = params.tolerance.w * footprint;
    let least = tolerance * radius_of(own, min(footprint, most_r) * scale);
    let most = tolerance * radius_of(own, most_r * scale);
    var tol = 0.0;
    if (f.d > pj.z + most || f.d < pj.z - most) {
        tol = most;
    } else if (f.d <= pj.z + least && f.d >= pj.z - least) {
        tol = least;
    } else {
        let rj = sample_radius(f.m, layer_of(j), c, neighbour_size(j, f.m), f.k.x, f.k.y, f.d);
        tol = tolerance * radius_of(own, rj * scale);
    }
    if (f.d > pj.z + tol) {
        return Ballot(select(params.w0.w, params.w0.z, inlier), 0u);
    }
    if (f.d >= pj.z - tol) {
        return Ballot(select(params.w0.y, params.w0.x, inlier), SUPPORT);
    }
    return Ballot(select(params.w1.y, params.w1.x, inlier), 0u);
}

// Steps 2 and 3 of every planned neighbour: the sum starts from the occlusion sum `occ`. The body
// of its loop is `ballot`'s in its own words, not a call of it: the device's compiler may fuse the
// arithmetic of one form and not of the other (a fused multiply-add rounds once), and this text is
// the one whose maps the stage made before the vote one neighbour at a time (pxc-mg9v: written as
// calls of `ballot` and `mean_term`, the whole vote's maps of phone-28 changed on the RTX 4090,
// while the entries one neighbour at a time gave this text's maps bit for bit). The same holds for
// `mean_depth` and `mean_term`.
fn ballots(p: vec3<f32>, l: u32, own: f32, inl: u32, occ: i32, tolerance: f32) -> Ballots {
    var out = Ballots(occ, 0u, 0u);
    for (var j = 0u; j < params.size.w; j++) {
        if (nbs[j].size.z == 0u) {
            continue;
        }
        let pj = to_neighbour(j, p);
        if (!(pj.z > 0.0)) {
            continue;
        }
        let cam = nbs[j].cam;
        let uv = project(cam, pj);
        let w0 = f32(nbs[j].size.x);
        let h0 = f32(nbs[j].size.y);
        if (!(uv.x >= -0.5 && uv.y >= -0.5 && uv.x < w0 - 0.5 && uv.y < h0 - 0.5)) {
            continue;
        }
        let inlier = (inl & (1u << j)) != 0u;
        let f = lookup(j, uv);
        if (!f.ok) {
            out.empty += 1u;
            out.sum += select(params.w1.w, params.w1.z, inlier);
            continue;
        }
        let c = at_level(cam, f.m);
        // A neighbour radius of its level m, scaled to level l.
        let scale = exp2(f32(l) - f32(f.m));
        let footprint = f.d / c.c.y;
        let most_r = params.tolerance.w * footprint;
        let least = tolerance * radius_of(own, min(footprint, most_r) * scale);
        let most = tolerance * radius_of(own, most_r * scale);
        var tol = 0.0;
        if (f.d > pj.z + most || f.d < pj.z - most) {
            tol = most;
        } else if (f.d <= pj.z + least && f.d >= pj.z - least) {
            tol = least;
        } else {
            let rj = sample_radius(f.m, j + 1u, c, neighbour_size(j, f.m), f.k.x, f.k.y, f.d);
            tol = tolerance * radius_of(own, rj * scale);
        }
        if (f.d > pj.z + tol) {
            out.sum += select(params.w0.w, params.w0.z, inlier);
        } else if (f.d >= pj.z - tol) {
            out.sum += select(params.w0.y, params.w0.x, inlier);
            out.supports |= 1u << j;
        } else {
            out.sum += select(params.w1.y, params.w1.x, inlier);
        }
    }
    return out;
}

// `measured`: the surface that supporting neighbour j measures at its point pj, in its frame, and
// its sample radius scaled to reference level l (w); w < 0 where it has none.
fn measured(j: u32, pj: vec3<f32>, l: u32) -> vec4<f32> {
    let none = vec4<f32>(0.0, 0.0, 0.0, -1.0);
    if (!(pj.z > 0.0)) {
        return none;
    }
    let cam = nbs[j].cam;
    let uv = project(cam, pj);
    let f = lookup(j, uv);
    if (!f.ok) {
        return none;
    }
    let size = neighbour_size(j, f.m);
    let c = at_level(cam, f.m);
    let nearest = f.d;
    let r = sample_radius(f.m, layer_of(j), c, size, f.k.x, f.k.y, nearest);
    let s = f32(1u << f.m);
    let x = (uv.x + 0.5) / s - 0.5;
    let y = (uv.y + 0.5) / s - 0.5;
    let x0 = floor(x);
    let y0 = floor(y);
    let fx = x - x0;
    let fy = y - y0;
    let dir = ray(cam, uv.x, uv.y);
    // Inverse depth is linear over the pixels of a plane.
    var inverse = 0.0;
    var whole = true;
    for (var k = 0u; k < 4u; k++) {
        let dx = k & 1u;
        let dy = k >> 1u;
        let w = select(1.0 - fx, fx, dx == 1u) * select(1.0 - fy, fy, dy == 1u);
        let d = depth_at(f.m, layer_of(j), size, i32(x0) + i32(dx), i32(y0) + i32(dy));
        if (d > 0.0 && abs(d - nearest) <= 2.0 * r) {
            inverse += w / d;
        } else {
            whole = false;
        }
    }
    var depth = nearest;
    if (whole) {
        depth = 1.0 / inverse;
    } else {
        // A pixel is missing: the tangent plane of the nearest one.
        let n = decode_normal(texel(f.m, layer_of(j), f.k.x, f.k.y).y);
        let d = dot(n, ray(c, f32(f.k.x), f32(f.k.y)) * nearest) / dot(n, dir);
        if (abs(d - nearest) <= 2.0 * r) {
            depth = d;
        }
    }
    return vec4<f32>(dir * depth, r * exp2(f32(l) - f32(f.m)));
}

// The part of supporting neighbour j in the mean of step 7 of the pixel of reference level l at
// point p (radius `own`, normal n, `along` = n · its ray): its weight, one over its sample radius
// against the pixel's, and the step along the pixel's ray to its surface; none (ok false) where it
// measures none or its surface lies past twice the tolerance.
struct Term {
    ok: bool,
    w: f32,
    step: f32,
}

fn mean_term(j: u32, p: vec3<f32>, own: f32, n: vec3<f32>, along: f32, l: u32, tolerance: f32) -> Term {
    let none = Term(false, 0.0, 0.0);
    let q = measured(j, to_neighbour(j, p), l);
    if (q.w < 0.0) {
        return none;
    }
    // From the pixel's depth, so that the sum loses no digits.
    let step = dot(n, from_neighbour(j, q.xyz) - p) / along;
    if (abs(step) <= 2.0 * tolerance * max(own, q.w)) {
        return Term(true, own / q.w, step);
    }
    return none;
}

// Step 7: the mean of the depth z of the pixel (x, y) of reference level l (point p, radius `own`,
// normal n) and those of its supporting neighbours, each weighted by one over its sample radius.
fn mean_depth(p: vec3<f32>, z: f32, own: f32, n: vec3<f32>, along: f32, supports: u32, l: u32, tolerance: f32) -> f32 {
    var sum = 0.0;
    var weight = 1.0;
    var left = supports;
    while (left != 0u) {
        let j = countTrailingZeros(left);
        left &= left - 1u;
        let q = measured(j, to_neighbour(j, p), l);
        if (q.w < 0.0) {
            continue;
        }
        // From the pixel's depth, so that the sum loses no digits.
        let step = dot(n, from_neighbour(j, q.xyz) - p) / along;
        if (abs(step) <= 2.0 * tolerance * max(own, q.w)) {
            let w = own / q.w;
            sum += w * step;
            weight += w;
        }
    }
    return z + sum / weight;
}

@compute @workgroup_size(8, 8, 1)
fn vote(@builtin(global_invocation_id) id: vec3<u32>) {
    let l = pc.level;
    let size = reference_size(l);
    let x = id.x;
    let y = pc.row0 + id.y;
    if (x >= size.x || id.y >= pc.rows || y >= size.y) {
        return;
    }
    let i = params.offset[l] + y * size.x + x;
    let t = texel(l, 0u, i32(x), i32(y));
    let z = bitcast<f32>(t.x);
    if (!(z > 0.0)) {
        out_depth[i] = 0.0;
        out_word[i] = NOT_ESTIMATED << 8u;
        return;
    }
    let c = at_level(params.cam, l);
    let dir = ray(c, f32(x), f32(y));
    let p = dir * z;
    let own = radius[i];
    let inl = inliers[i];
    let occ = atomicLoad(&occlusion[i]);
    let average = params.rule.y;
    var b = ballots(p, l, own, inl, occ, params.tolerance.x);
    var open = true;
    var depth = z;
    let n = decode_normal(t.y);
    let along = dot(n, dir);
    if (average == AVERAGE_FIRST) {
        // The vote at the pixel's own depth decides whether the vote at its mean depth may keep
        // it; the mean is over the neighbours within the wider tolerance.
        open = b.sum >= params.w2.w || b.empty >= params.rule.x;
        let wide = ballots(p, l, own, inl, occ, params.tolerance.y);
        depth = mean_depth(p, z, own, n, along, wide.supports, l, params.tolerance.y);
        let s = depth / z;
        b = ballots(vec3<f32>(p.x * s, p.y * s, depth), l, own, inl, occ, params.tolerance.z);
    }
    let kept = b.sum >= params.w2.z && open;
    if (kept && average == AVERAGE_KEPT) {
        depth = mean_depth(p, z, own, n, along, b.supports, l, params.tolerance.x);
    }
    var kind = DELETED;
    if (kept) {
        kind = select(KEPT, GOOD, b.sum >= 200);
    }
    out_depth[i] = select(0.0, depth, kept);
    out_word[i] = select(0u, 1u + countOneBits(b.supports), kept) | (kind << 8u);
}

// The output of reference pixel i, which has a depth: kept by its sum or deleted, the depth it
// keeps and its confidence.
fn put(i: u32, depth: f32, kept: bool, sum: i32, supports: u32) {
    var kind = DELETED;
    if (kept) {
        kind = select(KEPT, GOOD, sum >= 200);
    }
    out_depth[i] = select(0.0, depth, kept);
    out_word[i] = select(0u, 1u + countOneBits(supports), kept) | (kind << 8u);
}

// One neighbour at a time (module text): step 1 as `samples`, and the tallies at their start.
@compute @workgroup_size(8, 8, 1)
fn start(@builtin(global_invocation_id) id: vec3<u32>) {
    let q = reference_pixel(id);
    if (q.x == 0xffffffffu) {
        return;
    }
    sample(pc.level, q.x, q.y, q.z);
    tally_sum[q.z] = 0;
    tally_word[q.z] = 0u;
    mean_sum[q.z] = 0.0;
    // The mean's weight starts at the pixel's own, 1.
    mean_weight[q.z] = 1.0;
}

// One neighbour at a time: the ballot of the neighbour of the pass on the pixel at its own depth
// (as the first `ballots` of `vote`), and its part of the mean over the supports of the vote's
// tolerance (average kept) or of the mean's wider one (average first), as `mean_depth` adds it.
@compute @workgroup_size(8, 8, 1)
fn at_own(@builtin(global_invocation_id) id: vec3<u32>) {
    let q = reference_pixel(id);
    if (q.x == 0xffffffffu) {
        return;
    }
    let l = pc.level;
    let i = q.z;
    let t = texel(l, 0u, i32(q.x), i32(q.y));
    let z = bitcast<f32>(t.x);
    if (!(z > 0.0)) {
        return;
    }
    let j = pc.neighbour;
    let dir = ray(at_level(params.cam, l), f32(q.x), f32(q.y));
    let p = dir * z;
    let own = radius[i];
    let inl = inliers[i];
    let b = ballot(j, p, l, own, inl, params.tolerance.x);
    tally_sum[i] += b.add;
    var word = tally_word[i];
    word |= select(0u, 1u << j, b.kind == SUPPORT);
    word += select(0u, 1u << EMPTY_SHIFT, b.kind == NO_DEPTH);
    tally_word[i] = word;
    let average = params.rule.y;
    if (average == AVERAGE_OFF) {
        return;
    }
    var supports = b.kind == SUPPORT;
    var tolerance = params.tolerance.x;
    if (average == AVERAGE_FIRST) {
        tolerance = params.tolerance.y;
        supports = ballot(j, p, l, own, inl, tolerance).kind == SUPPORT;
    }
    if (supports) {
        let n = decode_normal(t.y);
        let term = mean_term(j, p, own, n, dot(n, dir), l, tolerance);
        if (term.ok) {
            mean_sum[i] += term.w * term.step;
            mean_weight[i] += term.w;
        }
    }
}

// One neighbour at a time, average first, after every neighbour's `at_own`: whether the vote at the
// pixel's own depth leaves it to the vote at its mean depth; the sum and the supports start again.
@compute @workgroup_size(8, 8, 1)
fn reopen(@builtin(global_invocation_id) id: vec3<u32>) {
    let q = reference_pixel(id);
    if (q.x == 0xffffffffu) {
        return;
    }
    let i = q.z;
    let word = tally_word[i];
    let sum = atomicLoad(&occlusion[i]) + tally_sum[i];
    let open = sum >= params.w2.w || ((word & EMPTY) >> EMPTY_SHIFT) >= params.rule.x;
    tally_sum[i] = 0;
    tally_word[i] = (word & EMPTY) | select(0u, OPEN, open);
}

// One neighbour at a time, average first: the ballot of the neighbour of the pass on the pixel at
// its mean depth (as the last `ballots` of `vote`).
@compute @workgroup_size(8, 8, 1)
fn at_mean(@builtin(global_invocation_id) id: vec3<u32>) {
    let q = reference_pixel(id);
    if (q.x == 0xffffffffu) {
        return;
    }
    let l = pc.level;
    let i = q.z;
    let z = depth_at(l, 0u, reference_size(l), i32(q.x), i32(q.y));
    if (!(z > 0.0)) {
        return;
    }
    let p = ray(at_level(params.cam, l), f32(q.x), f32(q.y)) * z;
    let depth = z + mean_sum[i] / mean_weight[i];
    let s = depth / z;
    let j = pc.neighbour;
    let b = ballot(j, vec3<f32>(p.x * s, p.y * s, depth), l, radius[i], inliers[i], params.tolerance.z);
    tally_sum[i] += b.add;
    tally_word[i] |= select(0u, 1u << j, b.kind == SUPPORT);
}

// One neighbour at a time, last: steps 5 and 7 from the tallies, the output of `vote`.
@compute @workgroup_size(8, 8, 1)
fn decide(@builtin(global_invocation_id) id: vec3<u32>) {
    let q = reference_pixel(id);
    if (q.x == 0xffffffffu) {
        return;
    }
    let l = pc.level;
    let i = q.z;
    let z = depth_at(l, 0u, reference_size(l), i32(q.x), i32(q.y));
    if (!(z > 0.0)) {
        out_depth[i] = 0.0;
        out_word[i] = NOT_ESTIMATED << 8u;
        return;
    }
    let sum = atomicLoad(&occlusion[i]) + tally_sum[i];
    let word = tally_word[i];
    let average = params.rule.y;
    let kept = sum >= params.w2.z && (average != AVERAGE_FIRST || (word & OPEN) != 0u);
    var depth = z;
    if (kept && average != AVERAGE_OFF) {
        depth = z + mean_sum[i] / mean_weight[i];
    }
    put(i, depth, kept, sum, word & SUPPORTS);
}
