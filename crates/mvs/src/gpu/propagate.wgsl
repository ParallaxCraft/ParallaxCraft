// Pass A by propagation on the GPU (parallaxcraft-mvs, gpu/propagate.rs): the steps of one level
// of `propagate::Work` (the refinement, the propagation of one colour, the fill, the final
// refinement, the random start), each a dispatch over the pixels of its grid. The CPU reference
// is crate::propagate with crate::cost; the same rules, the same proposals and random numbers, in
// f32 relative to the reference camera, so the kernel is tolerant (gpu/check.rs states its band).
//
// The images are one texture array (binding 2): the reference and its neighbours, each an atlas
// of its mips (mip 0 at the origin, the others side by side below it) from its first layer (the
// reference's `p.refl.x`, neighbour j's `p.nb[j].info.y`: a group of reference images keeps the
// images of all its references in the layers of one texture), 16 bits per texel: the grey
// value in [0, 1] in 65534 steps (MASKED: the texel is not valid). An atlas wider or taller than
// the device's texture side is cut into pieces of one layer each (`p.pieces`, `piece`), which
// overlap by a texel, so the four texels of a gather are always in one piece; an image takes
// `nx * ny` layers from its first. A bilinear read gathers its four texels at once and
// interpolates them by the CPU formula.
//
// The state of a pixel is one vec4<u32>: the depth bits (0: none), the octahedral normal code
// (crate::artifact::depth::encode_normal), the cost bits (BIG: none), the inlier bits. A step
// reads `state_in` and writes its pixels to `state_out`, which holds a copy of `state_in`. The
// pixel buffers may hold a region of rows and the rows within its reach (one buffer or binding of
// the device holds no more): pixel i is at i - pc.base in them. Both cuts are in the pipelines of the
// host's cut variant only (`CUT` true): without, the kernel spends nothing on them.

const BIG: f32 = 3.0e38;
// Whether the atlas may be in pieces and the pixel buffers in row regions (the host replaces this
// line for its cut pipelines).
const CUT: bool = false;
// The texel with no valid pixel, and the grey value of one step of the others (0 to 65534).
const MASKED: u32 = 0xffffu;
const GREY: f32 = 1.0 / 65534.0;
const MAX_SAMPLES: u32 = 32u;
const BAD_COST: f32 = 0.15;
const COS_MAX_INCIDENCE: f32 = 0.17364818;

struct Nb {
    // The rows of R (reference camera frame to the neighbour's); w: the translation t.
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
    // fx, fy, skew, cx of the neighbour's image (mip 0).
    k: vec4<f32>,
    // cy, the texture scale, 1 for a stereographic view (0: perspective), 0.
    k2: vec4<f32>,
    // The mip count (0: absent), its layer, 0, 0.
    info: vec4<u32>,
    // Per mip: x0, y0 in the atlas, width, height.
    mips: array<vec4<u32>, 12>,
}

struct Params {
    map: vec4<f32>,     // fx, fy, skew, cx of the level's map view
    map2: vec4<f32>,    // cy, flat, flat near the prior, the reference texture scale
    img: vec4<f32>,     // fx, fy, skew, cx of the reference image mip of the level
    img2: vec4<f32>,    // cy, s (image pixels per map pixel: 1 or 2), perturb normal, depth step
    size: vec4<u32>,    // map width, height, planned neighbours, seed
    refmip: vec4<u32>,  // x0, y0, width, height of the reference mip in its atlas
    misc: vec4<f32>,    // cos of the start cone, 1 with a prior, 1 / a layer's width and height
    pieces: vec4<u32>,  // the pieces of an atlas: columns, rows, their step in x and in y
    refl: vec4<u32>,    // the first layer of the reference's atlas, 0, 0, 0
    nb: array<Nb, 16>,
}

struct Pass {
    row0: u32,   // first grid row of the band
    rows: u32,   // grid rows of the band
    k: u32,      // the pass of the level (its neighbour subset and its step)
    g: u32,      // grid step: 1 or 2
    colour: u32, // the propagation's colour
    all: u32,    // 1: every neighbour (the finest level's last evaluation)
    base: u32,   // the first pixel of the pixel buffers (a region's, when cut)
    pad1: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<uniform> pc: Pass;
@group(0) @binding(2) var atlas: texture_2d_array<u32>;
@group(0) @binding(3) var<storage, read> state_in: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> state_out: array<vec4<u32>>;
// The coarse prior and its tolerance per pixel (0: none).
@group(0) @binding(5) var<storage, read> prior: array<vec2<f32>>;
// The admissible interval (za, zb) and the search interval (lo, hi) per pixel; za > zb: none.
@group(0) @binding(6) var<storage, read> interval: array<vec4<f32>>;

// Pass B's geometric term (crate::pass_b::Geometry): a planned neighbour's resolved pass A map.
struct GeoNb {
    // The rows of R (the reference camera frame to the neighbour map view's); w: the translation.
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
    // fx, fy, skew, cx of the neighbour's map view.
    k: vec4<f32>,
    // cy, width, height, 1 with a map (0: absent).
    k2: vec4<f32>,
}

struct Geo {
    // 1 in pass B (0: no term), the weight, the tolerance, 1 / the planned count.
    head: vec4<f32>,
    // The cosine of the normal agreement, the reprojection bound in pixels, the reference's lateral
    // footprint per unit of depth, 0.
    head2: vec4<f32>,
    nb: array<GeoNb, 16>,
}

@group(0) @binding(7) var<uniform> geo: Geo;
// Layer j: neighbour j's resolved map (pass_b::Resolved): depth bits (0: none), the radius at the
// map size, the normal code, 0.
@group(0) @binding(8) var nbmaps: texture_2d_array<u32>;
// The sampler of the gathers: it only addresses the 2 x 2 texels (nearest, clamped), it filters
// nothing.
@group(0) @binding(9) var corner: sampler;

// ---- random numbers (propagate::mix, propagate::uniform) ---------------------------------------

fn mix(x0: u32) -> u32 {
    var x = x0;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

fn uniform01(x: u32, y: u32, step: u32, proposal: u32) -> f32 {
    let h = mix(mix(mix(p.size.w ^ x) ^ y) ^ ((step << 8u) | proposal));
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

fn in_cap(axis: vec3<f32>, cos_max: f32, u: f32, v: f32) -> vec3<f32> {
    let c = 1.0 - u * (1.0 - cos_max);
    let s = sqrt(max(1.0 - c * c, 0.0));
    let phi = 6.28318530718 * v;
    var helper = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(axis.x) < 0.9) {
        helper = vec3<f32>(1.0, 0.0, 0.0);
    }
    let b1 = normalize(cross(axis, helper));
    let b2 = cross(axis, b1);
    return axis * c + (b1 * cos(phi) + b2 * sin(phi)) * s;
}

// ---- normals (artifact::depth::encode_normal and decode_normal) ---------------------------------

fn sgn(v: f32) -> f32 {
    return select(1.0, -1.0, v < 0.0);
}

fn encode(n: vec3<f32>) -> u32 {
    let l1 = abs(n.x) + abs(n.y) + abs(n.z);
    if (!(l1 > 0.0)) {
        return 0u;
    }
    var x = n.x / l1;
    var y = n.y / l1;
    if (n.z < 0.0) {
        let ox = x;
        let oy = y;
        x = (1.0 - abs(oy)) * sgn(ox);
        y = (1.0 - abs(ox)) * sgn(oy);
    }
    let qx = i32(round(clamp(x, -1.0, 1.0) * 32767.0));
    let qy = i32(round(clamp(y, -1.0, 1.0) * 32767.0));
    return (u32(qx) & 0xffffu) | ((u32(qy) & 0xffffu) << 16u);
}

fn decode(code: u32) -> vec3<f32> {
    let cx = i32(code << 16u) >> 16u;
    let cy = i32(code) >> 16u;
    var x = f32(max(cx, -32767)) / 32767.0;
    var y = f32(max(cy, -32767)) / 32767.0;
    let z = 1.0 - abs(x) - abs(y);
    if (z < 0.0) {
        let ox = x;
        let oy = y;
        x = (1.0 - abs(oy)) * sgn(ox);
        y = (1.0 - abs(ox)) * sgn(oy);
    }
    return normalize(vec3<f32>(x, y, z));
}

// ---- the state ---------------------------------------------------------------------------------

// The cost ranks (in pass B the photometric cost plus the geometric term); `photo` is the
// photometric cost alone, which pass B's last step stores in the cost word.
struct Hyp {
    z: f32,
    n: vec3<f32>,
    cost: f32,
    inliers: u32,
    photo: f32,
}

// The place of pixel i in the pixel buffers: i less their first pixel when cut.
fn at_base(i: u32) -> u32 {
    if (CUT) {
        return i - pc.base;
    }
    return i;
}

fn none_hyp() -> Hyp {
    return Hyp(0.0, vec3<f32>(0.0, 0.0, 0.0), BIG, 0u, BIG);
}

fn load(i: u32) -> Hyp {
    let s = state_in[at_base(i)];
    let z = bitcast<f32>(s.x);
    if (!(z > 0.0)) {
        return none_hyp();
    }
    return Hyp(z, decode(s.y), bitcast<f32>(s.z), s.w, bitcast<f32>(s.z));
}

fn store(i: u32, h: Hyp) {
    if (h.z > 0.0) {
        state_out[at_base(i)] = vec4<u32>(bitcast<u32>(h.z), encode(h.n), bitcast<u32>(h.cost), h.inliers);
    } else {
        state_out[at_base(i)] = vec4<u32>(0u, 0u, bitcast<u32>(BIG), 0u);
    }
}

fn map_ray(u: f32, v: f32) -> vec3<f32> {
    let y = (v - p.map2.x) / p.map.y;
    let x = (u - p.map.w - p.map.z * y) / p.map.x;
    return vec3<f32>(x, y, 1.0);
}

fn img_ray(u: f32, v: f32) -> vec3<f32> {
    let y = (v - p.img2.x) / p.img.y;
    let x = (u - p.img.w - p.img.z * y) / p.img.x;
    return vec3<f32>(x, y, 1.0);
}

// ---- the images --------------------------------------------------------------------------------

// The layer and the place in it of texel (x, y) of the atlas of the image whose first layer is
// `layer`: the piece of its column and row (the last takes the rest). Not cut: its layer.
fn piece(layer: u32, x: u32, y: u32) -> vec3<u32> {
    if (!CUT) {
        return vec3<u32>(layer, x, y);
    }
    let c = min(x / p.pieces.z, p.pieces.x - 1u);
    let r = min(y / p.pieces.w, p.pieces.y - 1u);
    return vec3<u32>(layer + r * p.pieces.x + c, x - c * p.pieces.z, y - r * p.pieces.w);
}

fn texel(layer: u32, x: u32, y: u32) -> u32 {
    let q = piece(layer, x, y);
    return textureLoad(atlas, vec2<i32>(i32(q.y), i32(q.z)), i32(q.x), 0).x;
}

struct Grey {
    g: f32,
    ok: bool,
}

// A bilinear sample of a mip (the rule of cost::sample): valid only when every texel with a
// weight is inside the mip and valid.
fn bilinear(layer: u32, mip: vec4<u32>, x: f32, y: f32) -> Grey {
    var out = Grey(0.0, false);
    let w = mip.z;
    let h = mip.w;
    if (!(x >= 0.0 && y >= 0.0 && x < f32(w) && y < f32(h))) {
        return out;
    }
    let xi = u32(x);
    let yi = u32(y);
    let fx = x - f32(xi);
    let fy = y - f32(yi);
    let nx = fx > 1e-9;
    let ny = fy > 1e-9;
    if ((nx && xi + 1u >= w) || (ny && yi + 1u >= h)) {
        return out;
    }
    // The texels (xi, yi), (xi + 1, yi), (xi, yi + 1), (xi + 1, yi + 1) by one gather at their
    // shared corner: w, z, x and y of the result. A texel without a weight may be outside the
    // mip: the one beside it stands in, so it is never used.
    let q = piece(layer, mip.x + xi, mip.y + yi);
    let g = textureGather(0, atlas, corner, (vec2<f32>(q.yz) + 1.0) * p.misc.zw, i32(q.x));
    let t10 = select(g.w, g.z, nx);
    let t01 = select(g.w, g.x, ny);
    let t11 = select(select(t01, t10, nx), g.y, nx && ny);
    if (g.w == MASKED || t10 == MASKED || t01 == MASKED || t11 == MASKED) {
        return out;
    }
    let v00 = f32(g.w) * GREY;
    let v10 = f32(t10) * GREY;
    let v01 = f32(t01) * GREY;
    let v11 = f32(t11) * GREY;
    let top = v00 + (v10 - v00) * fx;
    let bottom = v01 + (v11 - v01) * fx;
    out.g = top + (bottom - top) * fy;
    out.ok = true;
    return out;
}

// ---- the patch and the cost (crate::cost) -------------------------------------------------------

struct Patch {
    // The samples of the window (13 or 32), and those of them with a grey value.
    window: u32,
    n: u32,
    // The grey value of each sample of the window, -1 where it has none. Its place comes from its
    // index (sample_place): three arrays a thread were slower than the arithmetic.
    g: array<f32, 32>,
    centre: vec3<f32>,
    right: vec3<f32>,
    down: vec3<f32>,
    sigma: f32,
    ok: bool,
}

// The column and row of sample k of the window: the checkerboard of the 8 x 8 image pixels at
// twice the map size, else of the 5 x 5, row by row.
fn sample_place(k: u32) -> vec2<u32> {
    if (p.img2.y >= 2.0) {
        let row = k >> 2u;
        return vec2<u32>(2u * (k & 3u) + (row & 1u), row);
    }
    return vec2<u32>((2u * k) % 5u, (2u * k) / 5u);
}

fn make_patch(x: u32, y: u32) -> Patch {
    var pt: Patch;
    pt.ok = false;
    pt.n = 0u;
    pt.window = 13u;
    var x0 = i32(x) - 2;
    var y0 = i32(y) - 2;
    var cx = f32(x);
    var cy = f32(y);
    // At twice the map size (img2.y = 2): the 8 x 8 image pixels of the map pixel's 4 x 4.
    if (p.img2.y >= 2.0) {
        pt.window = 32u;
        x0 = 2 * i32(x) - 3;
        y0 = 2 * i32(y) - 3;
        cx = 2.0 * f32(x) + 0.5;
        cy = 2.0 * f32(y) + 0.5;
    }
    pt.centre = img_ray(cx, cy);
    pt.right = img_ray(cx + 1.0, cy);
    pt.down = img_ray(cx, cy + 1.0);
    let w = i32(p.refmip.z);
    let h = i32(p.refmip.w);
    var mean = 0.0;
    for (var k = 0u; k < pt.window; k = k + 1u) {
        pt.g[k] = -1.0;
        let place = sample_place(k);
        let sx = x0 + i32(place.x);
        let sy = y0 + i32(place.y);
        if (sx < 0 || sy < 0 || sx >= w || sy >= h) {
            continue;
        }
        let t = texel(p.refl.x, p.refmip.x + u32(sx), p.refmip.y + u32(sy));
        if (t == MASKED) {
            continue;
        }
        pt.g[k] = f32(t) * GREY;
        mean = mean + pt.g[k];
        pt.n = pt.n + 1u;
    }
    if (f32(pt.window - pt.n) > 0.6 * f32(pt.window) || pt.n < 5u) {
        return pt;
    }
    mean = mean / f32(pt.n);
    var v = 0.0;
    for (var k = 0u; k < pt.window; k = k + 1u) {
        let g = pt.g[k];
        if (g >= 0.0) {
            v = v + (g - mean) * (g - mean);
        }
    }
    pt.sigma = sqrt(v / f32(pt.n));
    pt.ok = true;
    return pt;
}

fn to_nb(j: u32, x: vec3<f32>) -> vec3<f32> {
    let nb = p.nb[j];
    return vec3<f32>(dot(nb.r0.xyz, x) + nb.r0.w, dot(nb.r1.xyz, x) + nb.r1.w, dot(nb.r2.xyz, x) + nb.r2.w);
}

fn rot_nb(j: u32, x: vec3<f32>) -> vec3<f32> {
    let nb = p.nb[j];
    return vec3<f32>(dot(nb.r0.xyz, x), dot(nb.r1.xyz, x), dot(nb.r2.xyz, x));
}

struct Px {
    u: vec2<f32>,
    ok: bool,
}

fn project_nb(j: u32, y: vec3<f32>) -> Px {
    // A wide view is stereographic (view::WIDE_VIEW), the others perspective.
    var divisor = y.z;
    if (p.nb[j].k2.z > 0.0) {
        divisor = 0.5 * (length(y) + y.z);
    }
    if (!(divisor > 0.0)) {
        return Px(vec2<f32>(0.0, 0.0), false);
    }
    let k = p.nb[j].k;
    let iz = 1.0 / divisor;
    let px = y.x * iz;
    let py = y.y * iz;
    return Px(vec2<f32>(k.w + k.x * px + k.z * py, p.nb[j].k2.x + k.y * py), true);
}

// The cost of neighbour j for the plane through depth z on the centre ray with normal n; -1: none.
fn cost_nb(pt: ptr<function, Patch>, j: u32, z: f32, n: vec3<f32>, flat: f32) -> f32 {
    let x0 = (*pt).centre * z;
    let c = dot(n, x0);
    let tr = c / dot(n, (*pt).right);
    let td = c / dot(n, (*pt).down);
    if (!(tr > 0.0 && tr < BIG && td > 0.0 && td < BIG)) {
        return -1.0;
    }
    let y0 = to_nb(j, x0);
    let u0 = project_nb(j, y0);
    if (!u0.ok || abs(dot(rot_nb(j, n), normalize(y0))) < COS_MAX_INCIDENCE) {
        return -1.0;
    }
    let ur = project_nb(j, to_nb(j, (*pt).right * tr));
    let ud = project_nb(j, to_nb(j, (*pt).down * td));
    if (!(ur.ok && ud.ok)) {
        return -1.0;
    }
    let a = ur.u - u0.u;
    let b = ud.u - u0.u;
    var step = sqrt(max(dot(a, a), dot(b, b)));
    var m = 0u;
    let count = p.nb[j].info.x;
    while (step > 1.5 && m + 1u < count) {
        step = step * 0.5;
        m = m + 1u;
    }
    let mip = p.nb[j].mips[m];
    let layer = p.nb[j].info.y;
    let kf = 1.0 / f32(1u << m);
    var sr = 0.0;
    var sn = 0.0;
    var srr = 0.0;
    var snn = 0.0;
    var srn = 0.0;
    var valid = 0u;
    // Half the window: its centre lies there from its first pixel.
    let half = select(2.0, 3.5, p.img2.y >= 2.0);
    for (var i = 0u; i < (*pt).window; i = i + 1u) {
        let r = (*pt).g[i];
        if (r < 0.0) {
            continue;
        }
        let place = vec2<f32>(sample_place(i)) - half;
        let dx = place.x;
        let dy = place.y;
        let u = u0.u.x + dx * a.x + dy * b.x;
        let v = u0.u.y + dx * a.y + dy * b.y;
        let s = bilinear(layer, mip, (u + 0.5) * kf - 0.5, (v + 0.5) * kf - 0.5);
        if (!s.ok) {
            continue;
        }
        valid = valid + 1u;
        sr = sr + r;
        sn = sn + s.g;
        srr = srr + r * r;
        snn = snn + s.g * s.g;
        srn = srn + r * s.g;
    }
    if (f32((*pt).window - valid) > 0.6 * f32((*pt).window) || valid < 5u) {
        return -1.0;
    }
    let nv = f32(valid);
    let mr = sr / nv;
    let mn = sn / nv;
    let var_r = max(srr / nv - mr * mr, 0.0);
    let var_n = max(snn / nv - mn * mn, 0.0);
    if (sqrt(var_r) < flat * p.map2.w || sqrt(var_n) < flat * p.nb[j].k2.y) {
        return -1.0;
    }
    let ncc = clamp((srn / nv - mr * mn) / sqrt(var_r * var_n), -1.0, 1.0);
    return (1.0 - ncc) / 2.0;
}

// The neighbours of pass k (cost::evaluated).
fn evaluated(k: u32, all: bool) -> u32 {
    var bits = 0u;
    for (var i = 0u; i < min(p.size.z, 16u); i = i + 1u) {
        if (all || i < 3u || ((i - 3u) % 4u) == (k % 4u)) {
            bits = bits | (1u << i);
        }
    }
    return bits;
}

// Pass k's neighbours at a pixel whose plane has the inliers `kept` (propagate::Work::subset).
fn subset_of(k: u32, all: bool, kept: u32) -> u32 {
    return evaluated(k, all) | kept;
}

struct Pixel {
    i: u32,
    x: u32,
    y: u32,
    iv: vec4<f32>,
    prior: vec2<f32>,
    held: bool,
    ok: bool,
}

// Pass B's geometric term of plane (z, n) at map pixel (x, y) (pass_b::Geometry::term).
fn geo_term(x: u32, y: u32, z: f32, n: vec3<f32>) -> f32 {
    if (geo.head.x < 0.5) {
        return 0.0;
    }
    let pt = map_ray(f32(x), f32(y)) * z;
    let weight = geo.head.y;
    var sum = 0.0;
    for (var j = 0u; j < 16u; j = j + 1u) {
        let e = geo.nb[j];
        if (e.k2.w < 0.5) {
            continue;
        }
        let pj = vec3<f32>(
            dot(e.r0.xyz, pt) + e.r0.w,
            dot(e.r1.xyz, pt) + e.r1.w,
            dot(e.r2.xyz, pt) + e.r2.w,
        );
        if (!(pj.z > 0.0)) {
            continue;
        }
        let a = pj.x / pj.z;
        let b = pj.y / pj.z;
        let u = e.k.w + e.k.x * a + e.k.z * b;
        let v = e.k2.x + e.k.y * b;
        if (!(u >= -0.5 && v >= -0.5 && u < e.k2.y - 0.5 && v < e.k2.z - 0.5)) {
            continue;
        }
        let t = textureLoad(nbmaps, vec2<i32>(i32(floor(u + 0.5)), i32(floor(v + 0.5))), i32(j), 0);
        let d = bitcast<f32>(t.x);
        if (!(d > 0.0)) {
            continue;
        }
        let tol = geo.head.z * max(bitcast<f32>(t.y), z * geo.head2.z);
        let delta = d - pj.z;
        if (delta < -tol) {
            continue;
        }
        if (delta > tol) {
            sum = sum + weight;
            continue;
        }
        // j's point at depth D back in the reference (Rᵀ (P_j D / Z − t)), and j's normal there.
        let s = pj * (d / pj.z) - vec3<f32>(e.r0.w, e.r1.w, e.r2.w);
        let q = e.r0.xyz * s.x + e.r1.xyz * s.y + e.r2.xyz * s.z;
        var reprojects = false;
        if (q.z > 0.0) {
            let qa = q.x / q.z;
            let qb = q.y / q.z;
            let du = p.map.w + p.map.x * qa + p.map.z * qb - f32(x);
            let dv = p.map2.x + p.map.y * qb - f32(y);
            reprojects = sqrt(du * du + dv * dv) <= geo.head2.y;
        }
        let m = decode(t.z);
        let nj = e.r0.xyz * m.x + e.r1.xyz * m.y + e.r2.xyz * m.z;
        if (reprojects && dot(nj, n) >= geo.head2.x) {
            sum = sum - weight * (1.0 - abs(delta) / tol);
        } else {
            sum = sum + weight;
        }
    }
    return sum * geo.head.w;
}

// The cost of plane (z, n) in each neighbour of `subset` (negative: no cost).
fn costs_of(px: ptr<function, Pixel>, pt: ptr<function, Patch>, z: f32, n: vec3<f32>, subset: u32) -> array<f32, 16> {
    let pr = (*px).prior;
    let near = pr.x > 0.0 && pr.y > 0.0 && abs(z - pr.x) < 3.0 * pr.y;
    let flat = select(p.map2.y, p.map2.z, near);
    var row: array<f32, 16>;
    for (var j = 0u; j < 16u; j = j + 1u) {
        row[j] = -1.0;
        if (j < p.size.z && (subset & (1u << j)) != 0u && p.nb[j].info.x != 0u) {
            row[j] = cost_nb(pt, j, z, n, flat);
        }
    }
    return row;
}

// The prior factor of depth z at the pixel (1 away from the prior).
fn prior_factor(px: ptr<function, Pixel>, z: f32) -> f32 {
    let pr = (*px).prior;
    if (pr.x > 0.0 && pr.y > 0.0) {
        let d = abs(z - pr.x) / (3.0 * pr.y);
        if (d < 1.0) {
            return 1.0 - 0.25 * (1.0 - d);
        }
    }
    return 1.0;
}

// The cost::combine of the evaluated neighbour costs times the prior factor, plus pass B's
// geometric term: (cost, inliers, the photometric cost).
fn eval(px: ptr<function, Pixel>, pt: ptr<function, Patch>, z: f32, n: vec3<f32>, subset: u32) -> vec3<u32> {
    return scored(px, z, n, costs_of(px, pt, z, n, subset));
}

// The joint view selection's weighted mean of a row of costs (a missing cost counts as 1), times
// the prior factor, plus pass B's term (propagate::Work::propagate_joint).
fn weighted(px: ptr<function, Pixel>, z: f32, n: vec3<f32>, row: array<f32, 16>, w: array<f32, 16>) -> f32 {
    var r = row;
    var ww = w;
    var sum = 0.0;
    var total = 0.0;
    for (var j = 0u; j < 16u; j = j + 1u) {
        if (ww[j] > 0.0) {
            var c = r[j];
            if (c < 0.0) {
                c = 1.0;
            }
            sum = sum + ww[j] * c;
            total = total + ww[j];
        }
    }
    return sum / total * prior_factor(px, z) + geo_term((*px).x, (*px).y, z, n);
}

// [`eval`] from a row of costs.
fn scored(px: ptr<function, Pixel>, z: f32, n: vec3<f32>, row: array<f32, 16>) -> vec3<u32> {
    var r = row;
    var costs: array<f32, 16>;
    var idx: array<u32, 16>;
    var count = 0u;
    for (var j = 0u; j < 16u; j = j + 1u) {
        let c = r[j];
        if (c < 0.0) {
            continue;
        }
        // Insertion in ascending order (equal costs: the lower index first, as it came first).
        var at = count;
        while (at > 0u && costs[at - 1u] > c) {
            costs[at] = costs[at - 1u];
            idx[at] = idx[at - 1u];
            at = at - 1u;
        }
        costs[at] = c;
        idx[at] = j;
        count = count + 1u;
    }
    if (count == 0u) {
        return vec3<u32>(bitcast<u32>(BIG), 0u, bitcast<u32>(BIG));
    }
    let threshold = max(1.15 * costs[0], 0.1);
    var sum = 0.0;
    var inl = 0u;
    var m = 0u;
    for (var i = 0u; i < min(count, 10u); i = i + 1u) {
        if (costs[i] <= threshold) {
            sum = sum + costs[i];
            m = m + 1u;
            inl = inl | (1u << idx[i]);
        }
    }
    var mean = sum / f32(m);
    if (mean < 0.075) {
        mean = mean / f32(m);
    }
    mean = mean * prior_factor(px, z);
    let cost = mean + geo_term((*px).x, (*px).y, z, n);
    return vec3<u32>(bitcast<u32>(cost), inl, bitcast<u32>(mean));
}

fn admitted(px: ptr<function, Pixel>, pt: ptr<function, Patch>, z: f32, n: vec3<f32>) -> bool {
    let iv = (*px).iv;
    if (!(z > 0.0 && z < BIG && iv.x <= z && z <= iv.y && dot(n, (*pt).centre) < 0.0)) {
        return false;
    }
    if ((*px).held) {
        return abs(z - (*px).prior.x) <= 3.0 * (*px).prior.y;
    }
    return true;
}

fn offer(px: ptr<function, Pixel>, pt: ptr<function, Patch>, z: f32, n: vec3<f32>, subset: u32, best: ptr<function, Hyp>) {
    if (!admitted(px, pt, z, n)) {
        return;
    }
    let e = eval(px, pt, z, n, subset);
    let c = bitcast<f32>(e.x);
    if (c < (*best).cost) {
        *best = Hyp(z, n, c, e.y, bitcast<f32>(e.z));
    }
}

fn pixel_of(x: u32, y: u32, pt: ptr<function, Patch>) -> Pixel {
    var px: Pixel;
    px.ok = false;
    px.x = x;
    px.y = y;
    px.i = y * p.size.x + x;
    px.iv = interval[at_base(px.i)];
    if (!(px.iv.x <= px.iv.y)) {
        return px;
    }
    *pt = make_patch(x, y);
    if (!(*pt).ok) {
        return px;
    }
    px.prior = vec2<f32>(0.0, 0.0);
    if (p.misc.y > 0.5) {
        px.prior = prior[at_base(px.i)];
    }
    px.held = px.prior.x > 0.0 && px.prior.y > 0.0 && (*pt).sigma < p.map2.y * p.map2.w;
    px.ok = true;
    return px;
}

fn on_ray(qx: u32, qy: u32, q: Hyp, ray: vec3<f32>) -> f32 {
    let point = map_ray(f32(qx), f32(qy)) * q.z;
    return dot(q.n, point) / dot(q.n, ray);
}

struct At {
    x: u32,
    y: u32,
    h: Hyp,
    ok: bool,
}

fn at(x: u32, y: u32, dx: i32, dy: i32, g: u32) -> At {
    let qx = i32(x) + dx * i32(g);
    let qy = i32(y) + dy * i32(g);
    if (qx < 0 || qy < 0 || qx >= i32(p.size.x) || qy >= i32(p.size.y)) {
        return At(0u, 0u, none_hyp(), false);
    }
    let h = load(u32(qy) * p.size.x + u32(qx));
    return At(u32(qx), u32(qy), h, h.z > 0.0);
}

fn random_depth(px: ptr<function, Pixel>, step: u32) -> f32 {
    let u = uniform01((*px).x, (*px).y, step, 0u);
    if ((*px).held) {
        return (*px).prior.x + 3.0 * (*px).prior.y * (2.0 * u - 1.0);
    }
    let iv = (*px).iv;
    return 1.0 / (1.0 / iv.w + u * (1.0 / iv.z - 1.0 / iv.w));
}

fn random_normal(px: ptr<function, Pixel>, pt: ptr<function, Patch>, step: u32) -> vec3<f32> {
    let u = uniform01((*px).x, (*px).y, step, 1u);
    let v = uniform01((*px).x, (*px).y, step, 2u);
    return in_cap(-normalize((*pt).centre), p.misc.x, u, v);
}

fn spacing(px: ptr<function, Pixel>, h: Hyp, g: u32) -> f32 {
    let pt = map_ray(f32((*px).x), f32((*px).y)) * h.z;
    var sum = 0.0;
    var count = 0u;
    var dirs = array<vec2<i32>, 4>(vec2<i32>(1, 0), vec2<i32>(-1, 0), vec2<i32>(0, 1), vec2<i32>(0, -1));
    for (var d = 0u; d < 4u; d = d + 1u) {
        let q = at((*px).x, (*px).y, dirs[d].x, dirs[d].y, g);
        if (q.ok) {
            sum = sum + length(map_ray(f32(q.x), f32(q.y)) * q.h.z - pt);
            count = count + 1u;
        }
    }
    if (count > 0u) {
        return sum / f32(count);
    }
    return h.z * f32(g) / max(abs(p.map.x), 1e-12);
}

// The thread's grid pixel, or none.
struct Grid {
    x: u32,
    y: u32,
    ok: bool,
}

fn grid(gid: vec3<u32>) -> Grid {
    let g = pc.g;
    let gx = gid.x;
    let gy = pc.row0 + gid.y;
    let x = gx * g;
    let y = gy * g;
    return Grid(x, y, gid.y < pc.rows && x < p.size.x && y < p.size.y);
}

// The thread's grid pixel of the pass's colour, or none: the threads of a row are its pixels of
// that colour only, every second one, so no thread of a group stands idle.
fn colour_grid(gid: vec3<u32>) -> Grid {
    let gy = pc.row0 + gid.y;
    return grid(vec3<u32>(2u * gid.x + ((gy + pc.colour) & 1u), gid.y, 0u));
}

// ---- the steps ---------------------------------------------------------------------------------

@compute @workgroup_size(8, 8, 1)
fn refine(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gr = grid(gid);
    if (!gr.ok) {
        return;
    }
    let x = gr.x;
    let y = gr.y;
    let g = pc.g;
    let i = y * p.size.x + x;
    let cur = load(i);
    var pt: Patch;
    var px = pixel_of(x, y, &pt);
    if (!px.ok) {
        store(i, none_hyp());
        return;
    }
    let subset = subset_of(pc.k, false, cur.inliers);
    let step = pc.k * 4u;
    var best = none_hyp();
    if (cur.z > 0.0) {
        let e = eval(&px, &pt, cur.z, cur.n, subset);
        best = Hyp(cur.z, cur.n, bitcast<f32>(e.x), e.y, bitcast<f32>(e.z));
    }
    let zr = random_depth(&px, step);
    let nr = random_normal(&px, &pt, step);
    offer(&px, &pt, zr, nr, subset, &best);
    let ray = pt.centre;
    if (cur.z > 0.0) {
        let turn = vec3<f32>(
            2.0 * uniform01(x, y, step, 3u) - 1.0,
            2.0 * uniform01(x, y, step, 4u) - 1.0,
            2.0 * uniform01(x, y, step, 5u) - 1.0,
        );
        var nt = cur.n;
        let tl = length(turn);
        if (tl > 1e-12) {
            let v = cur.n + turn / tl * p.img2.z;
            if (length(v) > 1e-12) {
                nt = normalize(v);
            }
        }
        offer(&px, &pt, zr, nt, subset, &best);
        offer(&px, &pt, cur.z, nt, subset, &best);
        let here = map_ray(f32(x), f32(y)) * cur.z;
        var a = at(x, y, 1, 0, g);
        if (!a.ok) {
            a = at(x, y, -1, 0, g);
        }
        var b = at(x, y, 0, 1, g);
        if (!b.ok) {
            b = at(x, y, 0, -1, g);
        }
        if (a.ok && b.ok) {
            let va = map_ray(f32(a.x), f32(a.y)) * a.h.z - here;
            let vb = map_ray(f32(b.x), f32(b.y)) * b.h.z - here;
            let c = cross(va, vb);
            if (length(c) > 1e-12) {
                var np = normalize(c);
                if (dot(np, ray) > 0.0) {
                    np = -np;
                }
                offer(&px, &pt, cur.z, np, subset, &best);
            }
        }
        let d = spacing(&px, cur, g);
        let zm = cur.z + p.img2.w * d * (2.0 * uniform01(x, y, step, 6u) - 1.0);
        offer(&px, &pt, zm, nr, subset, &best);
        offer(&px, &pt, zm, cur.n, subset, &best);
    }
    for (var pair = 0u; pair < 2u; pair = pair + 1u) {
        var qa: At;
        var qb: At;
        if (pair == 0u) {
            qa = at(x, y, 0, -1, g);
            qb = at(x, y, 0, 1, g);
        } else {
            qa = at(x, y, -1, 0, g);
            qb = at(x, y, 1, 0, g);
        }
        if (qa.ok && qb.ok) {
            let z = 0.5 * (on_ray(qa.x, qa.y, qa.h, ray) + on_ray(qb.x, qb.y, qb.h, ray));
            let s = qa.h.n + qb.h.n;
            if (length(s) > 1e-12) {
                offer(&px, &pt, z, normalize(s), subset, &best);
            }
        }
    }
    store(i, best);
}

var<private> POSITIONS: array<vec2<i32>, 24> = array<vec2<i32>, 24>(
    vec2<i32>(1, 0), vec2<i32>(-1, 0), vec2<i32>(0, 1), vec2<i32>(0, -1),
    vec2<i32>(5, 0), vec2<i32>(-5, 0), vec2<i32>(0, 5), vec2<i32>(0, -5),
    vec2<i32>(17, 0), vec2<i32>(-17, 0), vec2<i32>(0, 17), vec2<i32>(0, -17),
    vec2<i32>(17, 17), vec2<i32>(-17, 17), vec2<i32>(17, -17), vec2<i32>(-17, -17),
    vec2<i32>(2, 3), vec2<i32>(-2, 3), vec2<i32>(2, -3), vec2<i32>(-2, -3),
    vec2<i32>(3, 2), vec2<i32>(-3, 2), vec2<i32>(3, -2), vec2<i32>(-3, -2),
);

@compute @workgroup_size(8, 8, 1)
fn propagate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gr = colour_grid(gid);
    if (!gr.ok) {
        return;
    }
    let x = gr.x;
    let y = gr.y;
    let g = pc.g;
    let i = y * p.size.x + x;
    var best = load(i);
    var pt: Patch;
    var px = pixel_of(x, y, &pt);
    if (!px.ok) {
        return;
    }
    let o = offered(x, y, g);
    var which = o.which;
    let subset = offered_subset(x, y, g, best, o);
    best = again(&px, &pt, best, subset);
    for (var k = 0u; k < o.count; k = k + 1u) {
        let m = which[k];
        let q = at(x, y, POSITIONS[m].x, POSITIONS[m].y, g);
        let z = on_ray(q.x, q.y, q.h, pt.centre);
        offer(&px, &pt, z, q.h.n, subset, &best);
    }
    store(i, best);
}

// The positions of the 8 lowest costs of the 24 (equal costs: the earlier position).
struct Offered {
    count: u32,
    which: array<u32, 8>,
}

// The current plane scored again under `subset` (propagate::Work::again).
fn again(px: ptr<function, Pixel>, pt: ptr<function, Patch>, cur: Hyp, subset: u32) -> Hyp {
    if (!(cur.z > 0.0)) {
        return cur;
    }
    let e = eval(px, pt, cur.z, cur.n, subset);
    return Hyp(cur.z, cur.n, bitcast<f32>(e.x), e.y, bitcast<f32>(e.z));
}

// The neighbours a propagation step evaluates: those of the pass with the inliers of the pixel's
// plane and of the cheapest offered one.
fn offered_subset(x: u32, y: u32, g: u32, cur: Hyp, o: Offered) -> u32 {
    var subset = subset_of(pc.k, false, cur.inliers);
    if (o.count > 0u) {
        let m = o.which[0];
        subset = subset | at(x, y, POSITIONS[m].x, POSITIONS[m].y, g).h.inliers;
    }
    return subset;
}

fn offered(x: u32, y: u32, g: u32) -> Offered {
    var costs: array<f32, 8>;
    var o: Offered;
    o.count = 0u;
    for (var m = 0u; m < 24u; m = m + 1u) {
        let q = at(x, y, POSITIONS[m].x, POSITIONS[m].y, g);
        if (!q.ok || !(q.h.cost < BIG)) {
            continue;
        }
        let c = q.h.cost;
        if (o.count == 8u && !(c < costs[7])) {
            continue;
        }
        var k = min(o.count, 7u);
        if (o.count < 8u) {
            o.count = o.count + 1u;
        }
        while (k > 0u && costs[k - 1u] > c) {
            costs[k] = costs[k - 1u];
            o.which[k] = o.which[k - 1u];
            k = k - 1u;
        }
        costs[k] = c;
        o.which[k] = m;
    }
    return o;
}

// The propagation step with the joint view selection (propagate::Work::propagate_joint): its own
// entry, so that the arrays of the costs of every offered plane in every neighbour stay out of
// the `propagate` kernel.
@compute @workgroup_size(8, 8, 1)
fn propagate_joint(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gr = colour_grid(gid);
    if (!gr.ok) {
        return;
    }
    let x = gr.x;
    let y = gr.y;
    let g = pc.g;
    let i = y * p.size.x + x;
    var pt: Patch;
    var px = pixel_of(x, y, &pt);
    if (!px.ok) {
        return;
    }
    let o = offered(x, y, g);
    let cur = load(i);
    store(i, joint_step(&px, &pt, x, y, g, offered_subset(x, y, g, cur, o), o, cur));
}

fn joint_step(
    px: ptr<function, Pixel>,
    pt: ptr<function, Patch>,
    x: u32,
    y: u32,
    g: u32,
    subset: u32,
    o: Offered,
    incumbent: Hyp,
) -> Hyp {
    var best = incumbent;
    var wh = o.which;
    let count = o.count;
    var zs: array<f32, 8>;
    var ns: array<vec3<f32>, 8>;
    var rows: array<array<f32, 16>, 8>;
    var n_ok = 0u;
    for (var k = 0u; k < count; k = k + 1u) {
        let m = wh[k];
        let q = at(x, y, POSITIONS[m].x, POSITIONS[m].y, g);
        let z = on_ray(q.x, q.y, q.h, (*pt).centre);
        if (admitted(px, pt, z, q.h.n)) {
            zs[n_ok] = z;
            ns[n_ok] = q.h.n;
            rows[n_ok] = costs_of(px, pt, z, q.h.n, subset);
            n_ok = n_ok + 1u;
        }
    }
    // The weights (propagate::joint_weights).
    let good = 0.4 * exp(-f32(pc.k * pc.k) / 90.0);
    var w: array<f32, 16>;
    var any = false;
    for (var j = 0u; j < 16u; j = j + 1u) {
        w[j] = 0.0;
        if ((subset & (1u << j)) == 0u) {
            continue;
        }
        var n_good = 0u;
        var n_bad = 0u;
        var confidence = 0.0;
        for (var c = 0u; c < n_ok; c = c + 1u) {
            let v = rows[c][j];
            if (v >= 0.0 && v < good) {
                n_good = n_good + 1u;
                confidence = confidence + exp(-v * v / (2.0 * 0.15 * 0.15));
            } else if (!(v >= 0.0 && v <= 0.6)) {
                n_bad = n_bad + 1u;
            }
        }
        if (n_good > 2u && n_bad < 3u) {
            w[j] = confidence / f32(n_good);
            any = true;
        }
    }
    if (!any) {
        best = again(px, pt, best, subset);
        for (var c = 0u; c < n_ok; c = c + 1u) {
            let e = scored(px, zs[c], ns[c], rows[c]);
            let cost = bitcast<f32>(e.x);
            if (cost < best.cost) {
                best = Hyp(zs[c], ns[c], cost, e.y, bitcast<f32>(e.z));
            }
        }
        return best;
    }
    var key = BIG;
    if (best.z > 0.0) {
        key = weighted(px, best.z, best.n, costs_of(px, pt, best.z, best.n, subset), w);
    }
    var winner = 8u;
    for (var c = 0u; c < n_ok; c = c + 1u) {
        let v = weighted(px, zs[c], ns[c], rows[c], w);
        if (v < key) {
            key = v;
            winner = c;
        }
    }
    if (winner < 8u) {
        let e = scored(px, zs[winner], ns[winner], rows[winner]);
        let cost = bitcast<f32>(e.x);
        if (cost < BIG) {
            best = Hyp(zs[winner], ns[winner], cost, e.y, bitcast<f32>(e.z));
        }
    }
    return best;
}

@compute @workgroup_size(8, 8, 1)
fn fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gr = grid(gid);
    if (!gr.ok) {
        return;
    }
    let x = gr.x;
    let y = gr.y;
    if (x % 2u == 0u && y % 2u == 0u) {
        return;
    }
    let i = y * p.size.x + x;
    let cur = load(i);
    var pt: Patch;
    var px = pixel_of(x, y, &pt);
    if (!px.ok) {
        store(i, none_hyp());
        return;
    }
    let subset = subset_of(pc.k, false, cur.inliers);
    let ray = pt.centre;
    var best = none_hyp();
    if (cur.z > 0.0) {
        offer(&px, &pt, cur.z, cur.n, subset, &best);
    }
    let bx = x & ~1u;
    let by = y & ~1u;
    let q = at(bx, by, 0, 0, 1u);
    if (q.ok) {
        offer(&px, &pt, on_ray(q.x, q.y, q.h, ray), q.h.n, subset, &best);
    }
    var zs = 0.0;
    var ns = vec3<f32>(0.0, 0.0, 0.0);
    var count = 0u;
    var corners = array<vec2<i32>, 4>(vec2<i32>(0, 0), vec2<i32>(2, 0), vec2<i32>(0, 2), vec2<i32>(2, 2));
    for (var c = 0u; c < 4u; c = c + 1u) {
        let r = at(bx, by, corners[c].x, corners[c].y, 1u);
        if (r.ok && r.h.cost < BAD_COST) {
            zs = zs + on_ray(r.x, r.y, r.h, ray);
            ns = ns + r.h.n;
            count = count + 1u;
        }
    }
    if (count > 0u && length(ns) > 1e-12) {
        offer(&px, &pt, zs / f32(count), normalize(ns), subset, &best);
    }
    store(i, best);
}

@compute @workgroup_size(8, 8, 1)
fn final_refine(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gr = grid(gid);
    if (!gr.ok) {
        return;
    }
    let x = gr.x;
    let y = gr.y;
    let i = y * p.size.x + x;
    let cur = load(i);
    var pt: Patch;
    var px = pixel_of(x, y, &pt);
    if (!px.ok) {
        store(i, none_hyp());
        return;
    }
    if (!(cur.z > 0.0)) {
        return;
    }
    let subset = subset_of(pc.k, pc.all != 0u, cur.inliers);
    let e = eval(&px, &pt, cur.z, cur.n, subset);
    var best = Hyp(cur.z, cur.n, bitcast<f32>(e.x), e.y, bitcast<f32>(e.z));
    if (pt.sigma >= p.map2.y * p.map2.w) {
        let d = spacing(&px, cur, 1u);
        for (var m = 0u; m < 8u; m = m + 1u) {
            let z = cur.z + d * (f32(m) - 3.5) / 3.5;
            offer(&px, &pt, z, cur.n, subset, &best);
        }
    }
    // Pass B: the result's cost word is photometric (the checks read it).
    if (geo.head.x > 0.5) {
        best.cost = best.photo;
    }
    store(i, best);
}

@compute @workgroup_size(8, 8, 1)
fn start(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gr = grid(gid);
    if (!gr.ok) {
        return;
    }
    let x = gr.x;
    let y = gr.y;
    let i = y * p.size.x + x;
    var pt: Patch;
    var px = pixel_of(x, y, &pt);
    if (!px.ok) {
        store(i, none_hyp());
        return;
    }
    let z = random_depth(&px, 3u);
    let n = random_normal(&px, &pt, 3u);
    if (admitted(&px, &pt, z, n)) {
        store(i, Hyp(z, n, BIG, 0u, BIG));
    } else {
        store(i, none_hyp());
    }
}
