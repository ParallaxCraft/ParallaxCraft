// `fusion.refilter` (refilter/gpu.rs): steps 3 to 6 of the second depth filter for one reference
// map and its neighbours (refilter.rs): each neighbour drawn into the reference raster (the
// nearest depth and the first triangle at it: one pass with 64-bit atomics, else two), then the
// decision of each reference pixel (with the weight of that triangle there). The same rules as the
// CPU kernel, in f32.

// One camera of a round: 0 the reference, 1.. its neighbours in list order.
struct Cam {
    // fx, fy, skew, cx of the map's whole view
    k: vec4<f32>,
    // cy of the whole view; width, height of the map's cut; footprint per unit depth
    k2: vec4<f32>,
    // The rows of the map from this view to the reference (translation in w).
    to_ref: array<vec4<f32>, 3>,
    // The rows of the map from the reference to this view (translation in w).
    from_ref: array<vec4<f32>, 3>,
    // Its page in the table textures, width, height, and its corner in the page (x | y << 16).
    slot: vec4<u32>,
    // The first column and row of the map's cut in its whole view (pxc-jrrw): a batch cuts a map
    // it only draws to its depths, one it filters a pixel wider. Rays and projections are made in
    // the whole view, and the cut's pixels move by these integers, so that no f32 rounding
    // depends on the cut (a principal point moved by it rounds by it), nor the maps on the batch.
    // z: the first entry of the weight table of the map's width in `weights` (a whole number).
    origin: vec4<f32>,
}

struct Round {
    // Neighbours, reference pixels, reference width, reference height.
    n: u32,
    pixels: u32,
    width: u32,
    height: u32,
    // Items per row of the decisions' dispatch grid (x workgroups × 64), the first output place,
    // the drawing pass (0 the depth, or both in one pass; 1 the triangle: one entry point for
    // both, so that each computes the same depths), the first row of the band held in the
    // drawing buffers.
    grid: u32,
    out_first: u32,
    step: u32,
    band_row0: u32,
    // The rows of the band held (the decided rows and a row on each side), the first decided
    // pixel, the decided pixels, and the rows of quads kept in `reach` per neighbour (0: the
    // reference is drawn in one band, `reach` is not used).
    band_rows: u32,
    decide_first: u32,
    decide_count: u32,
    reach_rows: u32,
    // The neighbours in the first drawing buffer of one drawing pass (`drawn64.wgsl`).
    half: u32,
    // 1: the support rule asked of every pixel, as first written (a trial switch); else filled ones.
    support_all: u32,
    // The decided columns, first and last + 1: the band's pixels outside them stay empty.
    col0: u32,
    col1: u32,
}

@group(0) @binding(0) var<uniform> rd: Round;
@group(0) @binding(1) var<storage, read> cams: array<Cam>;
// A layer per map: the bits of its depth at each pixel.
@group(0) @binding(2) var depths: texture_2d_array<u32>;
// A layer per map: the facing triangles of the quad of each pixel (bits 0-3), filled (bit 4).
@group(0) @binding(3) var flags: texture_2d_array<u32>;
// Bindings 4, 5 (and 10, 11): the drawing buffers, per neighbour and reference pixel of the band
// the nearest depth and the first triangle at it, in `drawn32.wgsl` (two drawing passes) or
// `drawn64.wgsl` (one), appended to this file.
@group(0) @binding(7) var<storage, read_write> out_depth: array<f32>;
// input, kept, edge, no surface, depth, normal, unsupported
@group(0) @binding(8) var<storage, read_write> counts: array<atomic<u32>, 8>;
// Per neighbour and row of its quads, the reference rows its triangles cover: the complement of
// the first, the last + 1 (0, 0: none). Made by `reach` before the bands of a reference.
@group(0) @binding(9) var<storage, read_write> reach: array<atomic<u32>>;
// A layer per map: the code of its hole weight at each pixel, its place in the map's table of
// `weights` (0 no depth; refilter.rs `WeightCode`).
@group(0) @binding(12) var codes: texture_2d_array<u32>;
@group(0) @binding(13) var<storage, read> weights: array<f32>;

const SUPPORT: f32 = 2.0;
const KEEP: f32 = 10.0;
const MEAN: f32 = 5.0;
const NORMAL_DOT: f32 = 0.9;
const COARSE: f32 = 2.5;
const SPAN: f32 = 0.25;
const FILL_KEEP: f32 = 1.0;
const NEIGHBOURS: u32 = 1u;
// The most samples of a pixel: the reference and 127 neighbours.
const MAX_SAMPLES: u32 = 128u;

// The texel of pixel (x, y) of the map of camera `c`.
fn at_xy(c: Cam, x: u32, y: u32) -> vec2<i32> {
    return vec2<i32>(i32((c.slot.w & 0xffffu) + x), i32((c.slot.w >> 16u) + y));
}

// The texel of pixel `i` of the map of camera `c`.
fn texel(c: Cam, i: u32) -> vec2<i32> {
    return at_xy(c, i % c.slot.y, i / c.slot.y);
}

// The depth (0: none), the hole weight and the flags of pixel `i` of the map of camera `c`.
fn dep(c: Cam, i: u32) -> f32 {
    return bitcast<f32>(textureLoad(depths, texel(c, i), i32(c.slot.x), 0).x);
}

fn wgt(c: Cam, i: u32) -> f32 {
    return weights[u32(c.origin.z) + textureLoad(codes, texel(c, i), i32(c.slot.x), 0).x];
}

fn flg(c: Cam, i: u32) -> u32 {
    return textureLoad(flags, texel(c, i), i32(c.slot.x), 0).x;
}

// The ray of pixel (u, v) of the map's cut.
fn ray(c: Cam, u: f32, v: f32) -> vec3<f32> {
    let y = (v + c.origin.y - c.k2.x) / c.k.y;
    let x = (u + c.origin.x - c.k.w - c.k.z * y) / c.k.x;
    return vec3<f32>(x, y, 1.0);
}

// The pixel position in the whole view of a point of a view's frame; w = 0 when behind the
// camera.
fn project(c: Cam, p: vec3<f32>) -> vec3<f32> {
    if (!(p.z > 0.0)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let x = p.x / p.z;
    let y = p.y / p.z;
    return vec3<f32>(c.k.w + c.k.x * x + c.k.z * y, c.k2.x + c.k.y * y, 1.0);
}

fn apply(m: array<vec4<f32>, 3>, p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(m[0].xyz, p) + m[0].w, dot(m[1].xyz, p) + m[1].w, dot(m[2].xyz, p) + m[2].w);
}

// ---- step 3: drawing -------------------------------------------------------------------------

// A workgroup draws a tile of TW × TH quads of one neighbour map (workgroup (x, y) the tile, z the
// neighbour): its threads make the corners of the tile's VW × VH pixels once, each quad takes its
// four from them.
const TW: u32 = 16u;
const TH: u32 = 4u;
const VW: u32 = 17u;
const VERTS: u32 = 85u;

// The tile's corners in the reference raster (z = camera z there; w = 0: not drawn), and the
// depth of each corner's pixel in its own map (0: none).
var<workgroup> tile_at: array<vec4<f32>, VERTS>;
var<workgroup> tile_z: array<f32, VERTS>;
// Whether a row of the tile covers a row of the band.
var<workgroup> tile_live: u32;

// The quad of a thread, its camera, and its corners' places in the reference raster.
struct Quad {
    ok: bool,
    j: u32,
    i: u32,
    cut: u32,
    at: array<vec4<f32>, 4>,
}

// The place in the reference raster of pixel (x, y) of the map of camera `c`, of depth `d`.
fn corner(c: Cam, r: Cam, x: u32, y: u32, d: f32) -> vec4<f32> {
    if (!(d > 0.0)) {
        return vec4<f32>(0.0);
    }
    let q = apply(c.to_ref, ray(c, f32(x), f32(y)) * d);
    let whole = project(r, q);
    // The reference is cut alike in every batch.
    let uv = vec3<f32>(whole.xy - r.origin.xy, whole.z);
    if (uv.z == 0.0 || !(uv.x >= -0.5 && uv.x <= r.k2.y - 0.5 && uv.y >= -0.5 && uv.y <= r.k2.z - 0.5)) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(uv.x, uv.y, q.z, 1.0);
}

// Whether row `y` of the quads of neighbour `j` covers a row of the band (`reach`).
fn row_reaches(j: u32, y: u32) -> bool {
    if (rd.reach_rows == 0u) {
        return true;
    }
    let e = 2u * ((j - 1u) * rd.reach_rows + y);
    let last = atomicLoad(&reach[e + 1u]);
    return !(last == 0u || last <= rd.band_row0 || ~atomicLoad(&reach[e]) >= rd.band_row0 + rd.band_rows);
}

// The corners of the tile `wg` of neighbour `j` into `tile_at` and `tile_z`. Called by every
// thread of the workgroup (it holds a barrier).
fn make_tile(j: u32, wg: vec3<u32>, li: u32) {
    let c = cams[j];
    let r = cams[0];
    for (var v = li; v < VERTS; v += 64u) {
        let x = wg.x * TW + v % VW;
        let y = wg.y * TH + v / VW;
        var d = 0.0;
        if (x < c.slot.y && y < c.slot.z) {
            d = bitcast<f32>(textureLoad(depths, at_xy(c, x, y), i32(c.slot.x), 0).x);
        }
        tile_z[v] = d;
        tile_at[v] = corner(c, r, x, y, d);
    }
    workgroupBarrier();
}

// The quad of thread `li` of tile `wg` (after `make_tile`); with `cull`, none where `reach` shows
// its row covers no row of the band.
fn quad_of(j: u32, wg: vec3<u32>, li: u32, cull: bool) -> Quad {
    var q: Quad;
    q.ok = false;
    q.j = j;
    let c = cams[j];
    let w = c.slot.y;
    let h = c.slot.z;
    let x = wg.x * TW + li % TW;
    let y = wg.y * TH + li / TW;
    if (w < 2u || h < 2u || x >= w - 1u || y >= h - 1u) {
        return q;
    }
    q.i = y * w + x;
    let facing = flg(c, q.i) & 15u;
    if (facing == 0u) {
        return q;
    }
    if (cull && !row_reaches(j, y)) {
        return q;
    }
    let a = (li / TW) * VW + li % TW;
    q.at[0] = tile_at[a];
    q.at[1] = tile_at[a + 1u];
    q.at[2] = tile_at[a + VW];
    q.at[3] = tile_at[a + VW + 1u];
    let kept = vec4<bool>(q.at[0].w != 0.0, q.at[1].w != 0.0, q.at[2].w != 0.0, q.at[3].w != 0.0);
    var cut = 0u;
    if (all(kept)) {
        let za = tile_z[a];
        let zb = tile_z[a + 1u];
        let zc = tile_z[a + VW];
        let zd = tile_z[a + VW + 1u];
        if (abs(zb - zc) < abs(za - zd)) {
            cut = 3u;
        } else {
            cut = 12u;
        }
    } else if (!kept.x && kept.y && kept.z && kept.w) {
        cut = 2u;
    } else if (kept.x && !kept.y && kept.z && kept.w) {
        cut = 8u;
    } else if (kept.x && kept.y && !kept.z && kept.w) {
        cut = 4u;
    } else if (kept.x && kept.y && kept.z && !kept.w) {
        cut = 1u;
    }
    q.cut = cut & facing;
    q.ok = q.cut != 0u;
    return q;
}

// The corners (0 a, 1 b, 2 c, 3 d) of triangle k of a quad: [a c b], [b c d], [a d b], [a c d].
fn tri_corners(k: u32) -> vec3<u32> {
    switch (k) {
        case 0u: { return vec3<u32>(0u, 2u, 1u); }
        case 1u: { return vec3<u32>(1u, 2u, 3u); }
        case 2u: { return vec3<u32>(0u, 3u, 1u); }
        default: { return vec3<u32>(0u, 2u, 3u); }
    }
}

// Twice the signed area of a triangle in the raster (negative: it faces the reference camera).
fn area_of(v0: vec4<f32>, v1: vec4<f32>, v2: vec4<f32>) -> f32 {
    return (v1.x - v0.x) * (v2.y - v0.y) - (v1.y - v0.y) * (v2.x - v0.x);
}

// The first two barycentric coordinates of pixel (xf, yf) in a triangle of `inv` = 1 / its area.
fn bary(v0: vec4<f32>, v1: vec4<f32>, v2: vec4<f32>, inv: f32, xf: f32, yf: f32) -> vec2<f32> {
    let b0 = ((v1.x - xf) * (v2.y - yf) - (v1.y - yf) * (v2.x - xf)) * inv;
    let b1 = ((v2.x - xf) * (v0.y - yf) - (v2.y - yf) * (v0.x - xf)) * inv;
    return vec2<f32>(b0, b1);
}

// What a pass does at a covered pixel: 0 the depth, 1 the triangle (its weight is made where it
// is read, `weight_at`). One entry point for both, so that each computes the same depths.
@compute @workgroup_size(64)
fn draw(
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let j = wg.z + 1u;
    if (j > rd.n) {
        return;
    }
    // The tile's rows against the band, before its corners are made: most of a pass where a
    // reference takes several bands.
    if (li == 0u) {
        var live = 0u;
        let h = cams[j].slot.z;
        for (var y = wg.y * TH; y < min(wg.y * TH + TH, h); y++) {
            if (row_reaches(j, y)) {
                live = 1u;
            }
        }
        tile_live = live;
    }
    if (workgroupUniformLoad(&tile_live) == 0u) {
        return;
    }
    make_tile(j, wg, li);
    let q = quad_of(j, wg, li, true);
    if (!q.ok) {
        return;
    }
    let step = rd.step;
    let wf = rd.width;
    let hf = rd.height;
    let span = vec2<f32>(SPAN * f32(wf), SPAN * f32(hf));
    for (var k = 0u; k < 4u; k++) {
        if (((q.cut >> k) & 1u) == 0u) {
            continue;
        }
        let t = tri_corners(k);
        let v0 = q.at[t.x];
        let v1 = q.at[t.y];
        let v2 = q.at[t.z];
        let area = area_of(v0, v1, v2);
        if (!(area < 0.0)) {
            continue;
        }
        let lo = min(min(v0.xy, v1.xy), v2.xy);
        let hi = max(max(v0.xy, v1.xy), v2.xy);
        if (hi.x - lo.x > span.x || hi.y - lo.y > span.y) {
            continue;
        }
        let x0 = u32(max(ceil(lo.x), 0.0));
        let y0 = max(u32(max(ceil(lo.y), 0.0)), rd.band_row0);
        let x1 = i32(min(floor(hi.x), f32(wf) - 1.0));
        let y1 = min(i32(min(floor(hi.y), f32(hf) - 1.0)), i32(rd.band_row0 + rd.band_rows) - 1);
        if (x1 < i32(x0) || y1 < i32(y0)) {
            continue;
        }
        let inv = 1.0 / area;
        let mine = ~(q.i * 4u + k);
        for (var py = y0; py <= u32(y1); py++) {
            let yf = f32(py);
            for (var px = x0; px <= u32(x1); px++) {
                let xf = f32(px);
                let b = bary(v0, v1, v2, inv, xf, yf);
                let b2 = 1.0 - b.x - b.y;
                if (b.x < 0.0 || b.y < 0.0 || b2 < 0.0) {
                    continue;
                }
                let z = b.x * v0.z + b.y * v1.z + b2 * v2.z;
                if (!(z > 0.0)) {
                    continue;
                }
                let off = (py - rd.band_row0) * wf + px;
                let bits = ~bitcast<u32>(z);
                if (step == 0u) {
                    draw_depth(q.j, off, bits, mine);
                } else {
                    draw_triangle(q.j, off, bits, mine);
                }
            }
        }
    }
}

// The weight that the first triangle at the nearest depth of drawn neighbour `j` gives reference
// pixel (x, y), pixel `off` of the band: its corners' weights, linear in the raster.
fn weight_at(j: u32, off: u32, x: u32, y: u32) -> f32 {
    let won = ~drawn_triangle(j, off);
    let c = cams[j];
    let r = cams[0];
    let w = c.slot.y;
    let i = won / 4u;
    let t = tri_corners(won % 4u);
    let quad = array<u32, 4>(i, i + 1u, i + w, i + w + 1u);
    let a = quad[t.x];
    let b = quad[t.y];
    let d = quad[t.z];
    let v0 = corner(c, r, a % w, a / w, dep(c, a));
    let v1 = corner(c, r, b % w, b / w, dep(c, b));
    let v2 = corner(c, r, d % w, d / w, dep(c, d));
    let bc = bary(v0, v1, v2, 1.0 / area_of(v0, v1, v2), f32(x), f32(y));
    let b2 = 1.0 - bc.x - bc.y;
    return bc.x * wgt(c, a) + bc.y * wgt(c, b) + b2 * wgt(c, d);
}

// What a workgroup's quads cover, per row of its tile: the complement of the first reference row,
// the last + 1.
var<workgroup> group_rows: array<atomic<u32>, 8>;

// Step 3 of a reference drawn in bands, once before them: `reach`, per neighbour and row of its
// quads, the reference rows its triangles cover (as `draw` bounds them before the band).
@compute @workgroup_size(64)
fn reach_pass(
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let j = wg.z + 1u;
    if (j > rd.n) {
        return;
    }
    if (li < 8u) {
        atomicStore(&group_rows[li], 0u);
    }
    make_tile(j, wg, li);
    let q = quad_of(j, wg, li, false);
    if (q.ok) {
        let wf = rd.width;
        let hf = rd.height;
        let span = vec2<f32>(SPAN * f32(wf), SPAN * f32(hf));
        var first = 0u;
        var last = 0u;
        for (var k = 0u; k < 4u; k++) {
            if (((q.cut >> k) & 1u) == 0u) {
                continue;
            }
            let t = tri_corners(k);
            let v0 = q.at[t.x];
            let v1 = q.at[t.y];
            let v2 = q.at[t.z];
            if (!(area_of(v0, v1, v2) < 0.0)) {
                continue;
            }
            let lo = min(min(v0.xy, v1.xy), v2.xy);
            let hi = max(max(v0.xy, v1.xy), v2.xy);
            if (hi.x - lo.x > span.x || hi.y - lo.y > span.y) {
                continue;
            }
            let x0 = u32(max(ceil(lo.x), 0.0));
            let y0 = u32(max(ceil(lo.y), 0.0));
            let x1 = i32(min(floor(hi.x), f32(wf) - 1.0));
            let y1 = i32(min(floor(hi.y), f32(hf) - 1.0));
            if (x1 < i32(x0) || y1 < i32(y0)) {
                continue;
            }
            first = max(first, ~y0);
            last = max(last, u32(y1) + 1u);
        }
        if (last != 0u) {
            atomicMax(&group_rows[2u * (li / TW)], first);
            atomicMax(&group_rows[2u * (li / TW) + 1u], last);
        }
    }
    workgroupBarrier();
    if (li < TH) {
        let last = atomicLoad(&group_rows[2u * li + 1u]);
        if (last != 0u) {
            let e = 2u * ((j - 1u) * rd.reach_rows + wg.y * TH + li);
            atomicMax(&reach[e], atomicLoad(&group_rows[2u * li]));
            atomicMax(&reach[e + 1u], last);
        }
    }
}

// ---- steps 4 to 6: the pixels ------------------------------------------------------------------

// The pixels of the band held in the drawing buffers, for each neighbour.
fn band_pixels() -> u32 {
    return rd.band_rows * rd.width;
}

// The pixel of the held band of reference pixel `p` (in it).
fn band_off(p: u32) -> u32 {
    return p - rd.band_row0 * rd.width;
}

// The depth of layer `s` at reference pixel `p` (0: none): 0 the reference's own map, 1.. a drawn
// neighbour.
fn depth_at(s: u32, p: u32) -> f32 {
    if (s == 0u) {
        return dep(cams[0], p);
    }
    let v = drawn_bits(s, band_off(p));
    if (v == 0u) {
        return 0.0;
    }
    return bitcast<f32>(~v);
}

// The normal of layer `s` at reference pixel (x, y) from the adjacent pixels (refilter.rs
// `Around::normal`); w = 0: none.
fn normal_in_ref(s: u32, x: u32, y: u32) -> vec4<f32> {
    let r = cams[0];
    let w = rd.width;
    let h = rd.height;
    let p = y * w + x;
    let dc = depth_at(s, p);
    if (!(dc > 0.0)) {
        return vec4<f32>(0.0);
    }
    let c = ray(r, f32(x), f32(y)) * dc;
    var right = vec3<f32>(0.0);
    var has_r = false;
    var left = vec3<f32>(0.0);
    var has_l = false;
    var up = vec3<f32>(0.0);
    var has_u = false;
    var down = vec3<f32>(0.0);
    var has_d = false;
    if (x + 1u < w) {
        let d = depth_at(s, p + 1u);
        if (d > 0.0) { right = ray(r, f32(x + 1u), f32(y)) * d; has_r = true; }
    }
    if (x > 0u) {
        let d = depth_at(s, p - 1u);
        if (d > 0.0) { left = ray(r, f32(x - 1u), f32(y)) * d; has_l = true; }
    }
    if (y > 0u) {
        let d = depth_at(s, p - w);
        if (d > 0.0) { up = ray(r, f32(x), f32(y - 1u)) * d; has_u = true; }
    }
    if (y + 1u < h) {
        let d = depth_at(s, p + w);
        if (d > 0.0) { down = ray(r, f32(x), f32(y + 1u)) * d; has_d = true; }
    }
    return normal_of(c, right, has_r, left, has_l, up, has_u, down, has_d);
}

fn normal_of(
    c: vec3<f32>,
    right: vec3<f32>, has_r: bool,
    left: vec3<f32>, has_l: bool,
    up: vec3<f32>, has_u: bool,
    down: vec3<f32>, has_d: bool,
) -> vec4<f32> {
    var a: vec3<f32>;
    if (has_r && has_l) { a = right - left; } else if (has_r) { a = right - c; } else if (has_l) { a = c - left; } else {
        return vec4<f32>(0.0);
    }
    var b: vec3<f32>;
    if (has_u && has_d) { b = up - down; } else if (has_u) { b = up - c; } else if (has_d) { b = c - down; } else {
        return vec4<f32>(0.0);
    }
    let n = cross(a, b);
    let len = length(n);
    if (!(len > 0.0) || len > 3.0e38) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(n / len, 1.0);
}

// The normal of neighbour camera `j`'s own map at its pixel (x, y), in its frame.
fn normal_in_own(j: u32, x: u32, y: u32) -> vec4<f32> {
    let c = cams[j];
    let w = c.slot.y;
    let h = c.slot.z;
    let p = y * w + x;
    let dc = dep(c, p);
    if (!(dc > 0.0)) {
        return vec4<f32>(0.0);
    }
    let cc = ray(c, f32(x), f32(y)) * dc;
    var right = vec3<f32>(0.0);
    var has_r = false;
    var left = vec3<f32>(0.0);
    var has_l = false;
    var up = vec3<f32>(0.0);
    var has_u = false;
    var down = vec3<f32>(0.0);
    var has_d = false;
    if (x + 1u < w) {
        let d = dep(c, p + 1u);
        if (d > 0.0) { right = ray(c, f32(x + 1u), f32(y)) * d; has_r = true; }
    }
    if (x > 0u) {
        let d = dep(c, p - 1u);
        if (d > 0.0) { left = ray(c, f32(x - 1u), f32(y)) * d; has_l = true; }
    }
    if (y > 0u) {
        let d = dep(c, p - w);
        if (d > 0.0) { up = ray(c, f32(x), f32(y - 1u)) * d; has_u = true; }
    }
    if (y + 1u < h) {
        let d = dep(c, p + w);
        if (d > 0.0) { down = ray(c, f32(x), f32(y + 1u)) * d; has_d = true; }
    }
    return normal_of(cc, right, has_r, left, has_l, up, has_u, down, has_d);
}

// The weight of the cameras that see the candidate point in front of their own surface
// (refilter.rs `conflict`).
fn conflict(rayv: vec3<f32>, cd: f32, cn: vec3<f32>, tol: f32, own_d: f32, own_w: f32, own_n: vec3<f32>) -> f32 {
    let x = rayv * cd;
    var sum = 0.0;
    for (var c = 0u; c <= rd.n; c++) {
        let cam = cams[c];
        var z: f32;
        var s: f32;
        var wc: f32;
        var px = 0u;
        var py = 0u;
        if (c == 0u) {
            z = cd;
            s = own_d;
            wc = own_w;
        } else {
            let q = apply(cam.from_ref, x);
            let uv = project(cam, q);
            if (uv.z == 0.0) {
                continue;
            }
            let fx = floor(uv.x + 0.5) - cam.origin.x;
            let fy = floor(uv.y + 0.5) - cam.origin.y;
            if (!(fx >= 0.0 && fy >= 0.0 && fx < cam.k2.y && fy < cam.k2.z)) {
                continue;
            }
            px = u32(fx);
            py = u32(fy);
            let p = py * cam.slot.y + px;
            s = dep(cam, p);
            if (!(s > 0.0)) {
                continue;
            }
            z = q.z;
            wc = wgt(cam, p);
        }
        if (z > s) {
            continue;
        }
        if (z > s - tol) {
            var n = vec4<f32>(own_n, 1.0);
            if (c != 0u) {
                let o = normal_in_own(c, px, py);
                // Turned into the reference frame: the transpose of the map to the view.
                let m = cam.from_ref;
                n = vec4<f32>(o.x * m[0].xyz + o.y * m[1].xyz + o.z * m[2].xyz, o.w);
            }
            if (n.w != 0.0 && dot(n.xyz, cn) > NORMAL_DOT) {
                continue;
            }
        }
        var wgt = wc;
        if (s - z > COARSE * tol) {
            let r = 2.0 * (SUPPORT * cam.k2.w * s) / tol - 1.0;
            if (r > 1.0) {
                wgt = wgt / r;
            }
        }
        sum += wgt;
    }
    return sum;
}

@compute @workgroup_size(64)
fn decide(@builtin(global_invocation_id) id: vec3<u32>) {
    let item = id.y * rd.grid + id.x;
    if (item >= rd.decide_count) {
        return;
    }
    let p = rd.decide_first + item;
    let r = cams[0];
    let w = rd.width;
    let x = p % w;
    let y = p / w;
    let out = rd.out_first + p;
    out_depth[out] = 0.0;
    if (x < rd.col0 || x >= rd.col1) {
        return;
    }
    let own_d = dep(r, p);
    if (!(own_d > 0.0)) {
        return;
    }
    atomicAdd(&counts[0], 1u);
    let on = normal_in_ref(0u, x, y);
    if (on.w == 0.0) {
        atomicAdd(&counts[2], 1u);
        return;
    }
    let own_w = wgt(r, p);
    // The samples (depth, weight, layer), sorted by depth, stable: the reference first.
    var sd: array<f32, MAX_SAMPLES>;
    var sw: array<f32, MAX_SAMPLES>;
    var ss: array<u32, MAX_SAMPLES>;
    sd[0] = own_d;
    sw[0] = own_w;
    ss[0] = 0u;
    var count = 1u;
    for (var j = 1u; j <= rd.n; j++) {
        let d = depth_at(j, p);
        if (d > 0.0 && normal_in_ref(j, x, y).w != 0.0) {
            // Insertion: after every sample of equal depth.
            var at = count;
            while (at > 0u && sd[at - 1u] > d) {
                sd[at] = sd[at - 1u];
                sw[at] = sw[at - 1u];
                ss[at] = ss[at - 1u];
                at--;
            }
            sd[at] = d;
            sw[at] = weight_at(j, band_off(p), x, y);
            ss[at] = j;
            count++;
        }
    }
    let t = r.k2.w;
    let rv = ray(r, f32(x), f32(y));
    let filled = (flg(r, p) & 16u) != 0u;
    var keep = KEEP;
    if (filled) {
        keep = FILL_KEEP;
    }
    let reach = keep * t * own_d;
    var support = 0.0;
    var lead = 0u;
    var found = MAX_SAMPLES;
    var sn = vec3<f32>(0.0);
    for (var ci = 0u; ci < count; ci++) {
        let cd = sd[ci];
        // Past the keep reach of the own depth no surface keeps the pixel: the search stops.
        if (cd > own_d && abs(own_d - cd) > reach) {
            atomicAdd(&counts[4], 1u);
            return;
        }
        let tol = SUPPORT * t * cd;
        while (lead < count && sd[lead] < cd + tol) {
            support += sw[lead];
            lead++;
        }
        var cn = on.xyz;
        if (ss[ci] != 0u) {
            cn = normal_in_ref(ss[ci], x, y).xyz;
        }
        let k = conflict(rv, cd, cn, tol, own_d, own_w, on.xyz);
        if (support - k >= 0.0) {
            found = ci;
            sn = cn;
            break;
        }
    }
    if (found == MAX_SAMPLES) {
        atomicAdd(&counts[3], 1u);
        return;
    }
    let s = sd[found];
    if (abs(own_d - s) > reach) {
        atomicAdd(&counts[4], 1u);
        return;
    }
    if (filled && dot(on.xyz, sn) < NORMAL_DOT) {
        atomicAdd(&counts[5], 1u);
        return;
    }
    // A filled pixel: the neighbours' samples within the support band (the own one left out).
    let band_s = SUPPORT * t * s;
    var near = 0u;
    for (var k = 0u; k < count; k++) {
        if (ss[k] != 0u && abs(sd[k] - s) < band_s) {
            near++;
        }
    }
    if ((filled || rd.support_all != 0u) && near < NEIGHBOURS) {
        atomicAdd(&counts[6], 1u);
        return;
    }
    let band = MEAN * t * s;
    var sum = sw[found] * s;
    var swt = sw[found];
    var k = found;
    while (k > 0u && abs(sd[k - 1u] - s) < band) {
        k--;
        sum += sw[k] * sd[k];
        swt += sw[k];
    }
    k = found + 1u;
    while (k < count && abs(sd[k] - s) < band) {
        sum += sw[k] * sd[k];
        swt += sw[k];
        k++;
    }
    out_depth[out] = sum / swt;
    atomicAdd(&counts[1], 1u);
}
