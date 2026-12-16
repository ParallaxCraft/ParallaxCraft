// Kernels 1 and 2 of the C5 depth maps on the GPU (parallaxcraft-mvs, gpu/mod.rs; plans/speed.md
// §S4 "C5 depth maps"): the plane sweep (`sweep`) and the normal pass (`slanted`), the GPU form
// of `sweep::pass_a` (mvs.cpu_sweep/1). Same method, same rules and tie rules; f32 geometry
// relative to the reference camera (rule 1 of plans/speed.md §S3), so the kernel is tolerant and
// gpu/mod.rs states its band. Masks are a field of their own (rule 2): a view texel is one word,
// the bits of its grey value with the mask in the sign bit (set: not valid; a grey value is never
// negative, so the grey bits are exact). Bilinear reads are the four texels of the CPU formula
// (rule 4), fetched by one gather of the words and interpolated here, never by the device's
// filter.
//
// Where the arithmetic differs from the CPU kernel, for f32 and not for the result:
// - the weighted moments of a cost are summed about a shift (the centre grey for the reference,
//   the first valid sample for the neighbour): the same variance and covariance, without the
//   cancellation of E[g²] − E[g]² in f32 that would make a flat patch look textured;
// - a sample's neighbour pixel is the homography of the plane, the projective form of the CPU's
//   point-then-project;
// - the points of the normal fit are differences to the reference point, formed from ray and
//   depth differences.

const R: i32 = 2;            // the matching window radius and the fit radius this kernel has
const SAMPLES: u32 = 25u;    // (2R + 1)²
const CENTRE: u32 = 12u;     // the centre sample of the window
const BIG: f32 = 3.0e38;     // a finite stand-in for the CPU's infinity
const SWEPT: u32 = 0x40000u;
const WITH_NORMAL: u32 = 0x20000u;
const VALID: u32 = 0x10000u;

struct Neighbour {
    // The rows of R (reference camera frame to the neighbour's), w: the translation t.
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
    // The rows 0 and 1 of K·R, w: (K·t).x and (K·t).y; row 2 of K·R is row 2 of R.
    k0: vec4<f32>,
    k1: vec4<f32>,
    // K·R·e_x and K·R·e_y: the change of K·R·d per reference pixel step in x and in y.
    // ex.w: the flat threshold of the neighbour view.
    ex: vec4<f32>,
    ey: vec4<f32>,
    // width, height of the view; its layer in the view array.
    size: vec4<u32>,
}

struct Params {
    view: vec4<f32>,      // fx, fy, skew, cx of the reference view
    view2: vec4<f32>,     // cy, the flat threshold of the reference, cos of the largest incidence, 0
    size: vec4<u32>,      // width, height, the largest invalid count of a window, the least valid
    box0: vec4<f32>,      // rows of M (reference camera frame to the box axes); w: lower bound
    box1: vec4<f32>,      // of the box minus the camera centre, in box axes
    box2: vec4<f32>,
    box_hi: vec4<f32>,    // the upper bounds, the same way; w: 0
    proposal: vec4<f32>,  // a, b, 1 when there is a proposal interval, 0
    cost: vec4<f32>,      // 1/(2σs²), 1/(2σg²), 0, 0
    support: vec4<f32>,   // relative factor, relative floor, absolute bound, rejection cost
    walk: vec4<f32>,      // shift step in, shift step out, budget, the outside budget
    fit: vec4<f32>,       // fit residual, fit distance, radius cap, the least points
    counts: vec4<u32>,    // planned neighbours, present bits, best K, refinement rounds
    counts2: vec4<u32>,   // fit rounds, 0, 0, 0
    nb: array<Neighbour, 16>,
}

struct Pass {
    row0: u32,
    rows: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<uniform> pc: Pass;
@group(0) @binding(2) var views: texture_2d_array<u32>;
// The sampler of the gathers: it only addresses the 2 × 2 texels (nearest, clamped), it filters
// nothing.
@group(0) @binding(14) var corner: sampler;
@group(0) @binding(3) var<storage, read_write> sweep_depth: array<f32>;
@group(0) @binding(4) var<storage, read_write> sweep_half: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_depth: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_normal: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_flags: array<u32>;

// ---- views ------------------------------------------------------------------------------------

// The mask bit of a view word (set: the texel is not valid).
const MASKED: u32 = 0x80000000u;

fn texel(layer: u32, x: i32, y: i32) -> u32 {
    return textureLoad(views, vec2<i32>(x, y), i32(layer), 0).x;
}

// The ray of reference pixel (u, v), z = 1 (`DepthView::ray`).
fn ray_of(u: f32, v: f32) -> vec3<f32> {
    let y = (v - p.view2.x) / p.view.y;
    let x = (u - p.view.w - p.view.z * y) / p.view.x;
    return vec3<f32>(x, y, 1.0);
}

// The change of a reference ray per pixel step in x and in y.
fn step_x() -> vec3<f32> {
    return vec3<f32>(1.0 / p.view.x, 0.0, 0.0);
}

fn step_y() -> vec3<f32> {
    return vec3<f32>(-p.view.z / (p.view.x * p.view.y), 1.0 / p.view.y, 0.0);
}

// A bilinear sample of a neighbour view (the rule of `sweep::sample`): valid only when every
// texel with a weight is inside the view and valid. `ok` false: no sample.
struct Grey {
    g: f32,
    ok: bool,
}

fn bilinear(layer: u32, w: u32, h: u32, x: f32, y: f32, inv: vec2<f32>) -> Grey {
    var out = Grey(0.0, false);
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
    // shared corner (`inv`: one over the texture's size): w, z, x and y of the result. A texel
    // without a weight is never read: it may be outside the view.
    let g = textureGather(0, views, corner, (vec2<f32>(f32(xi), f32(yi)) + 1.0) * inv, i32(layer));
    var masked = g.w;
    if (nx) {
        masked = masked | g.z;
    }
    if (ny) {
        masked = masked | g.x;
    }
    if (nx && ny) {
        masked = masked | g.y;
    }
    if ((masked & MASKED) != 0u) {
        return out;
    }
    let v00 = bitcast<f32>(g.w);
    let v10 = select(v00, bitcast<f32>(g.z), nx);
    let v01 = select(v00, bitcast<f32>(g.x), ny);
    let v11 = select(select(v01, v10, nx), bitcast<f32>(g.y), nx && ny);
    let top = v00 + (v10 - v00) * fx;
    let bottom = v01 + (v11 - v01) * fx;
    out.g = top + (bottom - top) * fy;
    out.ok = true;
    return out;
}

// ---- the patch and the cost -------------------------------------------------------------------

struct Patch {
    // Grey minus the centre grey, and the bilateral weight, of each window sample.
    values: array<f32, 25>,
    weights: array<f32, 25>,
    ok: u32,             // bit k: sample k is inside the reference view and valid
    ray: vec3<f32>,      // the centre ray
}

// The patch of reference pixel (x, y) (`Scorer::patch`); false: the pixel has none.
fn make_patch(x: i32, y: i32, out: ptr<function, Patch>) -> bool {
    let w = i32(p.size.x);
    let h = i32(p.size.y);
    let c = texel(0u, x, y);
    if ((c & MASKED) != 0u) {
        return false;
    }
    let g0 = bitcast<f32>(c);
    var ok = 0u;
    var valid = 0u;
    var k = 0u;
    for (var dy = -R; dy <= R; dy++) {
        for (var dx = -R; dx <= R; dx++) {
            let sx = x + dx;
            let sy = y + dy;
            var g = 0.0;
            var good = false;
            if (sx >= 0 && sy >= 0 && sx < w && sy < h) {
                let t = texel(0u, sx, sy);
                good = (t & MASKED) == 0u;
                if (good) {
                    g = bitcast<f32>(t);
                }
            }
            let dg = g - g0;
            (*out).values[k] = dg;
            (*out).weights[k] = exp(-f32(dx * dx + dy * dy) * p.cost.x - dg * dg * p.cost.y);
            if (good) {
                ok = ok | (1u << k);
                valid++;
            }
            k++;
        }
    }
    if (SAMPLES - valid > p.size.z || valid < p.size.w) {
        return false;
    }
    (*out).ok = ok;
    (*out).ray = ray_of(f32(x), f32(y));
    return true;
}

// The costs of a hypothesis for each planned neighbour (`Scorer::costs`): the plane through the
// centre point at depth z with normal nrm (reference frame, facing the camera). Bit j of `has`:
// neighbour j gives a cost.
struct Costs {
    c: array<f32, 16>,
    has: u32,
}

fn costs(win: ptr<function, Patch>, z: f32, nrm: vec3<f32>) -> Costs {
    var out: Costs;
    out.has = 0u;
    let ray = (*win).ray;
    let x0 = ray * z;
    if (!(z > 0.0) || abs(dot(nrm, normalize(ray))) < p.view2.z) {
        return out;
    }
    // The plane intersection of each sample ray (the exact homography).
    let nx0 = dot(nrm, x0);
    let sx = step_x();
    let sy = step_y();
    let nd = dot(nrm, ray);
    let nsx = dot(nrm, sx);
    let nsy = dot(nrm, sy);
    var ts: array<f32, 25>;
    var tok = 0u;
    var k = 0u;
    for (var dy = -R; dy <= R; dy++) {
        for (var dx = -R; dx <= R; dx++) {
            let den = nd + f32(dx) * nsx + f32(dy) * nsy;
            // nx0 / den, finite and positive, without a division that can overflow.
            if (((*win).ok & (1u << k)) != 0u && nx0 * den > 0.0 && abs(nx0) < 1e30 * abs(den)) {
                ts[k] = nx0 / den;
                tok = tok | (1u << k);
            }
            k++;
        }
    }
    let planned = p.counts.x;
    let inv = 1.0 / vec2<f32>(textureDimensions(views));
    for (var j = 0u; j < planned; j++) {
        if ((p.counts.y & (1u << j)) == 0u) {
            continue;
        }
        let nb = p.nb[j];
        let rd = vec3<f32>(dot(nb.r0.xyz, ray), dot(nb.r1.xyz, ray), dot(nb.r2.xyz, ray));
        let y0 = rd * z + vec3<f32>(nb.r0.w, nb.r1.w, nb.r2.w);
        if (!(y0.z > 0.0)) {
            continue;
        }
        let rn = vec3<f32>(dot(nb.r0.xyz, nrm), dot(nb.r1.xyz, nrm), dot(nb.r2.xyz, nrm));
        if (abs(dot(rn, normalize(y0))) < p.view2.z) {
            continue;
        }
        let kd = vec3<f32>(dot(nb.k0.xyz, ray), dot(nb.k1.xyz, ray), rd.z);
        let kt = vec3<f32>(nb.k0.w, nb.k1.w, nb.r2.w);
        var sw = 0.0;
        var sr = 0.0;
        var sn = 0.0;
        var srr = 0.0;
        var snn = 0.0;
        var srn = 0.0;
        var shift = 0.0;
        var valid = 0u;
        var s = 0u;
        for (var dy = -R; dy <= R; dy++) {
            for (var dx = -R; dx <= R; dx++) {
                let kk = s;
                s++;
                if ((tok & (1u << kk)) == 0u) {
                    continue;
                }
                let q = kd + f32(dx) * nb.ex.xyz + f32(dy) * nb.ey.xyz;
                let hh = ts[kk] * q + kt;
                if (!(hh.z > 0.0)) {
                    continue;
                }
                let iz = 1.0 / hh.z;
                let gs = bilinear(nb.size.z, nb.size.x, nb.size.y, hh.x * iz, hh.y * iz, inv);
                if (!gs.ok) {
                    continue;
                }
                if (valid == 0u) {
                    shift = gs.g;
                }
                let g = gs.g - shift;
                let r = (*win).values[kk];
                let wk = (*win).weights[kk];
                valid++;
                sw += wk;
                sr += wk * r;
                sn += wk * g;
                srr += wk * r * r;
                snn += wk * g * g;
                srn += wk * r * g;
            }
        }
        if (SAMPLES - valid > p.size.z || valid < p.size.w || !(sw > 0.0)) {
            continue;
        }
        let mr = sr / sw;
        let mn = sn / sw;
        let var_r = max(srr / sw - mr * mr, 0.0);
        let var_n = max(snn / sw - mn * mn, 0.0);
        if (sqrt(var_r) < p.view2.y || sqrt(var_n) < nb.ex.w) {
            continue;
        }
        let ncc = clamp((srn / sw - mr * mn) / sqrt(var_r * var_n), -1.0, 1.0);
        out.c[j] = (1.0 - ncc) * 0.5;
        out.has = out.has | (1u << j);
    }
    return out;
}

// The support rules (`sweep::score`): the mean of the K′ smallest entries, an entry being a cost
// within the relative threshold below the rejection cost, or else the rejection cost; inliers
// among them at most the absolute bound. Equal costs: the lower neighbour index first.
struct Score {
    rank: f32,
    inliers: u32,
}

fn score(c: Costs) -> Score {
    let planned = p.counts.x;
    let kp = min(p.counts.z, planned);
    let reject = p.support.w;
    var best = BIG;
    for (var j = 0u; j < planned; j++) {
        if ((c.has & (1u << j)) != 0u) {
            best = min(best, c.c[j]);
        }
    }
    if (kp == 0u || c.has == 0u) {
        return Score(reject, 0u);
    }
    let threshold = max(p.support.x * best, p.support.y);
    var good = 0u;
    var m = 0u;
    for (var j = 0u; j < planned; j++) {
        if ((c.has & (1u << j)) != 0u && c.c[j] <= threshold && c.c[j] < reject) {
            good = good | (1u << j);
            m++;
        }
    }
    var sum = 0.0;
    var inliers = 0u;
    for (var j = 0u; j < planned; j++) {
        if ((good & (1u << j)) == 0u) {
            continue;
        }
        var taken = m <= kp;
        if (!taken) {
            // Its place among the good entries, by cost, then by index.
            var place = 0u;
            for (var i = 0u; i < planned; i++) {
                if ((good & (1u << i)) != 0u && (c.c[i] < c.c[j] || (c.c[i] == c.c[j] && i < j))) {
                    place++;
                }
            }
            taken = place < kp;
        }
        if (taken) {
            sum += c.c[j];
            if (c.c[j] <= p.support.z) {
                inliers = inliers | (1u << j);
            }
        }
    }
    if (m < kp) {
        sum += f32(kp - m) * reject;
    }
    return Score(sum / f32(kp), inliers);
}

// The local refinement (`sweep::refine`).
fn refine(
    win: ptr<function, Patch>,
    nrm: vec3<f32>,
    z_start: f32,
    rank_start: f32,
    lo_start: f32,
    hi_start: f32,
    range_lo: f32,
    range_hi: f32,
) -> f32 {
    var z = z_start;
    var rank = rank_start;
    var lo = lo_start;
    var hi = hi_start;
    for (var round = 0u; round < p.counts.w; round++) {
        let m1 = (lo + z) * 0.5;
        let m2 = (z + hi) * 0.5;
        var moved = false;
        var to = z;
        for (var e = 0u; e < 2u; e++) {
            let m = select(m2, m1, e == 0u);
            if (m <= 0.0 || m == z || m < range_lo || m > range_hi) {
                continue;
            }
            let s = score(costs(win, m, nrm));
            if (s.inliers != 0u && s.rank < rank) {
                rank = s.rank;
                moved = true;
                to = m;
            }
        }
        if (moved) {
            if (to < z) {
                hi = z;
            } else {
                lo = z;
            }
            z = to;
        } else {
            lo = m1;
            hi = m2;
        }
    }
    return z;
}

// ---- the hypotheses ---------------------------------------------------------------------------

// The projection of the centre ray in one neighbour (`sweep::Track`).
struct Track {
    h0z: f32,
    h1z: f32,
    rate: f32,
    lo: f32,
    hi: f32,
}

var<private> tracks: array<Track, 16>;
var<private> ntracks: u32;

// -a / b, kept finite.
fn ratio(a: f32, b: f32) -> f32 {
    if (abs(a) >= 1e30 * abs(b)) {
        return select(-BIG, BIG, (a < 0.0) != (b < 0.0));
    }
    return -a / b;
}

// One constraint a + b·z ≥ 0 on [lo, hi] (`sweep::clip`).
fn clip(lo: ptr<function, f32>, hi: ptr<function, f32>, a: f32, b: f32) {
    if (b == 0.0) {
        if (a < 0.0) {
            *hi = -BIG;
        }
    } else if (b > 0.0) {
        *lo = max(*lo, ratio(a, b));
    } else {
        *hi = min(*hi, ratio(a, b));
    }
}

fn make_tracks(d: vec3<f32>, za: f32, zb: f32) {
    ntracks = 0u;
    let margin = f32(R);
    for (var j = 0u; j < p.counts.x; j++) {
        if ((p.counts.y & (1u << j)) == 0u) {
            continue;
        }
        let nb = p.nb[j];
        let h0 = vec3<f32>(nb.k0.w, nb.k1.w, nb.r2.w);
        let h1 = vec3<f32>(dot(nb.k0.xyz, d), dot(nb.k1.xyz, d), dot(nb.r2.xyz, d));
        var lo = za;
        var hi = zb;
        clip(&lo, &hi, h0.z, h1.z);
        let x0 = -0.5 - margin;
        let x1 = f32(nb.size.x) - 0.5 + margin;
        let y0 = -0.5 - margin;
        let y1 = f32(nb.size.y) - 0.5 + margin;
        clip(&lo, &hi, h0.x - x0 * h0.z, h1.x - x0 * h1.z);
        clip(&lo, &hi, x1 * h0.z - h0.x, x1 * h1.z - h1.x);
        clip(&lo, &hi, h0.y - y0 * h0.z, h1.y - y0 * h1.z);
        clip(&lo, &hi, y1 * h0.z - h0.y, y1 * h1.z - h1.y);
        if (hi <= lo) {
            continue;
        }
        let ax = h1.x * h0.z - h0.x * h1.z;
        let ay = h1.y * h0.z - h0.y * h1.z;
        tracks[ntracks] = Track(h0.z, h1.z, sqrt(ax * ax + ay * ay), lo, hi);
        ntracks++;
    }
}

// The largest projection speed |dq/dz| at z of the tracks that cover it; −1: none covers z;
// BIG: a speed the CPU's f64 would hold as infinite.
fn speed(z: f32) -> f32 {
    var g = -1.0;
    for (var i = 0u; i < ntracks; i++) {
        let t = tracks[i];
        if (t.lo <= z && z <= t.hi) {
            let hz = t.h0z + z * t.h1z;
            let d2 = hz * hz;
            if (d2 * BIG <= t.rate) {
                g = BIG;
            } else {
                g = max(g, t.rate / d2);
            }
        }
    }
    return g;
}

fn inside(z: f32, prop: vec3<f32>) -> bool {
    return prop.z == 0.0 || (prop.x <= z && z <= prop.y);
}

// The smallest start of a track above z; BIG: none.
fn next_start(z: f32) -> f32 {
    var n = BIG;
    for (var i = 0u; i < ntracks; i++) {
        if (tracks[i].lo > z) {
            n = min(n, tracks[i].lo);
        }
    }
    return n;
}

// The step of the recurrence from z (a covered depth with speed g): the next depth.
fn advance(z: f32, g: f32, step: f32, zb: f32) -> f32 {
    // At least one unit in the last place of z, so that the walk moves in f32.
    let tiny = max(1e-9 * max(max(z, zb * 1e-6), 1.2e-38), z * 2.4e-7);
    if (!(g > 0.0 && g < BIG)) {
        // No projection moves: one depth stands for the stretch.
        var end = z;
        for (var i = 0u; i < ntracks; i++) {
            if (tracks[i].lo <= z && z <= tracks[i].hi) {
                end = max(end, tracks[i].hi);
            }
        }
        return end + tiny;
    }
    var dz = step / g;
    var g2 = speed(z + dz);
    if (g2 < 0.0) {
        g2 = g;
    }
    if (g2 > g && g2 < BIG) {
        dz = step / g2;
    }
    return z + max(dz, tiny);
}

fn first_depth() -> f32 {
    var z = BIG;
    for (var i = 0u; i < ntracks; i++) {
        z = min(z, tracks[i].lo);
    }
    return z;
}

// The depths of the walk inside and outside the proposal interval, at most `cap` in all
// (`sweep::shift_depths` without its list).
fn count_walk(zb: f32, prop: vec3<f32>, step_in: f32, step_out: f32, cap: u32) -> vec2<u32> {
    var n = vec2<u32>(0u, 0u);
    var z = first_depth();
    // The CPU's loop ends by its own tests; the bound only keeps a device loop finite.
    for (var it = 0u; it < cap + 64u; it++) {
        if (!(z <= zb) || n.x + n.y >= cap) {
            break;
        }
        let g = speed(z);
        if (g < 0.0) {
            let next = next_start(z);
            if (next >= BIG) {
                break;
            }
            z = next;
            continue;
        }
        let is_in = inside(z, prop);
        if (z > 0.0) {
            if (is_in) {
                n.x++;
            } else {
                n.y++;
            }
        }
        z = advance(z, g, select(step_out, step_in, is_in), zb);
    }
    return n;
}

// The admissible interval of the ray d (`plan::admissible`): the ray inside the work volume. x > y:
// none.
fn admissible(d: vec3<f32>) -> vec2<f32> {
    let dir = vec3<f32>(dot(p.box0.xyz, d), dot(p.box1.xyz, d), dot(p.box2.xyz, d));
    let lo = vec3<f32>(p.box0.w, p.box1.w, p.box2.w);
    let hi = p.box_hi.xyz;
    var t0 = 0.0;
    var t1 = BIG;
    for (var a = 0; a < 3; a++) {
        if (dir[a] == 0.0) {
            if (lo[a] > 0.0 || hi[a] < 0.0) {
                return vec2<f32>(1.0, 0.0);
            }
            continue;
        }
        let ta = lo[a] / dir[a];
        let tb = hi[a] / dir[a];
        t0 = max(t0, min(ta, tb));
        t1 = min(t1, max(ta, tb));
    }
    if (!(t1 > t0 && t1 < BIG)) {
        return vec2<f32>(1.0, 0.0);
    }
    return vec2<f32>(t0, t1);
}

// ---- kernel 1: the sweep ----------------------------------------------------------------------

@compute @workgroup_size(8, 8, 1)
fn sweep(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = pc.row0 + id.y;
    if (x >= p.size.x || id.y >= pc.rows || y >= p.size.y) {
        return;
    }
    let i = y * p.size.x + x;
    sweep_depth[i] = 0.0;
    sweep_half[i] = 0.0;
    var win: Patch;
    if (!make_patch(i32(x), i32(y), &win)) {
        return;
    }
    let d = win.ray;
    let ab = admissible(d);
    if (ab.x > ab.y) {
        return;
    }
    let za = ab.x;
    let zb = ab.y;
    var prop = vec3<f32>(0.0, 0.0, 0.0);
    if (p.proposal.z != 0.0) {
        let a = max(p.proposal.x, za);
        let b = min(p.proposal.y, zb);
        if (a < b) {
            prop = vec3<f32>(a, b, 1.0);
        }
    }
    make_tracks(d, za, zb);
    if (ntracks == 0u) {
        return;
    }
    // The steps that keep the budget (`sweep::hypotheses`).
    let budget = u32(p.walk.z);
    var si = p.walk.x;
    var so = p.walk.y;
    let cap = 4u * budget;
    var n = vec2<u32>(0u, 0u);
    for (var widen = 0u; widen < 32u; widen++) {
        n = count_walk(zb, prop, si, so, cap);
        if (n.x + n.y < cap) {
            break;
        }
        si *= 4.0;
        so *= 4.0;
    }
    let out_budget = max(u32(p.walk.w), select(0u, 1u, n.y > 0u));
    let in_budget = max(f32(budget - min(n.y, out_budget)) * 0.95, 1.0);
    var step_out = p.walk.y;
    if (out_budget > 0u) {
        step_out = max(so * f32(n.y) / f32(out_budget), p.walk.y);
    }
    let step_in = max(si * f32(n.x) / in_budget, p.walk.x);

    // The walk with the budget, each depth scored as it comes (the CPU keeps the list): the best
    // accepted one (the nearer on equal ranks) with its neighbouring depths.
    let fronto = vec3<f32>(0.0, 0.0, -1.0);
    var k = 0u;
    var z = first_depth();
    var previous = 0.0;
    var best_k = 0xffffffffu;
    var best_rank = BIG;
    var best_z = 0.0;
    var best_lo = 0.0;
    var best_hi = 0.0;
    for (var it = 0u; it < budget + 64u; it++) {
        if (!(z <= zb) || k >= budget) {
            break;
        }
        let g = speed(z);
        if (g < 0.0) {
            let next = next_start(z);
            if (next >= BIG) {
                break;
            }
            z = next;
            continue;
        }
        let is_in = inside(z, prop);
        if (z > 0.0) {
            if (best_k != 0xffffffffu && best_k + 1u == k) {
                best_hi = z;
            }
            let s = score(costs(&win, z, fronto));
            if (s.inliers != 0u && s.rank < best_rank) {
                best_k = k;
                best_rank = s.rank;
                best_z = z;
                best_lo = select(z, previous, k > 0u);
                best_hi = z;
            }
            previous = z;
            k++;
        }
        z = advance(z, g, select(step_out, step_in, is_in), zb);
    }
    if (best_k == 0xffffffffu) {
        return;
    }
    let refined = refine(&win, fronto, best_z, best_rank, best_lo, best_hi, za, zb);
    sweep_depth[i] = refined;
    sweep_half[i] = (best_hi - best_lo) * 0.5;
}

// ---- kernel 2: the normal pass ----------------------------------------------------------------

fn swept(x: i32, y: i32) -> f32 {
    if (x < 0 || y < 0 || x >= i32(p.size.x) || y >= i32(p.size.y)) {
        return 0.0;
    }
    return sweep_depth[u32(y) * p.size.x + u32(x)];
}

// The eigen decomposition of a symmetric 3 × 3 matrix by cyclic Jacobi rotations, a fixed number
// of sweeps (the CPU kernel uses nalgebra's symmetric QR; both converge to the same pairs). Out:
// the eigenvalues ascending (x, y, z) and the unit eigenvector of the smallest (w unused).
struct Eigen {
    values: vec3<f32>,
    smallest: vec3<f32>,
}

// One Jacobi rotation in the plane (i, j) (Golub and Van Loan, the symmetric Schur step): A ← JᵀAJ
// zeroes A(i, j); V ← VJ. A matrix is indexed [column][row]; A is symmetric.
fn rotate(a: ptr<function, mat3x3<f32>>, v: ptr<function, mat3x3<f32>>, i: u32, j: u32) {
    let aij = (*a)[j][i];
    if (aij == 0.0 || abs(aij) <= 1e-30 * (abs((*a)[i][i]) + abs((*a)[j][j]))) {
        return;
    }
    let theta = ((*a)[j][j] - (*a)[i][i]) / (2.0 * aij);
    var t = 1.0;
    if (abs(theta) > 1e18) {
        t = 0.5 / theta;
    } else if (theta != 0.0) {
        t = sign(theta) / (abs(theta) + sqrt(theta * theta + 1.0));
    }
    let c = 1.0 / sqrt(t * t + 1.0);
    let s = t * c;
    for (var k = 0u; k < 3u; k++) {
        let aki = (*a)[i][k];
        let akj = (*a)[j][k];
        (*a)[i][k] = c * aki - s * akj;
        (*a)[j][k] = s * aki + c * akj;
    }
    for (var k = 0u; k < 3u; k++) {
        let aik = (*a)[k][i];
        let ajk = (*a)[k][j];
        (*a)[k][i] = c * aik - s * ajk;
        (*a)[k][j] = s * aik + c * ajk;
    }
    (*a)[j][i] = 0.0;
    (*a)[i][j] = 0.0;
    for (var k = 0u; k < 3u; k++) {
        let vki = (*v)[i][k];
        let vkj = (*v)[j][k];
        (*v)[i][k] = c * vki - s * vkj;
        (*v)[j][k] = s * vki + c * vkj;
    }
}

fn eigen(m: mat3x3<f32>) -> Eigen {
    var a = m;
    var v = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    // Quadratic convergence: 8 cyclic sweeps are far past f32 precision for 3 × 3.
    for (var round = 0u; round < 8u; round++) {
        rotate(&a, &v, 0u, 1u);
        rotate(&a, &v, 0u, 2u);
        rotate(&a, &v, 1u, 2u);
    }
    let d = vec3<f32>(a[0][0], a[1][1], a[2][2]);
    // Ascending; equal values keep the lower index first (the CPU's stable sort).
    var i0 = 0u;
    var i1 = 1u;
    var i2 = 2u;
    if (d[i1] < d[i0]) {
        let t = i0;
        i0 = i1;
        i1 = t;
    }
    if (d[i2] < d[i1]) {
        let t = i1;
        i1 = i2;
        i2 = t;
    }
    if (d[i1] < d[i0]) {
        let t = i0;
        i0 = i1;
        i1 = t;
    }
    return Eigen(vec3<f32>(d[i0], d[i1], d[i2]), normalize(v[i0]));
}

// The 4-connected cells reachable from the centre through `accepted`, in a 5 × 5 bit window
// (bit (dy + 2)·5 + dx + 2): the set of the CPU's flood fill, which does not depend on its order.
fn flood(accepted: u32) -> u32 {
    let all = 0x1ffffffu;
    let column0 = 0x108421u;
    let not_first = all & ~column0;
    let not_last = all & ~(column0 << 4u);
    var reach = (1u << CENTRE) & accepted;
    for (var it = 0u; it < 25u; it++) {
        let grown = reach | ((reach << 1u) & not_first) | ((reach >> 1u) & not_last) | (reach << 5u) | (reach >> 5u);
        let next = grown & accepted & all;
        if (next == reach) {
            break;
        }
        reach = next;
    }
    return reach;
}

// The robust plane fit of a pixel's normal (`sweep::fit_normal`); w = 0: no plane.
fn fit_normal(x: i32, y: i32, z0: f32) -> vec4<f32> {
    let none = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    let r0 = ray_of(f32(x), f32(y));
    let p0 = r0 * z0;
    let footprint = z0 / sqrt(p.view.x * p.view.y);
    let sx = step_x();
    let sy = step_y();
    // Each point as its difference to the reference point.
    var q: array<vec3<f32>, 25>;
    var accepted = 0u;
    var radius = footprint;
    var k = 0u;
    for (var dy = -R; dy <= R; dy++) {
        for (var dx = -R; dx <= R; dx++) {
            let z = swept(x + dx, y + dy);
            if (z > 0.0) {
                let rel = (f32(dx) * sx + f32(dy) * sy) * z + r0 * (z - z0);
                q[k] = rel;
                let cheb = f32(max(abs(dx), abs(dy)));
                if (k == CENTRE || length(rel) <= p.fit.y * cheb * footprint) {
                    accepted = accepted | (1u << k);
                }
                if (abs(dx) + abs(dy) == 1) {
                    radius = max(radius, length(rel));
                }
            } else {
                q[k] = vec3<f32>(0.0, 0.0, 0.0);
            }
            k++;
        }
    }
    radius = min(radius, p.fit.z * footprint);
    var members = flood(accepted);
    let bound = p.fit.x * radius;
    let least = u32(p.fit.w);
    var normal = vec3<f32>(0.0, 0.0, 0.0);
    for (var round = 0u; round < max(p.counts2.x, 1u); round++) {
        let n = countOneBits(members);
        if (n < least) {
            return none;
        }
        var c = vec3<f32>(0.0, 0.0, 0.0);
        for (var b = 0u; b < SAMPLES; b++) {
            if ((members & (1u << b)) != 0u) {
                c += q[b];
            }
        }
        c = c / f32(n);
        var cov = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
        for (var b = 0u; b < SAMPLES; b++) {
            if ((members & (1u << b)) != 0u) {
                let e = q[b] - c;
                cov += mat3x3<f32>(e * e.x, e * e.y, e * e.z);
            }
        }
        cov = cov * (1.0 / f32(n));
        let eig = eigen(cov);
        if (eig.values.y < (0.5 * footprint) * (0.5 * footprint)) {
            return none;
        }
        normal = eig.smallest;
        var keep = 0u;
        for (var b = 0u; b < SAMPLES; b++) {
            if ((members & (1u << b)) != 0u && abs(dot(normal, q[b] - c)) <= bound) {
                keep = keep | (1u << b);
            }
        }
        if ((keep & (1u << CENTRE)) == 0u) {
            return none;
        }
        if (keep == members) {
            break;
        }
        members = keep;
    }
    if (countOneBits(members) < least) {
        return none;
    }
    if (dot(normal, p0) > 0.0) {
        normal = -normal;
    }
    let cosine = abs(dot(normal, normalize(p0)));
    if (!(cosine >= p.view2.z)) {
        return none;
    }
    return vec4<f32>(normal, 1.0);
}

// Rust's f64::round: half away from zero (WGSL's round is half to even).
fn round_away(v: f32) -> f32 {
    return sign(v) * floor(abs(v) + 0.5);
}

// `depth::encode_normal`: the octahedral code, two i16 in one u32 (x low, y high).
fn encode_normal(n: vec3<f32>) -> u32 {
    let l1 = abs(n.x) + abs(n.y) + abs(n.z);
    if (!(l1 > 0.0)) {
        return 0u;
    }
    var x = n.x / l1;
    var y = n.y / l1;
    if (n.z < 0.0) {
        let ox = x;
        let oy = y;
        x = (1.0 - abs(oy)) * select(1.0, -1.0, ox < 0.0);
        y = (1.0 - abs(ox)) * select(1.0, -1.0, oy < 0.0);
    }
    let qx = i32(round_away(clamp(x, -1.0, 1.0) * 32767.0));
    let qy = i32(round_away(clamp(y, -1.0, 1.0) * 32767.0));
    return (u32(qx) & 0xffffu) | ((u32(qy) & 0xffffu) << 16u);
}

@compute @workgroup_size(8, 8, 1)
fn slanted(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = pc.row0 + id.y;
    if (x >= p.size.x || id.y >= pc.rows || y >= p.size.y) {
        return;
    }
    let i = y * p.size.x + x;
    out_depth[i] = 0.0;
    out_normal[i] = 0u;
    out_flags[i] = 0u;
    let z0 = sweep_depth[i];
    if (!(z0 > 0.0)) {
        return;
    }
    var flags = SWEPT;
    let fit = fit_normal(i32(x), i32(y), z0);
    if (fit.w == 0.0) {
        out_flags[i] = flags;
        return;
    }
    flags = flags | WITH_NORMAL;
    let nrm = fit.xyz;
    var win: Patch;
    if (!make_patch(i32(x), i32(y), &win)) {
        out_flags[i] = flags;
        return;
    }
    // The slanted refinement: the same local search with the fitted plane.
    let s0 = score(costs(&win, z0, nrm));
    let rank0 = select(BIG, s0.rank, s0.inliers != 0u);
    let q = sweep_half[i] * 0.5;
    let zf = refine(&win, nrm, z0, rank0, z0 - q, z0 + q, 0.0, BIG);
    let s = score(costs(&win, zf, nrm));
    if (s.inliers == 0u || !(zf > 0.0)) {
        out_flags[i] = flags;
        return;
    }
    out_depth[i] = zf;
    out_normal[i] = encode_normal(nrm);
    out_flags[i] = flags | VALID | s.inliers;
}
