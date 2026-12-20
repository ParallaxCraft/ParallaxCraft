// The votes and the TGV-L1 solve of method D of C8 on the GPU, the kernel `surface.octree`
// (parallaxcraft-surface, gpu/octree.rs): the device form of octree/vote.rs (the reference vote
// rule) and octree/solve.rs. The cells of a cut lie in chunks, each with its own buffers; a cell
// that another chunk reads is copied to the exchange buffers after each half-step.

// ---- The solve ----

struct Rules {
    lambda_tv: f32,
    lambda_tgv: f32,
    lambda_data: f32,
    normalise: f32,      // 0: the raw counts
    sigma_p: f32,
    sigma_q: f32,
    tgv: u32,
    pad: u32,
    centres: array<vec4<f32>, 3>,
}

struct Chunk {
    cells: u32,
    export_first: u32,   // the first exchange slot of the chunk
    exports: u32,
    pad: u32,
}

const BINS: u32 = 10u;
const NONE: u32 = 0xffffffffu;
const LIST: u32 = 0x80000000u;       // a link to a list: its length less 1 in bits 29 and 30
const EXCHANGE: u32 = 0x40000000u;   // a cell of another chunk: its exchange slot

@group(0) @binding(0) var<uniform> rules: Rules;
@group(0) @binding(1) var<uniform> chunk: Chunk;
// Per cell: the links along +x, +y, +z, then along -x, -y, -z.
@group(0) @binding(2) var<storage, read> links: array<u32>;
// The lists: per entry a cell and the bits of its weight.
@group(0) @binding(3) var<storage, read> lists: array<vec2<u32>>;
// Per cell the over-relaxed fields (v, u).
@group(0) @binding(4) var<storage, read_write> bar: array<vec4<f32>>;
// Per cell and axis a: (q of v_x, v_y, v_z along a; p along a).
@group(0) @binding(5) var<storage, read_write> dual: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> bar_x: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> dual_x: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> counts: array<f32>;
// Per cell the fields (v, u).
@group(0) @binding(9) var<storage, read_write> fields: array<vec4<f32>>;
// The cells of the chunk that another chunk reads.
@group(0) @binding(10) var<storage, read> exported: array<u32>;

fn bar_at(i: u32) -> vec4<f32> {
    if ((i & EXCHANGE) != 0u) {
        return bar_x[i & ~EXCHANGE];
    }
    return bar[i];
}

fn dual_at(i: u32, a: u32) -> vec4<f32> {
    if ((i & EXCHANGE) != 0u) {
        return dual_x[3u * (i & ~EXCHANGE) + a];
    }
    return dual[3u * i + a];
}

// The dual step: p towards the gradient of u less v, q towards the gradient of v, each projected
// to its ball.
@compute @workgroup_size(64)
fn dual_step(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = id.x;
    if (c >= chunk.cells) {
        return;
    }
    let own = bar[c];
    var d: array<vec4<f32>, 3>;
    var pp = 0.0;
    var qq = 0.0;
    for (var a = 0u; a < 3u; a++) {
        let link = links[6u * c + a];
        var g = vec4<f32>(0.0);
        if (link != NONE) {
            if ((link & LIST) != 0u) {
                let n = ((link >> 29u) & 3u) + 1u;
                let first = link & 0x1fffffffu;
                for (var i = 0u; i < n; i++) {
                    let e = lists[first + i];
                    g += bitcast<f32>(e.y) * bar_at(e.x);
                }
            } else {
                g = bar_at(link);
            }
            g -= own;
        }
        var x = dual[3u * c + a];
        if (rules.tgv != 0u) {
            x = vec4<f32>(x.xyz + rules.sigma_q * g.xyz, x.w + rules.sigma_p * (g.w - own[a]));
        } else {
            x = vec4<f32>(0.0, 0.0, 0.0, x.w + rules.sigma_p * g.w);
        }
        pp += x.w * x.w;
        qq += dot(x.xyz, x.xyz);
        d[a] = x;
    }
    let p = sqrt(pp);
    let q = sqrt(qq);
    var sp = 1.0;
    var sq = 1.0;
    if (p > rules.lambda_tv) {
        sp = rules.lambda_tv / p;
    }
    if (q > rules.lambda_tgv) {
        sq = rules.lambda_tgv / q;
    }
    for (var a = 0u; a < 3u; a++) {
        dual[3u * c + a] = d[a] * vec4<f32>(sq, sq, sq, sp);
    }
}

// The minimiser of (u - u0)^2 / 2 + s * sum count_k |u - centre_k| (solve.rs, data_step).
fn data_step(c: u32, u0: f32, tau: f32) -> f32 {
    var total = 0.0;
    for (var i = 0u; i < BINS; i++) {
        total += counts[BINS * c + i];
    }
    if (total <= 0.0) {
        return u0;
    }
    var s = tau * rules.lambda_data;
    if (rules.normalise > 0.0) {
        s *= rules.normalise / total;
    }
    var w = -total;
    var lower = -1e30;
    for (var i = 0u; i < BINS; i++) {
        let cand = u0 - s * w;
        let centre = rules.centres[i / 4u][i % 4u];
        if (cand < centre) {
            return max(cand, lower);
        }
        w += 2.0 * counts[BINS * c + i];
        lower = centre;
    }
    return max(u0 - s * w, lower);
}

// The primal step with over-relaxation.
@compute @workgroup_size(64)
fn primal_step(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = id.x;
    if (c >= chunk.cells) {
        return;
    }
    var div = vec4<f32>(0.0);   // the transposed gradient: of q per field of v, and of p
    var column = 0.0;
    var p = vec3<f32>(0.0);
    for (var a = 0u; a < 3u; a++) {
        let link = links[6u * c + 3u + a];
        if (link != NONE) {
            if ((link & LIST) != 0u) {
                let n = ((link >> 29u) & 3u) + 1u;
                let first = link & 0x1fffffffu;
                for (var i = 0u; i < n; i++) {
                    let e = lists[first + i];
                    let w = bitcast<f32>(e.y);
                    div += w * dual_at(e.x, a);
                    column += w;
                }
            } else {
                div += dual_at(link, a);
                column += 1.0;
            }
        }
        let own = dual[3u * c + a];
        p[a] = own.w;
        if (links[6u * c + a] != NONE) {
            div -= own;
            column += 1.0;
        }
    }
    var tau_u = 1.0;
    if (column > 0.0) {
        tau_u = 1.0 / column;
    }
    let old = fields[c];
    var next = old;
    next.w = data_step(c, old.w - tau_u * div.w, tau_u);
    if (rules.tgv != 0u) {
        let tau_v = 1.0 / (1.0 + column);
        next = vec4<f32>(old.xyz - tau_v * (div.xyz - p), next.w);
    }
    fields[c] = next;
    bar[c] = 2.0 * next - old;
}

// The copies of the cells that another chunk reads.
@compute @workgroup_size(64)
fn export_bar(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < chunk.exports) {
        bar_x[chunk.export_first + id.x] = bar[exported[id.x]];
    }
}

@compute @workgroup_size(64)
fn export_dual(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < chunk.exports) {
        let slot = 3u * (chunk.export_first + id.x);
        let cell = 3u * exported[id.x];
        for (var a = 0u; a < 3u; a++) {
            dual_x[slot + a] = dual[cell + a];
        }
    }
}

// ---- The votes ----

// Another view of the map's physical image (vote.rs Owner): the rows of the turn from the map's
// frame to its frame, the first with 1 in w where the view comes before the map; fx, fy, skew;
// cx, cy, width, height of its raster.
struct OtherView {
    t0: vec4<f32>,
    t1: vec4<f32>,
    t2: vec4<f32>,
    focal: vec4<f32>,
    centre: vec4<f32>,
}

struct MapView {
    // Rows of the map from doubled cell offsets to the view frame: x_view = M * (2 c - k - f).
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
    origin: vec4<i32>,      // k: the whole part of the doubled camera centre in finest units
    fraction: vec4<f32>,    // f: its rest
    focal: vec4<f32>,       // fx, fy, skew, the geometric mean of fx and fy
    centre: vec4<f32>,      // cx, cy, width, height
    levels: vec4<u32>,      // the top pyramid level, the tree's depth, the map's precision k and slope (f32 bits)
    // Per pyramid level: its corner in the layer, width, height (level 0: layer 0, else layer 1).
    level: array<vec4<u32>, 32>,
    others: vec4<u32>,      // the other views of its physical image; the pixels lo and hi of the precision (f32 bits)
    other: array<OtherView, 63>,
}

struct VoteRules {
    half_radius: f32,       // the vote radius of a cell of edge 1 (finest units), model units
    cell: f32,              // the finest cell's edge, model units
    sigma: f32,
    inside: f32,
    front_weight: f32,
    behind_weight: f32,
    front_until: f32,
    saturation: f32,
    fade0: f32,
    fade1: f32,
    inside_seen: f32,       // deeper inside votes, counted only where a map sees through (fold)
    inside_backed: f32,     // or where the first bin holds at least this much (0: off)
    inside_many: f32,       // or where they weigh at least this much together (0: off)
    distance_weight: f32,   // a vote x (footprint / pixel)^this, clamped to [1/8, 8] (0: off)
    footprint: f32,         // the scene's median footprint, model units (0: off)
    pad0: f32,
}

@group(0) @binding(11) var<uniform> map: MapView;
@group(0) @binding(12) var<uniform> votes: VoteRules;
// Per cell its key, low word first (tree.rs: 19 bits a coordinate, then the level).
@group(0) @binding(13) var<storage, read> keys: array<vec2<u32>>;
@group(0) @binding(14) var<storage, read_write> tally: array<f32>;
// Per cell three counts of maps, a byte each, saturating at 255 (vote.rs Seen): bits 0-7 in the
// band, 8-15 agreeing, 16-23 seeing through.
@group(0) @binding(15) var<storage, read_write> in_band: array<u32>;
// Depth and sample radius (0: no depth).
@group(0) @binding(16) var pyramid: texture_2d_array<f32>;

// Adds one map to the count at bit `shift` of cell c's word, saturating at 255.
fn count(c: u32, shift: u32) {
    if (((in_band[c] >> shift) & 255u) < 255u) {
        in_band[c] += 1u << shift;
    }
}

fn add(c: u32, bin: u32, weight: f32) {
    let i = BINS * c + bin;
    tally[i] = min(tally[i] + weight, votes.saturation);
}

// The map's precision factor at a pixel of it (precision.rs Precision::at): k up to the pixel lo,
// x (pixel / lo)^slope up to hi, held beyond.
fn precision_at(pixel: f32) -> f32 {
    let k = bitcast<f32>(map.levels.z);
    let slope = bitcast<f32>(map.levels.w);
    let lo = bitcast<f32>(map.others.y);
    let hi = bitcast<f32>(map.others.z);
    if (slope == 0.0 || !(lo > 0.0 && hi >= lo)) {
        return k;
    }
    return k * pow(clamp(pixel, lo, hi) / lo, slope);
}

@compute @workgroup_size(64)
fn vote(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = id.x;
    if (c >= chunk.cells) {
        return;
    }
    let k = keys[c];
    let shift = map.levels.y - (k.y >> 25u);
    let size = 1u << shift;
    let at = vec3<u32>(
        k.x & 0x7ffffu,
        (k.x >> 19u) | ((k.y & 0x3fu) << 13u),
        (k.y >> 6u) & 0x7ffffu,
    ) << vec3<u32>(shift);
    let doubled = vec3<i32>(2u * at + size);
    let g = vec3<f32>(doubled - map.origin.xyz) - map.fraction.xyz;
    let x = vec3<f32>(dot(map.r0.xyz, g), dot(map.r1.xyz, g), dot(map.r2.xyz, g));
    if (!(x.z > 0.0)) {
        return;
    }
    let n = x.xy / x.z;
    let u = map.centre.x + map.focal.x * n.x + map.focal.z * n.y;
    let v = map.centre.y + map.focal.y * n.y;
    if (!(u >= -0.5 && v >= -0.5 && u < map.centre.z - 0.5 && v < map.centre.w - 0.5)) {
        return;
    }
    // The cell's ray is another view's when that view's raster holds it and its axis is closer to
    // it, or as close and the view comes first (vote.rs Owner::owns).
    for (var j = 0u; j < map.others.x; j++) {
        let o = map.other[j];
        let q = vec3<f32>(dot(o.t0.xyz, x), dot(o.t1.xyz, x), dot(o.t2.xyz, x));
        if (q.z > 0.0) {
            let m = q.xy / q.z;
            let ou = o.centre.x + o.focal.x * m.x + o.focal.z * m.y;
            let ov = o.centre.y + o.focal.y * m.y;
            let held = ou >= -0.5 && ov >= -0.5 && ou < o.centre.z - 0.5 && ov < o.centre.w - 0.5;
            if (held && (q.z > x.z || (q.z == x.z && o.t0.w > 0.0))) {
                return;
            }
        }
    }
    let r = votes.half_radius * f32(size);
    var level = 0u;
    var s = 0.70710678 * x.z / map.focal.w;
    while (level < map.levels.x && 4.0 * s < r) {
        level += 1u;
        s *= 2.0;
    }
    let fade = clamp((votes.fade1 - s / r) / (votes.fade1 - votes.fade0), 0.0, 1.0);
    // The depth and the radius at the level, bilinear over the valid pixels.
    let scale = f32(1u << level);
    let place = map.level[level];
    let t2 = vec2<f32>((u + 0.5) / scale - 0.5, (v + 0.5) / scale - 0.5);
    let base = floor(t2);
    let f = t2 - base;
    let b = vec2<i32>(base);
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        let o = vec2<i32>(i32(i & 1u), i32(i >> 1u));
        let q = b + o;
        let wx = select(1.0 - f.x, f.x, o.x == 1);
        let wy = select(1.0 - f.y, f.y, o.y == 1);
        let w = wx * wy;
        if (q.x < 0 || q.y < 0 || q.x >= i32(place.z) || q.y >= i32(place.w) || w <= 0.0) {
            continue;
        }
        let texel = textureLoad(pyramid, vec2<i32>(place.xy) + q, min(level, 1u), 0).xy;
        if (texel.x > 0.0) {
            sum += w * vec3<f32>(1.0, texel);
        }
    }
    if (!(sum.x > 0.0)) {
        return;
    }
    let d = sum.y / sum.x;
    let band = votes.sigma * (sum.z / sum.x) / scale;
    if (!(band > 0.0)) {
        return;
    }
    // The ray of the pixel, scaled to z = 1.
    let t = (d - x.z) * length(vec3<f32>(n, 1.0)) / band;
    let edge = votes.cell * f32(size);
    // Agreeing within the reach (the band, or the edge where that is more), seeing through behind it.
    let along = t * band;
    let reach = max(band, edge);
    if (abs(along) <= reach) {
        count(c, 8u);
    } else if (along > reach) {
        count(c, 16u);
    }
    // A map whose pixel is too coarse to vote in the cell still agrees with it or sees through it.
    if (fade <= 0.0) {
        return;
    }
    if (t < -1.0) {
        if (votes.inside <= 0.0) {
            return;
        }
        // Behind `inside` edges and 1.5 bands: the deeper vote waits in the slot after the bins of
        // the chunk's cells until `fold`, which counts it where a map sees through the cell.
        let depth = -(t + 1.5) * band;
        if (depth > votes.inside * edge) {
            if (depth <= votes.inside_seen * edge) {
                let i = BINS * chunk.cells + c;
                tally[i] = tally[i] + votes.behind_weight * fade;
            }
            return;
        }
    }
    var weight = votes.behind_weight;
    if (t > -votes.front_until) {
        weight = votes.front_weight * f32(1u << min(level, 2u));
    }
    weight *= fade;
    // The distance weight: a nearer map measures the place more precisely (vote.rs distance_factor).
    if (votes.distance_weight > 0.0 && votes.footprint > 0.0) {
        let pixel = x.z / map.focal.w;
        weight *= clamp(pow(votes.footprint / (pixel * precision_at(pixel)), votes.distance_weight), 0.125, 8.0);
    }
    let pos = (clamp(t, -1.0, 1.0) + 1.0) / 2.0 * f32(BINS - 1u);
    let lo = min(u32(pos), BINS - 1u);
    let part = pos - f32(lo);
    add(c, lo, weight * (1.0 - part));
    if (lo + 1u < BINS) {
        add(c, lo + 1u, weight * part);
    }
    if (abs(t) <= 1.0) {
        count(c, 0u);
    }
}

// After every map's votes: the deeper inside votes of a cell into its first bin where a map sees
// through it, its first bin holds `inside_backed` or they weigh `inside_many` (vote.rs vote_keys).
@compute @workgroup_size(64)
fn fold(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = id.x;
    if (c >= chunk.cells) {
        return;
    }
    let deep = tally[BINS * chunk.cells + c];
    let first = tally[BINS * c];
    let backed = votes.inside_backed > 0.0 && first >= votes.inside_backed;
    let many = votes.inside_many > 0.0 && deep >= votes.inside_many;
    if (deep > 0.0 && (((in_band[c] >> 16u) & 255u) > 0u || backed || many)) {
        add(c, 0u, deep);
    }
}

// ---- The result ----

// Per cell: u, and the maps in the band (bits 0-7) with bit 8 set where a map voted, the maps
// agreeing in bits 16-23 and seeing through in bits 24-31.
@group(0) @binding(17) var<storage, read_write> result: array<vec2<u32>>;

@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = id.x;
    if (c >= chunk.cells) {
        return;
    }
    var voted = 0u;
    for (var i = 0u; i < BINS; i++) {
        if (counts[BINS * c + i] > 0.0) {
            voted = 256u;
        }
    }
    let seen = in_band[c];
    result[c] = vec2<u32>(bitcast<u32>(fields[c].w), (seen & 255u) | voted | ((seen >> 8u) << 16u));
}
