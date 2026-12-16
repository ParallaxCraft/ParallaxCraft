// The volume integration of one tile of C8 on the GPU, the kernel `fusion.volume`
// (parallaxcraft-surface, gpu/volume.rs; plans/speed.md §S4 "C8 surface"): the method of
// `fusion.cpu_volume/4` (`parallaxcraft_fusion::volume::Accumulator`), in f32. Put after
// maps.wgsl (bind group 1): map j is view j of the batch, and its query frame is the voxel
// offset k inside the tile (x_map = R·k + t: t the view-frame position of the tile's first
// voxel, made in f64 on the CPU; rule 1 of §S3).
//
// Three entries:
// - `mark`: for each valid sample of each view of the batch, the bricks of the tile that its
//   box can reach (the truncation distance and four sample radii around the point, the rule of
//   the CPU kernel), made larger by a bound on the f32 rounding of the box; a bit per brick and
//   view, set by a bitwise or (no order).
// - `sums`: one invocation per voxel of an allocated brick that a view of the batch marked; it
//   walks the views of the batch in the stable image order and continues the sums of the
//   batches before (curless1996-volumetric-range: the sums are cumulative).
// - `finish`: the rule of `Accumulator::finish` for each voxel: its state, distance and weight;
//   a voxel whose measurements disagree in distance with compatible normals takes the robust
//   value of its histogram (the weighted mean of the bin of the weighted median and its two
//   neighbours, `Sum::robust_value`).

struct Tile {
    size: vec4<u32>,     // voxels of the tile along x, y and z (hi − lo); views in the batch
    bricks: vec4<u32>,   // bricks along x, y and z; words of the mark of one view
    band: vec4<f32>,     // the truncation distance, cos of the grazing limit, the confidence cap, the compatibility factor
    reach: vec4<f32>,    // the truncation distance in voxels, 4 / voxel, 1 / voxel, the chord² of the normal compatibility
    compat: vec4<f32>,   // the compatibility factor away from a depth edge; unused
}

struct Pass {
    first: u32,          // the first item of the pass: a view (mark), an active brick (sums), a slot (finish)
    count: u32,
    pad0: u32,
    pad1: u32,
}

// Per view of the batch: the map from its view frame to the voxel coordinates of the tile, and
// the rotation of its normals to the internal frame.
struct TileView {
    a0: vec4<f32>,       // rows of A (view frame → tile voxels), w: b
    a1: vec4<f32>,
    a2: vec4<f32>,
    n0: vec4<f32>,       // rows of the rotation view frame → internal frame, w: 0
    n1: vec4<f32>,
    n2: vec4<f32>,
}

@group(0) @binding(0) var<uniform> tile: Tile;
@group(0) @binding(1) var<uniform> pc: Pass;
@group(0) @binding(2) var<storage, read> tile_views: array<TileView>;
// The mark of view j of the batch: `tile.bricks.w` words, a bit per brick (x fastest).
@group(0) @binding(3) var<storage, read_write> marks: array<atomic<u32>>;
// The bricks that a view of the batch marked, in brick order: brick, slot, 1 when the slot is
// new in this batch, 0.
@group(0) @binding(4) var<storage, read> reached: array<vec4<u32>>;
// Eight vec4 per voxel of a slot: (w, wd, nd_min, nd_max), (tol, n_min), (n, n_max), then the
// histogram: the weights of bins 0 to 9 and the weighted distances of bins 0 to 9, in order.
@group(0) @binding(5) var<storage, read_write> state: array<vec4<f32>>;
// Per voxel of a slot: the state | 0x100 when it has a measurement; (distance, weight).
@group(0) @binding(6) var<storage, read_write> out_codes: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_values: array<vec2<f32>>;

const VOXELS: u32 = 512u;
// The vec4 of state of one voxel, and the bins of the histogram (`volume::BINS`).
const STATE: u32 = 8u;
const BINS: u32 = 10u;
const MARK_WORDS: u32 = 128u;   // 16³ bricks at most (a tile of 128 voxels a side)
// The bound on the f32 rounding of a box, in units of the magnitudes that enter it (module text
// of gpu/volume.rs): 2^-18, sixty-four times the unit roundoff.
const ROUNDING: f32 = 3.814697265625e-6;

var<workgroup> local_mark: array<atomic<u32>, 128>;

fn brick_index(b: vec3<u32>) -> u32 {
    return b.x + tile.bricks.x * (b.y + tile.bricks.y * b.z);
}

// The bricks that sample (x, y) of view j can reach, into the workgroup's mark.
fn mark_sample(j: u32, x: i32, y: i32) {
    let s = map_sample(j, x, y);
    if (!s.ok) {
        return;
    }
    let r = map_radius(j, x, y, s.point);
    let tv = tile_views[j];
    var rows = array<vec4<f32>, 3>(tv.a0, tv.a1, tv.a2);
    let reach = tile.reach.x + tile.reach.y * r;
    let far = length(s.point) * tile.reach.z;
    let top = vec3<f32>(tile.size.xyz) - vec3<f32>(1.0);
    var lo = vec3<u32>(0u);
    var hi = vec3<u32>(0u);
    for (var a = 0u; a < 3u; a++) {
        let row = rows[a];
        let g = dot(row.xyz, s.point) + row.w;
        let margin = ROUNDING * (6.0 * far + abs(row.w) + reach);
        let min_v = g - reach - margin;
        let max_v = g + reach + margin;
        if (!(max_v >= 0.0 && min_v <= top[a])) {
            return;
        }
        lo[a] = u32(floor(max(min_v, 0.0) / 8.0));
        hi[a] = u32(floor(min(max_v, top[a]) / 8.0));
    }
    for (var bz = lo.z; bz <= hi.z; bz++) {
        for (var by = lo.y; by <= hi.y; by++) {
            for (var bx = lo.x; bx <= hi.x; bx++) {
                let i = brick_index(vec3<u32>(bx, by, bz));
                atomicOr(&local_mark[i >> 5u], 1u << (i & 31u));
            }
        }
    }
}

// Dispatch: (window width / 8, window height / 8, views of the pass), the largest window.
@compute @workgroup_size(8, 8, 1)
fn mark(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    for (var i = li; i < MARK_WORDS; i += 64u) {
        atomicStore(&local_mark[i], 0u);
    }
    workgroupBarrier();
    let j = pc.first + id.z;
    let view_ok = id.z < pc.count && j < tile.size.w && maps[j].size.z != 0u;
    if (view_ok) {
        let w = maps[j].window;
        if (i32(id.x) < w.z && i32(id.y) < w.w) {
            mark_sample(j, w.x + i32(id.x), w.y + i32(id.y));
        }
    }
    workgroupBarrier();
    if (view_ok) {
        for (var i = li; i < tile.bricks.w; i += 64u) {
            let v = atomicLoad(&local_mark[i]);
            if (v != 0u) {
                atomicOr(&marks[j * tile.bricks.w + i], v);
            }
        }
    }
}

struct Sum {
    n: f32,
    w: f32,
    wd: f32,
    nd_min: f32,
    nd_max: f32,
    tol: f32,
    n_min: vec3<f32>,
    n_max: vec3<f32>,
    // The weight and the weighted normal distance of the measurements in each bin.
    bw: array<f32, 10>,
    bwd: array<f32, 10>,
}

// A function variable starts as zeros (WGSL): no measurement.
fn empty_sum() -> Sum {
    var s: Sum;
    return s;
}

fn load_sum(at: u32) -> Sum {
    let base = STATE * at;
    let a = state[base];
    let b = state[base + 1u];
    let c = state[base + 2u];
    var s = empty_sum();
    s.n = c.x;
    s.w = a.x;
    s.wd = a.y;
    s.nd_min = a.z;
    s.nd_max = a.w;
    s.tol = b.x;
    s.n_min = b.yzw;
    s.n_max = c.yzw;
    var h: array<f32, 20>;
    for (var q = 0u; q < 5u; q++) {
        let v = state[base + 3u + q];
        h[4u * q] = v.x;
        h[4u * q + 1u] = v.y;
        h[4u * q + 2u] = v.z;
        h[4u * q + 3u] = v.w;
    }
    for (var i = 0u; i < BINS; i++) {
        s.bw[i] = h[i];
        s.bwd[i] = h[BINS + i];
    }
    return s;
}

fn store_sum(at: u32, s: Sum) {
    let base = STATE * at;
    state[base] = vec4<f32>(s.w, s.wd, s.nd_min, s.nd_max);
    state[base + 1u] = vec4<f32>(s.tol, s.n_min);
    state[base + 2u] = vec4<f32>(s.n, s.n_max);
    var h: array<f32, 20>;
    for (var i = 0u; i < BINS; i++) {
        h[i] = s.bw[i];
        h[BINS + i] = s.bwd[i];
    }
    for (var q = 0u; q < 5u; q++) {
        state[base + 3u + q] = vec4<f32>(h[4u * q], h[4u * q + 1u], h[4u * q + 2u], h[4u * q + 3u]);
    }
}

// The bin of normal distance `nd` in the band [−band, +band] (`Sum::bin`).
fn bin_of(nd: f32, band: f32) -> u32 {
    let k = floor((nd + band) / (2.0 * band) * f32(BINS));
    return u32(clamp(k, 0.0, f32(BINS - 1u)));
}

// The robust value of disagreeing measurements (`Sum::robust_value`): the bin of the weighted
// median, and the weighted mean of the measurements in it and its two neighbours. x: the value,
// y: 1 when there is one.
fn robust_value(s: Sum) -> vec2<f32> {
    var total = 0.0;
    for (var i = 0u; i < BINS; i++) {
        total += s.bw[i];
    }
    if (!(total > 0.0)) {
        return vec2<f32>(0.0, 0.0);
    }
    var cum = 0.0;
    var k = BINS - 1u;
    for (var i = 0u; i < BINS; i++) {
        cum += s.bw[i];
        if (cum >= total / 2.0) {
            k = i;
            break;
        }
    }
    let first = select(k - 1u, 0u, k == 0u);
    let end = min(k + 2u, BINS);
    var w = 0.0;
    var wd = 0.0;
    for (var i = first; i < end; i++) {
        w += s.bw[i];
        wd += s.bwd[i];
    }
    if (!(w > 0.0)) {
        return vec2<f32>(0.0, 0.0);
    }
    return vec2<f32>(wd / w, 1.0);
}

// One measurement of view j for the voxel at offset k (`Accumulator::integrate`).
fn integrate_view(j: u32, k: vec3<f32>, s: ptr<function, Sum>) {
    let mv = maps[j];
    let v = vec3<f32>(dot(mv.r0.xyz, k) + mv.r0.w, dot(mv.r1.xyz, k) + mv.r1.w, dot(mv.r2.xyz, k) + mv.r2.w);
    if (!(v.z > 0.0)) {
        return;
    }
    let px = v.x / v.z;
    let py = v.y / v.z;
    let u = mv.view.w + mv.view.x * px + mv.view.z * py;
    let vv = mv.view2.x + mv.view.y * py;
    let m = map_lookup(j, u, vv);
    if (!m.ok) {
        return;
    }
    let dist = length(v);
    if (!(dist > 0.0)) {
        return;
    }
    let along = length(m.point) - dist;
    if (abs(along) > tile.band.x) {
        return;
    }
    let facing = abs(dot(m.normal, v / dist));
    if (facing < tile.band.y) {
        return;
    }
    // The confidence of the owner pixel (its mark: 0 where not valid, as the CPU's stored
    // confidence there); a rounded −1 at the raster's edge is pixel 0, as the CPU's cast.
    let confidence = map_mark(j, max(map_round(u), 0), max(map_round(vv), 0));
    let support = clamp(f32(max(confidence, 1u) - 1u), 1.0, tile.band.z);
    let weight = support / tile.band.z * facing;
    let nd = dot(m.normal, v - m.point);
    let tv = tile_views[j];
    let normal = vec3<f32>(dot(tv.n0.xyz, m.normal), dot(tv.n1.xyz, m.normal), dot(tv.n2.xyz, m.normal));
    // The compatibility tolerance (`volume::tolerance`): at a depth edge (EDGE_RATIO 3) the edge
    // factor × the spread, else the smooth factor × the sample radius.
    let tol = select(tile.compat.x * m.radius, tile.band.w * m.spread, m.radius > 3.0 * m.spread);
    if ((*s).n == 0.0) {
        (*s).nd_min = nd;
        (*s).nd_max = nd;
        (*s).tol = tol;
        (*s).n_min = normal;
        (*s).n_max = normal;
    } else {
        (*s).nd_min = min((*s).nd_min, nd);
        (*s).nd_max = max((*s).nd_max, nd);
        (*s).tol = min((*s).tol, tol);
        (*s).n_min = min((*s).n_min, normal);
        (*s).n_max = max((*s).n_max, normal);
    }
    let bin = bin_of(nd, tile.band.x);
    (*s).bw[bin] += weight;
    (*s).bwd[bin] += weight * nd;
    (*s).n += 1.0;
    (*s).w += weight;
    (*s).wd += weight * nd;
}

// Dispatch: 8 workgroups per active brick of the pass.
@compute @workgroup_size(64, 1, 1)
fn sums(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x / VOXELS;
    if (e >= pc.count) {
        return;
    }
    let k = id.x % VOXELS;
    let entry = reached[pc.first + e];
    let at = entry.y * VOXELS + k;
    var s = empty_sum();
    if (entry.z == 0u) {
        s = load_sum(at);
    }
    let b = entry.x;
    let brick = vec3<u32>(b % tile.bricks.x, (b / tile.bricks.x) % tile.bricks.y, b / (tile.bricks.x * tile.bricks.y));
    let voxel = brick * 8u + vec3<u32>(k % 8u, (k / 8u) % 8u, k / 64u);
    if (all(voxel < tile.size.xyz)) {
        let kf = vec3<f32>(voxel);
        let word = b >> 5u;
        let bit = 1u << (b & 31u);
        for (var j = 0u; j < tile.size.w; j++) {
            if ((atomicLoad(&marks[j * tile.bricks.w + word]) & bit) == 0u || maps[j].size.z == 0u) {
                continue;
            }
            integrate_view(j, kf, &s);
        }
    }
    store_sum(at, s);
}

const UNKNOWN: u32 = 0u;
const KNOWN: u32 = 1u;
const AMBIGUOUS: u32 = 2u;
const MEASURED: u32 = 0x100u;

// Dispatch: 8 workgroups per slot of the pass.
@compute @workgroup_size(64, 1, 1)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x / VOXELS >= pc.count) {
        return;
    }
    let at = pc.first * VOXELS + id.x;
    let s = load_sum(at);
    var code = UNKNOWN;
    var value = vec2<f32>(0.0, 0.0);
    if (s.n > 0.0) {
        code = MEASURED;
        if (s.w > 0.0) {
            let d = s.n_max - s.n_min;
            let distance_conflict = s.nd_max - s.nd_min > s.tol;
            let normal_conflict = dot(d, d) > tile.reach.w;
            var robust = vec2<f32>(0.0, 0.0);
            if (distance_conflict && !normal_conflict) {
                robust = robust_value(s);
            }
            if (robust.y > 0.0) {
                // Measurements that disagree in distance, with compatible normals: the robust
                // value (pxc-qojm), not ambiguous.
                code = code | KNOWN;
                value = vec2<f32>(robust.x, s.w);
            } else if (distance_conflict || normal_conflict) {
                code = code | AMBIGUOUS;
            } else {
                code = code | KNOWN;
                value = vec2<f32>(s.wd / s.w, s.w);
            }
        }
    }
    out_codes[at] = code;
    out_values[at] = value;
}
