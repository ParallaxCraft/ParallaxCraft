// The exact top-two search of C2, one direction (parallaxcraft-match, search_gpu.rs; plans/speed.md
// §S4 "C2 descriptor matching"; plans/fv/sparse.md §5.4).
//
// A workgroup takes 64 query key points and one chunk of the key points of the other image (the
// reference side); each invocation streams the chunk tile by tile through workgroup memory and
// keeps, for its query key point, the best two distinct reference locations of the chunk by
// (distance, location id), each with its lowest reference key point of that distance: the rule
// of `search::Top2::update` with the query key point fixed. `join` then merges the lists of
// all chunks of a query key point into one, and the host those of all key points of one location
// (search_gpu.rs). Chunks give the device enough invocations.
//
// The distance is |q|^2 + |r|^2 - 2 q.r with the norms from the host. No full distance matrix
// is stored. The dot product comes from the text before this one, search_packed.wgsl or
// search_float.wgsl: the parts of a descriptor as they lie in workgroup memory (Part, PARTS),
// and the exact products of one with STEP others (products).

struct Params {
    // Query and reference key points.
    nq: u32,
    nr: u32,
    // The first query key point of this pass and the number this pass covers.
    row0: u32,
    rows: u32,
    // Reference key points per chunk (a multiple of TILE), and chunks.
    chunk: u32,
    chunks: u32,
    pad0: u32,
    pad1: u32,
}

// Query key points per workgroup.
const GROUP: u32 = 64u;
// Reference key points per tile: at most 8 KiB of descriptors in workgroup memory.
const TILE: u32 = 16u;
const TILE_PARTS: u32 = TILE * PARTS;
const EMPTY: u32 = 0xffffffffu;

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(2) var<storage, read> q_norm: array<u32>;
@group(0) @binding(4) var<storage, read> r_norm: array<u32>;
@group(0) @binding(5) var<storage, read> r_loc: array<u32>;
// Six words per query key point and chunk: best distance, location, reference key point; the
// same of the second location. Query-major: (row * chunks + chunk) * 6.
@group(0) @binding(6) var<storage, read_write> top: array<u32>;
// The same six words per query key point, over all chunks.
@group(0) @binding(7) var<storage, read_write> joined: array<u32>;

var<workgroup> tile: array<Part, TILE_PARTS>;
var<workgroup> tile_norm: array<u32, TILE>;

struct Top {
    bd: u32,
    bl: u32,
    bj: u32,
    sd: u32,
    sl: u32,
    sj: u32,
}

// `search::Top2::update` for one query key point: (d, l) ranks the locations, and within a
// location the lower reference key point wins a tie of distance.
fn update(t: ptr<function, Top>, d: u32, l: u32, j: u32) {
    if (d > (*t).sd) {
        return;
    }
    if (l == (*t).bl) {
        if (d < (*t).bd || (d == (*t).bd && j < (*t).bj)) {
            (*t).bd = d;
            (*t).bj = j;
        }
        return;
    }
    if (l == (*t).sl) {
        if (d < (*t).sd || (d == (*t).sd && j < (*t).sj)) {
            (*t).sd = d;
            (*t).sj = j;
        }
        if ((*t).sd < (*t).bd || ((*t).sd == (*t).bd && (*t).sl < (*t).bl)) {
            let bd = (*t).bd;
            let bl = (*t).bl;
            let bj = (*t).bj;
            (*t).bd = (*t).sd;
            (*t).bl = (*t).sl;
            (*t).bj = (*t).sj;
            (*t).sd = bd;
            (*t).sl = bl;
            (*t).sj = bj;
        }
        return;
    }
    if (d < (*t).bd || (d == (*t).bd && l < (*t).bl)) {
        (*t).sd = (*t).bd;
        (*t).sl = (*t).bl;
        (*t).sj = (*t).bj;
        (*t).bd = d;
        (*t).bl = l;
        (*t).bj = j;
    } else if (d < (*t).sd || (d == (*t).sd && l < (*t).sl)) {
        (*t).sd = d;
        (*t).sl = l;
        (*t).sj = j;
    }
}

@compute @workgroup_size(64, 1, 1)
fn top2(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let k = wg.x * GROUP + li;
    let row = p.row0 + k;
    let live = k < p.rows && row < p.nq;
    let c = wg.y;
    let r0 = c * p.chunk;
    let r1 = min(r0 + p.chunk, p.nr);
    var q: array<Part, PARTS>;
    var nq = 0u;
    if (live) {
        for (var w = 0u; w < PARTS; w = w + 1u) {
            q[w] = q_part(row * PARTS + w);
        }
        nq = q_norm[row];
    }
    var t = Top(EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY);
    // Every invocation takes part in each tile's loads and barriers (uniform control flow).
    for (var t0 = r0; t0 < r1; t0 = t0 + TILE) {
        for (var e = li; e < TILE_PARTS; e = e + GROUP) {
            if (t0 + e / PARTS < r1) {
                tile[e] = r_part(t0 * PARTS + e);
            }
        }
        if (li < TILE && t0 + li < r1) {
            tile_norm[li] = r_norm[t0 + li];
        }
        workgroupBarrier();
        if (live) {
            let n = min(TILE, r1 - t0);
            // Four distances at a time: four independent sums. A tile entry past the chunk
            // holds old values; its distance is computed and never used.
            // A tile entry past the chunk holds old values; its product is never used.
            for (var i = 0u; i < n; i = i + STEP) {
                let s = products(&q, i);
                let m = min(STEP, n - i);
                for (var u = 0u; u < m; u = u + 1u) {
                    let d = nq + tile_norm[i + u] - 2u * s[u];
                    if (d <= t.sd) {
                        update(&t, d, r_loc[t0 + i + u], t0 + i + u);
                    }
                }
            }
        }
        workgroupBarrier();
    }
    if (live && r0 < r1) {
        let o = (row * p.chunks + c) * 6u;
        top[o] = t.bd;
        top[o + 1u] = t.bl;
        top[o + 2u] = t.bj;
        top[o + 3u] = t.sd;
        top[o + 4u] = t.sl;
        top[o + 5u] = t.sj;
    }
}

// The lists of all chunks of each query key point of the pass as one. The best two distinct
// locations of a stream do not depend on its order, and the list of a chunk holds every entry of
// the chunk that can be among them (search_gpu.rs), so this is the top two of the whole image.
@compute @workgroup_size(64, 1, 1)
fn join(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let k = wg.x * GROUP + li;
    let row = p.row0 + k;
    if (k >= p.rows || row >= p.nq) {
        return;
    }
    var t = Top(EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY);
    for (var c = 0u; c < p.chunks; c = c + 1u) {
        let o = (row * p.chunks + c) * 6u;
        if (top[o + 1u] != EMPTY) {
            update(&t, top[o], top[o + 1u], top[o + 2u]);
        }
        if (top[o + 4u] != EMPTY) {
            update(&t, top[o + 3u], top[o + 4u], top[o + 5u]);
        }
    }
    let o = row * 6u;
    joined[o] = t.bd;
    joined[o + 1u] = t.bl;
    joined[o + 2u] = t.bj;
    joined[o + 3u] = t.sd;
    joined[o + 4u] = t.sl;
    joined[o + 5u] = t.sj;
}
