// `fusion.support`, `fusion.thin` and `fusion.colour` (gpu/mod.rs): steps 3 to 5 of
// `fusion.cpu_points` over the groups of one slab, one invocation per group (j: the group's
// place in the slab). maps.wgsl comes before this file (bind group 1: the depth maps of one batch
// of images).

const SUPPORTED: u32 = 0x80000000u;   // an entry's flag: its image supports the group

// Per group: its offset from the node, its weight; its unit normal (lattice axes); node, first
// entry, images (global), support; per entry: image | SUPPORTED. Per group the thinning marks: two
// words of the states of its rounds (fusion.thin).
@group(0) @binding(7) var<storage, read_write> gpos: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> gnorm: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> ginfo: array<vec4<u32>>;
@group(0) @binding(10) var<storage, read_write> entries: array<u32>;
@group(0) @binding(12) var<storage, read_write> marks: array<vec2<u32>>;

// A map or a photo of the batch: lattice offsets from the origin to its view frame
// (A·q + c), and lattice directions to it (B).
struct Frame {
    a0: vec4<f32>,  // the rows of A; w: c
    a1: vec4<f32>,
    a2: vec4<f32>,
    b0: vec4<f32>,  // the rows of B
    b1: vec4<f32>,
    b2: vec4<f32>,
}

fn to_frame(f: Frame, q: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(f.a0.xyz, q) + f.a0.w, dot(f.a1.xyz, q) + f.a1.w, dot(f.a2.xyz, q) + f.a2.w);
}

fn dir_to_frame(f: Frame, n: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(f.b0.xyz, n), dot(f.b1.xyz, n), dot(f.b2.xyz, n));
}

// The lattice node of a group.
fn group_node(j: u32) -> vec3<u32> {
    return node_of(nodes[ginfo[j].x - u.base.x].xy);
}

// The group's point relative to the origin of the device geometry (the middle node of the
// lattice, the same for every slab).
fn group_point(j: u32) -> vec3<f32> {
    return vec3<f32>(vec3<i32>(group_node(j)) - vec3<i32>(u.origin.xyz)) + gpos[j].xyz;
}

// ---- fusion.support ---------------------------------------------------------------------------

@group(0) @binding(11) var<storage, read> xf: array<Frame>;

// Each image of a group that is in the batch, at the group's point and normal: the local-plane
// lookup and the geometric evidence test with the radius of the cloud (maps.wgsl), in the frame
// of the image's one view. The count sums over the batches.
@compute @workgroup_size(64)
fn support(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= pc.count) {
        return;
    }
    let j = pc.first + id.x;
    let info = ginfo[j];
    let q = group_point(j);
    let n = gnorm[j].xyz;
    var count = info.w;
    for (var e = info.y - u.base.z; e < info.y - u.base.z + info.z; e++) {
        let image = entries[e] & IMAGE_BITS;
        if (image < pc.batch0 || image >= pc.batch1) {
            continue;
        }
        let m = image - pc.batch0;
        let f = xf[m];
        let ev = map_evidence(m, to_frame(f, q), dir_to_frame(f, n), u.tol.w);
        if (ev.kind == AGREE && ev.normal_ok) {
            entries[e] = entries[e] | SUPPORTED;
            count++;
        }
    }
    ginfo[j].w = count;
}

// ---- fusion.thin ------------------------------------------------------------------------------

fn alive(j: u32) -> bool {
    return ginfo[j].w > 0u;
}

// The thinning priority (`cloud::before`): support count (saturated as the CPU's u8), weight,
// then the lower group.
fn before(a: u32, b: u32) -> bool {
    let sa = min(ginfo[a].w, 255u);
    let sb = min(ginfo[b].w, 255u);
    if (sa != sb) {
        return sa > sb;
    }
    let wa = gpos[a].w;
    let wb = gpos[b].w;
    if (wa != wb) {
        return wa > wb;
    }
    return a < b;
}

// The symmetric thinning test (`cloud::compatible`).
fn compatible(a: u32, b: u32) -> bool {
    let na = gnorm[a].xyz;
    let nb = gnorm[b].xyz;
    if (dot(na, nb) < u.thin.x) {
        return false;
    }
    let d = vec3<f32>(vec3<i32>(group_node(b)) - vec3<i32>(group_node(a))) + (gpos[b].xyz - gpos[a].xyz);
    if (abs(dot(na, d)) > u.thin.y || abs(dot(nb, d)) > u.thin.y) {
        return false;
    }
    let s = na + nb;
    if (!(length(s) > 1e-12)) {
        return false;
    }
    let m = normalize(s);
    return length(d - m * dot(m, d)) <= u.thin.z;
}

// The thinning states (`cloud::THIN_*`), 2 bits a round: bits 2(r - 1) of a word hold the state after
// round r. Round r reads the word r - 1 wrote and writes the other, so no invocation reads a word
// that another writes in the same pass: the word of round r (r & 1) holds rounds 1 to r. The layer
// below a slab comes from the host with its last state in both words.
const THIN_UNDECIDED: u32 = 0u;
const THIN_KEPT: u32 = 1u;
const THIN_REMOVED: u32 = 2u;

// The state of group j after round r (0: before the first round: removed outside its node's own
// cell, `cloud::own_cell`).
fn thin_state(j: u32, r: u32) -> u32 {
    if (!alive(j)) {
        return THIN_REMOVED;
    }
    if (r == 0u) {
        return select(THIN_REMOVED, THIN_UNDECIDED, all(abs(gpos[j].xyz) <= vec3<f32>(0.5)));
    }
    return (marks[j][r & 1u] >> (2u * (r - 1u))) & 3u;
}

// The state of an undecided group j after the round that follows round q (`cloud::thin_round`):
// removed when a compatible group of higher priority of the 27 nodes around is kept after round
// q, kept when every one is removed, undecided otherwise.
fn thin_decide(j: u32, q: u32) -> u32 {
    var open = false;
    let nd = vec3<i32>(group_node(j));
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let m = nd + vec3<i32>(dx, dy, dz);
                if (any(m < vec3<i32>(0))) {
                    continue;
                }
                let k = find_node(key_of(vec3<u32>(m)));
                if (k == NONE) {
                    continue;
                }
                for (var o = nodes[k].z - u.base.y; o < nodes[k + 1u].z - u.base.y; o++) {
                    if (o == j || !alive(o) || !before(o, j) || !compatible(j, o)) {
                        continue;
                    }
                    let st = thin_state(o, q);
                    if (st == THIN_KEPT) {
                        return THIN_REMOVED;
                    }
                    open = open || st == THIN_UNDECIDED;
                }
            }
        }
    }
    return select(THIN_KEPT, THIN_UNDECIDED, open);
}

// Round r (pc.batch0, 1 first) of the thinning (`cloud::thin`).
@compute @workgroup_size(64)
fn thin_round(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= pc.count) {
        return;
    }
    let j = pc.first + id.x;
    let r = pc.batch0;
    var s = thin_state(j, r - 1u);
    if (s == THIN_UNDECIDED) {
        s = thin_decide(j, r - 1u);
    }
    let earlier = select(marks[j][(r - 1u) & 1u], 0u, r == 1u);
    marks[j][r & 1u] = earlier | (s << (2u * (r - 1u)));
}

// ---- fusion.colour ----------------------------------------------------------------------------

// A photo of the batch: its frame (lattice to camera), the lens of the camera at the depth-map
// level (`FrameCamera::project`), its layer in the colour array.
struct Photo {
    frame: Frame,
    lens: vec4<f32>,    // f + b1, b2, f, the valid radius squared
    pp: vec4<f32>,      // the principal point (pixels); the width and height of the camera
    k: vec4<f32>,       // k1 to k4
    p: vec4<f32>,       // p1 to p4
    layer: vec4<u32>,   // the layer of the colour array; the width and height of the photo; 0
    crop: vec4<u32>,    // the part of the photo its layer holds: first column and row, width, height
}

@group(0) @binding(13) var<storage, read> photos: array<Photo>;
@group(0) @binding(14) var<storage, read_write> sums: array<vec4<f32>>;
// Linear RGB, f32 bits (rule 4 of plans/speed.md §S3: texel loads, no sampler).
@group(0) @binding(15) var colours: texture_2d_array<u32>;

// A pixel of the photo, clamped to the photo, read from the part its layer holds (clamped to it:
// the part holds every pixel the reads of the batch take, `ColourImage::sample`).
fn texel(layer: u32, w: i32, h: i32, crop: vec4<u32>, x: i32, y: i32) -> vec3<f32> {
    let cx = clamp(clamp(x, 0, w - 1) - i32(crop.x), 0, i32(crop.z) - 1);
    let cy = clamp(clamp(y, 0, h - 1) - i32(crop.y), 0, i32(crop.w) - 1);
    let t = textureLoad(colours, vec2<i32>(cx, cy), i32(layer), 0);
    return vec3<f32>(bitcast<f32>(t.x), bitcast<f32>(t.y), bitcast<f32>(t.z));
}

// The colour terms of a kept group from each image of the batch that supports it, in image order
// (the batches come in image order too): the facing weight, the lens projection, the bilinear read
// in linear light (`ColourImage::sample`).
@compute @workgroup_size(64)
fn colour(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= pc.count) {
        return;
    }
    let j = pc.first + id.x;
    if (marks[j].y == 0u) {
        return;
    }
    let info = ginfo[j];
    let q = group_point(j);
    let n = gnorm[j].xyz;
    var sum = sums[j];
    for (var e = info.y - u.base.z; e < info.y - u.base.z + info.z; e++) {
        let word = entries[e];
        let image = word & IMAGE_BITS;
        if ((word & SUPPORTED) == 0u || image < pc.batch0 || image >= pc.batch1) {
            continue;
        }
        let ph = photos[image - pc.batch0];
        let x = to_frame(ph.frame, q);
        let len = length(x);
        if (!(len > 1e-12)) {
            continue;
        }
        let facing = -dot(dir_to_frame(ph.frame, n), x) / len;
        if (!(facing > 0.0) || !(x.z > 0.0)) {
            continue;
        }
        let px = x.x / x.z;
        let py = x.y / x.z;
        let r2 = px * px + py * py;
        if (r2 > ph.lens.w) {
            continue;
        }
        let radial = 1.0 + r2 * (ph.k.x + r2 * (ph.k.y + r2 * (ph.k.z + r2 * ph.k.w)));
        let tangential = 1.0 + r2 * (ph.p.z + r2 * ph.p.w);
        let tx = ph.p.x * (r2 + 2.0 * px * px) + 2.0 * ph.p.y * px * py;
        let ty = ph.p.y * (r2 + 2.0 * py * py) + 2.0 * ph.p.x * px * py;
        let xd = px * radial + tangential * tx;
        let yd = py * radial + tangential * ty;
        let pu = ph.pp.x + xd * ph.lens.x + yd * ph.lens.y;
        let pv = ph.pp.y + yd * ph.lens.z;
        if (!(pu >= -0.5 && pv >= -0.5 && pu < ph.pp.z - 0.5 && pv < ph.pp.w - 0.5)) {
            continue;
        }
        let w = i32(ph.layer.y);
        let h = i32(ph.layer.z);
        if (!(pu < f32(w) - 0.5 && pv < f32(h) - 0.5)) {
            continue;
        }
        let x0 = floor(pu);
        let y0 = floor(pv);
        let fx = pu - x0;
        let fy = pv - y0;
        let ix = i32(x0);
        let iy = i32(y0);
        let rgb = (1.0 - fx) * (1.0 - fy) * texel(ph.layer.x, w, h, ph.crop, ix, iy)
            + fx * (1.0 - fy) * texel(ph.layer.x, w, h, ph.crop, ix + 1, iy)
            + (1.0 - fx) * fy * texel(ph.layer.x, w, h, ph.crop, ix, iy + 1)
            + fx * fy * texel(ph.layer.x, w, h, ph.crop, ix + 1, iy + 1);
        sum += vec4<f32>(facing * rgb, facing);
    }
    sums[j] = sum;
}
