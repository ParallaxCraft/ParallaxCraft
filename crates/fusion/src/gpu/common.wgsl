// The dense cloud of C6 on the GPU, the kernel `fusion.points` (parallaxcraft-fusion, gpu/mod.rs;
// plans/speed.md §S4 "C6 dense cloud"): the parts that every entry shares. The CPU made the global
// order before any kernel runs: the samples sorted by cube (then image, then pixel), the cube table
// and the node list in key order, and the place of each node's groups (a prefix sum of the counts
// of `group_count` in node order). No kernel makes an order of its own, and none depends on the
// order of atomic operations (rule 3 of plans/speed.md §S3): the only atomics are sums of counts.
//
// A key packs lattice coordinates below 2^21 into 63 bits, x + 2^21·y + 2^42·z, as (low, high)
// words: its order is the order of the CPU's keys (z, then y, then x).

const NONE: u32 = 0xffffffffu;
const IMAGE_BITS: u32 = 0x0fffffffu;  // an image; a sample keeps its continuous neighbours above it

// A slab holds a range of the node list and the groups and image entries of those nodes; the
// tables hold global indices (node, group, entry, sample), the buffers start at the slab's own.
struct Params {
    tol: vec4<f32>,             // group plane, cos of the group normal angle, least trilinear weight, support radius
    hole: array<vec4<f32>, 3>,  // the hole weight of a sample with 0 to 8 continuous neighbours
    lo: vec4<f32>,              // the work volume in lattice units with its rounding tolerance: lower bound
    hi: vec4<f32>,              // upper bound
    thin: vec4<f32>,            // cos of the thinning normal angle, band, tangent, 0
    cubes: vec4<u32>,           // the cubes of the lattice along x, y and z; the image cap (0: none)
    sizes: vec4<u32>,           // cubes in the table, nodes in the table, 0, 0
    base: vec4<u32>,            // the global index of the slab's first node, group, entry, sample
    origin: vec4<u32>,          // the origin node of the geometry (x, y, z), 0
}

struct Pass {
    first: u32,     // the first item of the pass, in the slab
    count: u32,     // its items
    batch0: u32,    // the first image of the batch (support, colour)
    batch1: u32,    // the end of the batch
}

@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<uniform> pc: Pass;
// Per node of the slab: key (low, high), its first group, its first image entry; one more record
// after the last node holds the ends (thinning reads a node's groups as [first, next first)).
@group(0) @binding(4) var<storage, read> nodes: array<vec4<u32>>;

fn node_of(key: vec2<u32>) -> vec3<u32> {
    return vec3<u32>(key.x & 0x1fffffu, (key.x >> 21u) | ((key.y & 0x3ffu) << 11u), key.y >> 10u);
}

fn key_of(c: vec3<u32>) -> vec2<u32> {
    return vec2<u32>(c.x | (c.y << 21u), (c.y >> 11u) | (c.z << 10u));
}

fn key_before(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}

// The index of the node with key k in the list, or NONE.
fn find_node(k: vec2<u32>) -> u32 {
    var lo = 0u;
    var hi = u.sizes.y;
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (key_before(nodes[mid].xy, k)) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo < u.sizes.y && all(nodes[lo].xy == k)) {
        return lo;
    }
    return NONE;
}
