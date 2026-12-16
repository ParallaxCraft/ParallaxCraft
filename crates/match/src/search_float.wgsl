// The dot product of search.wgsl in f32 over byte values, for a device without a packed integer
// dot product: four multiply-adds for each vec4, where unpacking into integer sums costs an
// extraction and a multiply-add for each byte.
//
// Exact: every product is an integer of at most 255^2 and every partial sum an integer of at
// most 128 * 255^2 = 8,323,200 < 2^24, so each f32 addition and multiplication has an exact
// result that f32 represents. WGSL rounds these operations correctly, so the sum is the exact
// integer in any order of additions and with or without fused multiply-add.

@group(0) @binding(1) var<storage, read> q_desc: array<u32>;
@group(0) @binding(3) var<storage, read> r_desc: array<u32>;

// Four bytes of a descriptor, unpacked once, and the parts of one descriptor.
alias Part = vec4<f32>;
const PARTS: u32 = 32u;
// Distances at a time: four independent sums for each invocation.
const STEP: u32 = 4u;

fn bytes(w: u32) -> vec4<f32> {
    return vec4<f32>(f32(w & 0xffu), f32((w >> 8u) & 0xffu), f32((w >> 16u) & 0xffu), f32(w >> 24u));
}

fn q_part(i: u32) -> Part {
    return bytes(q_desc[i]);
}

fn r_part(i: u32) -> Part {
    return bytes(r_desc[i]);
}

// The products of the query descriptor and the STEP descriptors of the tile from `i`.
fn products(q: ptr<function, array<Part, PARTS>>, i: u32) -> vec4<u32> {
    var s = vec4<f32>();
    for (var w = 0u; w < PARTS; w = w + 1u) {
        let x = (*q)[w];
        s.x = s.x + dot(x, tile[i * PARTS + w]);
        s.y = s.y + dot(x, tile[(i + 1u) * PARTS + w]);
        s.z = s.z + dot(x, tile[(i + 2u) * PARTS + w]);
        s.w = s.w + dot(x, tile[(i + 3u) * PARTS + w]);
    }
    return vec4<u32>(s);
}
