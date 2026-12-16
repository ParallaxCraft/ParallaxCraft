// The dot product of search.wgsl on packed bytes: for a device whose driver has the packed
// integer dot product, one instruction for four byte products. An integer sum, so exact.

@group(0) @binding(1) var<storage, read> q_desc: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> r_desc: array<vec4<u32>>;

// Sixteen bytes of a descriptor, and the parts of one descriptor.
alias Part = vec4<u32>;
const PARTS: u32 = 8u;
// Distances at a time: more at once were slower here (measured, pxc-f246).
const STEP: u32 = 1u;

fn q_part(i: u32) -> Part {
    return q_desc[i];
}

fn r_part(i: u32) -> Part {
    return r_desc[i];
}

// The products of the query descriptor and the STEP descriptors of the tile from `i`.
fn products(q: ptr<function, array<Part, PARTS>>, i: u32) -> vec4<u32> {
    var s = 0u;
    for (var w = 0u; w < PARTS; w = w + 1u) {
        let x = (*q)[w];
        let y = tile[i * PARTS + w];
        s = s + dot4U8Packed(x.x, y.x) + dot4U8Packed(x.y, y.y) + dot4U8Packed(x.z, y.z)
            + dot4U8Packed(x.w, y.w);
    }
    return vec4<u32>(s, 0u, 0u, 0u);
}
