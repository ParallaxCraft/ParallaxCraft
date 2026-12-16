// The 2 x 2 mean reduction of one band with its validity mask (parallaxcraft-gpu, reduce.rs).
// The same rule and the same order of additions as the CPU kernel `reduce::cpu`:
// an output pixel is the mean of its four source pixels (0,0), (1,0), (0,1), (1,1), summed in
// that order from 0 and scaled by 0.25; it is valid only when all four are inside the image and
// valid. An invalid output holds 0. The mask is its own buffer (no NaN carries a meaning).

struct Params {
    w: u32,
    h: u32,
    rw: u32,
    rh: u32,
    // The first output row of this pass and the number of rows it covers.
    row0: u32,
    rows: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> grey: array<f32>;
@group(0) @binding(2) var<storage, read> mask: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_grey: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_mask: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn reduce(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = p.row0 + id.y;
    if (x >= p.rw || id.y >= p.rows || y >= p.rh) {
        return;
    }
    var sum = 0.0;
    var ok = true;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let sx = 2u * x + (k & 1u);
        let sy = 2u * y + (k >> 1u);
        let cx = min(sx, p.w - 1u);
        let cy = min(sy, p.h - 1u);
        let i = cy * p.w + cx;
        ok = ok && mask[i] != 0u && sx < p.w && sy < p.h;
        sum = sum + grey[i];
    }
    let o = y * p.rw + x;
    if (ok) {
        out_grey[o] = sum * 0.25;
        out_mask[o] = 1u;
    } else {
        out_grey[o] = 0.0;
        out_mask[o] = 0u;
    }
}
