// The drawing buffers of `refilter.wgsl` in two drawing passes (devices without 64-bit atomics):
// per neighbour and reference pixel of the band, the complement of the nearest depth's bits (0:
// none), then the complement of the first triangle at it (4 × its quad's first pixel + its number
// in the quad).
@group(0) @binding(4) var<storage, read_write> dz: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> tri: array<atomic<u32>>;

// The place of pixel `off` of the band of drawn neighbour `s` (1..).
fn drawn_place(s: u32, off: u32) -> u32 {
    return (s - 1u) * band_pixels() + off;
}

// Pass 0: the nearest depth.
fn draw_depth(s: u32, off: u32, bits: u32, mine: u32) {
    atomicMax(&dz[drawn_place(s, off)], bits);
}

// Pass 1: the first triangle at the nearest depth.
fn draw_triangle(s: u32, off: u32, bits: u32, mine: u32) {
    let at = drawn_place(s, off);
    if (atomicLoad(&dz[at]) == bits) {
        atomicMax(&tri[at], mine);
    }
}

fn drawn_bits(s: u32, off: u32) -> u32 {
    return atomicLoad(&dz[drawn_place(s, off)]);
}

fn drawn_triangle(s: u32, off: u32) -> u32 {
    return atomicLoad(&tri[drawn_place(s, off)]);
}
