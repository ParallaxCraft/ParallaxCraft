// The drawing buffers of `refilter.wgsl` in one drawing pass (devices with 64-bit atomics): per
// neighbour and reference pixel of the band, a word of the complement of the nearest depth's bits
// (high) and of the first triangle at it (low), so one atomic maximum keeps the nearest depth
// and, of equal depths, the first triangle. The neighbours `1..=half` in the first buffer, the
// others in the second (each at most a binding); the decisions read them as pairs (low, high).
@group(0) @binding(4) var<storage, read_write> drawn_a: array<atomic<u64>>;
@group(0) @binding(5) var<storage, read_write> drawn_b: array<atomic<u64>>;
@group(0) @binding(10) var<storage, read> read_a: array<vec2<u32>>;
@group(0) @binding(11) var<storage, read> read_b: array<vec2<u32>>;

// Pass 0: the nearest depth and the first triangle at it.
fn draw_depth(s: u32, off: u32, bits: u32, mine: u32) {
    let word = (u64(bits) << 32u) | u64(mine);
    if (s <= rd.half) {
        atomicMax(&drawn_a[(s - 1u) * band_pixels() + off], word);
    } else {
        atomicMax(&drawn_b[(s - 1u - rd.half) * band_pixels() + off], word);
    }
}

// No second pass.
fn draw_triangle(s: u32, off: u32, bits: u32, mine: u32) {}

fn drawn_pair(s: u32, off: u32) -> vec2<u32> {
    if (s <= rd.half) {
        return read_a[(s - 1u) * band_pixels() + off];
    }
    return read_b[(s - 1u - rd.half) * band_pixels() + off];
}

fn drawn_bits(s: u32, off: u32) -> u32 {
    return drawn_pair(s, off).y;
}

fn drawn_triangle(s: u32, off: u32) -> u32 {
    return drawn_pair(s, off).x;
}
