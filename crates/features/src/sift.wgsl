// The GPU variant of the SIFT detector `c2.features.sift` (parallaxcraft-features, gpu.rs;
// plans/speed.md §S4 "C2 features"). Every entry point does the arithmetic of the CPU kernel
// (sift.rs, grey.rs) in the same order of operations, in f32; where the CPU kernel works in f64
// (the refinement) this one works in f32. Rules (plans/speed.md §S3): no atomics, no sampler
// (texels are read by index), no NaN or infinity with a meaning, every list in a stated order.
//
// One uniform block serves every entry point; the meaning of its fields is given at each entry.
// The binding numbers are unique in the module, so each pipeline's layout holds only what its
// entry point uses.
//
// A masked detection (sparse §5.2 row "Masks"; taint.rs) gives every excluded sample of the start
// image the value of its nearest valid one, and carries the mask beside the levels: one u32 per
// octave pixel, bit 0 set for an excluded sample, bit i (1..3) for one within the margin of
// scale i of an excluded sample (rule 2: the mask is its own channel, never a NaN). `p.mask` = 1
// turns the taint rules on; with 0 no taint is read and the arithmetic is that of the plain
// detector.

struct Params {
    w: u32,
    h: u32,
    ow: u32,
    oh: u32,
    first: u32,
    count: u32,
    a: u32,
    b: u32,
    fa: f32,
    fb: f32,
    fc: f32,
    fd: f32,
    fe: f32,
    ff: f32,
    fg: f32,
    fh: f32,
    mask: u32,
    m1: u32,
    m2: u32,
    m3: u32,
}

// A refined extremum: position and scale index in octave units, D(x̂), the sample point it
// settled at, and whether it settled (`ok` = 1) inside the octave and passed the edge test.
struct Refined {
    x: f32,
    y: f32,
    scale: f32,
    value: f32,
    i: u32,
    ax: u32,
    ay: u32,
    ok: u32,
}

// A key point whose orientations are wanted: position in octave pixels, the Gaussian window
// σ_w, its level (1..3), the rounded centre and the window radius (computed on the CPU, as the
// CPU kernel computes them), and 2 σ_w².
struct OSite {
    xo: f32,
    yo: f32,
    denom: f32,
    level: u32,
    xi: i32,
    yi: i32,
    r: i32,
    pad: u32,
}

// A kept key point whose descriptor is wanted: position, the cell width 3σ (`hw`), the cosine
// and sine of its orientation and the orientation itself, its level, the rounded centre and the
// window radius (all computed on the CPU, as the CPU kernel computes them).
struct DSite {
    xo: f32,
    yo: f32,
    hw: f32,
    cos_t: f32,
    sin_t: f32,
    theta: f32,
    level: u32,
    xi: i32,
    yi: i32,
    radius: i32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src_words: array<u32>;
@group(0) @binding(2) var<storage, read> img_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> img_out: array<f32>;
@group(0) @binding(4) var<storage, read> taps: array<f32>;
@group(0) @binding(10) var<storage, read> lv0: array<f32>;
@group(0) @binding(11) var<storage, read> lv1: array<f32>;
@group(0) @binding(12) var<storage, read> lv2: array<f32>;
@group(0) @binding(13) var<storage, read> lv3: array<f32>;
@group(0) @binding(14) var<storage, read> lv4: array<f32>;
@group(0) @binding(15) var<storage, read> lv5: array<f32>;
@group(0) @binding(16) var<storage, read_write> flags: array<u32>;
@group(0) @binding(17) var<storage, read_write> counts: array<u32>;
@group(0) @binding(18) var<storage, read_write> total: array<u32>;
@group(0) @binding(20) var<storage, read_write> refined: array<Refined>;
@group(0) @binding(21) var<storage, read> osites: array<OSite>;
@group(0) @binding(22) var<storage, read_write> angles: array<u32>;
@group(0) @binding(23) var<storage, read> dsites: array<DSite>;
@group(0) @binding(24) var<storage, read_write> descs: array<u32>;
@group(0) @binding(25) var<storage, read> tin: array<u32>;
@group(0) @binding(26) var<storage, read_write> tout: array<u32>;
@group(0) @binding(27) var<storage, read> taint: array<u32>;
@group(0) @binding(28) var<storage, read_write> shares: array<u32>;

// π and 2π as the CPU kernel's f32 constants (std::f32::consts::PI and 2.0 * PI; the literals
// round to exactly those bits: 0x40490FDB, 0x40C90FDB), and π/2, π/4.
const PI_F: f32 = 3.1415927f;
const TWO_PI: f32 = 6.2831855f;
const HALF_PI: f32 = 1.5707964f;
const QUARTER_PI: f32 = 0.7853982f;

// The orientation bins and the most peaks a histogram of 36 bins can have (a peak is strictly
// above both neighbours, so at most every second bin): the CPU rule, with no cut.
const BINS: u32 = 36u;
const MAX_PEAKS: u32 = 18u;
// One output record of `orient`: the count, then up to 18 angles, then one word of padding.
const ANGLE_WORDS: u32 = 20u;

// Rust's f32::round: half away from zero (WGSL's round goes to even).
fn round_away(v: f32) -> f32 {
    let t = trunc(v);
    if (abs(v - t) >= 0.5) {
        return t + sign(v);
    }
    return t;
}

// atan(x) for x >= 0: the argument reduction to |t| <= tan(π/8) and the odd polynomial of the
// classical single-precision arctangent (a few units in the last place). Written here rather
// than WGSL's atan2, whose stated accuracy (4096 ulp) is far looser than the CPU's libm and
// differs by device.
fn atan_pos(x: f32) -> f32 {
    var base = 0.0;
    var t = x;
    if (x > 2.4142135) {
        base = HALF_PI;
        t = -1.0 / x;
    } else if (x > 0.41421357) {
        base = QUARTER_PI;
        t = (x - 1.0) / (x + 1.0);
    }
    let z = t * t;
    let poly = (((0.0805374449538 * z - 0.138776856032) * z + 0.199777106478) * z - 0.333329491539) * z;
    return base + (poly * t + t);
}

// The angle of a gradient in [0, 2π), as the CPU kernel's angle_of (atan2, then + 2π below 0).
fn angle_of(gx: f32, gy: f32) -> f32 {
    var a = 0.0;
    if (gx == 0.0) {
        if (gy > 0.0) {
            a = HALF_PI;
        } else if (gy < 0.0) {
            a = -HALF_PI;
        }
    } else {
        a = atan_pos(abs(gy) / abs(gx));
        if (gx < 0.0) {
            a = PI_F - a;
        }
        if (gy < 0.0) {
            a = -a;
        }
    }
    if (a < 0.0) {
        a = a + TWO_PI;
    }
    return a;
}

// ---- The start image ----------------------------------------------------------------------

// One sample of the decoded image, as a float scaled to 0..1: `p.b` = 1 for 16-bit samples.
fn sample(i: u32) -> f32 {
    if (p.b == 1u) {
        return f32((src_words[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu) * p.fa;
    }
    return f32((src_words[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu) * p.fa;
}

// The grey value of a source pixel (grey.rs): Rec. 601 weights `fb`, `fc`, `fd` on the first
// three bands, or the first band of a grey image; `p.a` is the band count. `src_words` holds the
// source rows from `p.m1` on (a row band: pxc-f6oz).
fn grey_at(x: u32, y: u32) -> f32 {
    let at = ((y - p.m1) * p.w + x) * p.a;
    if (p.a >= 3u) {
        let r = sample(at);
        let g = sample(at + 1u);
        let b = sample(at + 2u);
        return p.fb * r + p.fc * g + p.fd * b;
    }
    return sample(at);
}

// The grey image (`p.first` = 0, output w × h) or its 2 × 2 mean (`p.first` = 1, output
// ⌊w/2⌋ × ⌊h/2⌋, the halve of sift.rs on the grey image, fused: the full-size grey image is never
// stored). w, h: the source; ow: the output's width; a: bands; b: 16 bit; fa: the sample scale;
// fb, fc, fd: the luma weights. One dispatch writes the output rows m2..oh from the source rows
// m1.. in `src_words` (one row band of the source; the whole source is m1 = m2 = 0).
@compute @workgroup_size(16, 16, 1)
fn grey(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y + p.m2;
    if (x >= p.ow || y >= p.oh) {
        return;
    }
    if (p.first == 0u) {
        img_out[y * p.ow + x] = grey_at(x, y);
    } else {
        let a0 = grey_at(2u * x, 2u * y);
        let a1 = grey_at(2u * x + 1u, 2u * y);
        let b0 = grey_at(2u * x, 2u * y + 1u);
        let b1 = grey_at(2u * x + 1u, 2u * y + 1u);
        img_out[y * p.ow + x] = 0.25 * ((a0 + a1) + (b0 + b1));
    }
}

// The 2 × 2 mean of sift.rs's halve: w × h in, ⌊w/2⌋ × ⌊h/2⌋ out (ow, oh).
@compute @workgroup_size(16, 16, 1)
fn halve(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    if (x >= p.ow || y >= p.oh) {
        return;
    }
    let a = 2u * y * p.w + 2u * x;
    let b = a + p.w;
    img_out[y * p.ow + x] = 0.25 * ((img_in[a] + img_in[a + 1u]) + (img_in[b] + img_in[b + 1u]));
}

// One sample of the row-doubled image of sift.rs's double: column X of source row y.
fn wide(xx: u32, y: u32) -> f32 {
    let row = y * p.w;
    let x = xx >> 1u;
    if ((xx & 1u) == 0u) {
        return img_in[row + x];
    }
    return 0.5 * (img_in[row + x] + img_in[row + x + 1u]);
}

// Double size by linear interpolation (sift.rs's double): (2w − 1) × (2h − 1).
@compute @workgroup_size(16, 16, 1)
fn double_size(@builtin(global_invocation_id) id: vec3<u32>) {
    let xx = id.x;
    let yy = id.y;
    if (xx >= p.ow || yy >= p.oh) {
        return;
    }
    let y = yy >> 1u;
    var v = wide(xx, y);
    if ((yy & 1u) == 1u) {
        v = 0.5 * (v + wide(xx, y + 1u));
    }
    img_out[yy * p.ow + xx] = v;
}

// ---- The scale space ----------------------------------------------------------------------

// The vertical pass of sift.rs's blur: taps `p.first` .. `p.first + 2 p.count` (radius
// p.count), rows replicated at the borders, the sum from 0 in ascending tap order.
@compute @workgroup_size(16, 16, 1)
fn blur_v(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    if (x >= p.w || y >= p.h) {
        return;
    }
    let r = p.count;
    var sum = 0.0;
    for (var t = 0u; t <= 2u * r; t = t + 1u) {
        let sy = min(max(y + t, r) - r, p.h - 1u);
        sum = sum + taps[p.first + t] * img_in[sy * p.w + x];
    }
    img_out[y * p.w + x] = sum;
}

// The horizontal pass of sift.rs's blur, columns replicated.
@compute @workgroup_size(16, 16, 1)
fn blur_h(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    if (x >= p.w || y >= p.h) {
        return;
    }
    let r = p.count;
    let row = y * p.w;
    var sum = 0.0;
    for (var t = 0u; t <= 2u * r; t = t + 1u) {
        let sx = min(max(x + t, r) - r, p.w - 1u);
        sum = sum + taps[p.first + t] * img_in[row + sx];
    }
    img_out[row + x] = sum;
}

// The next octave (sift.rs's downsample): every second pixel, ⌈w/2⌉ × ⌈h/2⌉.
@compute @workgroup_size(16, 16, 1)
fn downsample(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    if (x >= p.ow || y >= p.oh) {
        return;
    }
    img_out[y * p.ow + x] = img_in[2u * y * p.w + 2u * x];
}

// ---- The taint of a masked detection (taint.rs) -------------------------------------------

// Whether pixel (x, y) of the full image is excluded: `src_words` holds the valid bits of the
// mask (ValidMask: rows of `p.count` bytes, bit x % 8 of byte x / 8, 1 valid); outside the grid
// is excluded.
fn excluded_at(x: u32, y: u32) -> bool {
    if (x >= p.w || y >= p.h) {
        return true;
    }
    let i = y * p.count + (x >> 3u);
    let byte = (src_words[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu;
    return ((byte >> (x & 7u)) & 1u) == 0u;
}

// The taint of the start image (sift.rs run_with: Taint::double or Taint::halve k times), 0 or 1
// per pixel into `tout` (bit 0 of the first octave's words): for the reduction k = `p.a` (as
// i32) ≥ 1 a pixel is excluded when any
// pixel of its 2^k × 2^k block is excluded (k halvings, each tainted when any of four is, an odd
// last row or column dropped); for k = 0 the pixel itself; for double size (k = −1) sample
// (x, y) interpolates pixels ⌊x/2⌋..⌈x/2⌉ × ⌊y/2⌋..⌈y/2⌉. w, h: the full image; ow, oh: the start
// image.
@compute @workgroup_size(16, 16, 1)
fn taint_start(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    if (x >= p.ow || y >= p.oh) {
        return;
    }
    let k = bitcast<i32>(p.a);
    var t = false;
    if (k < 0) {
        let x0 = x >> 1u;
        let x1 = (x + 1u) >> 1u;
        let y0 = y >> 1u;
        let y1 = (y + 1u) >> 1u;
        t = excluded_at(x0, y0) || excluded_at(x1, y0) || excluded_at(x0, y1) || excluded_at(x1, y1);
    } else {
        let side = 1u << u32(k);
        for (var dy = 0u; dy < side; dy = dy + 1u) {
            for (var dx = 0u; dx < side; dx = dx + 1u) {
                t = t || excluded_at(x * side + dx, y * side + dy);
            }
        }
    }
    tout[y * p.ow + x] = select(0u, 1u, t);
}

// The nearest valid sample of every sample of the start image (taint.rs nearest), by jump
// flooding: an index per pixel, NONE while no valid sample is known. A valid sample knows itself.
const NONE: u32 = 0xffffffffu;

@compute @workgroup_size(16, 16, 1)
fn flood_start(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.w || id.y >= p.h) {
        return;
    }
    let at = id.y * p.w + id.x;
    tout[at] = select(at, NONE, (tin[at] & 1u) != 0u);
}

// One step of `p.count` samples: an excluded sample takes the nearest of the samples that the
// 3 × 3 samples a step away know, the first in row order on a tie (integers: the CPU's indices).
@compute @workgroup_size(16, 16, 1)
fn flood_step(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    if (x >= p.w || y >= p.h) {
        return;
    }
    let at = y * p.w + x;
    if (tin[at] == at) {
        tout[at] = at;
        return;
    }
    let step = p.count;
    var best = NONE;
    var least = NONE;
    for (var j = 0u; j < 3u; j = j + 1u) {
        // Row y − step, y, y + step (a wrapped index is past the grid).
        let sy = y + j * step - step;
        for (var i = 0u; i < 3u; i = i + 1u) {
            let sx = x + i * step - step;
            if (sx >= p.w || sy >= p.h) {
                continue;
            }
            let known = tin[sy * p.w + sx];
            if (known == NONE) {
                continue;
            }
            let fx = known % p.w;
            let fy = known / p.w;
            let dx = max(fx, x) - min(fx, x);
            let dy = max(fy, y) - min(fy, y);
            let d = dx * dx + dy * dy;
            if (d < least) {
                best = known;
                least = d;
            }
        }
    }
    tout[at] = best;
}

// The fill of the start image in place (taint.rs fill): `tin` the nearest valid samples. Only
// excluded samples are written and only valid ones read.
@compute @workgroup_size(16, 16, 1)
fn fill(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.w || id.y >= p.h) {
        return;
    }
    let at = id.y * p.w + id.x;
    let known = tin[at];
    if (known == NONE) {
        img_out[at] = 0.0;
    } else if (known != at) {
        img_out[at] = img_out[known];
    }
}

// The vertical pass of a dilation (taint.rs dilate: the square of radius r, clamped to the
// grid): bit 0 of `tin` over rows y − r ..= y + r (r = `p.count`), 0 or 1 into `tout`.
@compute @workgroup_size(16, 16, 1)
fn taint_v(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    if (x >= p.w || y >= p.h) {
        return;
    }
    let r = p.count;
    let hi = min(y + r, p.h - 1u);
    var t = 0u;
    for (var sy = max(y, r) - r; sy <= hi; sy = sy + 1u) {
        t = t | (tin[sy * p.w + x] & 1u);
    }
    tout[y * p.w + x] = t;
}

// The horizontal pass: `tin` (0 or 1) over columns x − r ..= x + r into bit `p.b` (1..3) of the
// octave's taint word `tout`, whose bits start clean.
@compute @workgroup_size(16, 16, 1)
fn taint_h(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    if (x >= p.w || y >= p.h) {
        return;
    }
    let r = p.count;
    let row = y * p.w;
    let hi = min(x + r, p.w - 1u);
    var t = 0u;
    for (var sx = max(x, r) - r; sx <= hi; sx = sx + 1u) {
        t = t | tin[row + sx];
    }
    let at = row + x;
    tout[at] = tout[at] | (t << p.b);
}

// The next octave's excluded samples (taint.rs downsample): bit 0 of any sample of each 2 × 2
// block, clamped to the grid. w, h: the octave; ow, oh: the next.
@compute @workgroup_size(16, 16, 1)
fn taint_down(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    if (x >= p.ow || y >= p.oh) {
        return;
    }
    let a = 2u * y * p.w;
    let b = min(2u * y + 1u, p.h - 1u) * p.w;
    let x0 = 2u * x;
    let x1 = min(x0 + 1u, p.w - 1u);
    tout[y * p.ow + x] = (tin[a + x0] | tin[a + x1] | tin[b + x0] | tin[b + x1]) & 1u;
}

// Whether the gradient at a pixel index is invalid, on every level (taint.rs gradient: a sample
// of its stencil, the four ±1 neighbours, is excluded).
fn gradient_tainted(at: u32) -> bool {
    return ((taint[at - 1u] | taint[at + 1u] | taint[at - p.w] | taint[at + p.w]) & 1u) != 0u;
}

// ---- Extrema ------------------------------------------------------------------------------

fn level(l: u32, i: u32) -> f32 {
    switch l {
        case 0u: {
            return lv0[i];
        }
        case 1u: {
            return lv1[i];
        }
        case 2u: {
            return lv2[i];
        }
        case 3u: {
            return lv3[i];
        }
        case 4u: {
            return lv4[i];
        }
        default: {
            return lv5[i];
        }
    }
}

// The difference of Gaussians D_i = L_{i+1} − L_i at a pixel index, as the CPU's dog.
fn dog(i: u32, at: u32) -> f32 {
    return level(i + 1u, at) - level(i, at);
}

// For each interior pixel, a bit for each scale 1..3 at which it is strictly above or below its
// 26 neighbours in the differences of Gaussians (sift.rs's is_extremum, after the pre-test
// |D| ≥ `p.fa` = 0.5 × contrast). Border pixels get 0. w, h: the octave.
@compute @workgroup_size(16, 16, 1)
fn extrema(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    if (x >= p.w || y >= p.h) {
        return;
    }
    let centre = y * p.w + x;
    if (x == 0u || y == 0u || x + 1u >= p.w || y + 1u >= p.h) {
        flags[centre] = 0u;
        return;
    }
    // The 3 × 3 neighbourhood of the five differences D_0 .. D_4.
    var d: array<array<f32, 9>, 5>;
    for (var k = 0u; k < 9u; k = k + 1u) {
        let at = (y + k / 3u - 1u) * p.w + (x + k % 3u - 1u);
        var lower = lv0[at];
        for (var i = 0u; i < 5u; i = i + 1u) {
            let upper = level(i + 1u, at);
            d[i][k] = upper - lower;
            lower = upper;
        }
    }
    var bits = 0u;
    for (var i = 1u; i <= 3u; i = i + 1u) {
        let v = d[i][4];
        if (abs(v) < p.fa) {
            continue;
        }
        let maximum = v > 0.0;
        var ok = true;
        for (var di = 0u; di < 3u; di = di + 1u) {
            for (var k = 0u; k < 9u; k = k + 1u) {
                if (di == 1u && k == 4u) {
                    continue;
                }
                let n = d[i + di - 1u][k];
                if ((maximum && n >= v) || (!maximum && n <= v)) {
                    ok = false;
                }
            }
        }
        if (ok) {
            bits = bits | (1u << (i - 1u));
        }
    }
    // taint.rs near: within the margin of scale i of an excluded sample.
    if (p.mask == 1u && bits != 0u) {
        bits = bits & ~(taint[centre] >> 1u);
    }
    flags[centre] = bits;
}

// The extrema of each scale 1..3 and row: counts[(i − 1) h + y]. One invocation per entry.
@compute @workgroup_size(64, 1, 1)
fn count_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x;
    if (e >= 3u * p.h) {
        return;
    }
    let bit = 1u << (e / p.h);
    let row = (e % p.h) * p.w;
    var n = 0u;
    for (var x = 0u; x < p.w; x = x + 1u) {
        n = n + select(0u, 1u, (flags[row + x] & bit) != 0u);
    }
    counts[e] = n;
}

// The exclusive prefix sum of the counts, in place, in the order scale, row: the offset of each
// row's first candidate in the list. One invocation; total[0] is the count of candidates.
@compute @workgroup_size(1, 1, 1)
fn scan() {
    var sum = 0u;
    for (var e = 0u; e < 3u * p.h; e = e + 1u) {
        let n = counts[e];
        counts[e] = sum;
        sum = sum + n;
    }
    total[0] = sum;
}

// The candidates in the order scale, row, column (the CPU's scan order), as the start of their
// refined records: the scale index and the sample point, not settled (`ok` = 0).
@compute @workgroup_size(64, 1, 1)
fn emit(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x;
    if (e >= 3u * p.h) {
        return;
    }
    let i = e / p.h + 1u;
    let y = e % p.h;
    let bit = 1u << (i - 1u);
    let row = y * p.w;
    var o = counts[e];
    for (var x = 0u; x < p.w; x = x + 1u) {
        if ((flags[row + x] & bit) != 0u) {
            var c: Refined;
            c.i = i;
            c.ax = x;
            c.ay = y;
            c.ok = 0u;
            refined[o] = c;
            o = o + 1u;
        }
    }
}

// ---- Refinement ---------------------------------------------------------------------------

fn dg(i: i32, x: i32, y: i32) -> f32 {
    return dog(u32(i), u32(y) * p.w + u32(x));
}

// sift.rs's solve3 in f32: Gaussian elimination with partial pivoting (the last row of the
// largest magnitude), refused below 1e-12 of the largest entry. `ok` false: no solution.
struct Solved {
    x: vec3<f32>,
    ok: bool,
}

fn solve3(a: mat3x3<f32>, b: vec3<f32>) -> Solved {
    var m: array<array<f32, 4>, 3>;
    var scale = 0.0;
    for (var r = 0u; r < 3u; r = r + 1u) {
        for (var c = 0u; c < 3u; c = c + 1u) {
            m[r][c] = a[r][c];
            scale = max(scale, abs(a[r][c]));
        }
        m[r][3] = b[r];
    }
    var out: Solved;
    out.ok = false;
    if (!(scale > 0.0) || scale > 1.0e30) {
        return out;
    }
    for (var c = 0u; c < 3u; c = c + 1u) {
        var piv = c;
        for (var r = c + 1u; r < 3u; r = r + 1u) {
            if (abs(m[r][c]) >= abs(m[piv][c])) {
                piv = r;
            }
        }
        if (abs(m[piv][c]) <= 1.0e-12 * scale) {
            return out;
        }
        let row = m[piv];
        m[piv] = m[c];
        m[c] = row;
        for (var r = c + 1u; r < 3u; r = r + 1u) {
            let f = m[r][c] / m[c][c];
            for (var k = c; k < 4u; k = k + 1u) {
                m[r][k] = m[r][k] - f * m[c][k];
            }
        }
    }
    var x = vec3<f32>(0.0);
    for (var cc = 0; cc < 3; cc = cc + 1) {
        let c = u32(2 - cc);
        var v = m[c][3];
        for (var k = c + 1u; k < 3u; k = k + 1u) {
            v = v - m[c][k] * x[k];
        }
        x[c] = v / m[c][c];
    }
    // A bound in place of a finiteness test (no infinity carries a meaning).
    out.ok = all(abs(x) < vec3<f32>(1.0e30));
    out.x = x;
    return out;
}

// The quadratic refinement of each candidate (sift.rs's refine, in f32): at most `p.a` steps;
// offsets above 0.5 move the sample point; a point that does not settle (it leaves scales
// 1..`p.b` or the interior, a singular step, or no settling in `p.a` steps) keeps its first
// step's estimate when every offset of that step is at most 1 and it passes the edge test; the
// edge test with r = `p.fa`. A step of a masked detection at a sample point within the margin
// of an excluded sample (taint.rs near) ends the refinement as a point that does not settle
// (sift.rs: the first step's estimate stands). The candidate comes in its own record (`emit`)
// and the result replaces it. Items `p.first` .. of `p.count`.
@compute @workgroup_size(64, 1, 1)
fn refine(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = p.first + id.x;
    if (n >= p.count) {
        return;
    }
    let c = refined[n];
    var i = i32(c.i);
    var x = i32(c.ax);
    var y = i32(c.ay);
    var out: Refined;
    out.ok = 0u;
    // The first step's estimate (`ok` = 1 when it may stand in for a point that does not settle).
    var first: Refined;
    first.ok = 0u;
    let last = i32(p.b);
    let r = p.fa;
    for (var step = 0u; step < p.a; step = step + 1u) {
        if (p.mask == 1u) {
            if (((taint[u32(y) * p.w + u32(x)] >> u32(i)) & 1u) != 0u) {
                break;
            }
        }
        let v = dg(i, x, y);
        let g = vec3<f32>(
            (dg(i, x + 1, y) - dg(i, x - 1, y)) / 2.0,
            (dg(i, x, y + 1) - dg(i, x, y - 1)) / 2.0,
            (dg(i + 1, x, y) - dg(i - 1, x, y)) / 2.0,
        );
        let dxx = dg(i, x + 1, y) + dg(i, x - 1, y) - 2.0 * v;
        let dyy = dg(i, x, y + 1) + dg(i, x, y - 1) - 2.0 * v;
        let dss = dg(i + 1, x, y) + dg(i - 1, x, y) - 2.0 * v;
        let dxy = (dg(i, x + 1, y + 1) - dg(i, x - 1, y + 1) - dg(i, x + 1, y - 1) + dg(i, x - 1, y - 1)) / 4.0;
        let dxs = (dg(i + 1, x + 1, y) - dg(i + 1, x - 1, y) - dg(i - 1, x + 1, y) + dg(i - 1, x - 1, y)) / 4.0;
        let dys = (dg(i + 1, x, y + 1) - dg(i + 1, x, y - 1) - dg(i - 1, x, y + 1) + dg(i - 1, x, y - 1)) / 4.0;
        // Rows of the Hessian (the matrix is symmetric, so columns are rows).
        let hm = mat3x3<f32>(vec3<f32>(dxx, dxy, dxs), vec3<f32>(dxy, dyy, dys), vec3<f32>(dxs, dys, dss));
        let s = solve3(hm, -g);
        if (!s.ok) {
            break;
        }
        let off = s.x;
        let tr = dxx + dyy;
        let det = dxx * dyy - dxy * dxy;
        let edge_passes = det > 0.0 && tr * tr * r < (r + 1.0) * (r + 1.0) * det;
        var estimate: Refined;
        estimate.x = f32(x) + off.x;
        estimate.y = f32(y) + off.y;
        estimate.scale = f32(i) + off.z;
        estimate.value = v + 0.5 * (g.x * off.x + g.y * off.y + g.z * off.z);
        estimate.i = u32(i);
        estimate.ax = u32(x);
        estimate.ay = u32(y);
        estimate.ok = 1u;
        if (all(abs(off) <= vec3<f32>(0.5))) {
            if (edge_passes) {
                out = estimate;
            } else {
                // A settled point that fails the edge test is dropped, with no fallback.
                first.ok = 0u;
            }
            break;
        }
        if (step == 0u && all(abs(off) <= vec3<f32>(1.0)) && edge_passes) {
            first = estimate;
        }
        let ni = f32(i) + round_away(off.z);
        let nx = f32(x) + round_away(off.x);
        let ny = f32(y) + round_away(off.y);
        if (ni < 1.0 || ni > f32(last) || nx < 1.0 || nx + 1.0 >= f32(p.w) || ny < 1.0 || ny + 1.0 >= f32(p.h)) {
            break;
        }
        i = i32(ni);
        x = i32(nx);
        y = i32(ny);
    }
    if (out.ok == 0u && first.ok == 1u) {
        out = first;
    }
    refined[n] = out;
}

// ---- Orientation and descriptor -----------------------------------------------------------

// Levels 1..3 only: the Gaussian level of a key point.
fn gauss(l: u32, i: u32) -> f32 {
    switch l {
        case 1u: {
            return lv1[i];
        }
        case 2u: {
            return lv2[i];
        }
        default: {
            return lv3[i];
        }
    }
}

// The orientations of each site (sift.rs's orientations): the 36-bin histogram of gradient
// angles over the disc of radius `r` (an invalid gradient of a masked detection has weight
// zero), weighted by exp(−d² ÷ 2σ_w²) and the gradient magnitude,
// summed in the CPU's order (rows, then columns); `p.a` circular [1, 1, 1] ÷ 3 smoothings; each
// local peak ≥ `p.fa` × the highest, refined by a parabola, by bin. Output: ANGLE_WORDS words per
// site, the count, then the angles as f32 bits. Items `p.first` .. of `p.count`.
@compute @workgroup_size(64, 1, 1)
fn orient(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = p.first + id.x;
    if (n >= p.count) {
        return;
    }
    let s = osites[n];
    var hist: array<f32, 36>;
    for (var b = 0u; b < BINS; b = b + 1u) {
        hist[b] = 0.0;
    }
    let w = i32(p.w);
    let h = i32(p.h);
    for (var dy = -s.r; dy <= s.r; dy = dy + 1) {
        for (var dx = -s.r; dx <= s.r; dx = dx + 1) {
            if (dx * dx + dy * dy > s.r * s.r) {
                continue;
            }
            let px = s.xi + dx;
            let py = s.yi + dy;
            if (px < 1 || py < 1 || px + 1 >= w || py + 1 >= h) {
                continue;
            }
            let at = u32(py) * p.w + u32(px);
            if (p.mask == 1u && gradient_tainted(at)) {
                continue;
            }
            let gx = gauss(s.level, at + 1u) - gauss(s.level, at - 1u);
            let gy = gauss(s.level, at + p.w) - gauss(s.level, at - p.w);
            let ox = f32(px) - s.xo;
            let oy = f32(py) - s.yo;
            let weight = exp(-(ox * ox + oy * oy) / s.denom);
            let bin = min(u32(angle_of(gx, gy) * f32(BINS) / TWO_PI), BINS - 1u);
            hist[bin] = hist[bin] + weight * sqrt(gx * gx + gy * gy);
        }
    }
    var prev: array<f32, 36>;
    for (var k = 0u; k < p.a; k = k + 1u) {
        prev = hist;
        for (var b = 0u; b < BINS; b = b + 1u) {
            hist[b] = (prev[(b + BINS - 1u) % BINS] + prev[b] + prev[(b + 1u) % BINS]) / 3.0;
        }
    }
    var top = 0.0;
    for (var b = 0u; b < BINS; b = b + 1u) {
        top = max(top, hist[b]);
    }
    let base = n * ANGLE_WORDS;
    var count = 0u;
    if (top > 0.0) {
        for (var b = 0u; b < BINS; b = b + 1u) {
            let l = hist[(b + BINS - 1u) % BINS];
            let c = hist[b];
            let rr = hist[(b + 1u) % BINS];
            if (c > l && c > rr && c >= p.fa * top && count < MAX_PEAKS) {
                let denom = l - 2.0 * c + rr;
                var q = 0.0;
                if (denom != 0.0) {
                    q = 0.5 * (l - rr) / denom;
                }
                var a = (f32(b) + 0.5 + q) * 2.0 * PI_F / f32(BINS);
                if (a >= TWO_PI) {
                    a = a - TWO_PI;
                }
                if (a < 0.0) {
                    a = a + TWO_PI;
                }
                angles[base + 1u + count] = bitcast<u32>(a);
                count = count + 1u;
            }
        }
    }
    angles[base] = count;
}

// The 8-bit RootSIFT descriptor of each kept site (sift.rs's descriptor): 4 × 4 cells of 8
// orientations, trilinear interpolation, Gaussian weight σ = 2 cells, the CPU's order of sums
// (an invalid gradient of a masked detection has weight zero);
// L2 normalisation, clip at `p.fa`, L2 normalisation, L1 normalisation and square root, then
// round(`p.fb` v) capped at 255. Output: 32 words (128 bytes, little-endian) per site. Items
// `p.first` .. of `p.count`.
@compute @workgroup_size(64, 1, 1)
fn describe(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = p.first + id.x;
    if (n >= p.count) {
        return;
    }
    let s = dsites[n];
    var hist: array<f32, 128>;
    for (var k = 0u; k < 128u; k = k + 1u) {
        hist[k] = 0.0;
    }
    let w = i32(p.w);
    let h = i32(p.h);
    // The weight's 2σ² with σ = d ÷ 2 = 2 cells.
    let weight_denom = 2.0 * 2.0 * 2.0;
    for (var dy = -s.radius; dy <= s.radius; dy = dy + 1) {
        for (var dx = -s.radius; dx <= s.radius; dx = dx + 1) {
            let px = s.xi + dx;
            let py = s.yi + dy;
            if (px < 1 || py < 1 || px + 1 >= w || py + 1 >= h) {
                continue;
            }
            let ox = f32(px) - s.xo;
            let oy = f32(py) - s.yo;
            let rx = (s.cos_t * ox + s.sin_t * oy) / s.hw;
            let ry = (-s.sin_t * ox + s.cos_t * oy) / s.hw;
            let rbin = ry + 4.0 / 2.0 - 0.5;
            let cbin = rx + 4.0 / 2.0 - 0.5;
            if (rbin <= -1.0 || rbin >= 4.0 || cbin <= -1.0 || cbin >= 4.0) {
                continue;
            }
            let at = u32(py) * p.w + u32(px);
            if (p.mask == 1u && gradient_tainted(at)) {
                continue;
            }
            let gx = gauss(s.level, at + 1u) - gauss(s.level, at - 1u);
            let gy = gauss(s.level, at + p.w) - gauss(s.level, at - p.w);
            let magnitude = sqrt(gx * gx + gy * gy);
            var angle = angle_of(gx, gy) - s.theta;
            if (angle < 0.0) {
                angle = angle + TWO_PI;
            }
            if (angle >= TWO_PI) {
                angle = angle - TWO_PI;
            }
            let obin = angle * 8.0 / TWO_PI;
            let weight = exp(-(rx * rx + ry * ry) / weight_denom);
            let v = magnitude * weight;
            let r0 = floor(rbin);
            let c0 = floor(cbin);
            let o0 = floor(obin);
            let fr = rbin - r0;
            let fc = cbin - c0;
            let fo = obin - o0;
            for (var dr = 0; dr < 2; dr = dr + 1) {
                let ri = r0 + f32(dr);
                let wr = select(1.0 - fr, fr, dr == 1);
                if (ri < 0.0 || ri >= 4.0) {
                    continue;
                }
                for (var dc = 0; dc < 2; dc = dc + 1) {
                    let ci = c0 + f32(dc);
                    let wc = select(1.0 - fc, fc, dc == 1);
                    if (ci < 0.0 || ci >= 4.0) {
                        continue;
                    }
                    for (var dor = 0; dor < 2; dor = dor + 1) {
                        let oi = o0 + f32(dor);
                        let wo = select(1.0 - fo, fo, dor == 1);
                        let ob = u32(oi) % 8u;
                        let idx = (u32(ri) * 4u + u32(ci)) * 8u + ob;
                        hist[idx] = hist[idx] + v * wr * wc * wo;
                    }
                }
            }
        }
    }
    var norm = 0.0;
    for (var k = 0u; k < 128u; k = k + 1u) {
        norm = norm + hist[k] * hist[k];
    }
    norm = sqrt(norm);
    if (norm > 0.0) {
        for (var k = 0u; k < 128u; k = k + 1u) {
            hist[k] = min(hist[k] / norm, p.fa);
        }
        var norm2 = 0.0;
        for (var k = 0u; k < 128u; k = k + 1u) {
            norm2 = norm2 + hist[k] * hist[k];
        }
        norm2 = sqrt(norm2);
        if (norm2 > 0.0) {
            for (var k = 0u; k < 128u; k = k + 1u) {
                hist[k] = hist[k] / norm2;
            }
        }
    }
    var l1 = 0.0;
    for (var k = 0u; k < 128u; k = k + 1u) {
        l1 = l1 + hist[k];
    }
    let base = n * 32u;
    for (var word = 0u; word < 32u; word = word + 1u) {
        var packed = 0u;
        if (l1 > 0.0) {
            for (var j = 0u; j < 4u; j = j + 1u) {
                let q = min(round_away(sqrt(hist[word * 4u + j] / l1) * p.fb), 255.0);
                packed = packed | (u32(q) << (8u * j));
            }
        }
        descs[base + word] = packed;
    }
}

// The descriptor support of each site of a masked detection (sift.rs's descriptor, its Support):
// the samples inside the rotated window of `describe` and of those the invalid gradients, as two
// words per site into `shares`. The share test (sift.rs MAX_INVALID_SUPPORT) runs on the CPU
// before the limit, so the limit is filled from valid key points. Items `p.first` .. of
// `p.count`.
@compute @workgroup_size(64, 1, 1)
fn support(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = p.first + id.x;
    if (n >= p.count) {
        return;
    }
    let s = dsites[n];
    let w = i32(p.w);
    let h = i32(p.h);
    var samples = 0u;
    var invalid = 0u;
    for (var dy = -s.radius; dy <= s.radius; dy = dy + 1) {
        for (var dx = -s.radius; dx <= s.radius; dx = dx + 1) {
            let px = s.xi + dx;
            let py = s.yi + dy;
            if (px < 1 || py < 1 || px + 1 >= w || py + 1 >= h) {
                continue;
            }
            let ox = f32(px) - s.xo;
            let oy = f32(py) - s.yo;
            let rx = (s.cos_t * ox + s.sin_t * oy) / s.hw;
            let ry = (-s.sin_t * ox + s.cos_t * oy) / s.hw;
            let rbin = ry + 4.0 / 2.0 - 0.5;
            let cbin = rx + 4.0 / 2.0 - 0.5;
            if (rbin <= -1.0 || rbin >= 4.0 || cbin <= -1.0 || cbin >= 4.0) {
                continue;
            }
            samples = samples + 1u;
            if (gradient_tainted(u32(py) * p.w + u32(px))) {
                invalid = invalid + 1u;
            }
        }
    }
    shares[2u * n] = samples;
    shares[2u * n + 1u] = invalid;
}
