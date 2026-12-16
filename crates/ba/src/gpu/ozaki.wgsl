// The double-precision product C = A Bᵀ from exact 8-bit residue products (parallaxcraft-ba,
// ozaki.rs; pxc-8qf8). Integers only (plans/speed.md §S3 rule 1); every value is exact up to the
// one rounding to f64 at the end, so the bits are the CPU function `ozaki::product_scaled`'s.
//
// `residues`: the rows of a matrix of scaled integers (i64 as two u32, least significant first)
// to 16 planes of signed 8-bit residues, four to a word: plane t, row r, word w at
// (t · rows + r) · words + w; entries past k are zero.
//
// `product`: per tile of 64 × 64 outputs, for each modulus the exact 32-bit sums of the packed
// dot products of the residue rows, reduced modulo the modulus and added into the Chinese
// remainder sum (128 bits in four limbs, reduced modulo M after each term); then the signed
// value times 2^-(ea + eb), rounded once to the nearest f64 (ties to even; zero below the normal
// range, infinite past it), written as two u32 (low, high).

struct Params {
    // product: the rows of A and B, the first row of A of this pass (C has m rows).
    m: u32,
    n: u32,
    // Words of a plane row (a multiple of KC).
    words: u32,
    row0: u32,
    // residues: the rows and the entries per row of the input.
    rows: u32,
    k: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
// Per modulus: m, (M/m)⁻¹ mod m, 2^32 mod m, 0, then M/m in four limbs; then M and (M-1)/2.
@group(0) @binding(1) var<storage, read> crt: array<u32>;
@group(0) @binding(2) var<storage, read> ints: array<u32>;
@group(0) @binding(3) var<storage, read_write> planes: array<u32>;
@group(0) @binding(4) var<storage, read> pa: array<u32>;
@group(0) @binding(5) var<storage, read> pb: array<u32>;
@group(0) @binding(6) var<storage, read> ea: array<i32>;
@group(0) @binding(7) var<storage, read> eb: array<i32>;
@group(0) @binding(8) var<storage, read_write> out: array<u32>;

const MODULI: u32 = 16u;
const TILE: u32 = 64u;
const KC: u32 = 16u;
const STRIDE: u32 = 17u;

// The signed residue of one scaled integer modulo crt[8t], in the low byte.
fn residue(lo: u32, hi: u32, t: u32) -> u32 {
    let m = crt[t * 8u];
    let c32 = crt[t * 8u + 2u];
    let negative = (hi & 0x80000000u) != 0u;
    var l = lo;
    var h = hi;
    if (negative) {
        l = ~lo + 1u;
        h = ~hi + select(0u, 1u, l == 0u);
    }
    var r = ((h % m) * c32 + (l % m)) % m;
    if (negative && r != 0u) {
        r = m - r;
    }
    var s = i32(r);
    if (2u * r >= m) {
        s = s - i32(m);
    }
    return u32(s) & 0xffu;
}

@compute @workgroup_size(64, 1, 1)
fn residues(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = id.x;
    let r = id.y;
    if (w >= p.words || r >= p.rows) {
        return;
    }
    var lo: array<u32, 4>;
    var hi: array<u32, 4>;
    for (var e = 0u; e < 4u; e = e + 1u) {
        let c = 4u * w + e;
        if (c < p.k) {
            let at = 2u * (r * p.k + c);
            lo[e] = ints[at];
            hi[e] = ints[at + 1u];
        } else {
            lo[e] = 0u;
            hi[e] = 0u;
        }
    }
    for (var t = 0u; t < MODULI; t = t + 1u) {
        var word = 0u;
        for (var e = 0u; e < 4u; e = e + 1u) {
            word = word | (residue(lo[e], hi[e], t) << (8u * e));
        }
        planes[(t * p.rows + r) * p.words + w] = word;
    }
}

// a + b in 128 bits (no carry out: both below 2^127).
fn add128(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    var r: vec4<u32>;
    var carry = 0u;
    for (var i = 0u; i < 4u; i = i + 1u) {
        let s = a[i] + b[i];
        let c1 = select(0u, 1u, s < a[i]);
        let s2 = s + carry;
        let c2 = select(0u, 1u, s2 < s);
        r[i] = s2;
        carry = c1 + c2;
    }
    return r;
}

// a − b in 128 bits, for a ≥ b.
fn sub128(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    var r: vec4<u32>;
    var borrow = 0u;
    for (var i = 0u; i < 4u; i = i + 1u) {
        let d = a[i] - b[i];
        let b1 = select(0u, 1u, a[i] < b[i]);
        let d2 = d - borrow;
        let b2 = select(0u, 1u, d < borrow);
        r[i] = d2;
        borrow = b1 + b2;
    }
    return r;
}

// a ≥ b in 128 bits.
fn ge128(a: vec4<u32>, b: vec4<u32>) -> bool {
    for (var i = 3; i >= 0; i = i - 1) {
        if (a[i] != b[i]) {
            return a[i] > b[i];
        }
    }
    return true;
}

// v · w for a small w (below 2^8; the product below 2^127).
fn mul_small(v: vec4<u32>, w: u32) -> vec4<u32> {
    var r: vec4<u32>;
    var carry = 0u;
    for (var i = 0u; i < 4u; i = i + 1u) {
        let lo = (v[i] & 0xffffu) * w;
        let hi = (v[i] >> 16u) * w;
        let s = lo + (hi << 16u);
        let c1 = select(0u, 1u, s < lo);
        let s2 = s + carry;
        let c2 = select(0u, 1u, s2 < s);
        r[i] = s2;
        carry = (hi >> 16u) + c1 + c2;
    }
    return r;
}

fn limb(v: vec4<u32>, i: u32) -> u32 {
    if (i > 3u) {
        return 0u;
    }
    return v[i];
}

// The 32 bits of v from bit `pos` up (pos ≤ 127).
fn bits_at(v: vec4<u32>, pos: u32) -> u32 {
    let w = pos / 32u;
    let b = pos % 32u;
    if (b == 0u) {
        return limb(v, w);
    }
    return (limb(v, w) >> b) | (limb(v, w + 1u) << (32u - b));
}

// Whether any bit of v below bit `q` is set.
fn any_below(v: vec4<u32>, q: u32) -> bool {
    let w = q / 32u;
    for (var i = 0u; i < 4u; i = i + 1u) {
        if (i < w && v[i] != 0u) {
            return true;
        }
    }
    let b = q % 32u;
    return b != 0u && (limb(v, w) & ((1u << b) - 1u)) != 0u;
}

// The f64 nearest to the signed value x (in [0, M), above (M-1)/2 negative) times 2^power, as
// (low, high) words: the rule of `ozaki::round_to_f64`.
fn to_f64(x: vec4<u32>, power: i32) -> vec2<u32> {
    let big = vec4<u32>(crt[128], crt[129], crt[130], crt[131]);
    let half = vec4<u32>(crt[132], crt[133], crt[134], crt[135]);
    let negative = !ge128(half, x);
    var mag = x;
    if (negative) {
        mag = sub128(big, x);
    }
    let sign = select(0u, 0x80000000u, negative);
    var top = -1;
    for (var i = 0; i < 4; i = i + 1) {
        if (mag[i] != 0u) {
            top = 32 * i + 31 - i32(countLeadingZeros(mag[i]));
        }
    }
    if (top < 0) {
        return vec2<u32>(0u, 0u);
    }
    var lo: u32;
    var hi: u32;
    if (top <= 52) {
        // At most 53 bits: in the two low limbs, shifted up to put the top bit at 52.
        let s = u32(52 - top);
        if (s >= 32u) {
            hi = mag.x << (s - 32u);
            lo = 0u;
        } else if (s > 0u) {
            hi = (mag.y << s) | (mag.x >> (32u - s));
            lo = mag.x << s;
        } else {
            hi = mag.y;
            lo = mag.x;
        }
    } else {
        let s = u32(top - 52);
        lo = bits_at(mag, s);
        hi = bits_at(mag, s + 32u) & 0x1fffffu;
        let guard = (bits_at(mag, s - 1u) & 1u) == 1u;
        let sticky = any_below(mag, s - 1u);
        if (guard && (sticky || (lo & 1u) == 1u)) {
            lo = lo + 1u;
            if (lo == 0u) {
                hi = hi + 1u;
            }
            if (hi == 0x200000u) {
                hi = 0x100000u;
                top = top + 1;
            }
        }
    }
    let biased = top + power + 1023;
    if (biased >= 2047) {
        return vec2<u32>(0u, sign | 0x7ff00000u);
    }
    if (biased <= 0) {
        return vec2<u32>(0u, sign);
    }
    return vec2<u32>(lo, sign | (u32(biased) << 20u) | (hi & 0xfffffu));
}

var<workgroup> sa: array<u32, 1088>;
var<workgroup> sb: array<u32, 1088>;

@compute @workgroup_size(16, 16, 1)
fn product(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let tx = lid.x;
    let ty = lid.y;
    let flat = ty * 16u + tx;
    let row0 = p.row0 + wid.y * TILE;
    let col0 = wid.x * TILE;
    var x: array<vec4<u32>, 16>;
    for (var e = 0u; e < 16u; e = e + 1u) {
        x[e] = vec4<u32>(0u);
    }
    let big = vec4<u32>(crt[128], crt[129], crt[130], crt[131]);
    for (var t = 0u; t < MODULI; t = t + 1u) {
        var acc: array<i32, 16>;
        for (var e = 0u; e < 16u; e = e + 1u) {
            acc[e] = 0;
        }
        let abase = t * p.m * p.words;
        let bbase = t * p.n * p.words;
        for (var kw = 0u; kw < p.words; kw = kw + KC) {
            for (var l = 0u; l < 4u; l = l + 1u) {
                let e = flat + l * 256u;
                let r = e / KC;
                let c = e % KC;
                let gr = row0 + r;
                var va = 0u;
                if (gr < p.m) {
                    va = pa[abase + gr * p.words + kw + c];
                }
                sa[r * STRIDE + c] = va;
                let gc = col0 + r;
                var vb = 0u;
                if (gc < p.n) {
                    vb = pb[bbase + gc * p.words + kw + c];
                }
                sb[r * STRIDE + c] = vb;
            }
            workgroupBarrier();
            for (var c = 0u; c < KC; c = c + 1u) {
                let a0 = sa[ty * STRIDE + c];
                let a1 = sa[(ty + 16u) * STRIDE + c];
                let a2 = sa[(ty + 32u) * STRIDE + c];
                let a3 = sa[(ty + 48u) * STRIDE + c];
                let b0 = sb[tx * STRIDE + c];
                let b1 = sb[(tx + 16u) * STRIDE + c];
                let b2 = sb[(tx + 32u) * STRIDE + c];
                let b3 = sb[(tx + 48u) * STRIDE + c];
                acc[0] = acc[0] + dot4I8Packed(a0, b0);
                acc[1] = acc[1] + dot4I8Packed(a0, b1);
                acc[2] = acc[2] + dot4I8Packed(a0, b2);
                acc[3] = acc[3] + dot4I8Packed(a0, b3);
                acc[4] = acc[4] + dot4I8Packed(a1, b0);
                acc[5] = acc[5] + dot4I8Packed(a1, b1);
                acc[6] = acc[6] + dot4I8Packed(a1, b2);
                acc[7] = acc[7] + dot4I8Packed(a1, b3);
                acc[8] = acc[8] + dot4I8Packed(a2, b0);
                acc[9] = acc[9] + dot4I8Packed(a2, b1);
                acc[10] = acc[10] + dot4I8Packed(a2, b2);
                acc[11] = acc[11] + dot4I8Packed(a2, b3);
                acc[12] = acc[12] + dot4I8Packed(a3, b0);
                acc[13] = acc[13] + dot4I8Packed(a3, b1);
                acc[14] = acc[14] + dot4I8Packed(a3, b2);
                acc[15] = acc[15] + dot4I8Packed(a3, b3);
            }
            workgroupBarrier();
        }
        let m = crt[t * 8u];
        let inverse = crt[t * 8u + 1u];
        let part = vec4<u32>(crt[t * 8u + 4u], crt[t * 8u + 5u], crt[t * 8u + 6u], crt[t * 8u + 7u]);
        let mi = i32(m);
        for (var e = 0u; e < 16u; e = e + 1u) {
            let q = u32(((acc[e] % mi) + mi) % mi);
            let w = (q * inverse) % m;
            var s = add128(x[e], mul_small(part, w));
            if (ge128(s, big)) {
                s = sub128(s, big);
            }
            x[e] = s;
        }
    }
    for (var i = 0u; i < 4u; i = i + 1u) {
        let row = row0 + ty + 16u * i;
        if (row >= p.m) {
            continue;
        }
        for (var j = 0u; j < 4u; j = j + 1u) {
            let col = col0 + tx + 16u * j;
            if (col >= p.n) {
                continue;
            }
            let bits = to_f64(x[i * 4u + j], -(ea[row] + eb[col]));
            let at = 2u * (row * p.n + col);
            out[at] = bits.x;
            out[at + 1u] = bits.y;
        }
    }
}
