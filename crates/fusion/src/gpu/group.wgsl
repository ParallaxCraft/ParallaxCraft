// `fusion.group` (gpu/mod.rs): the groups of one node in one invocation, the grouping of
// `cloud::group` on arrays of a fixed size. The samples of the node's up to 8 cubes come in the
// stable order by image (a merge of the cubes' runs, each sorted by image), each image's in falling
// weight (an insertion after the equal ones: a stable sort); the seed test for each image gives
// its parts, the seed test across images gives the groups (a part of an image that a group already
// has merges into it), then the two rejection tests, the work volume, and the images under the
// cap. Coordinates are relative to the node. A node past a bound gives OVERFLOW and nothing else:
// the CPU kernel makes it.
//
// The module runs twice with other hooks (count.wgsl, write.wgsl): `emit_group` and `emit_entry`
// write a group and one of its images in the second run only.

const OVERFLOW: u32 = 0xffffffffu;
// The bounds of one node (gpu/mod.rs, from the counts on phone-28).
const MAX_IMAGE_SAMPLES: u32 = 64u;   // the samples of one image at the node
const MAX_PARTS: u32 = 32u;           // the image parts of the node
const MAX_GROUPS: u32 = 8u;           // the groups of the node

// 5 words a sample of the slab: the lattice coordinates (f32 bits), the normal code (lattice
// axes), image | continuous neighbours << 28.
@group(0) @binding(2) var<storage, read> samples: array<u32>;
// Per occupied cube of the slab in key order: key (low, high), its first sample, the end of its
// samples (global).
@group(0) @binding(3) var<storage, read> cubes: array<vec4<u32>>;

fn sample_g(s: u32) -> vec3<f32> {
    return vec3<f32>(bitcast<f32>(samples[5u * s]), bitcast<f32>(samples[5u * s + 1u]), bitcast<f32>(samples[5u * s + 2u]));
}

fn sample_image(s: u32) -> u32 {
    return samples[5u * s + 4u] & IMAGE_BITS;
}

fn sample_hole(s: u32) -> f32 {
    let k = samples[5u * s + 4u] >> 28u;
    return u.hole[k / 4u][k % 4u];
}

// The index of the cube with key k in the table, or NONE.
fn find_cube(k: vec2<u32>) -> u32 {
    var lo = 0u;
    var hi = u.sizes.x;
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (key_before(cubes[mid].xy, k)) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo < u.sizes.x && all(cubes[lo].xy == k)) {
        return lo;
    }
    return NONE;
}

// The seed test (`cloud::joins`): plane distances both ways and the normal angle.
fn joins(sp: vec3<f32>, sn: vec3<f32>, p: vec3<f32>, n: vec3<f32>) -> bool {
    let d = p - sp;
    return dot(n, sn) >= u.tol.y && abs(dot(sn, d)) <= u.tol.x && abs(dot(n, d)) <= u.tol.x;
}

// What one node gave.
struct Made {
    groups: u32,        // the kept groups (the candidates), or OVERFLOW
    images: u32,        // their images
    total: u32,         // the groups made
    inseparable: u32,   // rejected: not separable at the cell size
    outside: u32,       // rejected: outside the work volume
}

fn make_groups(i: u32) -> Made {
    var made = Made(0u, 0u, 0u, 0u, 0u);
    let nd = node_of(nodes[i].xy);
    let ndf = vec3<f32>(nd);
    // The runs of the 8 cubes around the node, in key order (z, then y, then x).
    var at: array<u32, 8>;
    var end: array<u32, 8>;
    for (var d = 0u; d < 8u; d++) {
        at[d] = 0u;
        end[d] = 0u;
        // Below 0 wraps past the lattice.
        let c = nd - vec3<u32>(1u - (d & 1u), 1u - ((d >> 1u) & 1u), 1u - (d >> 2u));
        if (any(c >= u.cubes.xyz)) {
            continue;
        }
        let k = find_cube(key_of(c));
        if (k != NONE) {
            at[d] = cubes[k].z - u.base.w;
            end[d] = cubes[k].w - u.base.w;
        }
    }

    // Per image: the samples in falling weight, then its parts by the seed test.
    var wts: array<f32, MAX_IMAGE_SAMPLES>;
    var ids: array<u32, MAX_IMAGE_SAMPLES>;
    var p_img: array<u32, MAX_PARTS>;
    var p_sw: array<f32, MAX_PARTS>;
    var p_max: array<f32, MAX_PARTS>;
    var p_swp: array<vec3<f32>, MAX_PARTS>;
    var p_swn: array<vec3<f32>, MAX_PARTS>;
    var p_seed: array<vec3<f32>, MAX_PARTS>;
    var p_seedn: array<vec3<f32>, MAX_PARTS>;
    var parts = 0u;
    loop {
        var image = NONE;
        for (var d = 0u; d < 8u; d++) {
            if (at[d] < end[d]) {
                image = min(image, sample_image(at[d]));
            }
        }
        if (image == NONE) {
            break;
        }
        var n = 0u;
        for (var d = 0u; d < 8u; d++) {
            loop {
                if (at[d] >= end[d]) {
                    break;
                }
                let s = at[d];
                if (sample_image(s) != image) {
                    break;
                }
                at[d] = s + 1u;
                let t3 = max(vec3<f32>(0.0), vec3<f32>(1.0) - abs(sample_g(s) - ndf));
                let t = t3.x * t3.y * t3.z;
                if (t < u.tol.z || t <= 0.0) {
                    continue;
                }
                if (n == MAX_IMAGE_SAMPLES) {
                    made.groups = OVERFLOW;
                    return made;
                }
                let w = t * sample_hole(s);
                var j = n;
                while (j > 0u && wts[j - 1u] < w) {
                    wts[j] = wts[j - 1u];
                    ids[j] = ids[j - 1u];
                    j--;
                }
                wts[j] = w;
                ids[j] = s;
                n++;
            }
        }
        let first = parts;
        for (var e = 0u; e < n; e++) {
            let s = ids[e];
            let p = sample_g(s) - ndf;
            let nrm = decode_normal(samples[5u * s + 3u]);
            let w = wts[e];
            var k = first;
            loop {
                if (k >= parts || joins(p_seed[k], p_seedn[k], p, nrm)) {
                    break;
                }
                k++;
            }
            if (k < parts) {
                p_sw[k] += w;
                p_swp[k] += p * w;
                p_swn[k] += nrm * w;
                p_max[k] = max(p_max[k], w);
            } else {
                if (parts == MAX_PARTS) {
                    made.groups = OVERFLOW;
                    return made;
                }
                p_img[k] = image;
                p_seed[k] = p;
                p_seedn[k] = nrm;
                p_sw[k] = w;
                p_swp[k] = p * w;
                p_swn[k] = nrm * w;
                p_max[k] = w;
                parts++;
            }
        }
    }

    // The parts with a mean, in falling largest weight, then image (stable).
    var order: array<u32, MAX_PARTS>;
    var nv = 0u;
    for (var k = 0u; k < parts; k++) {
        if (!(p_sw[k] > 0.0) || !(length(p_swn[k]) > 1e-12)) {
            continue;
        }
        var j = nv;
        loop {
            if (j == 0u) {
                break;
            }
            let o = order[j - 1u];
            if (!(p_max[o] < p_max[k] || (p_max[o] == p_max[k] && p_img[o] > p_img[k]))) {
                break;
            }
            order[j] = o;
            j--;
        }
        order[j] = k;
        nv++;
    }

    // Across images: groups by the seed test on the part means.
    var g_of: array<u32, MAX_PARTS>;
    var g_seed: array<vec3<f32>, MAX_GROUPS>;
    var g_seedn: array<vec3<f32>, MAX_GROUPS>;
    var groups = 0u;
    for (var o = 0u; o < nv; o++) {
        let k = order[o];
        let p = p_swp[k] / p_sw[k];
        let nrm = normalize(p_swn[k]);
        var g = 0u;
        loop {
            if (g >= groups || joins(g_seed[g], g_seedn[g], p, nrm)) {
                break;
            }
            g++;
        }
        if (g == groups) {
            if (groups == MAX_GROUPS) {
                made.groups = OVERFLOW;
                return made;
            }
            g_seed[g] = p;
            g_seedn[g] = nrm;
            groups++;
        }
        g_of[o] = g;
    }

    // Each group: its members (one per image: the parts of an image merge, in order), the
    // rejection tests, the images under the cap.
    var m_img: array<u32, MAX_PARTS>;
    var m_sw: array<f32, MAX_PARTS>;
    var m_max: array<f32, MAX_PARTS>;
    var m_swp: array<vec3<f32>, MAX_PARTS>;
    var m_swn: array<vec3<f32>, MAX_PARTS>;
    let base_group = nodes[i].z;
    let base_entry = nodes[i].w;
    for (var g = 0u; g < groups; g++) {
        made.total++;
        var members = 0u;
        for (var o = 0u; o < nv; o++) {
            if (g_of[o] != g) {
                continue;
            }
            let k = order[o];
            var m = 0u;
            loop {
                if (m >= members || m_img[m] == p_img[k]) {
                    break;
                }
                m++;
            }
            if (m < members) {
                m_sw[m] += p_sw[k];
                m_swp[m] += p_swp[k];
                m_swn[m] += p_swn[k];
                m_max[m] = max(m_max[m], p_max[k]);
            } else {
                m_img[m] = p_img[k];
                m_sw[m] = p_sw[k];
                m_swp[m] = p_swp[k];
                m_swn[m] = p_swn[k];
                m_max[m] = p_max[k];
                members++;
            }
        }
        // The weighted mean of the member means, each with the weight of its sample nearest to
        // the node; a member with no mean is left out of it.
        var sw = 0.0;
        var sp = vec3<f32>(0.0);
        var sn = vec3<f32>(0.0);
        for (var m = 0u; m < members; m++) {
            if (!(m_sw[m] > 0.0) || !(length(m_swn[m]) > 1e-12)) {
                continue;
            }
            sw += m_max[m];
            sp += (m_swp[m] / m_sw[m]) * m_max[m];
            sn += normalize(m_swn[m]) * m_max[m];
        }
        if (!(sw > 0.0) || length(sn) / sw < u.tol.y) {
            made.inseparable++;
            continue;
        }
        let p = sp / sw;
        let nrm = normalize(sn);
        var far = false;
        for (var m = 0u; m < members; m++) {
            if (!(m_sw[m] > 0.0) || !(length(m_swn[m]) > 1e-12)) {
                continue;
            }
            if (abs(dot(nrm, m_swp[m] / m_sw[m] - p)) > u.tol.x) {
                far = true;
            }
        }
        if (far) {
            made.inseparable++;
            continue;
        }
        if (any(p < u.lo.xyz - ndf) || any(p > u.hi.xyz - ndf)) {
            made.outside++;
            continue;
        }
        // The images in ascending order; under a cap only the members of largest weight (ties:
        // the lower image).
        var count = 0u;
        var last = 0u;
        loop {
            var next = NONE;
            for (var m = 0u; m < members; m++) {
                let im = m_img[m];
                if ((count > 0u && im <= last) || im >= next) {
                    continue;
                }
                if (u.cubes.w > 0u) {
                    var rank = 0u;
                    for (var b = 0u; b < members; b++) {
                        if (m_max[b] > m_max[m] || (m_max[b] == m_max[m] && m_img[b] < im)) {
                            rank++;
                        }
                    }
                    if (rank >= u.cubes.w) {
                        continue;
                    }
                }
                next = im;
            }
            if (next == NONE) {
                break;
            }
            emit_entry(base_entry + made.images + count, next);
            count++;
            last = next;
        }
        emit_group(base_group + made.groups, u.base.x + i, p, sw, nrm, base_entry + made.images, count);
        made.groups++;
        made.images += count;
    }
    return made;
}
