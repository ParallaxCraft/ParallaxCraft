// The wgpu renderer of parallaxcraft-synth (crate::gpu): the scene of crate::scene traced and
// shaded in f32, one thread per pixel. The rays come from the CPU (the camera crate's
// back-projection), S samples then the pixel centre per pixel; w = 0 marks a ray outside the
// valid region. The layout of `scene` is written by crate::gpu::pack (offsets there).

@group(0) @binding(0) var<storage, read> scene: array<f32>;
@group(0) @binding(1) var<storage, read> rays: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out_rgb: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_depth: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_usable: array<u32>;
@group(0) @binding(5) var<uniform> pass_range: vec4<u32>;

const TAU: f32 = 6.283185307179586;
const MARCH_STEPS: u32 = 512u;
const BISECT_STEPS: u32 = 40u;
const FAR: f32 = 10000.0;

const S_NONE: u32 = 0u;
const S_GROUND: u32 = 1u;
const S_BOX: u32 = 2u;
const S_ROOM: u32 = 3u;
const S_TUBE: u32 = 4u;
const S_WATER: u32 = 5u;
const S_BACKDROP: u32 = 6u;

struct Hit {
    t: f32,
    p: vec3<f32>,
    n: vec3<f32>,
    surf: u32,
    idx: u32,
}

fn fu(i: u32) -> u32 { return bitcast<u32>(scene[i]); }
fn ff(i: u32) -> f32 { return scene[i]; }
fn fv(i: u32) -> vec3<f32> { return vec3<f32>(scene[i], scene[i + 1u], scene[i + 2u]); }

fn no_hit() -> Hit { return Hit(FAR * 2.0, vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0), S_NONE, 0u); }

fn hash32(x0: u32) -> u32 {
    var x = x0;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

fn lattice(seed: u32, x: i32, y: i32, z: i32) -> f32 {
    let h = hash32(bitcast<u32>(x) ^ hash32(bitcast<u32>(y) ^ hash32(bitcast<u32>(z) ^ hash32(seed))));
    return f32(h >> 8u) / 16777216.0;
}

fn wrapi(c: i32, w: i32) -> i32 {
    if (w > 0) { return ((c % w) + w) % w; }
    return c;
}

fn value_noise(seed: u32, p: vec3<f32>, wrap: i32) -> f32 {
    let c = floor(p);
    let f = p - c;
    let s = f * f * (3.0 - 2.0 * f);
    let b = vec3<i32>(c);
    let x0 = wrapi(b.x, wrap);
    let x1 = wrapi(b.x + 1, wrap);
    let y0 = wrapi(b.y, wrap);
    let y1 = wrapi(b.y + 1, wrap);
    let z0 = b.z;
    let z1 = b.z + 1;
    let a00 = mix(lattice(seed, x0, y0, z0), lattice(seed, x1, y0, z0), s.x);
    let a10 = mix(lattice(seed, x0, y1, z0), lattice(seed, x1, y1, z0), s.x);
    let a01 = mix(lattice(seed, x0, y0, z1), lattice(seed, x1, y0, z1), s.x);
    let a11 = mix(lattice(seed, x0, y1, z1), lattice(seed, x1, y1, z1), s.x);
    return mix(mix(a00, a10, s.y), mix(a01, a11, s.y), s.z);
}

fn cellular(seed: u32, p: vec3<f32>) -> f32 {
    let b = vec3<i32>(floor(p));
    var f1 = 1e30;
    var f2 = 1e30;
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let x = b.x + dx;
                let y = b.y + dy;
                let z = b.z + dz;
                let q = vec3<f32>(
                    f32(x) + lattice(seed, x, y, z),
                    f32(y) + lattice(seed ^ 0x68e31da4u, x, y, z),
                    f32(z) + lattice(seed ^ 0xb5c0fbcfu, x, y, z),
                );
                let d = length(q - p);
                if (d < f1) {
                    f2 = f1;
                    f1 = d;
                } else if (d < f2) {
                    f2 = d;
                }
            }
        }
    }
    return clamp(f2 - f1, 0.0, 1.0);
}

// A texture at offset o: kind, cell, seed, period cells.
fn texture(o: u32, seed: u32, x: vec3<f32>) -> f32 {
    let kind = fu(o);
    let p = x / ff(o + 1u);
    if (kind == 0u) {
        return 0.55 * value_noise(seed, p, 0) + 0.3 * value_noise(seed ^ 0x9e37u, p * 2.7, 0)
            + 0.15 * value_noise(seed ^ 0x51edu, p * 7.3, 0);
    }
    if (kind == 1u) {
        let n = i32(fu(o + 3u));
        return 0.55 * value_noise(seed, p, n) + 0.3 * value_noise(seed ^ 0x9e37u, p * 2.0, 2 * n)
            + 0.15 * value_noise(seed ^ 0x51edu, p * 4.0, 4 * n);
    }
    return 0.5 * cellular(seed, p) + 0.5 * value_noise(seed ^ 0x2545u, p * 2.3, 0);
}

fn keep(best: Hit, h: Hit) -> Hit {
    if (h.surf != S_NONE && h.t > 0.0 && h.t < best.t) { return h; }
    return best;
}

fn plane_z(o: vec3<f32>, d: vec3<f32>, level: f32) -> f32 {
    if (abs(d.z) < 1e-12) { return -1.0; }
    return (level - o.z) / d.z;
}

fn terrain_height(x: f32, y: f32) -> f32 {
    let n = fu(12u);
    let off = fu(13u);
    var h = 0.0;
    for (var i = 0u; i < n; i++) {
        let w = off + 4u * i;
        h += ff(w) * sin(ff(w + 1u) * x + ff(w + 2u) * y + ff(w + 3u));
    }
    return h;
}

fn terrain(o: vec3<f32>, d: vec3<f32>) -> Hit {
    let n = fu(12u);
    let off = fu(13u);
    let half = ff(11u);
    var lip = 0.0;
    var top = 0.0;
    for (var i = 0u; i < n; i++) {
        let w = off + 4u * i;
        lip += abs(ff(w)) * length(vec2<f32>(ff(w + 1u), ff(w + 2u)));
        top += abs(ff(w));
    }
    var near = 0.0;
    var far = FAR;
    for (var i = 0u; i < 3u; i++) {
        var bound = half;
        if (i == 2u) { bound = top + 1e-6; }
        if (abs(d[i]) < 1e-15) {
            if (abs(o[i]) > bound) { return no_hit(); }
            continue;
        }
        let t1 = (-bound - o[i]) / d[i];
        let t2 = (bound - o[i]) / d[i];
        near = max(near, min(t1, t2));
        far = min(far, max(t1, t2));
    }
    if (near > far) { return no_hit(); }
    let slope = abs(d.z) + lip * length(d.xy);
    var s = near;
    var p = o + d * s;
    var gs = p.z - terrain_height(p.x, p.y);
    if (gs <= 0.0) { return no_hit(); }
    for (var k = 0u; k < MARCH_STEPS * 8u; k++) {
        let next = min(s + max(gs / slope, 1e-4), far);
        let q = o + d * next;
        let gn = q.z - terrain_height(q.x, q.y);
        if (gn <= 0.0) {
            var lo = s;
            var hi = next;
            for (var b = 0u; b < BISECT_STEPS; b++) {
                let mid = 0.5 * (lo + hi);
                let m = o + d * mid;
                if (m.z - terrain_height(m.x, m.y) > 0.0) { lo = mid; } else { hi = mid; }
            }
            let t = 0.5 * (lo + hi);
            let pt = o + d * t;
            var hx = 0.0;
            var hy = 0.0;
            for (var i = 0u; i < n; i++) {
                let w = off + 4u * i;
                let c = ff(w) * cos(ff(w + 1u) * pt.x + ff(w + 2u) * pt.y + ff(w + 3u));
                hx += c * ff(w + 1u);
                hy += c * ff(w + 2u);
            }
            return Hit(t, pt, normalize(vec3<f32>(-hx, -hy, 1.0)), S_GROUND, 0u);
        }
        if (next >= far) { return no_hit(); }
        s = next;
        gs = gn;
    }
    return no_hit();
}

fn slab(i: u32, o: vec3<f32>, d: vec3<f32>) -> Hit {
    let b = fu(15u) + 9u * i;
    let mn = fv(b);
    let mx = fv(b + 3u);
    var near = -1e30;
    var far = 1e30;
    var axis = 0u;
    for (var k = 0u; k < 3u; k++) {
        if (abs(d[k]) < 1e-15) {
            if (o[k] < mn[k] || o[k] > mx[k]) { return no_hit(); }
            continue;
        }
        let t1 = (mn[k] - o[k]) / d[k];
        let t2 = (mx[k] - o[k]) / d[k];
        let lo = min(t1, t2);
        let hi = max(t1, t2);
        if (lo > near) {
            near = lo;
            axis = k;
        }
        far = min(far, hi);
    }
    if (near > far || near <= 0.0) { return no_hit(); }
    var n = vec3<f32>(0.0);
    n[axis] = -sign(d[axis]);
    return Hit(near, o + d * near, n, S_BOX, i);
}

fn inside_room(o: vec3<f32>, d: vec3<f32>) -> Hit {
    let mn = fv(17u);
    let mx = fv(20u);
    for (var k = 0u; k < 3u; k++) {
        if (o[k] <= mn[k] || o[k] >= mx[k]) { return no_hit(); }
    }
    var far = 1e30;
    var axis = 0u;
    for (var k = 0u; k < 3u; k++) {
        if (abs(d[k]) < 1e-15) { continue; }
        var bound = mn[k];
        if (d[k] > 0.0) { bound = mx[k]; }
        let t = (bound - o[k]) / d[k];
        if (t < far) {
            far = t;
            axis = k;
        }
    }
    var n = vec3<f32>(0.0);
    n[axis] = -sign(d[axis]);
    return Hit(far, o + d * far, n, S_ROOM, 0u);
}

fn piece_distance(i: u32, p: vec3<f32>) -> f32 {
    let o = fu(24u) + 6u * i;
    if (fu(o) == 0u) {
        let a = vec2<f32>(ff(o + 1u), ff(o + 2u));
        let b = vec2<f32>(ff(o + 3u), ff(o + 4u));
        let ab = b - a;
        let l2 = dot(ab, ab);
        var t = 0.0;
        if (l2 > 0.0) { t = clamp(dot(p.xy - a, ab) / l2, 0.0, 1.0); }
        let q = a + t * ab;
        return length(vec3<f32>(p.x - q.x, p.y - q.y, p.z));
    }
    let c = vec2<f32>(ff(o + 1u), ff(o + 2u));
    let r = ff(o + 3u);
    let start = ff(o + 4u);
    let sweep = ff(o + 5u);
    let q = p.xy - c;
    let angle = atan2(q.y, q.x);
    let x = (angle - start) * sign(sweep);
    let along = x - TAU * floor(x / TAU);
    if (along <= abs(sweep)) {
        return length(vec2<f32>(length(q) - r, p.z));
    }
    let e1 = vec3<f32>(q.x - r * cos(start), q.y - r * sin(start), p.z);
    let e2 = vec3<f32>(q.x - r * cos(start + sweep), q.y - r * sin(start + sweep), p.z);
    return min(length(e1), length(e2));
}

fn tube_field(p: vec3<f32>) -> f32 {
    var d = 1e30;
    for (var i = 0u; i < fu(23u); i++) {
        d = min(d, piece_distance(i, p));
    }
    let n = value_noise(fu(28u), p / ff(27u), 0);
    return d - (ff(25u) + ff(26u) * (2.0 * n - 1.0));
}

fn tube(o: vec3<f32>, d: vec3<f32>) -> Hit {
    let f0 = tube_field(o);
    if (f0 >= 0.0) { return no_hit(); }
    let lip = 1.0 + 2.0 * ff(26u) * 1.5 * sqrt(3.0) / ff(27u);
    var s = 0.0;
    var f = f0;
    for (var k = 0u; k < MARCH_STEPS; k++) {
        let next = s + max(-f / lip, 2e-4);
        let fnext = tube_field(o + d * next);
        if (fnext >= 0.0) {
            var lo = s;
            var hi = next;
            for (var b = 0u; b < BISECT_STEPS; b++) {
                let mid = 0.5 * (lo + hi);
                if (tube_field(o + d * mid) < 0.0) { lo = mid; } else { hi = mid; }
            }
            let t = 0.5 * (lo + hi);
            let p = o + d * t;
            let h = 1e-3;
            var g = vec3<f32>(
                tube_field(p + vec3<f32>(h, 0.0, 0.0)) - tube_field(p - vec3<f32>(h, 0.0, 0.0)),
                tube_field(p + vec3<f32>(0.0, h, 0.0)) - tube_field(p - vec3<f32>(0.0, h, 0.0)),
                tube_field(p + vec3<f32>(0.0, 0.0, h)) - tube_field(p - vec3<f32>(0.0, 0.0, h)),
            );
            var n = vec3<f32>(0.0, 0.0, 1.0);
            if (length(g) > 0.0) { n = normalize(g); }
            if (dot(n, d) > 0.0) { n = -n; }
            return Hit(t, p, n, S_TUBE, 0u);
        }
        s = next;
        f = fnext;
        if (s > FAR) { break; }
    }
    return no_hit();
}

fn backdrop(o: vec3<f32>, d: vec3<f32>) -> Hit {
    let r = ff(33u);
    let a = d.x * d.x + d.y * d.y;
    let bq = o.x * d.x + o.y * d.y;
    let c = o.x * o.x + o.y * o.y - r * r;
    if (a < 1e-15 || c >= 0.0) { return no_hit(); }
    let s = (-bq + sqrt(bq * bq - a * c)) / a;
    let p = o + d * s;
    if (p.z < ff(34u) || p.z > ff(35u)) { return no_hit(); }
    return Hit(s, p, normalize(vec3<f32>(-p.x, -p.y, 0.0)), S_BACKDROP, 0u);
}

fn trace(o: vec3<f32>, d: vec3<f32>) -> Hit {
    var best = no_hit();
    let ground = fu(10u);
    if (ground == 1u || ground == 2u) {
        let s = plane_z(o, d, 0.0);
        let p = o + d * s;
        let half = ff(11u);
        if (s > 0.0 && (ground == 2u || (abs(p.x) <= half && abs(p.y) <= half))) {
            best = keep(best, Hit(s, p, vec3<f32>(0.0, 0.0, -sign(d.z)), S_GROUND, 0u));
        }
    } else if (ground == 3u) {
        best = keep(best, terrain(o, d));
    }
    for (var i = 0u; i < fu(14u); i++) {
        best = keep(best, slab(i, o, d));
    }
    if (fu(16u) == 1u) { best = keep(best, inside_room(o, d)); }
    if (fu(29u) == 1u) { best = keep(best, tube(o, d)); }
    for (var i = 0u; i < fu(30u); i++) {
        let w = fu(31u) + 4u * i;
        let s = plane_z(o, d, ff(w + 3u));
        let p = o + d * s;
        if (s > 0.0 && length(p.xy - vec2<f32>(ff(w), ff(w + 1u))) <= ff(w + 2u)) {
            best = keep(best, Hit(s, p, vec3<f32>(0.0, 0.0, -sign(d.z)), S_WATER, 0u));
        }
    }
    if (fu(32u) == 1u) { best = keep(best, backdrop(o, d)); }
    return best;
}

fn shade(h: Hit, eye: vec3<f32>, shot: u32) -> vec3<f32> {
    for (var i = 0u; i < fu(36u); i++) {
        let t = fu(37u) + 8u * i;
        let dd = h.p - fv(t);
        let r = length(dd);
        let radius = ff(t + 6u);
        if (r < radius * 1.6 && abs(dot(dd, fv(t + 3u))) < 0.25 * radius) {
            if (r < radius) { return vec3<f32>(0.02); }
            return vec3<f32>(0.96);
        }
    }
    var tint = fv(46u);
    var n = 0.5;
    if (h.surf == S_GROUND) {
        n = texture(38u, fu(40u), h.p);
    } else if (h.surf == S_BOX) {
        tint = fv(fu(15u) + 9u * h.idx + 6u);
        n = texture(38u, fu(40u), h.p);
    } else if (h.surf == S_ROOM || h.surf == S_TUBE) {
        tint = fv(49u);
        n = texture(42u, fu(44u), h.p);
    } else if (h.surf == S_WATER) {
        tint = vec3<f32>(0.18, 0.3, 0.36);
    } else if (h.surf == S_BACKDROP) {
        tint = fv(49u);
        n = texture(42u, hash32(fu(44u) ^ (shot * 0x9e3779b9u)), h.p);
    }
    var light = 0.0;
    if (fu(52u) == 0u) {
        light = 0.45 + 0.55 * max(dot(h.n, normalize(vec3<f32>(0.3, -0.4, 0.866))), 0.0);
    } else {
        let to_eye = eye - h.p;
        let d = length(to_eye);
        var facing = 1.0;
        if (d > 0.0) { facing = max(dot(h.n, to_eye / d), 0.0); }
        let q = d / ff(53u);
        light = 0.08 + 1.1 * facing / (1.0 + q * q);
    }
    return clamp(tint * ((0.35 + 0.9 * n) * light), vec3<f32>(0.0), vec3<f32>(1.0));
}

@compute @workgroup_size(64)
fn render(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pass_range.y) { return; }
    let pixel = pass_range.x + gid.x;
    let eye = fv(0u);
    let forward = fv(3u);
    let samples = fu(8u);
    let shot = fu(9u);
    let base = pixel * (samples + 1u);
    var sum = vec3<f32>(0.0);
    for (var k = 0u; k < samples; k++) {
        let r = rays[base + k];
        var c = vec3<f32>(0.0);
        if (r.w > 0.5) {
            let h = trace(eye, r.xyz);
            if (h.surf == S_NONE) {
                c = vec3<f32>(0.55, 0.6, 0.65);
            } else {
                c = shade(h, eye, shot);
            }
        }
        sum += c;
    }
    sum = sum / f32(samples);
    out_rgb[3u * pixel] = sum.x;
    out_rgb[3u * pixel + 1u] = sum.y;
    out_rgb[3u * pixel + 2u] = sum.z;
    let r = rays[base + samples];
    var depth = 0.0;
    var usable = 0u;
    var has_depth = 0u;
    if (r.w > 0.5) {
        let h = trace(eye, r.xyz);
        usable = 1u;
        if (h.surf != S_NONE) {
            depth = dot(h.p - eye, forward);
            has_depth = 1u;
            if (h.surf == S_BACKDROP) { usable = 0u; }
        }
    }
    out_depth[pixel] = depth;
    out_usable[pixel] = usable | (has_depth << 1u);
}
