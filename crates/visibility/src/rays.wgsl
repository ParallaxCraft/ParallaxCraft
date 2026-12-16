// visibility.rays v10: the walk of the surface index and its three ray queries (plans/speed.md
// §S4 "Visibility and colour sampling"). The design, the bounds and the rules are in the
// document of rays.rs, whose functions mirror these line by line: a change of one is made in the
// other. A dispatch walks one part of the index (rays.rs "The parts"); the state of each query
// is carried from one part to the next in its state words, and the last part writes the answer.

struct Node {
    lo: vec3<f32>,
    // The first slot of a leaf, or the first node of the group of an inner node.
    a: u32,
    hi: vec3<f32>,
    // The face count of a leaf, or INNER with the size of the group.
    b: u32,
}

struct Query {
    // The origin relative to the index centre.
    o: vec3<f32>,
    // The end of the range (rounded up); not above zero: the query is close.
    t1: f32,
    d: vec3<f32>,
    // A segment: TARGET_VERTEX with the vertex id, TARGET_FACE with the face id, or zero.
    target_word: u32,
}

// A corner of the part: its position and its vertex id.
struct Corner {
    p: vec3<f32>,
    id: u32,
}

struct Params {
    count: u32,
    base: u32,
    radius: f32,
    abs_term: f32,
    // The box of a front-hits batch: its centre, then each axis with its half extent.
    vol: array<vec4<f32>, 4>,
    merge: f32,
    // A front-hits batch: 1 takes a face met from either side, 0 only its front.
    any_facing: u32,
    // FIRST: the first part of the index (no state yet); LAST: the last (the answer).
    part: u32,
    // The state words of a query.
    stride: u32,
    // A first-hit batch whose rays share one origin (`one_origin` 1): that origin relative to the
    // index centre, and each query is its four last words (rays.rs "One origin").
    origin: vec3<f32>,
    one_origin: u32,
    // The error of each query's direction beyond the host's rounding, per component (rays.rs "A
    // direction made on the device"): 0 for queries the host encoded.
    dir_err: f32,
}

// The nodes, slots and corners of one part.
@group(0) @binding(0) var<storage, read> nodes: array<Node>;
@group(0) @binding(1) var<storage, read> slots: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> corners: array<Corner>;
// The queries: eight words each (a `Query`), or four of a first hit from the shared origin.
@group(0) @binding(3) var<storage, read> queries: array<vec4<u32>>;
// The answers: two words a query, six of a first hit.
@group(0) @binding(4) var<storage, read_write> answers: array<u32>;
@group(0) @binding(5) var<uniform> params: Params;
// The state of each query between parts (a word when the index is one part: never read).
@group(0) @binding(6) var<storage, read_write> carried: array<u32>;

const U: f32 = 0x1p-23f;
const ETA: f32 = 0x1p-100f;
const K: f32 = 1.01f;
const M4: f32 = 4e-10f;
const MIN_DIR: f32 = 0x1p-40f;
const MIN_DD: f32 = 1e-30f;
const CPU_REL: f32 = 0x1p-45f;
const BEFORE_END: f32 = 0x1.fffff8p-1f;
const AFTER_END: f32 = 0x1.000004p+0f;
const STACK: u32 = 48u;
const FRONT_LIST: u32 = 16u;
const FIRST_LIST: u32 = 3u;
const CLASS_NONE: u32 = 0u;
const CLASS_YES: u32 = 1u;
const CLASS_CLOSE: u32 = 2u;
const CLASS_AMONG: u32 = 3u;
const TARGET_VERTEX: u32 = 0x80000000u;
const TARGET_FACE: u32 = 0x40000000u;
const INNER: u32 = 0x80000000u;
const FIRST: u32 = 1u;
const LAST: u32 = 2u;
// The first state word: flags.
const S_CLOSE: u32 = 1u;
const S_DONE: u32 = 2u;
const S_BEST: u32 = 4u;
const S_DROPPED: u32 = 8u;

// Query i of a batch of whole queries.
fn query_at(i: u32) -> Query {
    let a = queries[2u * i];
    let b = queries[2u * i + 1u];
    return Query(bitcast<vec3<f32>>(a.xyz), bitcast<f32>(a.w), bitcast<vec3<f32>>(b.xyz), b.w);
}

// Query i of a first-hit batch from the shared origin: the direction and the end of the range.
fn beam_at(i: u32) -> Query {
    let a = queries[i];
    return Query(params.origin, bitcast<f32>(a.w), bitcast<vec3<f32>>(a.xyz), 0u);
}

fn first_part() -> bool {
    return (params.part & FIRST) != 0u;
}

fn last_part() -> bool {
    return (params.part & LAST) != 0u;
}

// Word k of the state of query i.
fn at(i: u32, k: u32) -> u32 {
    return i * params.stride + k;
}

fn vmax(v: vec3<f32>) -> f32 {
    let a = abs(v);
    return max(a.x, max(a.y, a.z));
}

fn vsum(v: vec3<f32>) -> f32 {
    let a = abs(v);
    return a.x + a.y + a.z;
}

fn gt(x: f32, y: f32, g: f32) -> bool {
    let r = g * (1.0 + 4.0 * U) + (2.0 * U) * (abs(x) + abs(y));
    return x - y > r;
}

fn answer(kind: u32, face: u32, layers: u32) -> vec2<u32> {
    return vec2<u32>((kind + 1u) | (layers << 8u), face);
}

struct Ray {
    o: vec3<f32>,
    d: vec3<f32>,
    no: f32,
    dn: f32,
    dn1: f32,
    t1: f32,
    inv: vec3<f32>,
    tau: f32,
    delta: f32,
    inv_dd: f32,
    x: f32,
}

fn make_ray(q: Query) -> Ray {
    var r: Ray;
    r.o = q.o;
    r.t1 = q.t1;
    r.d = q.d;
    r.no = vmax(r.o);
    r.dn = vmax(r.d);
    r.dn1 = vsum(r.d);
    r.tau = r.dn * MIN_DIR;
    let ok = abs(r.d) >= vec3<f32>(r.tau);
    r.inv = select(vec3<f32>(0.0), vec3<f32>(1.0) / select(vec3<f32>(1.0), r.d, ok), ok);
    r.x = params.dir_err;
    r.delta = (2.0 * U) * (r.no + r.t1 * r.dn + params.radius) + ETA + 1.01 * r.t1 * r.x;
    let dd = dot(r.d, r.d);
    r.inv_dd = select(0.0, 1.0 / select(1.0, dd, dd > MIN_DD), dd > MIN_DD);
    return r;
}

struct Face {
    kind: u32,
    lo: f32,
    hi: f32,
    front: bool,
    ad: f32,
    gd: f32,
    ct: f32,
    n1: f32,
}

fn face_test(r: Ray, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> Face {
    let e1 = b - a;
    let e2 = c - a;
    // The origin moved along the ray to near the face: U, V, det are those of o, and T is less
    // by lam * det.
    let s0 = r.o - a;
    let lam = min(max(-dot(s0, r.d) * r.inv_dd, 0.0), r.t1);
    let s = s0 + lam * r.d;
    let p = cross(r.d, e2);
    let q = cross(s, e1);
    let det = dot(e1, p);
    let uu = dot(s, p);
    let vv = dot(r.d, q);
    let tq = dot(e2, q);
    let lp = max(vmax(a), max(vmax(b), vmax(c)));
    let ne1 = vmax(e1);
    let ne2 = vmax(e2);
    let ns = vmax(s);
    let le1 = vsum(e1);
    let le2 = vsum(e2);
    let ls = vsum(s);
    let lp1 = vsum(p);
    let lq1 = vsum(q);
    let eps1 = U * (lp + ne1) + ETA;
    let eps2 = U * (lp + ne2) + ETA;
    // The direction's error beyond the host's rounding enters lam d, d x e2 and d . q.
    let epss = U * (1.5 * (r.no + lp) + 2.51 * lam * r.dn + ns) + ETA + 1.01 * lam * r.x;
    let epsp = r.dn * (2.01 * eps2 + 5.01 * U * ne2) + ETA + 2.01 * r.x * (ne2 + eps2);
    let epsq = 2.01 * (ns * eps1 + epss * (ne1 + eps1)) + 4.01 * U * ns * ne1 + ETA;
    let mdet = dot(abs(e1), abs(p));
    let mu = dot(abs(s), abs(p));
    let mv = dot(abs(r.d), abs(q));
    let mt = dot(abs(e2), abs(q));
    // The CPU's own errors.
    let no_a = r.no + lp;
    let ce1 = ne1 + eps1;
    let ce2 = ne2 + eps2;
    var f: Face;
    f.gd = K * (le1 * epsp + eps1 * (lp1 + 3.0 * epsp) + 3.01 * U * mdet) + ETA;
    let gu = K * (ls * epsp + epss * (lp1 + 3.0 * epsp) + 3.01 * U * mu) + CPU_REL * no_a * r.dn * ce2 + ETA;
    let gv = K * (r.dn1 * epsq + (0.505 * U * r.dn + r.x) * (lq1 + 3.0 * epsq) + 3.01 * U * mv)
        + CPU_REL * r.dn1 * no_a * ce1
        + ETA;
    let cq = CPU_REL * (le2 + 3.0 * eps2) * no_a * ce1;
    let gq = K * (le2 * epsq + eps2 * (lq1 + 3.0 * epsq) + 3.01 * U * mt) + cq + ETA;
    f.ad = abs(det);
    let ad = f.ad;
    let gd = f.gd;
    let lad = lam * ad;
    let cdet = CPU_REL * (le1 + 3.0 * eps1) * r.dn * ce2;
    f.ct = cq + 2.0 * cdet;
    f.n1 = le1 * le2;
    f.lo = 0.0;
    f.hi = 0.0;
    f.front = false;
    if !gt(ad, 0.0, gd) {
        // The sign of det is not known: a miss only when |u|, |v| or |t| is out of range
        // whatever the sign (T of the ray from o: T' + lam * det).
        let big = (ad + gd) * (1.0 + 4.0 * U);
        let tt = tq + lam * det;
        let gtt = gq + K * (lam * gd + U * (lad + abs(tt))) + ETA;
        if gt(abs(uu), big, gu) || gt(abs(vv), big, gv) || gt(abs(tt), r.t1 * big, gtt) {
            f.kind = CLASS_NONE;
            return f;
        }
        f.kind = CLASS_CLOSE;
        f.hi = r.t1;
        return f;
    }
    let positive = det > 0.0;
    let sg = select(-1.0, 1.0, positive);
    let us = uu * sg;
    let vs = vv * sg;
    // t = lam + T' / det: ts is T' with the sign of det.
    let ts = tq * sg;
    let m4 = M4 * (ad + gd);
    let w = us + vs;
    let gw = gu + gv + gd + 2.0 * U * (abs(us) + abs(vs));
    // t > 0: ts > -lam |det|; t < t1: ts < (t1 - lam) |det|.
    let g0 = gq + lam * gd + U * lad;
    let rest = r.t1 - lam;
    let thr = rest * ad;
    let g1 = gq + rest * gd + r.t1 * cdet + 2.0 * U * thr;
    let miss = gt(-m4, us, gu)
        || gt(us, ad + m4, gu + gd)
        || gt(-m4, vs, gv)
        || gt(w, ad + m4, gw)
        || gt(-lad, ts, g0)
        || gt(ts, thr, g1);
    if miss {
        f.kind = CLASS_NONE;
        return f;
    }
    let hit = gt(us, 0.0, gu)
        && gt(ad, us, gu + gd)
        && gt(vs, 0.0, gv)
        && gt(ad, w, gw)
        && gt(ts, -lad, g0)
        && gt(thr, ts, g1);
    // The CPU's t is lam + (T' + delta) / |det_CPU| with |delta| <= g_T' + lam c_det and
    // |det_CPU| within g_det of |det|.
    let gn = gq + lam * cdet;
    let x = ts - gn;
    let y = ts + gn;
    let t_lo = select(x / (ad - gd), x / (ad + gd), x >= 0.0);
    let t_hi = select(y / (ad + gd), y / (ad - gd), y >= 0.0);
    let e8 = 8.0 * U;
    let lo = lam + (t_lo - e8 * abs(t_lo));
    f.lo = max(lo - e8 * abs(lo), 0.0);
    let hi = lam + (t_hi + e8 * abs(t_hi));
    f.hi = max(hi + e8 * abs(hi), 0.0);
    f.front = positive;
    f.kind = select(CLASS_CLOSE, CLASS_YES, hit);
    return f;
}

fn holding_ignored(r: Ray, f: Face) -> bool {
    return gt(f.ad, 2.0 * f.gd, 0.0)
        && gt(f.ad - f.gd, 67108864.0 * f.ct, 0.0)
        && gt(134217728.0 * (f.ad - f.gd), f.n1 * r.dn, 0.0);
}

fn slab(r: Ray, node: Node) -> bool {
    let w = 16.0 * U;
    var near = 0.0;
    var far = r.t1;
    for (var k = 0u; k < 3u; k++) {
        let lo = node.lo[k] - r.delta;
        let hi = node.hi[k] + r.delta;
        if abs(r.d[k]) >= r.tau {
            let a = (lo - r.o[k]) * r.inv[k];
            let b = (hi - r.o[k]) * r.inv[k];
            let nn = min(a, b);
            let ff = max(a, b);
            near = max(near, nn - w * abs(nn));
            far = min(far, ff + w * abs(ff));
        } else {
            let slack = r.tau * r.t1 + r.delta;
            if r.o[k] < lo - slack || r.o[k] > hi + slack {
                return false;
            }
        }
    }
    return near <= far;
}

fn test_slot(r: Ray, a: Corner, b: Corner, c: Corner) -> Face {
    return face_test(r, a.p, b.p, c.p);
}

// The walk is written out in each query (WGSL has no closures): the stack holds the nodes whose
// box the ray meets, each as its words `a` and `b`; pop one, and of an inner node test the boxes
// of its group and push those the ray meets (`push_group`: the stack of STACK never overflows
// for a tree of the index; one that would makes the query close), or test the faces of a leaf. Each query starts from the state the earlier parts left (none in the first part), skips
// the walk once it is decided, and leaves its state for the next part or, in the last, gives the
// answer.

// The walk's stack with the root of the part when the ray meets its box: the size of the stack.
fn push_root(r: Ray, stack: ptr<function, array<vec2<u32>, STACK>>) -> u32 {
    if arrayLength(&nodes) == 0u {
        return 0u;
    }
    let root = nodes[0];
    if !slab(r, root) {
        return 0u;
    }
    (*stack)[0] = vec2<u32>(root.a, root.b);
    return 1u;
}

// The nodes of the group of the inner node whose words are `a` and `b` that the ray meets,
// pushed on the stack of size `*sp`, the first one last (it is walked first); false when the
// group would not fit.
fn push_group(
    r: Ray,
    a: u32,
    b: u32,
    stack: ptr<function, array<vec2<u32>, STACK>>,
    sp: ptr<function, u32>,
) -> bool {
    let count = b & ~INNER;
    if *sp + count > STACK {
        return false;
    }
    for (var k = a + count; k > a; k--) {
        let node = nodes[k - 1u];
        if slab(r, node) {
            (*stack)[*sp] = vec2<u32>(node.a, node.b);
            *sp += 1u;
        }
    }
    return true;
}

fn query_segment(q: Query, i: u32) -> vec2<u32> {
    if !(q.t1 > 0.0) {
        return answer(CLASS_CLOSE, 0u, 0u);
    }
    var close = false;
    var occluded = false;
    if !first_part() {
        let s = carried[at(i, 0u)];
        close = (s & S_CLOSE) != 0u;
        occluded = (s & S_DONE) != 0u;
    }
    if !occluded {
        let r = make_ray(q);
        let has_vertex = (q.target_word & TARGET_VERTEX) != 0u;
        let vertex = q.target_word & ~TARGET_VERTEX;
        let has_face = (q.target_word & (TARGET_VERTEX | TARGET_FACE)) == TARGET_FACE;
        let face = q.target_word & ~TARGET_FACE;
        var stack: array<vec2<u32>, STACK>;
        var sp = push_root(r, &stack);
        while sp > 0u {
            sp -= 1u;
            let node = stack[sp];
            if (node.y & INNER) != 0u {
                if !push_group(r, node.x, node.y, &stack, &sp) {
                    close = true;
                    break;
                }
                continue;
            }
            for (var k = node.x; k < node.x + node.y; k++) {
                let slot = slots[k];
                if has_face && slot.x == face {
                    continue;
                }
                let ca = corners[slot.y];
                let cb = corners[slot.z];
                let cc = corners[slot.w];
                let f = test_slot(r, ca, cb, cc);
                if has_vertex && (ca.id == vertex || cb.id == vertex || cc.id == vertex) {
                    close = close || !holding_ignored(r, f);
                    continue;
                }
                if f.kind == CLASS_YES && f.hi < BEFORE_END {
                    occluded = true;
                    break;
                }
                if !(f.kind == CLASS_NONE || (f.kind == CLASS_YES && f.lo > AFTER_END)) {
                    close = true;
                }
            }
            if occluded {
                break;
            }
        }
    }
    if !last_part() {
        carried[at(i, 0u)] = select(0u, S_CLOSE, close) | select(0u, S_DONE, occluded);
    }
    if occluded {
        return answer(CLASS_YES, 0u, 0u);
    }
    return answer(select(CLASS_NONE, CLASS_CLOSE, close), 0u, 0u);
}

// The six answer words of a first hit (rays.rs `first_answer`).
struct FirstWords {
    a: vec4<u32>,
    b: vec2<u32>,
}

fn first_words(a: vec4<u32>) -> FirstWords {
    return FirstWords(a, vec2<u32>(0u, 0u));
}

fn first_close() -> FirstWords {
    return first_words(vec4<u32>(answer(CLASS_CLOSE, 0u, 0u), 0u, 0u));
}

// Among the first `count` of `faces`, the CPU's t in [lo, hi] (bits; hi infinite with no clear hit).
fn among(count: u32, faces: vec3<u32>, lo: u32, hi: u32) -> FirstWords {
    return FirstWords(vec4<u32>((CLASS_AMONG + 1u) | (count << 8u), faces.x, lo, hi), faces.yz);
}

// The bits of +infinity (written, never computed).
const INFINITE_BITS: u32 = 0x7f800000u;

// The state words of a first hit: flags with the list count from bit 8; the best face, its lo
// and hi; the least lower t let go; the list, face and lo each.
fn query_first_hit(q: Query, i: u32) -> FirstWords {
    if !(q.t1 > 0.0) {
        return first_close();
    }
    var has_best = false;
    var best_face = 0u;
    var best_lo = 0.0;
    var best_hi = 0.0;
    var list_face: array<u32, FIRST_LIST>;
    var list_lo: array<f32, FIRST_LIST>;
    var count = 0u;
    var has_dropped = false;
    var dropped = 0.0;
    // Close for good: a stack that would overflow.
    var done = false;
    if !first_part() {
        let s = carried[at(i, 0u)];
        done = (s & S_DONE) != 0u;
        has_best = (s & S_BEST) != 0u;
        has_dropped = (s & S_DROPPED) != 0u;
        count = s >> 8u;
        if has_best {
            best_face = carried[at(i, 1u)];
            best_lo = bitcast<f32>(carried[at(i, 2u)]);
            best_hi = bitcast<f32>(carried[at(i, 3u)]);
        }
        if has_dropped {
            dropped = bitcast<f32>(carried[at(i, 4u)]);
        }
        for (var k = 0u; k < count; k++) {
            list_face[k] = carried[at(i, 5u + 2u * k)];
            list_lo[k] = bitcast<f32>(carried[at(i, 6u + 2u * k)]);
        }
    }
    if !done {
        let r = make_ray(q);
        var stack: array<vec2<u32>, STACK>;
        var sp = push_root(r, &stack);
        while sp > 0u {
            sp -= 1u;
            let node = stack[sp];
            if (node.y & INNER) != 0u {
                if !push_group(r, node.x, node.y, &stack, &sp) {
                    done = true;
                    break;
                }
                continue;
            }
            for (var k = node.x; k < node.x + node.y; k++) {
                let slot = slots[k];
                let f = test_slot(r, corners[slot.y], corners[slot.z], corners[slot.w]);
                var has_other = false;
                var other_face = 0u;
                var other_lo = 0.0;
                if f.kind == CLASS_YES {
                    if !has_best {
                        has_best = true;
                        best_face = slot.x;
                        best_lo = f.lo;
                        best_hi = f.hi;
                    } else if f.hi < best_hi {
                        has_other = true;
                        other_face = best_face;
                        other_lo = best_lo;
                        best_face = slot.x;
                        best_lo = f.lo;
                        best_hi = f.hi;
                        // The others now above the best's upper t are let go for good.
                        var kept = 0u;
                        for (var j = 0u; j < count; j++) {
                            if !(list_lo[j] > f.hi) {
                                list_face[kept] = list_face[j];
                                list_lo[kept] = list_lo[j];
                                kept += 1u;
                            }
                        }
                        count = kept;
                    } else {
                        has_other = true;
                        other_face = slot.x;
                        other_lo = f.lo;
                    }
                } else if f.kind == CLASS_CLOSE {
                    has_other = true;
                    other_face = slot.x;
                    other_lo = f.lo;
                }
                if !has_other || (has_best && other_lo > best_hi) {
                    continue;
                }
                if count < FIRST_LIST {
                    list_face[count] = other_face;
                    list_lo[count] = other_lo;
                    count += 1u;
                    continue;
                }
                // The list is full: the face with the greatest lower t goes.
                var m = 0u;
                for (var j = 1u; j < count; j++) {
                    if list_lo[j] > list_lo[m] {
                        m = j;
                    }
                }
                var gone = other_lo;
                if other_lo < list_lo[m] {
                    gone = list_lo[m];
                    list_face[m] = other_face;
                    list_lo[m] = other_lo;
                }
                dropped = select(gone, min(dropped, gone), has_dropped);
                has_dropped = true;
            }
        }
    }
    if !last_part() {
        carried[at(i, 0u)] = select(0u, S_DONE, done) | select(0u, S_BEST, has_best)
            | select(0u, S_DROPPED, has_dropped) | (count << 8u);
        if has_best {
            carried[at(i, 1u)] = best_face;
            carried[at(i, 2u)] = bitcast<u32>(best_lo);
            carried[at(i, 3u)] = bitcast<u32>(best_hi);
        }
        if has_dropped {
            carried[at(i, 4u)] = bitcast<u32>(dropped);
        }
        for (var k = 0u; k < count; k++) {
            carried[at(i, 5u + 2u * k)] = list_face[k];
            carried[at(i, 6u + 2u * k)] = bitcast<u32>(list_lo[k]);
        }
    }
    if done {
        return first_close();
    }
    if has_best {
        if has_dropped && !(dropped > best_hi) {
            return first_close();
        }
        var faces = vec3<u32>(best_face, 0u, 0u);
        var k = 1u;
        // The least lower t of the faces of the answer.
        var least = best_lo;
        for (var j = 0u; j < count; j++) {
            if !(list_lo[j] > best_hi) {
                if k == FIRST_LIST {
                    return first_close();
                }
                faces[k] = list_face[j];
                k += 1u;
                if list_lo[j] < least {
                    least = list_lo[j];
                }
            }
        }
        if k == 1u {
            return first_words(
                vec4<u32>(answer(CLASS_YES, best_face, 0u), bitcast<u32>(best_lo), bitcast<u32>(best_hi)),
            );
        }
        return among(k, faces, bitcast<u32>(least), bitcast<u32>(best_hi));
    }
    if has_dropped {
        return first_close();
    }
    if count == 0u {
        return first_words(vec4<u32>(answer(CLASS_NONE, 0u, 0u), 0u, 0u));
    }
    var faces = vec3<u32>(0u, 0u, 0u);
    var least = list_lo[0];
    for (var j = 0u; j < count; j++) {
        faces[j] = list_face[j];
        if list_lo[j] < least {
            least = list_lo[j];
        }
    }
    return among(count, faces, bitcast<u32>(least), INFINITE_BITS);
}

// 1: inside clearly, 0: outside clearly, 2: neither.
fn inside(r: Ray, lo: f32, hi: f32) -> u32 {
    let c = params.vol[0].xyz;
    let w = r.o - c;
    let ew = U * (0.5 * (r.no + vmax(c)) + vmax(w)) + ETA;
    let lw1 = vsum(w);
    var all_in = true;
    for (var k = 1u; k < 4u; k++) {
        let ax = params.vol[k].xyz;
        let extent = params.vol[k].w;
        let alpha = dot(ax, w);
        let beta = dot(ax, r.d);
        let la = vsum(ax);
        let na = vmax(ax);
        let ea = la * ew + (0.5 * U) * na * (lw1 + 3.0 * ew) + 3.01 * U * dot(abs(ax), abs(w));
        let eb = la * (0.5 * U) * r.dn + (0.5 * U) * na * r.dn1 + 3.01 * U * dot(abs(ax), abs(r.d));
        let c_lo = alpha + beta * lo;
        let c_hi = alpha + beta * hi;
        let err = K * (ea + eb * hi + 2.0 * U * (abs(alpha) + abs(beta) * hi))
            + U * extent
            + params.abs_term
            + ETA;
        let cmax = max(abs(c_lo), abs(c_hi));
        let same_side = (c_lo > 0.0 && c_hi > 0.0) || (c_lo < 0.0 && c_hi < 0.0);
        let cmin = select(0.0, min(abs(c_lo), abs(c_hi)), same_side);
        if gt(cmin, extent, err) {
            return 0u;
        }
        if !gt(extent, cmax, err) {
            all_in = false;
        }
    }
    return select(2u, 1u, all_in);
}


fn query_front_hits(q: Query, i: u32) -> vec2<u32> {
    if !(q.t1 > 0.0) {
        return answer(CLASS_CLOSE, 0u, 0u);
    }
    var list_lo: array<f32, FRONT_LIST>;
    var list_hi: array<f32, FRONT_LIST>;
    var list_face: array<u32, FRONT_LIST>;
    var count = 0u;
    // Close for good: a close face, a full list, or a stack that would overflow.
    var done = false;
    if !first_part() {
        done = (carried[at(i, 0u)] & S_DONE) != 0u;
        if !done {
            count = min(carried[at(i, 1u)], FRONT_LIST);
            for (var k = 0u; k < count; k++) {
                list_lo[k] = bitcast<f32>(carried[at(i, 2u + 3u * k)]);
                list_hi[k] = bitcast<f32>(carried[at(i, 3u + 3u * k)]);
                list_face[k] = carried[at(i, 4u + 3u * k)];
            }
        }
    }
    if !done {
        let r = make_ray(q);
        var stack: array<vec2<u32>, STACK>;
        var sp = push_root(r, &stack);
        while sp > 0u {
            sp -= 1u;
            let node = stack[sp];
            if (node.y & INNER) != 0u {
                if !push_group(r, node.x, node.y, &stack, &sp) {
                    done = true;
                    break;
                }
                continue;
            }
            for (var k = node.x; k < node.x + node.y; k++) {
                let slot = slots[k];
                let f = test_slot(r, corners[slot.y], corners[slot.z], corners[slot.w]);
                if f.kind == CLASS_NONE || (f.kind == CLASS_YES && !f.front && params.any_facing == 0u) {
                    continue;
                }
                if f.kind != CLASS_YES {
                    done = true;
                    break;
                }
                let side = inside(r, f.lo, f.hi);
                if side == 0u {
                    continue;
                }
                if side != 1u || count >= FRONT_LIST {
                    done = true;
                    break;
                }
                list_lo[count] = f.lo;
                list_hi[count] = f.hi;
                list_face[count] = slot.x;
                count += 1u;
            }
            if done {
                break;
            }
        }
    }
    if !last_part() {
        carried[at(i, 0u)] = select(0u, S_DONE, done);
        if !done {
            carried[at(i, 1u)] = count;
            for (var k = 0u; k < count; k++) {
                carried[at(i, 2u + 3u * k)] = bitcast<u32>(list_lo[k]);
                carried[at(i, 3u + 3u * k)] = bitcast<u32>(list_hi[k]);
                carried[at(i, 4u + 3u * k)] = list_face[k];
            }
        }
    }
    if done {
        return answer(CLASS_CLOSE, 0u, 0u);
    }
    if count == 0u {
        return answer(CLASS_NONE, 0u, 0u);
    }
    // By the lower t; then every neighbour must be clearly farther than the merge distance.
    for (var a = 1u; a < count; a++) {
        var j = a;
        while j > 0u && list_lo[j] < list_lo[j - 1u] {
            let lo = list_lo[j];
            list_lo[j] = list_lo[j - 1u];
            list_lo[j - 1u] = lo;
            let hi = list_hi[j];
            list_hi[j] = list_hi[j - 1u];
            list_hi[j - 1u] = hi;
            let face = list_face[j];
            list_face[j] = list_face[j - 1u];
            list_face[j - 1u] = face;
            j -= 1u;
        }
    }
    for (var a = 1u; a < count; a++) {
        if !gt(list_lo[a] - list_hi[a - 1u], params.merge, 0.0) {
            return answer(CLASS_CLOSE, 0u, 0u);
        }
    }
    return answer(CLASS_YES, list_face[0], count);
}

// The answer is written by the last part only: an earlier part leaves the query's state.

@compute @workgroup_size(64)
fn segment(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.count {
        return;
    }
    let i = params.base + id.x;
    let a = query_segment(query_at(i), i);
    if last_part() {
        answers[2u * i] = a.x;
        answers[2u * i + 1u] = a.y;
    }
}

@compute @workgroup_size(64)
fn first_hit(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.count {
        return;
    }
    let i = params.base + id.x;
    var q: Query;
    if params.one_origin != 0u {
        q = beam_at(i);
    } else {
        q = query_at(i);
    }
    let w = query_first_hit(q, i);
    if last_part() {
        answers[6u * i] = w.a.x;
        answers[6u * i + 1u] = w.a.y;
        answers[6u * i + 2u] = w.a.z;
        answers[6u * i + 3u] = w.a.w;
        answers[6u * i + 4u] = w.b.x;
        answers[6u * i + 5u] = w.b.y;
    }
}

@compute @workgroup_size(64)
fn front_hits(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.count {
        return;
    }
    let i = params.base + id.x;
    let a = query_front_hits(query_at(i), i);
    if last_part() {
        answers[2u * i] = a.x;
        answers[2u * i + 1u] = a.y;
    }
}
