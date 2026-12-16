//! Tier-0 tests of the ray queries of the device: the guard band (the mirror of the kernel with
//! adversarial rounding against the CPU operation), the stack bound, and the WGSL on wgpu's noop
//! device.

use std::cell::Cell;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::sync::atomic::AtomicBool;

use nalgebra::Vector3;

use super::*;
use crate::LEAF_FACES;
use crate::gpu::{CASES, FACINGS, GpuRays, case, confirmed_answers, cpu_answers, split_bytes};

thread_local! {
    static STATE: Cell<u64> = const { Cell::new(1) };
}

fn seed(s: u64) {
    STATE.with(|c| c.set(s.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1));
}

fn bits64() -> u64 {
    STATE.with(|c| {
        let mut x = c.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        c.set(x);
        x
    })
}

fn coin() -> bool {
    bits64() & 1 == 1
}

/// A rounding of `x` that the device may give: one of the two `f32` neighbours of `x` (either
/// direction, `x` itself when it is one), a subnormal result flushed to zero or not.
fn faithful(x: f64) -> f32 {
    let f = x as f32;
    let r = if f64::from(f) == x {
        f
    } else {
        let (lo, hi) = if f64::from(f) < x { (f, f.next_up()) } else { (f.next_down(), f) };
        if coin() { lo } else { hi }
    };
    if r != 0.0 && r.abs() < f32::MIN_POSITIVE && coin() { 0.0 } else { r }
}

/// A number whose every operation rounds as the WGSL rules allow, chosen at random: either
/// direction, a division within 2 ulp, a fused or unfused `a·b − c·d`, a dot product in any
/// order with or without fusion, a comparison `x − y > r` in any of its forms.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
struct A(f32);

impl Add for A {
    type Output = A;
    fn add(self, o: A) -> A {
        A(faithful(f64::from(self.0) + f64::from(o.0)))
    }
}

impl Sub for A {
    type Output = A;
    fn sub(self, o: A) -> A {
        A(faithful(f64::from(self.0) - f64::from(o.0)))
    }
}

impl Mul for A {
    type Output = A;
    fn mul(self, o: A) -> A {
        A(faithful(f64::from(self.0) * f64::from(o.0)))
    }
}

impl Div for A {
    type Output = A;
    fn div(self, o: A) -> A {
        let mut r = faithful(f64::from(self.0) / f64::from(o.0));
        for _ in 0..bits64() % 3 {
            r = if coin() { r.next_up() } else { r.next_down() };
        }
        A(r)
    }
}

impl Neg for A {
    type Output = A;
    fn neg(self) -> A {
        A(-self.0)
    }
}

impl Num for A {
    fn of(v: f32) -> Self {
        A(v)
    }
    fn get(self) -> f32 {
        self.0
    }
    fn dop(a: Self, b: Self, c: Self, d: Self) -> Self {
        let (ab, cd) = (f64::from(a.0) * f64::from(b.0), f64::from(c.0) * f64::from(d.0));
        A(match bits64() % 3 {
            0 => faithful(f64::from(faithful(ab)) - f64::from(faithful(cd))),
            1 => faithful(ab - f64::from(faithful(cd))),
            _ => faithful(f64::from(faithful(ab)) - cd),
        })
    }
    fn dot(x: [Self; 3], y: [Self; 3]) -> Self {
        let p = [0, 1, 2].map(|k| f64::from(x[k].0) * f64::from(y[k].0));
        let order = match bits64() % 3 {
            0 => [0, 1, 2],
            1 => [1, 2, 0],
            _ => [2, 0, 1],
        };
        // ((p_i + p_j) + p_k) in each pairing; each sum fused with its product or not.
        let mut s = faithful(p[order[0]]);
        for &k in &order[1..] {
            s = if coin() {
                faithful(f64::from(s) + p[k])
            } else {
                faithful(f64::from(s) + f64::from(faithful(p[k])))
            };
        }
        A(s)
    }
    fn shifted(o: Self, a: Self, lam: Self, d: Self) -> Self {
        let (o, a, y) = (f64::from(o.0), f64::from(a.0), f64::from(lam.0) * f64::from(d.0));
        // The product fused with its sum or not, and the three terms in any association.
        let y = if coin() { y } else { f64::from(faithful(y)) };
        A(match bits64() % 3 {
            0 => faithful(f64::from(faithful(o - a)) + y),
            1 => faithful(f64::from(faithful(o + y)) - a),
            _ => faithful(o + f64::from(faithful(y - a))),
        })
    }
    fn exceeds(x: Self, y: Self, r: Self) -> bool {
        match bits64() % 3 {
            0 => (x - y) > r,
            1 => x > (y + r),
            _ => (x - r) > y,
        }
    }
}

/// The guard band (plans/speed.md §S3 rule 7): on every case of the check row, the kernel's
/// arithmetic with adversarial rounding, order and fusion answers a query clearly only when
/// the CPU operation's `f64` answer is that one; the confirmed answers are the CPU's. Two
/// roundings per case, each on about a thousand queries of each kind (the rounds take
/// alternate queries of the larger kinds; `PXC_GUARD_ROUNDS` asks for more, for a longer run in
/// release), the index whole in one round and in parts in the other. A clear answer that is
/// wrong fails the test, whatever the share.
#[test]
fn no_clear_answer_differs_from_the_cpu_under_adversarial_rounding() {
    let rounds: usize = std::env::var("PXC_GUARD_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    for (k, name) in CASES.iter().enumerate() {
        let c = case(k);
        let cpu = cpu_answers(&c);
        let layouts =
            [Layout::of(&c.index).unwrap(), Layout::split(&c.index, split_bytes(&c.index).unwrap()).unwrap()];
        let extras = FACINGS.map(|f| Extra::of(&layouts[0], &c.volume, c.merge, f, &c.tops));
        let mut close = [0usize; 3];
        let mut asked = [0usize; 3];
        let mut among = 0usize;
        let mut device_close = 0usize;
        for round in 0..rounds {
            seed(1 + 31 * k as u64 + round as u64);
            let layout = &layouts[round % 2];
            let pick = |len: usize, i: usize| {
                let stride = len.div_ceil(1000).max(1);
                stride == 1 || i % stride == round % stride
            };
            for (i, q) in c.segments.iter().enumerate().filter(|(i, _)| pick(c.segments.len(), *i)) {
                asked[0] += 1;
                // A clear answer is confirmed as it is: a wrong one shows here.
                let a = segment_answer(segment::<A>(layout, &encode_segment(layout, q))).unwrap();
                if a == SegmentAnswer::Close {
                    close[0] += 1;
                }
                assert_eq!(
                    cpu[0][i],
                    seen(c.index.confirm_segment(q, a)),
                    "{name}: segment {i} {q:?}: {a:?}"
                );
            }
            for (i, r) in c.rays.iter().enumerate().filter(|(i, _)| pick(c.rays.len(), *i)) {
                asked[1] += 1;
                let a = first_answer(first_hit::<A>(layout, &encode_ray(layout, r), 0.0)).unwrap();
                let face = c.index.confirm_first(r, a).map_or(u32::MAX, |h| h.face);
                if a == FirstAnswer::Close {
                    close[1] += 1;
                }
                if let FirstAnswer::Among { lo, hi, .. } = a {
                    among += 1;
                    // A finite interval holds the t of the CPU's first hit, which exists.
                    if hi.is_finite() {
                        let h = c.index.confirm_first(r, a);
                        assert!(
                            h.is_some_and(|h| f64::from(lo) <= h.t && h.t <= f64::from(hi)),
                            "{name}: first hit {i} {r:?}: CPU hit {h:?} outside [{lo}, {hi}]"
                        );
                    }
                }
                assert_eq!(cpu[1][i], face, "{name}: first hit {i} {r:?}: {a:?}");
                // The same ray with its direction made on the device (module document, "A
                // direction made on the device"): each component off by up to `x` beyond the
                // host's rounding, in either direction; its clear answers are still the CPU's.
                let x = (8.0 * f64::from(U)) * r.dir.amax();
                let off = Vector3::from_fn(|_, _| if coin() { x } else { -x } * 0.999);
                let mut q = encode_ray(layout, &Ray { dir: r.dir + off, ..*r });
                q[3] = encode_ray(layout, r)[3];
                let d = first_answer(first_hit::<A>(layout, &q, x as f32)).unwrap();
                let face = c.index.confirm_first(r, d).map_or(u32::MAX, |h| h.face);
                assert_eq!(cpu[1][i], face, "{name}: first hit {i} {r:?} made on the device: {d:?}");
                let t = match d {
                    FirstAnswer::Hit { face: f, lo, hi } => {
                        Some((c.index.intersect_face(f, &r.origin, &r.dir), lo, hi))
                    }
                    FirstAnswer::Among { lo, hi, .. } if hi.is_finite() => {
                        Some((c.index.confirm_first(r, d).map(|h| h.t), lo, hi))
                    }
                    _ => None,
                };
                if let Some((t, lo, hi)) = t {
                    assert!(
                        t.is_some_and(|t| f64::from(lo) <= t && t <= f64::from(hi)),
                        "{name}: first hit {i} {r:?} made on the device: CPU t {t:?} outside [{lo}, {hi}]"
                    );
                }
                device_close += usize::from(d == FirstAnswer::Close);
                if let FirstAnswer::Hit { face: f, lo, hi } = a {
                    assert_eq!(cpu[1][i], f, "{name}: first hit {i} {r:?} is clear and wrong");
                    // The interval holds the CPU's t (the colour pass decides nearness on it).
                    let t = c.index.intersect_face(f, &r.origin, &r.dir);
                    assert!(
                        t.is_some_and(|t| f64::from(lo) <= t && t <= f64::from(hi)),
                        "{name}: first hit {i} {r:?}: CPU t {t:?} outside [{lo}, {hi}]"
                    );
                }
            }
            for (n, (facing, extra)) in FACINGS.into_iter().zip(&extras).enumerate() {
                for (i, r) in c.tops.iter().enumerate().filter(|(i, _)| pick(c.tops.len(), *i)) {
                    asked[2] += 1;
                    let at = n * c.tops.len() + i;
                    let a = front_answer(front_hits::<A>(layout, extra, &encode_ray(layout, r))).unwrap();
                    let f = c.index.confirm_front(r, &c.volume, c.merge, facing, a);
                    if a == FrontAnswer::Close {
                        close[2] += 1;
                    }
                    assert_eq!(
                        (cpu[2][at], cpu[3][at]),
                        (f.map_or(u32::MAX, |f| f.face), f.map_or(0, |f| f.layers)),
                        "{name}: {facing:?} hits {i} {r:?}: {a:?}"
                    );
                    match a {
                        FrontAnswer::Top { face, layers } => {
                            assert_eq!(
                                (cpu[2][at], cpu[3][at]),
                                (face, layers),
                                "{name}: {facing:?} {i} clear and wrong"
                            )
                        }
                        FrontAnswer::Miss => {
                            assert_eq!(cpu[2][at], u32::MAX, "{name}: {facing:?} {i} clear and wrong")
                        }
                        FrontAnswer::Close => {}
                    }
                }
            }
        }
        let share = |n: usize, of: usize| 100.0 * n as f64 / of.max(1) as f64;
        eprintln!(
            "{name}: close {:.1} % of {} segments, {:.1} % of {} rays ({:.1} % among faces; {:.1} % with \
             directions made on the device), {:.1} % of {} front queries",
            share(close[0], asked[0]),
            asked[0],
            share(close[1], asked[1]),
            asked[1],
            share(among, asked[1]),
            share(device_close, asked[1]),
            share(close[2], asked[2]),
            asked[2]
        );
        // The guard is not so wide that the device decides nothing: on the plain scenes most
        // queries are clear (a wide guard is a cost, never an error, so only a coarse bound).
        if k == 0 || k == 5 {
            assert!(share(close.iter().sum(), asked.iter().sum()) < 10.0, "{name}: {close:?} of {asked:?}");
        }
        // Rays through shared edges and vertices: the device names the faces a ray may hit
        // there, so the CPU tests those alone instead of walking the index (pxc-80sv).
        if k == 1 {
            assert!(among > 0 && among > close[1], "{name}: {among} among faces, {} close", close[1]);
        }
    }
}

fn seen(s: Seen) -> u32 {
    match s {
        Seen::Visible => 0,
        Seen::Occluded => 1,
        Seen::Undecided => 2,
    }
}

/// The depth in groups of the tree under node `i` of a part (a leaf: 0).
fn depth(part: &Part, i: usize) -> u32 {
    let n = part.nodes[i];
    group(n[3], n[7]).map(|k| 1 + depth(part, k)).max().unwrap_or(0)
}

/// The cut into parts (module document, "The parts"): at every part size, from a leaf's to the
/// whole index, each part's nodes, slots and corners fit the size, each face is in one slot of
/// one part with its own corners (positions and vertex ids), every node of a part is reached
/// from its root, and the kernel's answers (its `f32` mirror) are those of the index in one
/// part, query by query, for the three kinds.
#[test]
fn the_parts_change_no_answer() {
    for (k, name) in CASES.iter().enumerate() {
        let c = case(k);
        let whole = Layout::of(&c.index).unwrap();
        let extras = FACINGS.map(|f| Extra::of(&whole, &c.volume, c.merge, f, &c.tops));
        let answers = |l: &Layout| {
            let s: Vec<[u32; 2]> =
                c.segments.iter().map(|q| segment::<f32>(l, &encode_segment(l, q))).collect();
            let f: Vec<[u32; FIRST_WORDS]> =
                c.rays.iter().map(|r| first_hit::<f32>(l, &encode_ray(l, r), 0.0)).collect();
            let t: Vec<[u32; 2]> = extras
                .iter()
                .flat_map(|e| c.tops.iter().map(|r| front_hits::<f32>(l, e, &encode_ray(l, r))))
                .collect();
            (s, f, t)
        };
        let expected = answers(&whole);
        for bytes in [256, 1024, split_bytes(&c.index).unwrap(), u64::MAX] {
            let layout = Layout::split(&c.index, bytes).unwrap();
            assert_eq!(layout.is_empty(), c.index.triangles.is_empty(), "{name}");
            let mut faces = vec![0u32; c.index.triangles.len()];
            for part in &layout.parts {
                let fits = |n: usize, b: u64| bytes == u64::MAX || n as u64 * b <= bytes.max(256);
                assert!(fits(part.nodes.len(), NODE_BYTES), "{name}: {} nodes in {bytes}", part.nodes.len());
                assert!(fits(part.slots.len(), SLOT_BYTES), "{name}: {} slots in {bytes}", part.slots.len());
                assert!(
                    fits(part.corners.len(), CORNER_BYTES),
                    "{name}: {} corners in {bytes}",
                    part.corners.len()
                );
                let mut reached = vec![false; part.nodes.len()];
                let mut todo = vec![0usize];
                while let Some(i) = todo.pop() {
                    reached[i] = true;
                    todo.extend(group(part.nodes[i][3], part.nodes[i][7]));
                }
                assert!(reached.iter().all(|r| *r), "{name}: a node of a part is not under its root");
                for slot in &part.slots {
                    faces[slot[0] as usize] += 1;
                    let t = c.index.triangles[slot[0] as usize];
                    for (v, &corner) in t.iter().zip(&slot[1..]) {
                        let w = part.corners[corner as usize];
                        let p = c.index.vertices[*v as usize] - whole.centre;
                        assert_eq!(
                            w,
                            [(p.x as f32).to_bits(), (p.y as f32).to_bits(), (p.z as f32).to_bits(), *v]
                        );
                    }
                }
            }
            assert!(faces.iter().all(|f| *f == 1), "{name}: a face is not in exactly one part");
            if bytes == 256 && c.index.triangles.len() > 100 {
                assert!(layout.part_count() > 10, "{name}: {} parts of {bytes} bytes", layout.part_count());
            }
            assert!(answers(&layout) == expected, "{name}: the answers in parts of {bytes} bytes differ");
        }
    }
}

/// The stack bound (module document): the median split gives the depth `⌈log₂⌈n/4⌉⌉`, half of
/// it in groups (rounded up), so the deepest tree a `u32` face count can make needs 1 + 3·15
/// entries of the stack of 48. The face counts just past a power of two make the deepest trees
/// of their size. A tree deeper than the stack (one read from a damaged cache) makes the query
/// close, never a wrong answer.
#[test]
fn the_stack_holds_the_deepest_tree_and_a_deeper_one_is_close() {
    let binary = |n: u64| (n.div_ceil(LEAF_FACES as u64) as f64).log2().ceil().max(0.0) as u32;
    let bound = |n: u64| binary(n).div_ceil(2);
    assert!((GROUP as u32 - 1) * bound(u64::from(u32::MAX)) < STACK as u32);
    for n in [1usize, 4, 5, 9, 17, 4 * 64 + 1, 4 * 256 + 1] {
        let (mut positions, mut faces) = (Vec::new(), Vec::new());
        for f in 0..n {
            let x = f as f64;
            positions.extend([[x, 0.0, 0.0], [x + 0.5, 1.0, 0.0], [x, 0.0, 1.0]]);
            faces.push([3 * f as u32, 3 * f as u32 + 1, 3 * f as u32 + 2]);
        }
        let layout = Layout::of(&SurfaceIndex::new(&positions, &faces).unwrap()).unwrap();
        assert_eq!(depth(&layout.parts[0], 0), bound(n as u64), "{n} faces");
    }
    // A chain of inner nodes, each with the next one and a leaf in its group, so that the leaves
    // wait on the stack; the ray meets every box and misses the face. 40 fit the stack, 60 do
    // not.
    let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let chain = |levels: usize| {
        let mut layout = Layout::of(&SurfaceIndex::new(&positions, &[[0, 1, 2]]).unwrap()).unwrap();
        let leaf = layout.parts[0].nodes[0];
        // Inner node k at 2k - 1 (the root at 0), its group at 2k + 1 (the next inner node; after
        // the last, a leaf) and 2k + 2 (a leaf).
        let mut nodes = vec![leaf; 2 * levels + 1];
        for k in 0..levels {
            let mut inner = leaf;
            inner[3] = 2 * k as u32 + 1;
            inner[7] = INNER | 2;
            nodes[(2 * k).saturating_sub(1)] = inner;
        }
        layout.parts[0].nodes = nodes;
        let r = Ray { origin: Vector3::new(0.8, 0.8, -1.0), dir: Vector3::z(), t_max: 3.0 };
        first_answer(first_hit::<f32>(&layout, &encode_ray(&layout, &r), 0.0)).unwrap()
    };
    assert_eq!(chain(40), FirstAnswer::Miss);
    assert_eq!(chain(60), FirstAnswer::Close);
}

/// Tier 0, no GPU: on wgpu's noop device the WGSL compiles (its three entry points), the
/// bindings validate, and the queries dispatch in the asked number of passes; the noop device
/// computes nothing, so its answers read as never written, which the reader refuses.
#[test]
fn the_kernel_compiles_and_dispatches_on_the_noop_device() {
    let runner = parallaxcraft_gpu::runner::noop();
    assert!(runner.is_some(), "wgpu's noop device opens");
    let Some(runner) = runner else { return };
    let c = case(0);
    let cancel = AtomicBool::new(false);
    let rays = GpuRays::new(&runner, &c.index, 100, &cancel).unwrap();
    let layout = Layout::of(&c.index).unwrap();
    let words: Vec<[u32; 8]> = c.rays.iter().map(|r| encode_ray(&layout, r)).collect();
    for entry in ["segment", "first_hit", "front_hits"] {
        let mut answers = Vec::new();
        let stats = rays
            .dispatch(
                entry,
                words.len(),
                |i| words[i],
                None,
                &Extra::of(&layout, &c.volume, c.merge, Facing::Any, &c.tops),
                &mut answers,
                Ok::<_, GpuError>,
            )
            .unwrap();
        assert_eq!(answers.len(), words.len());
        assert_eq!((stats.passes as usize, stats.items as usize), (words.len().div_ceil(100), words.len()));
    }
    // Rays of one origin go as four words each (the noop device writes no answer).
    assert!(shared_origin(&layout, &c.rays[..3]).is_some() && shared_origin(&layout, &c.rays).is_none());
    assert!(matches!(rays.first_hits(&c.rays[..3]), Err(GpuError::Kernel(_))));
    // In parts: one dispatch a part, each with its passes, the state words bound.
    let parts = GpuRays::in_parts(&runner, &c.index, 100, &cancel, split_bytes(&c.index).unwrap()).unwrap();
    assert!(parts.part_count() >= 3, "{} parts", parts.part_count());
    for entry in ["segment", "first_hit", "front_hits"] {
        let mut answers = Vec::new();
        let stats = parts
            .dispatch(
                entry,
                words.len(),
                |i| words[i],
                None,
                &Extra::of(&layout, &c.volume, c.merge, Facing::Any, &c.tops),
                &mut answers,
                Ok::<_, GpuError>,
            )
            .unwrap();
        assert_eq!(answers.len(), words.len());
        assert_eq!(stats.passes as usize, parts.part_count() * words.len().div_ceil(100));
    }
    // An empty index never reaches the device: the host answers.
    let e = case(4);
    let empty = GpuRays::new(&runner, &e.index, 100, &cancel).unwrap();
    assert_eq!(confirmed_answers(&e, &empty, false).unwrap(), cpu_answers(&e));
    assert_eq!(confirmed_answers(&e, &empty, true).unwrap(), cpu_answers(&e));
}
