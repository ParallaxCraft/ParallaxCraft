//! The check row of `fusion.points` (plans/speed.md §S3 "Check, self-test, report"; §S4 "C6
//! dense cloud"): the CPU kernel and the GPU path on one input, compared group by group.
//!
//! **The band** (the error budget of `f32` in the method). The sample set and its order are the
//! CPU's own; the sums inside a node are `f32`, so where two samples' weights or two seed tests
//! are within its rounding, the device may take the other order or the other side, and a node's
//! groups change as a whole. So the band is on shares, not on every value:
//!
//! - the nodes whose groups differ in count or in their image lists: at most 0.1 % of the nodes
//!   with groups on either path;
//! - the groups of the other nodes with a position more than 1e-4 of the cell or a normal more
//!   than 0.01° from the CPU's: at most 0.1 % of them;
//! - the support decisions of their images that differ: at most the share of kernel 3 of C5
//!   (`parallaxcraft_mvs::gpu::check::EVIDENCE_SHARE`), the test being kernel 3's code;
//! - the point count within 0.2 %;
//! - the colours of the points kept on both paths with the same supporting images: within 1 of
//!   255 on every channel;
//! - two slab, batch and pass sizes give the same groups, marks and sums: the row's two pass
//!   sizes set all three ([`sizes_of`]).

use std::sync::atomic::AtomicBool;

use nalgebra::{UnitQuaternion, Vector3};
use parallaxcraft_artifact::depth::VolumeBox;
use parallaxcraft_gpu::GpuError;
use parallaxcraft_gpu::check::{KernelCheck, Output, Run, Tolerance, Values};
use parallaxcraft_gpu::runner::Runner;
use parallaxcraft_mvs::DepthParams;
use parallaxcraft_mvs::gpu::check::EVIDENCE_SHARE;
use parallaxcraft_mvs::testkit::{Quad, TestScene, plane_scene};

use super::{IMAGE_BITS, KERNEL, Made, PASS_ITEMS, SUPPORTED, Sizes, make};
use crate::cloud::{self, FusionSource};
use crate::colour::linear_to_srgb8;
use crate::lattice::{Lattice, Tile};
use crate::params::FusionParams;
use crate::testkit::analytic;

/// The bars of the band (module text).
pub const NODE_SHARE: f64 = 1e-3;
pub const GROUP_SHARE: f64 = 1e-3;
pub const POSITION_CELLS: f64 = 1e-4;
pub const NORMAL_DEG: f64 = 0.01;
pub const POINT_COUNT: f64 = 2e-3;
pub const COLOUR_STEPS: f64 = 1.0;

/// The sizes of a run of the row with pass size `pass_items`: small passes come with small slabs
/// and batches, so that the two runs of a case cut the work differently.
pub fn sizes_of(pass_items: u64) -> Sizes {
    if pass_items >= PASS_ITEMS {
        Sizes::default()
    } else {
        Sizes {
            pass_items,
            slab_bytes: pass_items << 9,
            resident_bytes: pass_items << 12,
            batch_bytes: pass_items << 11,
            photo_bytes: pass_items << 11,
        }
    }
}

fn measure(name: &'static str, value: f64, bar: f64) -> Output {
    Output { name, values: Values::Measure { value, bar }, valid: None }
}

fn kernel_error(e: impl std::fmt::Debug) -> GpuError {
    GpuError::Kernel(format!("{KERNEL} check: {e:?}"))
}

/// Runs `source` on the CPU kernel and on the GPU (sizes of `pass_items`) and compares: the row's
/// outputs.
pub fn points_run<S: FusionSource + Sync>(
    runner: &Runner,
    source: &S,
    lattice: &Lattice,
    params: &FusionParams,
    dp: &DepthParams,
    pass_items: u64,
) -> Result<Run, GpuError>
where
    S::Error: Send + std::fmt::Debug,
{
    let tile = Tile::whole(lattice);
    let cpu = cloud::steps(source, lattice, &tile, params, dp).map_err(kernel_error)?;
    let cancel = AtomicBool::new(false);
    let gpu = match make(runner, source, lattice, &tile, params, dp, &sizes_of(pass_items), &cancel) {
        Ok(m) => m,
        Err(super::GpuFuseError::Gpu(e)) => return Err(e),
        Err(super::GpuFuseError::Fuse(e)) => return Err(kernel_error(e)),
    };
    Ok(Run { outputs: compare(&cpu, &gpu, params), stats: gpu.report.stats })
}

/// The colour of a group from its device sums, as the GPU path stores it.
fn gpu_colour(s: &[f32; 4]) -> [u8; 3] {
    let s = s.map(f64::from);
    if s[3] > 0.0 {
        [linear_to_srgb8(s[0] / s[3]), linear_to_srgb8(s[1] / s[3]), linear_to_srgb8(s[2] / s[3])]
    } else {
        [128, 128, 128]
    }
}

fn compare(cpu: &cloud::Steps, gpu: &Made, params: &FusionParams) -> Vec<Output> {
    let g = &gpu.groups;
    let c = &cpu.candidates;
    // The groups of each node on both paths, in node order (both lists are).
    let (mut nodes, mut differ) = (0u64, 0u64);
    let (mut equal_groups, mut position_off, mut normal_off) = (0u64, 0u64, 0u64);
    let mut worst = [0f64; 2];
    let (mut decisions, mut other_decisions) = (0u64, 0u64);
    let mut colour_worst = 0f64;
    let (mut a, mut b) = (0usize, 0usize);
    while a < c.len() || b < g.pos.len() {
        let key_a = c.get(a).map_or(u64::MAX, |x| x.node);
        let key_b = g.info.get(b).map_or(u64::MAX, |i| gpu.node_keys[i[0] as usize]);
        let key = key_a.min(key_b);
        let a1 = a + c[a..].iter().take_while(|x| x.node == key).count();
        let b1 = b + g.info[b..].iter().take_while(|i| gpu.node_keys[i[0] as usize] == key).count();
        nodes += 1;
        let images = |j: usize| -> Vec<u32> {
            let i = g.info[j];
            g.entries[i[1] as usize..(i[1] + i[2]) as usize].iter().map(|e| e & IMAGE_BITS).collect()
        };
        let same = a1 - a == b1 - b
            && (a..a1).zip(b..b1).all(|(x, y)| {
                let r = c[x].first as usize..c[x].first as usize + usize::from(c[x].count);
                cpu.flat[r] == images(y)[..]
            });
        if !same {
            differ += 1;
        } else {
            for (x, y) in (a..a1).zip(b..b1) {
                equal_groups += 1;
                let node = gpu.node_coords[g.info[y][0] as usize];
                let off = g.pos[y];
                let far = (0..3)
                    .any(|k| (c[x].p[k] - (f64::from(node[k]) + f64::from(off[k]))).abs() > POSITION_CELLS);
                // The angle by atan2: acos of a dot product near 1 turns the rounding of two
                // f32 unit vectors (1e-7) into 0.03°.
                let n = Vector3::new(
                    f64::from(g.normal[y][0]),
                    f64::from(g.normal[y][1]),
                    f64::from(g.normal[y][2]),
                );
                let m = c[x].n.cast::<f64>();
                let angle = n.cross(&m).norm().atan2(n.dot(&m)).to_degrees();
                position_off += u64::from(far);
                normal_off += u64::from(angle > NORMAL_DEG);
                worst =
                    [
                        worst[0].max(c[x].p.iter().enumerate().fold(0f64, |w, (k, v)| {
                            w.max((v - (f64::from(node[k]) + f64::from(off[k]))).abs())
                        })),
                        worst[1].max(angle),
                    ];
                let first = g.info[y][1] as usize;
                let mut same_support = true;
                for k in 0..usize::from(c[x].count) {
                    decisions += 1;
                    let on_gpu = g.entries[first + k] & SUPPORTED != 0;
                    if on_gpu != cpu.supported[c[x].first as usize + k] {
                        other_decisions += 1;
                        same_support = false;
                    }
                }
                if let Some(colours) = &cpu.colours
                    && same_support
                    && cpu.keep[x]
                    && g.marks[y][1] != 0
                {
                    let mine = gpu_colour(&g.sums[y]);
                    for k in 0..3 {
                        colour_worst =
                            colour_worst.max((f64::from(mine[k]) - f64::from(colours[x][k])).abs());
                    }
                }
            }
        }
        a = a1;
        b = b1;
    }
    let share = |n: u64, of: u64| if of == 0 { 0.0 } else { n as f64 / of as f64 };
    let kept_cpu = cpu.keep.iter().filter(|k| **k).count() as f64;
    let kept_gpu = g.marks.iter().filter(|m| m[1] != 0).count() as f64;
    let mut bytes: Vec<u32> = Vec::new();
    for j in 0..g.pos.len() {
        bytes.extend(g.pos[j].map(f32::to_bits));
        bytes.extend(g.normal[j].map(f32::to_bits));
        bytes.extend(g.info[j]);
        bytes.extend(g.marks[j]);
        if params.colours {
            bytes.extend(g.sums[j].map(f32::to_bits));
        }
    }
    bytes.extend(&g.entries);
    vec![
        measure("nodes whose groups differ (share)", share(differ, nodes), NODE_SHARE),
        measure(
            "groups of equal nodes past 1e-4 cell (share)",
            share(position_off, equal_groups),
            GROUP_SHARE,
        ),
        measure("groups of equal nodes past 0.01° (share)", share(normal_off, equal_groups), GROUP_SHARE),
        // The largest differences, for the report: their bars are the shares above.
        measure("largest position difference (cells)", worst[0], f64::INFINITY),
        measure("largest normal difference (degrees)", worst[1], f64::INFINITY),
        measure("support decisions that differ (share)", share(other_decisions, decisions), EVIDENCE_SHARE),
        measure(
            "point count (relative difference)",
            if kept_cpu > 0.0 { (kept_gpu - kept_cpu).abs() / kept_cpu } else { kept_gpu },
            POINT_COUNT,
        ),
        measure("colour of equal points (largest step of 255)", colour_worst, COLOUR_STEPS),
        Output { name: "groups, marks and sums", values: Values::GpuBytes(bytes), valid: None },
    ]
}

/// The row: the stage-test scenes of `crate::tests` on analytic depth.
#[derive(Debug)]
pub struct PointsCheck;

/// The check row of [`KERNEL`].
pub static POINTS_CHECK: PointsCheck = PointsCheck;

/// The cases: the scene, the cell and the parameters.
fn case(case: usize) -> (TestScene, f64, FusionParams) {
    let cell = 4.0 / 60.0;
    match case {
        0 => (plane_scene(3, 0.4, 4.0, 0.3, (64, 48), 60.0), cell, FusionParams::default()),
        1 => {
            // Two surfaces 1.8 cells apart (nodes with two groups), in a work volume rotated
            // against them, with a cap of two check images.
            let gap = 1.8 * cell;
            let quad = |x: f64, z: f64, seed| Quad {
                origin: Vector3::new(x, -3.0, z),
                u: Vector3::new(3.0, 0.0, 0.0),
                v: Vector3::new(0.0, 6.0, 0.0),
                seed,
                cell: 0.1,
            };
            let z0 = 4.0 + 0.37 * cell;
            let q = UnitQuaternion::from_euler_angles(0.4, 0.1, 0.0);
            let c = q * Vector3::new(0.0, 0.0, 4.0);
            let scene = TestScene {
                quads: vec![quad(-3.0, z0, 1), quad(0.0, z0 + gap, 2)],
                cameras: plane_scene(4, 0.5, 4.0, 0.0, (64, 48), 60.0).cameras,
                volume: VolumeBox {
                    rotation: [q.w, q.i, q.j, q.k],
                    min: [c.x - 1.5, c.y - 1.5, c.z - 1.0],
                    max: [c.x + 1.5, c.y + 1.5, c.z + 1.0],
                },
                background: 128,
            };
            (scene, cell, FusionParams { max_check_images: Some(2), ..FusionParams::default() })
        }
        _ => {
            // A plane crossing the faces of a rotated work volume (groups outside it).
            let mut scene = plane_scene(3, 0.4, 4.0, 0.2, (64, 48), 60.0);
            let q = UnitQuaternion::from_euler_angles(0.3, -0.2, 0.7);
            let c = q * Vector3::new(0.0, 0.0, 4.0);
            scene.volume = VolumeBox {
                rotation: [q.w, q.i, q.j, q.k],
                min: [c.x - 1.0, c.y - 1.0, c.z - 1.0],
                max: [c.x + 1.0, c.y + 1.0, c.z + 1.0],
            };
            (scene, cell, FusionParams::default())
        }
    }
}

impl KernelCheck for PointsCheck {
    fn kernel(&self) -> &'static str {
        KERNEL
    }

    fn tolerance(&self) -> Tolerance {
        // Every comparison is a measure with its own bar (module text).
        Tolerance { abs: 0.0, ulps: 0 }
    }

    fn invariants(&self) -> &'static str {
        "the CPU's samples and node order; integer counts; groups, support, thinning and colour within the band of the module text; two slab, batch and pass sizes give the same bytes"
    }

    fn cases(&self) -> &'static [&'static str] {
        &[
            "a tilted plane, three cameras of 64 x 48",
            "two surfaces 1.8 cells apart in a rotated work volume, a cap of two check images",
            "a plane crossing the faces of a rotated work volume",
        ]
    }

    fn pass_sizes(&self) -> [u64; 2] {
        [64, PASS_ITEMS]
    }

    fn run(&self, runner: &Runner, case_index: usize, pass_items: u64) -> Result<Run, GpuError> {
        let (scene, cell, params) = case(case_index);
        let dp = DepthParams::default();
        let colours = [[0.2, 0.5, 0.8], [0.9, 0.1, 0.3], [0.4, 0.4, 0.4], [0.7, 0.6, 0.1]];
        let source = analytic(&scene, &colours, &dp).map_err(kernel_error)?;
        let lattice = Lattice::new(scene.volume, cell, params.max_cells_per_axis).map_err(kernel_error)?;
        points_run(runner, &source, &lattice, &params, &dp, pass_items)
    }
}
