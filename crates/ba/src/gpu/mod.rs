//! The adjustment's dense products on the GPU (pxc-8qf8): the product of [`crate::ozaki`] from
//! exact packed 8-bit residue products (`dot4I8Packed`, WGSL's packed integer dot product, on
//! the ordinary cores of any GPU), with the same bits as the CPU function
//! [`crate::ozaki::product_scaled`].
//!
//! The CPU scales the rows to integers (step 1 of the scheme: `O(rows · k)`), the GPU writes
//! their residues and computes the product (`O(m · n · k)`), and the CPU reads `C` back.

use std::sync::atomic::AtomicBool;

use parallaxcraft_gpu::error::GpuError;
use parallaxcraft_gpu::runner::{PassStats, Runner};

use crate::ozaki::{self, MODULI, ProductError, Scaled, Scheme};

/// The kernel's id (its pipelines' names start with it).
pub const KERNEL_ID: &str = "ba.ozaki";

const WGSL: &str = include_str!("ozaki.wgsl");

/// Output tile side of a workgroup.
const TILE: u64 = 64;

/// Words of a plane row are a multiple of this (the kernel's step along k).
const KC: usize = 16;

fn bytes_u32(values: impl Iterator<Item = u32>) -> Vec<u8> {
    values.flat_map(u32::to_le_bytes).collect()
}

/// The integers of rows `r0..r1` as little-endian bytes (on the threads).
fn ints_bytes(s: &Scaled, (r0, r1): (usize, usize)) -> Vec<u8> {
    use rayon::prelude::*;
    let ints = &s.ints[r0 * s.k..r1 * s.k];
    let mut out = vec![0u8; ints.len() * 8];
    out.par_chunks_mut(8 * 4096).zip(ints.par_chunks(4096)).for_each(|(o, v)| {
        for (d, x) in o.as_chunks_mut::<8>().0.iter_mut().zip(v) {
            *d = x.to_le_bytes();
        }
    });
    out
}

/// The words of a plane row of inner dimension `k`.
fn words_of(k: usize) -> usize {
    k.div_ceil(4).next_multiple_of(KC).max(KC)
}

/// The product `C = A Bᵀ` of [`ozaki::product`] on the GPU: `a` is `m × k`, `b` is `n × k`,
/// row-major; `C` is `m × n`, row-major. In passes of `pass_rows` rows of `C` (a multiple of
/// the tile, at least one tile).
pub fn product(
    runner: &Runner,
    a: &[f64],
    b: &[f64],
    (m, n, k): (usize, usize, usize),
    pass_rows: u64,
    cancel: &AtomicBool,
) -> Result<(Vec<f64>, PassStats), GpuError> {
    let wrong = |e: ProductError| GpuError::Kernel(format!("{KERNEL_ID}: {e}"));
    let scheme = Scheme::new(k).map_err(wrong)?;
    let sa = ozaki::scale_rows(a, m, scheme).map_err(wrong)?;
    let sb = ozaki::scale_rows(b, n, scheme).map_err(wrong)?;
    product_scaled(runner, &sa, &sb, pass_rows, cancel)
}

/// The residue planes of a block of rows on the device, with its exponents.
struct Planes {
    rows: (usize, usize),
    planes: parallaxcraft_gpu::runner::Buffer,
    exponents: parallaxcraft_gpu::runner::Buffer,
}

/// [`product`] from rows already scaled. The rows of A and of B go in blocks whose integers,
/// residues and part of C each fit one binding of the baseline; each block's residues are made
/// once, and C is computed block by block.
pub fn product_scaled(
    runner: &Runner,
    sa: &Scaled,
    sb: &Scaled,
    pass_rows: u64,
    cancel: &AtomicBool,
) -> Result<(Vec<f64>, PassStats), GpuError> {
    let (m, n, k) = (sa.rows, sb.rows, sa.k);
    let mut c = vec![0.0; m * n];
    if m == 0 || n == 0 {
        return Ok((c, PassStats::default()));
    }
    let too_large =
        |what: &str| GpuError::TooLarge(format!("{KERNEL_ID}: {what} of a {m} × {n} × {k} product"));
    let limits = runner.limits();
    let binding = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size) as usize;
    let words = words_of(k);
    let max_groups = limits.max_compute_workgroups_per_dimension as usize;
    // Rows per block: their residues, their integers, and a square part of C fit a binding.
    let by_planes = binding / (MODULI.len() * words * 4);
    let by_ints = binding / (k.max(1) * 8);
    let by_out = ((binding / 8) as f64).sqrt() as usize;
    let block = by_planes.min(by_ints).min(by_out).min(max_groups) / TILE as usize * TILE as usize;
    if block == 0 {
        return Err(too_large("a row"));
    }
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| too_large("a dimension"));
    let (k32, words32) = (to_u32(k)?, to_u32(words)?);
    let word_groups = to_u32(words.div_ceil(64))?;
    if word_groups as usize > max_groups {
        return Err(too_large("the inner dimension"));
    }

    #[cfg(test)]
    let started = std::time::Instant::now();
    let residues = runner.pipeline(&format!("{KERNEL_ID}.residues"), WGSL, "residues")?;
    let product = runner.pipeline(&format!("{KERNEL_ID}.product"), WGSL, "product")?;
    let storage = wgpu::BufferUsages::STORAGE;
    let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
    let crt = runner.upload("ozaki.crt", &bytes_u32(ozaki::crt_table().into_iter()), storage)?;
    let params = |label: &str, v: [u32; 8]| -> Result<_, GpuError> {
        let buf = runner.buffer(label, 32, uniform)?;
        runner.scoped(|| runner.queue().write_buffer(buf.wgpu(), 0, &bytes_u32(v.into_iter())))?;
        Ok(buf)
    };
    // The residues of every block of A and of B (one dispatch each).
    let make = |s: &Scaled| -> Result<Vec<Planes>, GpuError> {
        let mut out = Vec::new();
        for r0 in (0..s.rows).step_by(block) {
            let r1 = (r0 + block).min(s.rows);
            let rows = to_u32(r1 - r0)?;
            let ints = runner.upload("ozaki.ints", &ints_bytes(s, (r0, r1)), storage)?;
            let planes =
                runner.buffer("ozaki.planes", (MODULI.len() * (r1 - r0) * words * 4) as u64, storage)?;
            let exponents = runner.upload(
                "ozaki.exponents",
                &bytes_u32(s.exponents[r0..r1].iter().map(|&e| e as u32)),
                storage,
            )?;
            let pr = params("ozaki.residue_params", [0, 0, words32, 0, rows, k32, 0, 0])?;
            let bind = runner.scoped(|| {
                runner.device().create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ozaki.residues"),
                    layout: &residues.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: pr.binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: crt.binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: ints.binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: planes.binding() },
                    ],
                })
            })?;
            runner.run_passes(
                1,
                1,
                cancel,
                |encoder, _| {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("ozaki.residues"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&residues);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(word_groups, rows, 1);
                    Ok(())
                },
                |_, _| {},
            )?;
            out.push(Planes { rows: (r0, r1), planes, exponents });
        }
        Ok(out)
    };
    let blocks_a = make(sa)?;
    let blocks_b = make(sb)?;
    #[cfg(test)]
    let residues_done = started.elapsed();
    let mut stats = PassStats::default();
    #[cfg(test)]
    let mut download = std::time::Duration::ZERO;
    let pp = params("ozaki.product_params", [0; 8])?;
    for pa in &blocks_a {
        for pb in &blocks_b {
            let (ma, nb) = (pa.rows.1 - pa.rows.0, pb.rows.1 - pb.rows.0);
            let (m32, n32) = (to_u32(ma)?, to_u32(nb)?);
            let groups_x = to_u32(nb.div_ceil(TILE as usize))?;
            let out =
                runner.buffer("ozaki.out", (ma * nb * 8) as u64, storage | wgpu::BufferUsages::COPY_SRC)?;
            let bind = runner.scoped(|| {
                runner.device().create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ozaki.product"),
                    layout: &product.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: pp.binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: crt.binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: pa.planes.binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: pb.planes.binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: pa.exponents.binding() },
                        wgpu::BindGroupEntry { binding: 7, resource: pb.exponents.binding() },
                        wgpu::BindGroupEntry { binding: 8, resource: out.binding() },
                    ],
                })
            })?;
            // A pass covers whole tile rows of the block.
            let tile_rows = (ma as u64).div_ceil(TILE);
            let pass_tiles = (pass_rows / TILE).clamp(1, max_groups as u64);
            let s = runner.run_passes(
                tile_rows,
                pass_tiles,
                cancel,
                |encoder, tiles| {
                    let row0 = (tiles.start * TILE) as u32;
                    runner.queue().write_buffer(
                        pp.wgpu(),
                        0,
                        &bytes_u32([m32, n32, words32, row0, 0, 0, 0, 0].into_iter()),
                    );
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("ozaki.product"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&product);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(groups_x, (tiles.end - tiles.start) as u32, 1);
                    Ok(())
                },
                |_, _| {},
            )?;
            stats = if stats.passes == 0 { s } else { stats + s };
            #[cfg(test)]
            let t = std::time::Instant::now();
            let bytes = runner.download(&out)?;
            #[cfg(test)]
            {
                download += t.elapsed();
            }
            let values = bytes.as_chunks::<8>().0;
            for (r, row) in values.chunks_exact(nb).enumerate() {
                let dst = &mut c[(pa.rows.0 + r) * n + pb.rows.0..(pa.rows.0 + r) * n + pb.rows.1];
                for (d, v) in dst.iter_mut().zip(row) {
                    *d = f64::from_le_bytes(*v);
                }
            }
        }
    }
    #[cfg(test)]
    if std::env::var_os("PXC_OZAKI_PHASES").is_some() {
        eprintln!(
            "PHASES {m}x{n}x{k}: blocks {}x{} of {block} rows; residues {:.1} ms, products {:.1} ms (download {:.1} ms), all {:.1} ms",
            blocks_a.len(),
            blocks_b.len(),
            residues_done.as_secs_f64() * 1e3,
            (started.elapsed() - residues_done).as_secs_f64() * 1e3,
            download.as_secs_f64() * 1e3,
            started.elapsed().as_secs_f64() * 1e3
        );
    }
    Ok((c, stats))
}

/// The products of [`crate::dense`] on the GPU from [`MIN_GPU_WORK`] multiply-adds up, the
/// smaller ones on the CPU threads (their transfers and passes would cost more than they save).
#[derive(Debug)]
pub struct GpuProducts<'a> {
    pub runner: &'a Runner,
    pub cancel: &'a AtomicBool,
    /// The smallest product (m · n · k) sent to the GPU.
    pub min_work: usize,
}

/// The default of [`GpuProducts::min_work`].
pub const MIN_GPU_WORK: usize = 1 << 27;

impl crate::dense::Products for GpuProducts<'_> {
    fn product(&self, a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Option<Vec<f64>> {
        if m * n * k < self.min_work {
            return crate::dense::CpuProducts.product(a, b, m, n, k);
        }
        product(self.runner, a, b, (m, n, k), 1 << 20, self.cancel).ok().map(|(c, _)| c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(rows: usize, k: usize, seed: u64, spread: bool) -> Vec<f64> {
        let mut s = seed;
        (0..rows * k)
            .map(|i| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = ((s >> 11) as f64) / (1u64 << 53) as f64 * 2.0 - 1.0;
                if spread { v * 10f64.powi((i % 13) as i32 - 6) } else { v }
            })
            .collect()
    }

    /// Tier 0, no GPU: on wgpu's noop device the WGSL compiles, the bindings validate and both
    /// kernels dispatch.
    #[test]
    fn the_kernel_compiles_and_dispatches_on_the_noop_device() -> Result<(), String> {
        let runner = parallaxcraft_gpu::runner::noop().ok_or("wgpu's noop device opens")?;
        let (m, n, k) = (70, 5, 33);
        let (a, b) = (matrix(m, k, 1, false), matrix(n, k, 2, false));
        let cancel = AtomicBool::new(false);
        product(&runner, &a, &b, (m, n, k), 64, &cancel).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// On a real GPU the kernel gives the bits of the CPU function, for shapes past and inside
    /// one tile, an inner dimension that is not a multiple of the word step, rows spread over
    /// twelve orders of magnitude, and two pass sizes.
    #[test]
    #[ignore = "needs a GPU (pxc-8qf8)"]
    fn the_kernel_gives_the_cpu_bits() -> Result<(), String> {
        let runner =
            Runner::open(&parallaxcraft_gpu::setting::GpuSetting::Auto).map_err(|e| e.to_string())?;
        let cancel = AtomicBool::new(false);
        for (m, n, k, spread) in
            [(1, 1, 1, false), (70, 130, 257, false), (129, 64, 1000, true), (200, 333, 64, true)]
        {
            let (a, b) = (matrix(m, k, 3, spread), matrix(n, k, 4, spread));
            let want = ozaki::product(&a, &b, m, n, k).map_err(|e| e.to_string())?;
            for pass_rows in [64, 1 << 20] {
                let (got, _) =
                    product(&runner, &a, &b, (m, n, k), pass_rows, &cancel).map_err(|e| e.to_string())?;
                let differ = got.iter().zip(&want).filter(|(g, w)| g.to_bits() != w.to_bits()).count();
                assert_eq!(differ, 0, "{m} × {n} × {k}: {differ} of {} entries differ", want.len());
            }
        }
        Ok(())
    }

    /// The rate of the kernel against the CPU (pxc-8qf8 measure): per size, the GPU product's
    /// wall (scaling on the CPU, upload, residues, product, download) and its passes' GPU time,
    /// the plain `f64` product on the CPU threads, in GFLOP/s of `2 m n k`. `PXC_OZAKI_SIZES`:
    /// a comma list of `m x n x k`.
    #[test]
    #[ignore = "needs a GPU; a measure (pxc-8qf8)"]
    fn product_rate() -> Result<(), String> {
        use crate::dense::Products;
        use std::time::Instant;
        let runner =
            Runner::open(&parallaxcraft_gpu::setting::GpuSetting::Auto).map_err(|e| e.to_string())?;
        eprintln!("RATE device {}", runner.info().name);
        let cancel = AtomicBool::new(false);
        let sizes = std::env::var("PXC_OZAKI_SIZES")
            .unwrap_or_else(|_| "512x512x512,1024x1024x1024,2048x2048x2048,2048x2048x4096".into());
        for size in sizes.split(',') {
            let d: Vec<usize> = size.split('x').filter_map(|v| v.parse().ok()).collect();
            let (m, n, k) = (d[0], d[1], d[2]);
            let (a, b) = (matrix(m, k, 5, false), matrix(n, k, 6, false));
            let flop = 2.0 * (m * n * k) as f64;
            // A warm-up compiles the pipelines.
            product(&runner, &a[..k], &b[..k], (1, 1, k), 1 << 20, &cancel).map_err(|e| e.to_string())?;
            let mut best = (f64::MAX, f64::MAX);
            let mut got = Vec::new();
            for _ in 0..3 {
                let t = Instant::now();
                let (c, stats) =
                    product(&runner, &a, &b, (m, n, k), 1 << 20, &cancel).map_err(|e| e.to_string())?;
                let wall = t.elapsed().as_secs_f64();
                best = (best.0.min(wall), best.1.min(stats.gpu_time().as_secs_f64()));
                got = c;
            }
            let mut cpu = f64::MAX;
            let mut plain = Vec::new();
            for _ in 0..3 {
                let t = Instant::now();
                plain = crate::dense::CpuProducts.product(&a, &b, m, n, k).unwrap_or_default();
                cpu = cpu.min(t.elapsed().as_secs_f64());
            }
            let worst = got.iter().zip(&plain).map(|(g, p)| (g - p).abs()).fold(0.0f64, f64::max);
            eprintln!(
                "RATE {m}x{n}x{k}: gpu wall {:.1} ms ({:.0} GFLOP/s), passes {:.1} ms ({:.0} GFLOP/s); cpu f64 {:.1} ms ({:.0} GFLOP/s); max |gpu - cpu f64| {worst:.2e}",
                best.0 * 1e3,
                flop / best.0 / 1e9,
                best.1 * 1e3,
                flop / best.1 / 1e9,
                cpu * 1e3,
                flop / cpu / 1e9,
            );
        }
        Ok(())
    }

    /// Replays the factorisation of a dumped reduced camera system (pxc-8qf8 measure;
    /// `PXC_REDUCED_DUMP`: a file written by a temporary hook in `lm::solve_step`, kept out of the
    /// product: "PXCRS1\0\0", the node count, the widths, the rows, then per row its values and
    /// right-hand side, all little-endian u64 and f64), through [`compare`].
    #[test]
    #[ignore = "needs a GPU and a dump; a measure (pxc-8qf8)"]
    fn replay_reduced_system() -> Result<(), String> {
        use crate::sparse::Structure;
        let path = std::env::var("PXC_REDUCED_DUMP").map_err(|_| "PXC_REDUCED_DUMP")?;
        let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
        let mut at = 8;
        let mut u = || {
            let v = u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap_or_default()) as usize;
            at += 8;
            v
        };
        let n = u();
        let width: Vec<usize> = (0..n).map(|_| u()).collect();
        let row: Vec<Vec<usize>> = (0..n)
            .map(|_| {
                let len = u();
                (0..len).map(|_| u()).collect()
            })
            .collect();
        let mut values = Vec::with_capacity(n);
        let mut rhs = Vec::with_capacity(n);
        for &w in width.iter() {
            let len = u();
            let mut v: Vec<f64> = (0..len + w).map(|_| f64::from_bits(u() as u64)).collect();
            rhs.push(v.split_off(len));
            values.push(v);
        }
        let st = Structure::from_rows(width, row);
        compare(&path, &st, &values, &rhs)
    }

    /// Fully coupled systems of `PXC_DENSE_NODES` camera nodes of six unknowns (default 500,
    /// 1000, 2000): the worst case of the reduced system of a large set, `D + U Uᵀ` with `U` of
    /// rank 64, through the comparison of [`replay_reduced_system`] (pxc-8qf8 measure).
    #[test]
    #[ignore = "needs a GPU; a measure (pxc-8qf8)"]
    fn dense_system_replay() -> Result<(), String> {
        use crate::sparse::Structure;
        let nodes = std::env::var("PXC_DENSE_NODES").unwrap_or_else(|_| "500,1000,2000".into());
        for count in nodes.split(',').filter_map(|v| v.parse::<usize>().ok()) {
            let order = 6 * count;
            let rank = 64;
            let u = matrix(order, rank, 9, false);
            let mut values = Vec::with_capacity(count);
            let mut rhs = Vec::with_capacity(count);
            let rows: Vec<Vec<usize>> = (0..count).map(|i| (0..i).collect()).collect();
            let entry = |r: usize, q: usize| -> f64 {
                let d: f64 = u[r * rank..(r + 1) * rank]
                    .iter()
                    .zip(&u[q * rank..(q + 1) * rank])
                    .map(|(a, b)| a * b)
                    .sum();
                d + if r == q { 1.0 + (r % 7) as f64 } else { 0.0 }
            };
            for i in 0..count {
                let mut v = Vec::with_capacity(6 * 6 * (i + 1));
                for c in 0..i {
                    for r in 0..6 {
                        for q in 0..6 {
                            v.push(entry(6 * i + r, 6 * c + q));
                        }
                    }
                }
                for r in 0..6 {
                    for q in 0..6 {
                        v.push(entry(6 * i + r, 6 * i + q));
                    }
                }
                values.push(v);
                rhs.push((0..6).map(|r| ((6 * i + r) as f64).sin()).collect());
            }
            let st = Structure::from_rows(vec![6; count], rows);
            compare(&format!("dense {count} nodes"), &st, &values, &rhs)?;
        }
        Ok(())
    }

    /// The block-sparse factorisation and solve on the CPU, the dense one with CPU products, and
    /// the dense one with GPU products (`PXC_MIN_GPU_WORK`), each best of three; the solutions
    /// against the sparse one and their residuals.
    fn compare(
        label: &str,
        st: &crate::sparse::Structure,
        values: &[Vec<f64>],
        rhs: &[Vec<f64>],
    ) -> Result<(), String> {
        use crate::dense::{self, CpuProducts, Dense, Products};
        use crate::sparse::{self, Rows};
        use std::time::Instant;
        let (path, n, width) = (label, st.len(), &st.width);
        let best = |f: &mut dyn FnMut() -> Option<Vec<f64>>| -> Result<(f64, Vec<f64>), String> {
            let mut t_best = f64::MAX;
            let mut x = Vec::new();
            for _ in 0..3 {
                let t = Instant::now();
                x = f().ok_or("not positive definite or a product failed")?;
                t_best = t_best.min(t.elapsed().as_secs_f64());
            }
            Ok((t_best, x))
        };
        let order: usize = width.iter().sum();
        let blocks: usize = st.row.iter().map(Vec::len).sum::<usize>() + n;
        eprintln!(
            "REPLAY {path}: {n} nodes, {order} unknowns, {blocks} factor blocks of {} ({:.0} % of the lower triangle), {} levels",
            n * (n + 1) / 2,
            100.0 * blocks as f64 / (n * (n + 1) / 2) as f64,
            st.levels.len()
        );
        let (t_sparse, x_sparse) = best(&mut || {
            let mut rows = Rows { values: values.to_vec(), rhs: rhs.to_vec() };
            sparse::factor(st, &mut rows).then(|| sparse::solve(st, &rows).concat())
        })?;
        eprintln!("REPLAY sparse cpu: {:.1} ms", t_sparse * 1e3);
        // The dense factorisations only up to PXC_DENSE_MAX unknowns (its matrix is order² f64).
        let dense_max = std::env::var("PXC_DENSE_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(12_000);
        if order > dense_max {
            return Ok(());
        }
        // The dense matrix (lower triangle) of the unfactored rows.
        let mut full = Dense { n: order, a: vec![0.0; order * order] };
        for i in 0..n {
            let (oi, wi) = (st.offset[i], st.width[i]);
            for (t, &c) in st.row[i].iter().enumerate() {
                let (oc, wc, b) = (st.offset[c], st.width[c], st.start[i][t]);
                for r in 0..wi {
                    for q in 0..wc {
                        full.a[(oi + r) * order + oc + q] = values[i][b + r * wc + q];
                    }
                }
            }
            let d = st.start[i][st.row[i].len()];
            for r in 0..wi {
                for q in 0..=r {
                    full.a[(oi + r) * order + oi + q] = values[i][d + r * wi + q];
                }
            }
        }
        let b: Vec<f64> = (0..n).flat_map(|i| rhs[i].clone()).collect();
        let residual = |x: &[f64]| -> f64 {
            let worst = (0..order)
                .map(|i| {
                    let ax: f64 = (0..order).map(|j| full.a[i.max(j) * order + i.min(j)] * x[j]).sum();
                    (ax - b[i]).abs()
                })
                .fold(0.0f64, f64::max);
            worst / b.iter().fold(0.0f64, |m, v| m.max(v.abs()))
        };
        let scale = x_sparse.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        eprintln!("REPLAY sparse cpu residual {:.2e}", residual(&x_sparse));
        let runner =
            Runner::open(&parallaxcraft_gpu::setting::GpuSetting::Auto).map_err(|e| e.to_string())?;
        let cancel = AtomicBool::new(false);
        let min_work =
            std::env::var("PXC_MIN_GPU_WORK").ok().and_then(|v| v.parse().ok()).unwrap_or(MIN_GPU_WORK);
        let gpu = GpuProducts { runner: &runner, cancel: &cancel, min_work };
        // A warm-up compiles the pipelines.
        let warm = vec![1.0; 64];
        gpu.product(&warm, &warm, 1, 1, 64);
        for (name, products) in [("dense cpu", &CpuProducts as &dyn Products), ("dense gpu", &gpu)] {
            let (t, x) = best(&mut || {
                let mut m = full.clone();
                dense::factor(&mut m, products)?;
                Some(dense::solve(&m, &b))
            })?;
            let diff = x.iter().zip(&x_sparse).map(|(a, s)| (a - s).abs()).fold(0.0f64, f64::max) / scale;
            eprintln!(
                "REPLAY {name}: {:.1} ms, residual {:.2e}, max |x - x_sparse| / max |x_sparse| {diff:.2e}",
                t * 1e3,
                residual(&x)
            );
        }
        Ok(())
    }
}
