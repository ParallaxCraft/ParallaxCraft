//! Steps 3 to 6 of the second depth filter on the GPU (kernel [`KERNEL`]; plans/speed.md §S4
//! "C6 dense cloud": the re-filter was 3× the time of C5 on the CPU). The rules of the CPU kernel
//! ([`super::refilter_one`]) in `f32`, in `refilter.wgsl`:
//!
//! - **Drawing** (step 3): one thread per quad of each neighbour map, a workgroup a tile of 16 × 4
//!   quads whose corners it makes once (pxc-kjcq: each corner was made by four quads in each
//!   pass), its facing triangles drawn into the reference raster: the nearest depth (an atomic
//!   maximum of the complement of its bits, which orders positive floats) and the first triangle
//!   at that depth (the CPU draws in quad order and keeps the first of equal depths). On a device
//!   with 64-bit atomics ([`INT64_ATOMICS`]) one pass keeps both with one maximum of a word of the
//!   two complements (`drawn64.wgsl`); else two passes of one entry point (`drawn32.wgsl`), the
//!   second keeping the first triangle at the depth the first pass kept: they compute each depth
//!   with the same code, so a triangle finds its own depth again. Both give the same bytes.
//! - **The pixels** (steps 4 to 6): one thread per reference pixel, the weight of each drawn
//!   sample made from the triangle that won it (a third drawing pass before pxc-kjcq), its
//!   samples sorted by an insertion that keeps the order of equal depths (the reference first,
//!   then the list), the surface found and the pixel decided as on the CPU.
//!
//! **Batches.** The layers that a set of reference maps reads (each with its neighbours) go to
//! the device once, as three tables (depth, weight code, a byte of flags: 7 bytes a pixel,
//! [`table_bytes_per_pixel`]) and the weights of the codes; the references whose layers
//! fit `budget` with the drawing buffers of one reference form a batch, in order. A reference
//! with more than [`MAX_NEIGHBOURS`] neighbours, or one whose layers alone do not fit, is
//! [`GpuError::TooLarge`]: the caller runs the CPU kernel.
//!
//! **Cut maps** (pxc-jrrw). A task holds a map it filters a pixel wider than a map it only draws,
//! and a cut moves the view's principal point. In f32 the moved point rounds differently for each
//! cut, so the device gets the whole view's principal point and the cut's integer corner: rays
//! and projections are made in the whole view, and the maps do not depend on how the stage splits
//! the maps into tasks (box-s1 gave three products at three splits).

use std::sync::atomic::AtomicBool;

use parallaxcraft_gpu::GpuError;
use parallaxcraft_gpu::runner::{Buffer, Runner};
use rayon::prelude::*;

use super::{Depths, Layer, RefilterCounts, Rel, Unit, per_depth};

/// The kernel id of the registry.
pub const KERNEL: &str = "fusion.refilter";
/// The most neighbours of a reference map on the device (`MAX_SAMPLES` of the shader less one).
pub const MAX_NEIGHBOURS: usize = 127;
/// The device bytes of a reference pixel for each neighbour drawn into it (depth, triangle).
pub const DRAWN_BYTES_PER_PIXEL: u64 = 8;

/// The device bytes of a layer pixel in the tables of a batch whose widest map is `widest`
/// pixels wide: its depth (4), its weight code (2, or 4 where the codes of that width pass 2
/// bytes: [`super::largest_code`]) and its flags (1). The weights of the codes are a table of
/// each width beside them (pxc-hwr5: 9 bytes a pixel with the weights themselves).
pub fn table_bytes_per_pixel(widest: u32) -> u64 {
    4 + code_bytes(super::largest_code(widest)) + 1
}

/// The bytes of a weight code on the device where the largest is `largest`.
fn code_bytes(largest: u64) -> u64 {
    if largest <= u64::from(u16::MAX) { 2 } else { 4 }
}

/// The device bytes of `budget` that the layers of a batch and its outputs may take: what the
/// drawings of one reference (a quarter, in bands of its rows) leave.
pub fn table_room(budget: u64) -> u64 {
    budget - budget / 4
}

/// The kernel drawn in two passes, and in one with 64-bit atomics.
const WGSL_TWO: &str = concat!(include_str!("refilter.wgsl"), include_str!("drawn32.wgsl"));
const WGSL_ONE: &str = concat!(include_str!("refilter.wgsl"), include_str!("drawn64.wgsl"));
/// The device features of the drawing in one pass ([`parallaxcraft_gpu::device::INT64_ATOMICS`]).
pub use parallaxcraft_gpu::device::INT64_ATOMICS;

thread_local! {
    /// The check row's switch to the drawing in two passes on a device that has one.
    static TWO_PASSES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
const WORKGROUP: u64 = 64;
const MAX_GROUPS: u64 = 65_535;
/// The quads of a drawing workgroup's tile on each axis (`TW`, `TH` of the shader).
const TILE: [u32; 2] = [16, 4];

/// The new depths of the units `units` (layers as indices into `layers`, each with its rows and
/// its neighbour list in `lists`; each over its layer's raster, 0 outside its rows) and the
/// counts, on the device, within `budget` device bytes.
pub(super) fn refilter(
    runner: &Runner,
    layers: &[&Layer],
    units: &[Unit],
    lists: &[Vec<usize>],
    budget: u64,
    pass_items: u64,
    cancel: &AtomicBool,
) -> Result<Depths, GpuError> {
    if let Some(l) = lists.iter().find(|l| l.len() > MAX_NEIGHBOURS) {
        return Err(GpuError::TooLarge(format!("{KERNEL}: a map with {} neighbours", l.len())));
    }
    let limits = runner.limits();
    let binding = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
    let pixels = |l: usize| layers[l].pixels() as u64;
    let widest = |set: &[usize]| set.iter().map(|l| layers[*l].whole.width).max().unwrap_or(0);
    // The layers of the units `r` (each with its neighbours), and the device bytes of a batch of
    // them ([`batch_bytes`]).
    let set_of = |r: std::ops::Range<usize>| -> Vec<usize> {
        let mut set: Vec<usize> = units[r.clone()]
            .iter()
            .zip(&lists[r])
            .flat_map(|((k, _), list)| std::iter::once(*k).chain(list.iter().copied()))
            .collect();
        set.sort_unstable();
        set.dedup();
        set
    };
    let layout_of = |r: std::ops::Range<usize>| -> Option<Packed> {
        let slots: Vec<(u32, u32)> = set_of(r.clone()).iter().map(|l| slot_of(layers[*l])).collect();
        let refs = || units[r.clone()].iter().map(|(k, _)| pixels(*k));
        let per_pixel = table_bytes_per_pixel(widest(&set_of(r.clone())));
        layout(&slots, (refs().sum(), refs().max().unwrap_or(0)), (budget, per_pixel), limits)
    };
    let mut out: Vec<Vec<f32>> = Vec::with_capacity(units.len());
    let mut counts = RefilterCounts::default();
    let one = runner.device().features().contains(INT64_ATOMICS) && !TWO_PASSES.with(std::cell::Cell::get);
    let (wgsl, names) = if one {
        (WGSL_ONE, ["fusion.refilter.draw.one", "fusion.refilter.decide.one", "fusion.refilter.reach.one"])
    } else {
        (WGSL_TWO, ["fusion.refilter.draw", "fusion.refilter.decide", "fusion.refilter.reach"])
    };
    let draw = runner.pipeline(names[0], wgsl, "draw")?;
    let decide = runner.pipeline(names[1], wgsl, "decide")?;
    let reach = runner.pipeline(names[2], wgsl, "reach_pass")?;
    // A quarter of the budget for the drawings of one reference (in bands of its rows where its
    // neighbours drawn over the whole raster would not fit), the rest for the layers of a batch
    // and its outputs. Each drawing buffer at most a binding: in two passes a buffer of 4 bytes
    // for each neighbour's pixel, in one a buffer of 8 bytes for each pixel of half of them.
    let drawn_room = budget / 4 / DRAWN_BYTES_PER_PIXEL;
    let binding_room = if one { binding / 8 } else { binding / 4 };
    let table_room = table_room(budget);
    let mut bands: Vec<u64> = Vec::with_capacity(units.len());
    for (unit, list) in units.iter().zip(lists) {
        let width = layers[unit.0].width() as u64;
        let per_row = list.len().max(1) as u64 * width;
        let per_buffer_row = buffer_lanes(list.len(), one) * width;
        let own = decided_rows(layers, unit).len() as u64;
        let rows =
            (drawn_room / per_row).min(binding_room / per_buffer_row).saturating_sub(2).min(own.max(1));
        if rows == 0 {
            return Err(GpuError::TooLarge(format!(
                "{KERNEL}: three rows of a map with its {} neighbours past {budget} device bytes",
                list.len()
            )));
        }
        bands.push(rows);
    }
    let mut start = 0;
    while start < units.len() {
        // The batch: every reference left where they fit together (a planned round does,
        // [`round_fits`]), else references in order while their layers and outputs fit.
        let (end, packed) = match layout_of(start..units.len()) {
            Some(packed) => (units.len(), packed),
            None => {
                let mut end = start;
                let mut packed = None;
                while let Some(p) = (end < units.len()).then(|| layout_of(start..end + 1)).flatten() {
                    (end, packed) = (end + 1, Some(p));
                }
                let packed = packed.ok_or_else(|| {
                    GpuError::TooLarge(format!(
                        "{KERNEL}: a map with its {} neighbours past {table_room} device bytes",
                        lists[start].len()
                    ))
                })?;
                (end, packed)
            }
        };
        let set = set_of(start..end);
        let outputs: u64 = units[start..end].iter().map(|(k, _)| pixels(*k)).sum();
        // The drawing buffers: the pixels of each, by the largest band of the batch.
        let drawn = (start..end)
            .map(|r| {
                let reference = layers[units[r].0];
                let held_rows = (bands[r] + 2).min(reference.height() as u64);
                buffer_lanes(lists[r].len(), one) * held_rows * reference.width() as u64
            })
            .max()
            .unwrap_or(1);
        let sizes = (drawn, outputs, pass_items, &bands[start..end]);
        let (depths, c) = batch(
            runner,
            ([&draw, &decide, &reach], one),
            layers,
            (&set, packed),
            (&units[start..end], &lists[start..end]),
            sizes,
            cancel,
        )?;
        out.extend(depths);
        counts.add(&c);
        start = end;
    }
    Ok((out, counts))
}

/// The weight tables of the layers `tables` of a batch ([`super::weight_table`], one for each
/// width), each once, one after the other, and the place of the table of each layer: a whole
/// number below 2^24, which an `f32` of the camera ([`Cam::origin`]) holds exactly.
fn weight_tables<'a>(
    tables: impl Iterator<Item = &'a std::sync::Arc<[f32]>>,
) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
    let mut all: Vec<f32> = Vec::new();
    let mut seen: Vec<(&std::sync::Arc<[f32]>, f32)> = Vec::new();
    let mut at = Vec::new();
    for t in tables {
        let place = match seen.iter().find(|(s, _)| std::sync::Arc::ptr_eq(s, t)) {
            Some((_, p)) => *p,
            None => {
                if all.len() >= 1 << 24 {
                    return Err(GpuError::TooLarge(format!("{KERNEL}: weight tables past 2^24 entries")));
                }
                let p = all.len() as f32;
                all.extend_from_slice(t);
                seen.push((t, p));
                p
            }
        };
        at.push(place);
    }
    Ok((all, at))
}

/// The flags texel of pixel `i` of a layer: its facing marks and its fill mark.
fn flag(layer: &Layer, i: usize) -> u8 {
    (layer.facing[i] & 15) | u8::from(layer.filled.get(i).copied().unwrap_or(false)) << 4
}

/// The size (width, height) of a layer's arrays.
fn size_of(layer: &Layer) -> (u32, u32) {
    (layer.region[2], layer.region[3])
}

/// The size (width, height) of the rectangle a layer takes in the tables ([`Layer::slot`]).
fn slot_of(layer: &Layer) -> (u32, u32) {
    (layer.slot[0], layer.slot[1])
}

/// The tables of a batch within `budget` device bytes on a device of `limits`: the layout of its
/// layers (`slots`, the size of each; `per_pixel` bytes a pixel, [`table_bytes_per_pixel`]) in
/// what the drawings and the new depths of its references leave (`outputs` pixels, the most of
/// one `largest`, each in a buffer of at most a binding; [`table_room`]); None where they do not
/// fit.
fn layout(
    slots: &[(u32, u32)],
    (outputs, largest): (u64, u64),
    (budget, per_pixel): (u64, u64),
    limits: &wgpu::Limits,
) -> Option<Packed> {
    let binding = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
    if largest * 4 > binding {
        return None;
    }
    let room = table_room(budget).checked_sub(outputs * 4)? / per_pixel;
    pack(slots, (limits.max_texture_dimension_2d, limits.max_texture_array_layers), room)
}

/// Whether one batch of the kernel holds a round within `budget` device bytes on a device of the
/// baseline profile (as every device is opened): its layers (`slots`, each a layer's slot: a
/// filtered layer's [`super::Probe::own`], another the part of it the round holds; the widest
/// of their maps at most `widest` pixels wide) and the new depths of its references, `outputs`
/// pixels and the most of one `largest`. The plan cuts the second depth filter into rounds that
/// each fit, so none falls to the CPU kernel, whose depths differ within the check's tolerance
/// (pxc-j87w).
pub fn round_fits(
    slots: &[(u32, u32)],
    (outputs, largest): (u64, u64),
    (budget, widest): (u64, u32),
) -> bool {
    let limits = parallaxcraft_gpu::baseline::BASELINE.limits();
    layout(slots, (outputs, largest), (budget, table_bytes_per_pixel(widest)), &limits).is_some()
}

/// The rows a unit decides: those of its rows from its layer's first with a depth to its last.
fn decided_rows(layers: &[&Layer], (k, [rows, _]): &Unit) -> std::ops::Range<usize> {
    let own = super::own_rows(layers[*k]);
    own.start.max(rows.start)..own.end.min(rows.end).max(own.start.max(rows.start))
}

/// The neighbours of a list of `n` in one drawing buffer: all in two passes (a buffer for the
/// depths, one for the triangles), the first half (rounded up) in one pass (two buffers of both).
fn buffer_lanes(n: usize, one: bool) -> u64 {
    (if one { n.div_ceil(2) } else { n }).max(1) as u64
}

/// One camera of a round (the shader's `Cam`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Cam {
    k: [f32; 4],
    k2: [f32; 4],
    to_ref: [[f32; 4]; 3],
    from_ref: [[f32; 4]; 3],
    slot: [u32; 4],
    origin: [f32; 4],
}

fn rows(rel: &Rel) -> [[f32; 4]; 3] {
    std::array::from_fn(|r| {
        [rel.m[(r, 0)] as f32, rel.m[(r, 1)] as f32, rel.m[(r, 2)] as f32, rel.t[r] as f32]
    })
}

/// A round of a batch: its three uniforms (two drawing steps, the decisions), the cameras of
/// its reference, the workgroups of its drawing and of its decisions, the output buffer of its
/// reference, and whether it is the first of several bands (the `reach_pass` runs before it).
type RoundBuffers = (Vec<Buffer>, std::rc::Rc<Buffer>, [u32; 3], [u32; 3], usize, bool);

/// The output buffers of references of `pixels` each, in order: the buffer of each reference and
/// the pixels of each buffer, a buffer closed when the next reference would pass `cap` pixels
/// (a reference past `cap` alone in its own).
fn out_chunks(pixels: impl Iterator<Item = u64>, cap: u64) -> (Vec<usize>, Vec<u64>) {
    let (mut of, mut chunks) = (Vec::new(), Vec::<u64>::new());
    for n in pixels {
        match chunks.last_mut() {
            Some(last) if *last + n <= cap => *last += n,
            _ => chunks.push(n),
        }
        of.push(chunks.len() - 1);
    }
    (of, chunks)
}

/// Packed rectangles ([`pack`]): the texture's extent (width, height, pages) and each rectangle
/// as (page, x, y, width, height).
type Packed = ((u32, u32, u32), Vec<[u32; 5]>);

/// The page counts past the fewest that [`pack`] tries, each with lower pages: on the rounds of
/// gopro-415 at 6 GiB of GPU memory and 48, a layout within 1.105 and 1.031 times their pixels
/// (median), as within a search of every count and height; 1.24 and 1.48 with the fewest pages
/// the side's height (pxc-j87w).
const MORE_PAGES: u32 = 8;

/// The raster size of a check case and its patches: (corner, depth factor).
type CaseBlocks = ((u32, u32), &'static [((usize, usize), f32)]);

/// One batch: its layers `set` (ascending) on the device, then a round for each reference
/// (`pass_items` rounds a submission: scheduling only).
fn batch(
    runner: &Runner,
    ([draw, decide, reach], one): ([&wgpu::ComputePipeline; 3], bool),
    layers: &[&Layer],
    (set, (extent, mut rects)): (&[usize], Packed),
    (units, lists): (&[Unit], &[Vec<usize>]),
    (drawn, outputs, pass_items, bands): (u64, u64, u64, &[u64]),
    cancel: &AtomicBool,
) -> Result<Depths, GpuError> {
    let storage = wgpu::BufferUsages::STORAGE;
    // The tables: each layer of the set a rectangle of the pages of three textures (its depths,
    // its weight codes, its flags), written a layer at a time, and the weights of the codes of
    // each width of its maps in one buffer.
    // Each in its slot ([`layout`]), which holds its arrays.
    let atlas_span = tracing::info_span!("refilter.atlas", maps = set.len()).entered();
    for (rect, l) in rects.iter_mut().zip(set) {
        (rect[3], rect[4]) = size_of(layers[*l]);
    }
    let (weights, table_at) = weight_tables(set.iter().map(|l| &layers[*l].weights))?;
    let wide = code_bytes(set.iter().map(|l| layers[*l].weights.len() as u64 - 1).max().unwrap_or(0)) > 2;
    let spare = Spare::default();
    // A pixel without a depth has code 0, and zero flags but where only the fill gave it a mark.
    let no_depth = |k: usize, i: usize| layers[set[k]].depth[i].to_bits() == 0;
    let (_depths_texture, depths) = atlas_beside(
        runner,
        ("fusion.refilter.depths", wgpu::TextureFormat::R32Uint),
        (extent, &rects),
        &no_depth,
        &|k, (rows, cols), out| {
            let layer = layers[set[k]];
            let w = layer.width();
            out.par_chunks_mut(4 * cols.len()).zip(rows.clone()).for_each(|(out, r)| {
                let depth = &layer.depth[r * w + cols.start..r * w + cols.end];
                for (o, d) in out.as_chunks_mut::<4>().0.iter_mut().zip(depth) {
                    *o = d.to_bits().to_le_bytes();
                }
            });
        },
        &spare,
    )?;
    let (_codes_texture, codes) = atlas_beside(
        runner,
        (
            "fusion.refilter.codes",
            if wide { wgpu::TextureFormat::R32Uint } else { wgpu::TextureFormat::R16Uint },
        ),
        (extent, &rects),
        &|k, i| layers[set[k]].code[i] == 0,
        &|k, (rows, cols), out| {
            let layer = layers[set[k]];
            let w = layer.width();
            let texel = if wide { 4 } else { 2 };
            out.par_chunks_mut(texel * cols.len()).zip(rows.clone()).for_each(|(out, r)| {
                let code = &layer.code[r * w + cols.start..r * w + cols.end];
                if wide {
                    for (o, c) in out.as_chunks_mut::<4>().0.iter_mut().zip(code) {
                        *o = c.to_le_bytes();
                    }
                } else {
                    // Each code fits: the batch's largest does.
                    for (o, c) in out.as_chunks_mut::<2>().0.iter_mut().zip(code) {
                        *o = (*c as u16).to_le_bytes();
                    }
                }
            });
        },
        &spare,
    )?;
    // A layer only drawn into others has no fill marks: none is read.
    let (_flags_texture, flags) = atlas_beside(
        runner,
        ("fusion.refilter.flags", wgpu::TextureFormat::R8Uint),
        (extent, &rects),
        &|k, i| flag(layers[set[k]], i) == 0,
        &|k, (rows, cols), out| {
            let layer = layers[set[k]];
            let w = layer.width();
            out.par_chunks_mut(cols.len()).zip(rows.clone()).for_each(|(out, r)| {
                for (o, c) in out.iter_mut().zip(cols.clone()) {
                    *o = flag(layer, r * w + c);
                }
            });
        },
        &spare,
    )?;
    let weights = runner.upload("fusion.refilter.weights", bytemuck::cast_slice(&weights), storage)?;
    drop(atlas_span);
    let rounds_span = tracing::info_span!("refilter.rounds", refs = units.len()).entered();
    let slot = |l: usize| -> [u32; 2] {
        let [z, x, y, _, _] = rects[set.partition_point(|s| *s < l)];
        [z, x | (y << 16)]
    };
    let drawn_usage = storage | wgpu::BufferUsages::COPY_DST;
    // In two passes the depths and the triangles; in one the words of the first half of the
    // neighbours and of the others.
    let (dz, tri) = if one {
        let a = runner.buffer("fusion.refilter.drawn_a", drawn.max(1) * 8, drawn_usage)?;
        (a, runner.buffer("fusion.refilter.drawn_b", drawn.max(1) * 8, drawn_usage)?)
    } else {
        let dz = runner.buffer("fusion.refilter.dz", drawn.max(1) * 4, drawn_usage)?;
        (dz, runner.buffer("fusion.refilter.tri", drawn.max(1) * 4, drawn_usage)?)
    };
    // The outputs: each reference's pixels in one of the buffers, each buffer at most a binding.
    let limits = runner.limits();
    let binding = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
    let (chunk_of, chunk_pixels) =
        out_chunks(units.iter().map(|(k, _)| layers[*k].pixels() as u64), binding / 4);
    debug_assert_eq!(chunk_pixels.iter().sum::<u64>(), outputs);
    let outs = chunk_pixels
        .iter()
        .map(|n| {
            runner.buffer(
                "fusion.refilter.out",
                n.max(&1) * 4,
                storage | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let counts =
        runner.upload("fusion.refilter.counts", &[0u8; 32], storage | wgpu::BufferUsages::COPY_SRC)?;
    // The words of `reach` the references drawn in several bands need: two per neighbour and
    // row of its quads.
    let mut reach_words = 0u64;
    // The rounds' uniforms and cameras, made before the passes.
    let mut out_first = 0u32;
    let mut rounds: Vec<RoundBuffers> = Vec::with_capacity(units.len());
    for (r, ((unit, list), band)) in units.iter().zip(lists).zip(bands).enumerate() {
        if r > 0 && chunk_of[r] != chunk_of[r - 1] {
            out_first = 0;
        }
        let k = unit.0;
        let reference = layers[k];
        let rv = &reference.whole;
        let cams: Vec<Cam> = std::iter::once(k)
            .chain(list.iter().copied())
            .map(|j| {
                let (v, [x0, y0, w, h]) = (&layers[j].whole, layers[j].region);
                Cam {
                    k: [v.fx as f32, v.fy as f32, v.skew as f32, v.cx as f32],
                    k2: [v.cy as f32, w as f32, h as f32, per_depth(v) as f32],
                    to_ref: rows(&Rel::between(v, rv)),
                    from_ref: rows(&Rel::between(rv, v)),
                    slot: [slot(j)[0], w, h, slot(j)[1]],
                    origin: [x0 as f32, y0 as f32, table_at[set.partition_point(|s| *s < j)], 0.0],
                }
            })
            .collect();
        let cams = runner.upload("fusion.refilter.cams", bytemuck::cast_slice(&cams), storage)?;
        let cams = std::rc::Rc::new(cams);
        // A workgroup a tile of quads of a neighbour: the tiles of the largest neighbour.
        let quads = |axis: fn((u32, u32)) -> u32| {
            list.iter().map(|j| axis(size_of(layers[*j])).saturating_sub(1)).max().unwrap_or(0)
        };
        let (qw, qh) = (quads(|s| s.0), quads(|s| s.1));
        let draw_groups = if qw == 0 || qh == 0 {
            [0, 0, 0]
        } else {
            [qw.div_ceil(TILE[0]), qh.div_ceil(TILE[1]), list.len() as u32]
        };
        // A round for each band of the rows the unit decides (those with a depth of the
        // reference: the others stay empty), with a row of each side held for the normals.
        let (w, h) = size_of(reference);
        let band = u32::try_from(*band).unwrap_or(h).max(1);
        let own = decided_rows(layers, unit);
        let (first, end) = (own.start as u32, own.end as u32);
        // The columns it decides (the others of its rows stay empty).
        let cols = &unit.1[1];
        let (col0, col1) = (cols.start.min(w as usize) as u32, cols.end.min(w as usize) as u32);
        // Rows of quads that cover no row of a band are left out of its drawing (`reach`).
        let many = end - first > band;
        let quad_rows = list.iter().map(|j| size_of(layers[*j]).1.saturating_sub(1)).max().unwrap_or(0);
        let reach_rows = if many { quad_rows } else { 0 };
        reach_words = reach_words.max(2 * list.len() as u64 * u64::from(reach_rows));
        for y0 in (first..end).step_by(band as usize) {
            let y1 = (y0 + band).min(end);
            let (held0, held1) = (y0.saturating_sub(1), (y1 + 1).min(h));
            let (pixel_grid, pixel_groups) = grid(u64::from((y1 - y0) * w), 1);
            let uniforms = (0..3u32)
                .map(|step| {
                    let words = [
                        list.len() as u32,
                        reference.pixels() as u32,
                        w,
                        h,
                        pixel_grid,
                        out_first,
                        step,
                        held0,
                        held1 - held0,
                        y0 * w,
                        (y1 - y0) * w,
                        reach_rows,
                        list.len().div_ceil(2) as u32,
                        u32::from(super::support_for_all()),
                        col0,
                        col1,
                    ];
                    runner.upload(
                        "fusion.refilter.round",
                        bytemuck::cast_slice(&words),
                        wgpu::BufferUsages::UNIFORM,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            let first_of_many = many && y0 == first;
            rounds.push((
                uniforms,
                std::rc::Rc::clone(&cams),
                draw_groups,
                pixel_groups,
                chunk_of[r],
                first_of_many,
            ));
        }
        // Its outputs are its arrays' pixels (its cut), as `out_chunks` and the download count.
        out_first += reference.pixels() as u32;
    }
    let reach_buffer = runner.buffer("fusion.refilter.reach", reach_words.max(1) * 4, drawn_usage)?;
    // The bindings of a step: 0 and 1 a drawing step, 2 the decisions (into `out`), 3 the reach.
    let group = |step: usize, uniform: &Buffer, cams: &Buffer, out: &Buffer| {
        let mut entries = vec![
            (0, uniform.binding()),
            (1, cams.binding()),
            (2, wgpu::BindingResource::TextureView(&depths)),
            (3, wgpu::BindingResource::TextureView(&flags)),
        ];
        let pipeline = match step {
            0 | 1 => {
                entries.extend([(4, dz.binding()), (5, tri.binding()), (9, reach_buffer.binding())]);
                draw
            }
            2 => {
                let (a, b) = if one { (10, 11) } else { (4, 5) };
                entries.extend([
                    (a, dz.binding()),
                    (b, tri.binding()),
                    (7, out.binding()),
                    (8, counts.binding()),
                    (12, wgpu::BindingResource::TextureView(&codes)),
                    (13, weights.binding()),
                ]);
                decide
            }
            _ => {
                entries.push((9, reach_buffer.binding()));
                reach
            }
        };
        bind_group(runner, pipeline, &entries)
    };
    drop(rounds_span);
    let passes_span = tracing::info_span!("refilter.passes", rounds = rounds.len()).entered();
    runner.run_passes(
        rounds.len() as u64,
        pass_items.max(1),
        cancel,
        |encoder, r| {
            // The rounds decide only the rows with a depth of each reference: the others stay 0,
            // and a pooled buffer holds what an earlier batch left in it (pxc-d09j: stale depths
            // gave 37 k samples that no decision kept on phone-28).
            if r.start == 0 {
                for out in &outs {
                    encoder.clear_buffer(out.wgpu(), 0, None);
                }
            }
            for (uniforms, cams, draw_groups, pixel_groups, chunk, first_of_many) in
                &rounds[r.start as usize..r.end as usize]
            {
                if *first_of_many {
                    encoder.clear_buffer(reach_buffer.wgpu(), 0, None);
                }
                encoder.clear_buffer(dz.wgpu(), 0, None);
                encoder.clear_buffer(tri.wgpu(), 0, None);
                let steps: &[usize] = match (*first_of_many, one) {
                    (true, true) => &[3, 0, 2],
                    (true, false) => &[3, 0, 1, 2],
                    (false, true) => &[0, 2],
                    (false, false) => &[0, 1, 2],
                };
                for &s in steps {
                    // The reach reads the round's words as the first drawing step does.
                    let bind = group(s, &uniforms[s % 3], cams, &outs[*chunk])?;
                    let (label, pipeline) = match s {
                        0 | 1 => ("fusion.refilter.draw", draw),
                        2 => ("fusion.refilter.decide", decide),
                        _ => ("fusion.refilter.reach", reach),
                    };
                    let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(label),
                        timestamp_writes: None,
                    });
                    cp.set_pipeline(pipeline);
                    cp.set_bind_group(0, &bind, &[]);
                    let g = if s == 2 { pixel_groups } else { draw_groups };
                    if g.iter().all(|n| *n > 0) {
                        cp.dispatch_workgroups(g[0], g[1], g[2]);
                    }
                }
            }
            Ok(())
        },
        |_, _| {},
    )?;
    drop(passes_span);
    let _download = tracing::info_span!("refilter.download").entered();
    // A download a buffer: the staging of one is at most a buffer too.
    let c: Vec<u64> = runner.download_all(&[&counts])?[0]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u64::from(u32::from_le_bytes(*b)))
        .collect();
    let mut depths = Vec::with_capacity(units.len());
    let mut r = 0usize;
    for (chunk, out) in outs.iter().enumerate() {
        let bytes = runner.download_all(&[out])?.swap_remove(0);
        let words: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let mut at = 0usize;
        while r < units.len() && chunk_of[r] == chunk {
            let n = layers[units[r].0].pixels();
            depths.push(words.get(at..at + n).map(<[f32]>::to_vec).ok_or_else(|| {
                GpuError::Kernel(format!("{KERNEL}: the output holds fewer pixels than the maps"))
            })?);
            at += n;
            r += 1;
        }
    }
    let get = |i: usize| c.get(i).copied().unwrap_or(0);
    let counts = RefilterCounts {
        input: get(0),
        kept: get(1),
        edge: get(2),
        no_surface: get(3),
        depth: get(4),
        normal: get(5),
        unsupported: get(6),
        ..RefilterCounts::default()
    };
    Ok((depths, counts))
}

/// The bytes the layers of an atlas made ahead hold at once on the host: half the upload room
/// of a batch (`UPLOAD_BYTES` of the plan), the staging of the writes the other half; two chunks
/// of half of it, one written while the next is made ([`ahead_beside`]).
const AHEAD_BYTES: u64 = 128 << 20;

/// Buffers of the bytes of an atlas's layers, given back once written ([`Made`]): the layers of
/// a batch are made in memory already in use, not in fresh pages faulted in for each (pxc-i5zu: a
/// gopro-415 round's 3.5 GB of tables took 8 s to make in fresh buffers at 16 threads).
type Spare = std::sync::Mutex<Vec<Vec<u8>>>;

/// The bytes of an item made ahead ([`ahead`]): its buffer goes back to the spare ones when it is
/// dropped (written).
struct Made<'a> {
    bytes: Vec<u8>,
    spare: &'a Spare,
}

impl AsRef<[u8]> for Made<'_> {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

impl Drop for Made<'_> {
    fn drop(&mut self) {
        let bytes = std::mem::take(&mut self.bytes);
        self.spare.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(bytes);
    }
}

/// The bytes of a band of a layer's rectangle that one item of [`atlas_beside`] makes and
/// writes at most, and its rows at most: the band's columns are those of what its rows hold,
/// so a band over the edge of a map's depths writes only that.
const BAND_BYTES: u64 = 16 << 20;
const BAND_ROWS: usize = 64;

/// The pixels of a layer's rectangle in a band: its rows and its columns.
type Band = (std::ops::Range<usize>, std::ops::Range<usize>);

/// The texture `label` of `format` and `extent` with the rectangle of each layer `set[k]` (its
/// place in `rects`, `(width, height)` the layer's) written from `make(k, band, into)`, the
/// texels of the layer's pixels in `band`, row after row: in bands of at most [`BAND_ROWS`] rows
/// and about [`BAND_BYTES`], each over the columns of its rows' texels that `empty(k, i)` (pixel
/// `i` of the layer's arrays) does not call empty, and none where they all are. A texel left
/// out is 0: a texture starts zeroed (WebGPU), and `empty` holds where `make` gives zero bytes.
/// The next bands are made across the threads while one thread writes the bands before
/// ([`ahead_beside`]).
#[allow(clippy::type_complexity)]
fn atlas_beside(
    runner: &Runner,
    (label, format): (&str, wgpu::TextureFormat),
    (extent, rects): ((u32, u32, u32), &[[u32; 5]]),
    empty: &(dyn Fn(usize, usize) -> bool + Sync),
    make: &(dyn Fn(usize, &Band, &mut [u8]) + Sync),
    spare: &Spare,
) -> Result<(wgpu::Texture, wgpu::TextureView), GpuError> {
    let texel = u64::from(format.block_copy_size(None).unwrap_or(4));
    let bands = bands_of(rects, texel, empty);
    let band_rects: Vec<[u32; 5]> = bands.iter().map(|b| b.2).collect();
    let bytes = |b: usize| {
        let [_, _, _, w, h] = bands[b].2;
        u64::from(w) * u64::from(h) * texel
    };
    ahead_beside(
        bands.len(),
        bytes,
        |b, into| make(bands[b].0, &bands[b].1, into),
        (spare, AHEAD_BYTES / 2),
        |next| runner.texture_atlas(label, format, extent, &band_rects, next),
    )
}

/// The bands of [`atlas_beside`] of the rectangles `rects` of `texel` bytes: each its layer (by
/// its place in `rects`), its pixels and its rectangle; bands of rows of at most [`BAND_ROWS`]
/// and about [`BAND_BYTES`], each over the columns of what its rows hold (pixels that `empty`
/// does not call empty), none where they hold nothing.
#[allow(clippy::type_complexity)]
fn bands_of(
    rects: &[[u32; 5]],
    texel: u64,
    empty: &(dyn Fn(usize, usize) -> bool + Sync),
) -> Vec<(usize, Band, [u32; 5])> {
    let mut bands = Vec::new();
    for (k, [z, x, y, w, h]) in rects.iter().copied().enumerate() {
        let (wu, hu) = (w as usize, h as usize);
        // The columns of each row from its first pixel held to its last.
        let held: Vec<Option<(usize, usize)>> = (0..hu)
            .into_par_iter()
            .map(|r| {
                let full = |c: &usize| !empty(k, r * wu + c);
                Some(((0..wu).find(full)?, (0..wu).rfind(full)? + 1))
            })
            .collect();
        let rows = (BAND_BYTES / (u64::from(w) * texel).max(1)).clamp(1, BAND_ROWS as u64) as usize;
        for r0 in (0..hu).step_by(rows) {
            let r1 = (r0 + rows).min(hu);
            let cols = held[r0..r1].iter().flatten().copied().reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)));
            if let Some((c0, c1)) = cols {
                let rect = [z, x + c0 as u32, y + r0 as u32, (c1 - c0) as u32, (r1 - r0) as u32];
                bands.push((k, (r0..r1, c0..c1), rect));
            }
        }
    }
    bands
}

/// The bytes of items `0..n`, each `bytes(k)` long and made by `make(k, into)` (every byte of
/// `into`: its contents are anything), in chunks of about `chunk` bytes (at least one item), in
/// the buffers of `spare` where it has them. `consume` runs on a scoped thread and asks for the
/// items (in increasing order; a gap drops the items in it), while the calling
/// thread makes the chunks in order, each across the threads of its pool (the task's), and
/// hands each over when `consume` has the one before. So the next chunk is made while `consume`
/// writes the items of the last, and the host holds at most two chunks.
fn ahead_beside<'s, R: Send>(
    n: usize,
    bytes: impl Fn(usize) -> u64 + Sync,
    make: impl Fn(usize, &mut [u8]) + Sync,
    (spare, chunk): (&'s Spare, u64),
    consume: impl FnOnce(&mut dyn FnMut(usize) -> Option<Made<'s>>) -> R + Send,
) -> R {
    std::thread::scope(|s| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<(usize, Made<'s>)>>(0);
        let user = s.spawn(move || {
            let mut ready: std::collections::VecDeque<(usize, Made<'s>)> = std::collections::VecDeque::new();
            let mut next = |k: usize| -> Option<Made<'s>> {
                loop {
                    while ready.front().is_some_and(|(j, _)| *j < k) {
                        ready.pop_front();
                    }
                    if let Some((j, _)) = ready.front() {
                        return (*j == k).then(|| ready.pop_front().map(|(_, m)| m)).flatten();
                    }
                    if k >= n {
                        return None;
                    }
                    let got = rx.recv().ok()?;
                    ready.extend(got);
                }
            };
            // Dropping the receiver on return stops the maker at its next hand-over.
            consume(&mut next)
        });
        let mut k = 0;
        while k < n {
            let mut end = k;
            let mut held = 0u64;
            while end < n && (end == k || held + bytes(end) <= chunk) {
                held += bytes(end);
                end += 1;
            }
            let buffers: Vec<(usize, Vec<u8>)> =
                (k..end).map(|j| (j, spare_buffer(spare, bytes(j)))).collect();
            let made: Vec<(usize, Made<'s>)> = buffers
                .into_par_iter()
                .map(|(j, mut b)| {
                    make(j, &mut b);
                    (j, Made { bytes: b, spare })
                })
                .collect();
            // The user is done (it wrote all it asked for, or a write failed).
            if tx.send(made).is_err() {
                break;
            }
            k = end;
        }
        drop(tx);
        user.join().unwrap_or_else(|e| std::panic::resume_unwind(e))
    })
}

/// A buffer of `len` bytes from `spare` where it has one (the largest: the fewest grow), else a
/// new one; its contents are anything.
fn spare_buffer(spare: &Spare, len: u64) -> Vec<u8> {
    let mut list = spare.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let largest = (0..list.len()).max_by_key(|i| list[*i].capacity());
    let mut b = largest.map(|i| list.swap_remove(i)).unwrap_or_default();
    drop(list);
    b.resize(len as usize, 0);
    b
}

/// Rectangles of `sizes` (width, height) packed into the pages of an array texture of at most
/// `side` × `side` × `pages` within `room` texels in all: the extent (width, height, pages) and
/// each rectangle as (page, x, y, width, height), in the order of `sizes`; None where they do not
/// fit. A page is a whole number of the widest rectangles wide, near the side of the square of
/// their area; the widest first, each at the lowest place of the first page that holds it (on
/// the skyline of what the page holds). As few pages as hold them at the side's height where
/// those fit the room, else more (at most [`MORE_PAGES`] more), each as high as the room leaves:
/// all pages of an array are as high, and a round's layers (most of them whole views of one
/// width and many heights) take little more than their pixels (pxc-j87w).
fn pack(sizes: &[(u32, u32)], (side, pages): (u32, u32), room: u64) -> Option<Packed> {
    let area: u64 = sizes.iter().map(|(w, h)| u64::from(*w) * u64::from(*h)).sum();
    if area > room || sizes.iter().any(|(w, h)| *w > side || *h > side) {
        return None;
    }
    let widest = sizes.iter().map(|s| s.0).max().unwrap_or(1).max(1);
    let tallest = sizes.iter().map(|s| s.1).max().unwrap_or(1).max(1);
    let across = (area.isqrt().div_ceil(u64::from(widest)) as u32).max(1);
    let width = across.saturating_mul(widest).min(side / widest * widest).max(widest);
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by_key(|k| (std::cmp::Reverse(sizes[*k].0), std::cmp::Reverse(sizes[*k].1)));
    let mut rects = vec![[0u32; 5]; sizes.len()];
    // On pages at most `height` high: the pages taken and the highest top.
    let mut place = |height: u32| -> Option<(u32, u32)> {
        // The skyline of each page: segments (x, top, width), left to right, across the page.
        let mut lines: Vec<Vec<[u32; 3]>> = Vec::new();
        let mut used = 1u32;
        for k in &order {
            let (w, h) = sizes[*k];
            if w == 0 || h == 0 {
                rects[*k] = [0, 0, 0, w, h];
                continue;
            }
            let found = lines
                .iter()
                .enumerate()
                .find_map(|(p, line)| lowest(line, (w, h), (width, height)).map(|at| (p, at)));
            let (p, (i, x, y)) = match found {
                Some(found) => found,
                None if (lines.len() as u32) < pages => {
                    lines.push(vec![[0, 0, width]]);
                    (lines.len() - 1, lowest(&lines[lines.len() - 1], (w, h), (width, height))?)
                }
                None => return None,
            };
            raise(&mut lines[p], i, [x, y + h, w]);
            rects[*k] = [p as u32, x, y, w, h];
            used = used.max(y + h);
        }
        Some((lines.len().max(1) as u32, used))
    };
    let texels = |(n, used): (u32, u32)| u64::from(width) * u64::from(used) * u64::from(n);
    let (n, used) = place(side)?;
    if texels((n, used)) <= room {
        return Some(((width, used, n), rects));
    }
    for m in n..=n + MORE_PAGES {
        let height = (room / (u64::from(width) * u64::from(m))).min(u64::from(side)) as u32;
        if height < tallest {
            return None;
        }
        if let Some((n, used)) = place(height).filter(|p| texels(*p) <= room) {
            return Some(((width, used, n), rects));
        }
    }
    None
}

/// The lowest place on the skyline `line` of a page `page` (width, height) for a rectangle of
/// `size`, the leftmost of the lowest: the segment it starts at, its x and its y.
fn lowest(line: &[[u32; 3]], (w, h): (u32, u32), (width, height): (u32, u32)) -> Option<(usize, u32, u32)> {
    let mut best: Option<(usize, u32, u32)> = None;
    for (i, [x, _, _]) in line.iter().copied().enumerate() {
        if x + w > width {
            break;
        }
        // The top of the segments under it.
        let y = line[i..].iter().take_while(|s| s[0] < x + w).map(|s| s[1]).max().unwrap_or(0);
        if y + h <= height && best.is_none_or(|b| y < b.2) {
            best = Some((i, x, y));
        }
    }
    best
}

/// The skyline `line` with the segment `seg` (x, top, width) placed from its segment `i` on.
fn raise(line: &mut Vec<[u32; 3]>, i: usize, seg: [u32; 3]) {
    let end = seg[0] + seg[2];
    let mut j = i;
    while j < line.len() && line[j][0] < end {
        let seg_end = line[j][0] + line[j][2];
        if seg_end > end {
            line[j] = [end, line[j][1], seg_end - end];
            break;
        }
        j += 1;
    }
    line.splice(i..j, [seg]);
    // Neighbours as high as one another are one segment.
    let mut k = 1;
    while k < line.len() {
        if line[k - 1][1] == line[k][1] {
            line[k - 1][2] += line[k][2];
            line.remove(k);
        } else {
            k += 1;
        }
    }
}

/// The dispatch of `items` items in rows of the grid, `layers` deep: the items per row and the
/// workgroups on each axis.
fn grid(items: u64, layers: u32) -> (u32, [u32; 3]) {
    let groups = items.div_ceil(WORKGROUP);
    let x = groups.clamp(1, MAX_GROUPS);
    let y = groups.div_ceil(x);
    ((x * WORKGROUP) as u32, [if items == 0 { 0 } else { x as u32 }, y as u32, layers])
}

fn bind_group(
    runner: &Runner,
    pipeline: &wgpu::ComputePipeline,
    entries: &[(u32, wgpu::BindingResource<'_>)],
) -> Result<wgpu::BindGroup, GpuError> {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = entries
        .iter()
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding: *binding, resource: resource.clone() })
        .collect();
    runner.scoped(|| {
        runner.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(KERNEL),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        })
    })
}

// ---- registry entry and check row ---------------------------------------------------------------

/// The version of the kernel entry.
pub const KERNEL_VERSION: u32 = 1;
/// The GPU memory the GPU variant asks for where its task gives no size of its own.
pub const GPU_MEMORY: u64 = 2 << 30;
/// Keep decisions that may differ between the paths: `f32` against `f64` near the thresholds of
/// the method (the surface's support against its conflict, the keep band, the normal test).
pub const DECISION_SHARE: f64 = 2e-3;
/// The largest relative difference of a new depth kept on both paths.
pub const DEPTH_REL: f64 = 1e-4;

/// Registers the kernel: the GPU variant first, then the CPU variant.
pub fn register(
    registry: &mut parallaxcraft_gpu::KernelRegistry,
) -> Result<(), parallaxcraft_gpu::RegistryError> {
    use parallaxcraft_gpu::{
        ExecutionProfile, KernelEntry, KernelId, KernelVariant, NumericClass, ResourceRequest,
    };
    registry.register(KernelEntry {
        id: KernelId::new(KERNEL)?,
        version: KERNEL_VERSION,
        class: NumericClass::Tolerant,
        variants: vec![
            KernelVariant {
                profile: ExecutionProfile::gpu(),
                resources: ResourceRequest {
                    cpu_slots: u32::MAX,
                    ..ResourceRequest::gpu(GPU_MEMORY, 2 << 30)
                },
            },
            KernelVariant { profile: ExecutionProfile::cpu(), resources: ResourceRequest::cpu(2 << 30) },
        ],
    })
}

/// The check row of [`KERNEL`]: the CPU kernel and the GPU path on one set of maps.
#[derive(Debug)]
pub struct RefilterCheck;

pub static REFILTER_CHECK: RefilterCheck = RefilterCheck;

fn kernel_error(e: impl std::fmt::Debug) -> GpuError {
    GpuError::Kernel(format!("{KERNEL} check: {e:?}"))
}

/// The maps of case `case`: true maps of a tilted plane seen by four cameras, one with patches
/// in front of the surface and behind it (the CPU tests' scene); an odd raster with a hole; the
/// first case with no depth below row 24 of any map.
fn case_source(case: usize) -> Result<crate::testkit::Analytic, GpuError> {
    if case == 2 {
        use parallaxcraft_artifact::depth::encode_normal;
        use parallaxcraft_mvs::filter::SampleMap;
        let dp = parallaxcraft_mvs::DepthParams::default();
        let mut source = case_source(0)?;
        for v in &mut source.views {
            let m = &v[0];
            let w = m.view.width as usize;
            let depth: Vec<f32> = m.points.iter().map(|p| p.z as f32).collect();
            let normal: Vec<[i16; 2]> = m.normals.iter().map(|n| encode_normal([n.x, n.y, n.z])).collect();
            let valid: Vec<bool> = m.valid.iter().enumerate().map(|(i, v)| *v && i / w < 24).collect();
            v[0] = SampleMap::new(m.view, &depth, &normal, &valid, &dp);
        }
        return Ok(source);
    }
    use parallaxcraft_artifact::depth::encode_normal;
    use parallaxcraft_mvs::DepthParams;
    use parallaxcraft_mvs::filter::SampleMap;
    use parallaxcraft_mvs::testkit::plane_scene;
    let dp = DepthParams::default();
    let (size, blocks): CaseBlocks = match case {
        0 => ((64, 48), &[((20, 12), 0.8), ((36, 12), 1.25), ((28, 28), 1.003)]),
        _ => ((63, 47), &[((10, 10), 0.0), ((40, 20), 0.9)]),
    };
    let scene = plane_scene(4, 0.4, 4.0, 0.3, size, 60.0);
    let mut source = crate::testkit::analytic(&scene, &[[0.5, 0.5, 0.5]], &dp).map_err(kernel_error)?;
    let m = &source.views[1][0];
    let w = m.view.width as usize;
    let mut depth: Vec<f32> = m.points.iter().map(|p| p.z as f32).collect();
    let normal: Vec<[i16; 2]> = m.normals.iter().map(|n| encode_normal([n.x, n.y, n.z])).collect();
    let mut valid = m.valid.clone();
    for ((x0, y0), f) in blocks {
        for y in *y0..y0 + 8 {
            for x in *x0..x0 + 8 {
                depth[y * w + x] *= *f;
                if *f == 0.0 {
                    valid[y * w + x] = false;
                }
            }
        }
    }
    source.views[1][0] = SampleMap::new(m.view, &depth, &normal, &valid, &dp);
    if case == 1 {
        // An empty margin on map 0: a batch that only draws it holds the window of its depths.
        let m = &source.views[0][0];
        let w = m.view.width as usize;
        let depth: Vec<f32> = m.points.iter().map(|p| p.z as f32).collect();
        let normal: Vec<[i16; 2]> = m.normals.iter().map(|n| encode_normal([n.x, n.y, n.z])).collect();
        let valid: Vec<bool> =
            m.valid.iter().enumerate().map(|(i, v)| *v && i % w >= 16 && i / w < 41).collect();
        source.views[0][0] = SampleMap::new(m.view, &depth, &normal, &valid, &dp);
        // A principal point off the f32 grid (the scene's lies on a half pixel), 31.8: a map's
        // view cut to a window moves it, and in f32 the moved point rounds by the window
        // (pxc-jrrw). Map 0 cut to its depths from column 16 moves it to 15.8, a pixel wider to
        // 16.8, which f32 holds at half the precision: there the cuts round differently.
        for v in &mut source.views {
            let m = &v[0];
            let mut view = m.view;
            (view.cx, view.cy) = (view.cx + 0.3, view.cy + 0.2);
            let depth: Vec<f32> = m.points.iter().map(|p| p.z as f32).collect();
            let normal: Vec<[i16; 2]> = m.normals.iter().map(|n| encode_normal([n.x, n.y, n.z])).collect();
            v[0] = SampleMap::new(view, &depth, &normal, &m.valid, &dp);
        }
    }
    Ok(source)
}

impl parallaxcraft_gpu::check::KernelCheck for RefilterCheck {
    fn kernel(&self) -> &'static str {
        KERNEL
    }

    fn tolerance(&self) -> parallaxcraft_gpu::check::Tolerance {
        // Every comparison is a measure with its own bar.
        parallaxcraft_gpu::check::Tolerance { abs: 0.0, ulps: 0 }
    }

    fn invariants(&self) -> &'static str {
        "the CPU's layers, neighbours and counts of input; keep decisions within the share of DECISION_SHARE; new depths within DEPTH_REL; the maps of two batches, and of each map in tiles holding the parts of its neighbours they read, the bytes of one batch of every map; two pass sizes, the first with bands of rows and drawn in two passes, the second in one where the device has 64-bit atomics, give the same bytes"
    }

    fn cases(&self) -> &'static [&'static str] {
        &[
            "a tilted plane, four cameras of 64 x 48, patches in front, far behind and just behind",
            "an odd raster of 63 x 47 with a hole, a patch in front, a map with empty margins and a principal point off the f32 grid",
            "the first case without depths below row 24, after the whole maps on the same runner",
        ]
    }

    fn pass_sizes(&self) -> [u64; 2] {
        [1, 4]
    }

    fn run(
        &self,
        runner: &Runner,
        case: usize,
        pass_items: u64,
    ) -> Result<parallaxcraft_gpu::check::Run, GpuError> {
        let source = case_source(case)?;
        // The first pass size with a budget that cuts each raster into bands of rows. Two
        // batches, the even layers then the odd: each holds the others cut to their windows and
        // packed beside its own in the pages of the tables.
        let budget = if pass_items == 1 { 256 << 10 } else { 1 << 30 };
        // The first pass size drawn in two passes, the second in one where the device can.
        TWO_PASSES.with(|t| t.set(pass_items == 1));
        let run = self.compare(runner, case, pass_items, budget, &source);
        TWO_PASSES.with(|t| t.set(false));
        run
    }
}

impl RefilterCheck {
    /// The row's run of `case` within `budget` device bytes (see [`KernelCheck::run`]).
    fn compare(
        &self,
        runner: &Runner,
        case: usize,
        pass_items: u64,
        budget: u64,
        source: &crate::testkit::Analytic,
    ) -> Result<parallaxcraft_gpu::check::Run, GpuError> {
        use parallaxcraft_gpu::check::{Output, Run, Values};
        let probes = super::probes(source, 4).map_err(kernel_error)?;
        let lists = super::neighbour_lists(&probes, MAX_NEIGHBOURS);
        let all: Vec<usize> = (0..lists.len()).collect();
        let whole = [super::Round::whole(&all, &lists)];
        let cpu = super::refilter_layers(source, true, &all, (&all, &lists), &whole, super::Pace::default())
            .map_err(kernel_error)?;
        let cancel = AtomicBool::new(false);
        let started = std::time::Instant::now();
        if case == 2 {
            // The whole maps first, on the same runner: the buffers of the case's batches come
            // from its pool with their depths in them.
            let full = case_source(0)?;
            super::refilter_layers_gpu(
                &full,
                true,
                &all,
                (&all, &lists),
                &whole,
                super::Pace::default(),
                || Ok(runner),
                budget,
                pass_items,
                &cancel,
            )
            .map_err(|e| GpuError::Kernel(format!("{KERNEL}: {e:?}")))?;
        }
        let (mut maps, mut input_count, mut neighbours) = (Vec::new(), 0u64, 0u64);
        for parity in [0, 1] {
            let wanted: Vec<usize> = all.iter().copied().filter(|k| k % 2 == parity).collect();
            let wanted_lists: Vec<Vec<usize>> = wanted.iter().map(|k| lists[*k].clone()).collect();
            let rounds = [super::Round::whole(&wanted, &wanted_lists)];
            let r = match super::refilter_layers_gpu(
                source,
                true,
                &all,
                (&wanted, &wanted_lists),
                &rounds,
                super::Pace::default(),
                || Ok(runner),
                budget,
                pass_items,
                &cancel,
            ) {
                Ok(r) => r,
                Err(crate::gpu::GpuFuseError::Gpu(e)) => return Err(e),
                Err(crate::gpu::GpuFuseError::Fuse(e)) => return Err(kernel_error(e)),
            };
            // The kernel, not the CPU path it falls back to on a batch too large for the device.
            if r.times.draw_ns.load(std::sync::atomic::Ordering::Relaxed) > 0 {
                return Err(GpuError::Kernel(format!("{KERNEL}: the check drew on the CPU")));
            }
            input_count += r.counts.input;
            neighbours += r.counts.neighbours;
            maps.extend(wanted.into_iter().zip(r.maps));
        }
        maps.sort_by_key(|(k, _)| *k);
        // One batch of every map: there each map is cut as a map it filters, where the two
        // batches above hold the other's maps cut to their windows. The maps must not differ.
        let one = super::refilter_layers_gpu(
            source,
            true,
            &all,
            (&all, &lists),
            &whole,
            super::Pace::default(),
            || Ok(runner),
            budget,
            pass_items,
            &cancel,
        )
        .map_err(|e| GpuError::Kernel(format!("{KERNEL}: {e:?}")))?;
        let differ_from_one = |a: &super::CleanMap, b: &super::CleanMap| {
            if a.region != b.region {
                a.depth.len().max(b.depth.len())
            } else {
                a.depth.iter().zip(&b.depth).filter(|(p, q)| p.to_bits() != q.to_bits()).count()
            }
        };
        let mut split_differ =
            one.maps.iter().zip(&maps).map(|(a, (_, b))| differ_from_one(a, b)).sum::<usize>();
        // Each map in tiles of two block rows by three columns, each holding of its neighbours
        // only the parts it reads (pxc-j87w).
        let geometry: Vec<_> = probes.iter().map(super::Probe::geometry).collect();
        for (k, list) in lists.iter().enumerate() {
            let cells = super::parts::cell_parts(&geometry, k, list);
            let (side, cols) = (probes[k].blocks.side as usize, probes[k].blocks.cols as usize);
            let rounds = super::parts::tile_rounds(&cells, cols, list, side, [2, 3]);
            let r = super::refilter_layers_gpu(
                source,
                true,
                &all,
                (&[k], std::slice::from_ref(list)),
                &rounds,
                super::Pace::default(),
                || Ok(runner),
                budget,
                pass_items,
                &cancel,
            )
            .map_err(|e| GpuError::Kernel(format!("{KERNEL}: {e:?}")))?;
            split_differ += differ_from_one(&one.maps[k], &r.maps[0]);
        }
        let (mut differ, mut input, mut worst) = (0u64, 0u64, 0f64);
        let mut bytes: Vec<u32> = Vec::new();
        for (c, (_, g)) in cpu.maps.iter().zip(&maps) {
            if c.region != g.region {
                return Err(GpuError::Kernel(format!(
                    "{KERNEL}: a map cut to {:?} on the CPU, {:?} on the GPU",
                    c.region, g.region
                )));
            }
            // The share of the whole raster, as the bar was set (a map holds only its region).
            input += c.view.pixels() as u64;
            for (a, b) in c.depth.iter().zip(&g.depth) {
                bytes.push(b.to_bits());
                if (*a > 0.0) != (*b > 0.0) {
                    differ += 1;
                } else if *a > 0.0 {
                    worst = worst.max(f64::from((a - b).abs() / a));
                }
            }
        }
        let same_counts = cpu.counts.input == input_count && cpu.counts.neighbours == neighbours;
        let measure = |name, value, bar| Output { name, values: Values::Measure { value, bar }, valid: None };
        Ok(Run {
            outputs: vec![
                measure(
                    "keep decisions that differ (share)",
                    differ as f64 / input.max(1) as f64,
                    DECISION_SHARE,
                ),
                measure("relative depth difference", worst, DEPTH_REL),
                measure("input and neighbour counts differ", if same_counts { 0.0 } else { 1.0 }, 0.5),
                measure("new depths that differ from one batch of every map", split_differ as f64, 0.0),
                Output { name: "new depths", values: Values::GpuBytes(bytes), valid: None },
            ],
            stats: parallaxcraft_gpu::runner::PassStats {
                passes: 1,
                items: lists.len() as u64,
                time: started.elapsed(),
                ..Default::default()
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use parallaxcraft_gpu::check::{KernelCheck, check_row};

    use super::*;

    /// Made beside their use, each item comes back as asked, over gaps and past the chunk ends,
    /// and a user that stops early does not wait for the rest.
    #[test]
    fn made_beside_gives_each_asked_item() {
        let spare = Spare::default();
        let asked = ahead_beside(
            9,
            |k| 1 + (k % 3) as u64,
            |k, into| into.fill(k as u8),
            (&spare, 4),
            |next| {
                let got: Vec<_> = [0, 1, 2, 3, 5, 6, 8].map(|k| next(k).map(|m| m.bytes.clone())).into();
                (got, next(9).is_none())
            },
        );
        let want: Vec<_> = [0, 1, 2, 3, 5, 6, 8].map(|k| Some(vec![k as u8; 1 + k % 3])).into();
        assert_eq!(asked, (want, true));
        let first = ahead_beside(1000, |_| 4, |k, into| into.fill(k as u8), (&spare, 4), |next| next(0));
        assert_eq!(first.map(|m| m.bytes.clone()), Some(vec![0; 4]));
    }

    /// The bands of an atlas cover each pixel a layer holds exactly once, each inside its
    /// layer's rectangle at the place of its pixels, of at most a band's rows, and none is all
    /// empty: a pixel left out would be a 0 in the tables (pxc-dikj).
    #[test]
    fn atlas_bands_cover_each_held_pixel_once() {
        // Three layers: one with scattered pixels and empty rows, one empty, one full.
        let rects = [[0u32, 5, 7, 41, 150], [0, 50, 0, 9, 9], [1, 0, 0, 30, 70]];
        let held = |k: usize, i: usize| match k {
            0 => (i % 41 + 3 * (i / 41)) % 17 == 0 && (i / 41) % 50 > 9,
            1 => false,
            _ => true,
        };
        let bands = bands_of(&rects, 8, &|k, i| !held(k, i));
        let mut seen: Vec<Vec<u32>> = rects.iter().map(|r| vec![0; (r[3] * r[4]) as usize]).collect();
        for (k, (rows, cols), [z, x, y, w, h]) in &bands {
            let [rz, rx, ry, rw, rh] = rects[*k];
            assert_eq!(
                (*z, *x, *y, *w, *h),
                (rz, rx + cols.start as u32, ry + rows.start as u32, cols.len() as u32, rows.len() as u32)
            );
            assert!(rows.end <= rh as usize && cols.end <= rw as usize && rows.len() <= BAND_ROWS);
            let mut any = false;
            for r in rows.clone() {
                for c in cols.clone() {
                    let i = r * rw as usize + c;
                    seen[*k][i] += 1;
                    any |= held(*k, i);
                }
            }
            assert!(any, "a band of nothing");
        }
        for (k, counts) in seen.iter().enumerate() {
            for (i, n) in counts.iter().enumerate() {
                assert!(*n <= 1 && (*n == 1 || !held(k, i)), "layer {k} pixel {i} written {n} times");
            }
        }
        assert!(bands.iter().all(|b| b.0 != 1));
    }

    /// The outputs of a batch fill buffers of at most a binding in order, each reference whole in
    /// one, so a batch holds more references than one binding (the box's batches were cut to
    /// four references of 6.78 Mpx by the 128 MiB binding).
    #[test]
    fn outputs_fill_buffers_of_a_binding_in_order() {
        let (of, chunks) = out_chunks([4, 3, 2, 6, 1, 9].into_iter(), 9);
        assert_eq!(of, vec![0, 0, 0, 1, 1, 2]);
        assert_eq!(chunks, vec![9, 7, 9]);
        let (of, chunks) = out_chunks([12, 1].into_iter(), 9);
        assert_eq!((of, chunks), (vec![0, 1], vec![12, 1]));
    }

    /// The tables of a batch share pages: no two maps overlap, each lies inside the extent, maps
    /// of one size fill the page without a gap, mixed maps fit a room a little past their area,
    /// and maps past the limits or the room are refused.
    #[test]
    fn packed_maps_do_not_overlap() {
        let sizes = [(64, 48), (64, 48), (64, 48), (64, 48)];
        assert_eq!(pack(&sizes, (8192, 256), u64::MAX).map(|p| p.0), Some((128, 96, 1)));
        let sizes: Vec<(u32, u32)> = (0..40u32).map(|k| (30 + k * 7 % 50, 20 + k * 13 % 40)).collect();
        let area: u64 = sizes.iter().map(|(w, h)| u64::from(*w) * u64::from(*h)).sum();
        let apart = |((w, h, n), rects): Packed| {
            for (k, [z, x, y, rw, rh]) in rects.iter().copied().enumerate() {
                assert!(z < n && x + rw <= w && y + rh <= h && (rw, rh) == sizes[k]);
                for [z2, x2, y2, w2, h2] in rects[..k].iter().copied() {
                    assert!(
                        z != z2 || x + rw <= x2 || x2 + w2 <= x || y + rh <= y2 || y2 + h2 <= y,
                        "map {k}"
                    );
                }
            }
            u64::from(w) * u64::from(h) * u64::from(n)
        };
        assert!(apart(pack(&sizes, (256, 8), u64::MAX).expect("fits")) > area + area / 4);
        // Within a room little past their area: more pages, each lower (the device room a round
        // of the plan takes, pxc-j87w); never below their area.
        let room = area + area / 4;
        assert!(apart(pack(&sizes, (256, 8), room).expect("fits the room")) <= room);
        assert!(pack(&sizes, (256, 8), area - 1).is_none());
        assert!(pack(&sizes, (128, 1), u64::MAX).is_none());
        assert!(pack(&[(300, 10)], (256, 8), u64::MAX).is_none());
    }

    /// Tier 0, no GPU: on wgpu's noop device every entry compiles and every bind group validates,
    /// drawn in two passes (the first pass size) and in one (the second, where the noop device has
    /// 64-bit atomics). The noop device downloads nothing, so the output is short.
    #[test]
    fn the_kernel_compiles_and_binds_on_the_noop_device() -> Result<(), String> {
        let runner = parallaxcraft_gpu::runner::noop().ok_or("wgpu's noop device opens")?;
        for pass_items in REFILTER_CHECK.pass_sizes() {
            match REFILTER_CHECK.run(&runner, 1, pass_items) {
                Err(GpuError::Kernel(e)) if e.contains("fewer pixels") => {}
                Ok(_) => {}
                Err(e) => return Err(e.to_string()),
            }
        }
        Ok(())
    }

    /// Tier 1, on this node's GPU: every case of the row within its band (the row the node's
    /// self-test runs one case of).
    #[test]
    #[ignore = "needs a GPU"]
    fn the_row_passes_on_this_gpu() -> Result<(), String> {
        let runner =
            Runner::open(&parallaxcraft_gpu::setting::GpuSetting::Auto).map_err(|e| e.to_string())?;
        let results = check_row(&REFILTER_CHECK, &runner);
        for r in &results {
            eprintln!("{}", r.line());
        }
        assert!(results.iter().all(|r| r.passed()));
        Ok(())
    }
}
