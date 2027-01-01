//! Pass A by propagation on the GPU (plans/speed.md §S4 "C5 depth maps", the propagation; the
//! CPU reference is [`crate::propagate::pass_a`]). The levels, their checks, seeds and the map
//! are the CPU's own code ([`crate::propagate::pass_a_with`]); the GPU solves each level: the
//! steps of `propagate::Work::run` as kernels of `propagate.wgsl`, in the same order.
//!
//! **Data.** The images are one texture array: layer 0 the reference, layer j + 1 neighbour j,
//! each an atlas of its mips (the [`Mips`] of the CPU: mip 0 at the origin, the others side by
//! side below it), 16 bits per texel with one value for "not valid" ([`MASKED`]). At 1/2 of a
//! 12 MP photo a layer is 4032 × 4536 texels (37 MB). An atlas past the device's texture side is
//! cut into pieces of one layer each ([`Pieces`]). Per level: the uniform (the views, the
//! neighbours' poses and mip tables), the intervals (16 bytes a pixel), the prior (8 bytes) and
//! two state buffers (16 bytes each: depth, normal code, cost, inliers); a step reads one and
//! writes the other, which holds a copy of the first. A level whose buffers pass one binding or
//! one buffer of the device runs in row regions with buffers of their own ([`Regions`]).
//!
//! **Agreement with the CPU.** The same proposals, in the same order, with the same random
//! numbers; the GPU computes in `f32` and stores normals as their octahedral code, so where two
//! hypotheses of a pixel are within rounding it may keep the other one, which its neighbours then
//! propagate: the same surface by another path. The band of [`super::check`] is on shares of
//! pixels and medians.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use nalgebra::Vector3;
use parallaxcraft_artifact::depth::{
    Absent, DepthEstimate, DepthView, MAX_NEIGHBOURS, decode_normal, encode_normal,
};
use parallaxcraft_gpu::GpuError;
use parallaxcraft_gpu::runner::{Buffer, Downloads, PassStats, Runner, STAGING_BYTES};

use super::{GROUP, Passes, Pipeline, Words, bind_group, row_passes, too_large};
use crate::cost::{Image, Mips};
use crate::params::DepthParams;
use crate::pass_b::{Resolved, Term};
use crate::plan::{DepthPlan, ViewPlan};
use crate::propagate::{Hyp, NONE, Schedule, Tiles, Work, pass_a_with};
use crate::sweep::SweepCounts;
use crate::view::{GREY_STEPS, GreyView, NO_GREY};

/// The kernel of pass A by propagation (the registry id).
pub const PROPAGATE_KERNEL: &str = "mvs.propagate";

/// The kernel of pass B, the propagation with the geometric term (the registry id; the same
/// pipelines as [`PROPAGATE_KERNEL`]).
pub const PASS_B_KERNEL: &str = "mvs.pass_b";

/// The WGSL of the propagation.
pub const PROPAGATE_WGSL: &str = include_str!("propagate.wgsl");

const START: Pipeline = Pipeline { name: "mvs.propagate.start", wgsl: PROPAGATE_WGSL, entry: "start" };
const REFINE: Pipeline = Pipeline { name: "mvs.propagate.refine", wgsl: PROPAGATE_WGSL, entry: "refine" };
const PROPAGATE: Pipeline =
    Pipeline { name: "mvs.propagate.propagate", wgsl: PROPAGATE_WGSL, entry: "propagate" };
const PROPAGATE_JOINT: Pipeline =
    Pipeline { name: "mvs.propagate.propagate_joint", wgsl: PROPAGATE_WGSL, entry: "propagate_joint" };
const FILL: Pipeline = Pipeline { name: "mvs.propagate.fill", wgsl: PROPAGATE_WGSL, entry: "fill" };
const FINAL_REFINE: Pipeline =
    Pipeline { name: "mvs.propagate.final_refine", wgsl: PROPAGATE_WGSL, entry: "final_refine" };
/// The WGSL of the propagation's cut variant: an atlas in pieces and pixel buffers in row regions
/// (`CUT` of propagate.wgsl; [`Pieces`], [`Regions`]). Its pipelines compile on first use, for a
/// level that is cut only, so the others keep the plain kernel.
static PROPAGATE_CUT_WGSL: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
    PROPAGATE_WGSL.replacen("const CUT: bool = false;", "const CUT: bool = true;", 1)
});

/// The pipeline `p` of the propagation on `runner`, of its cut variant where `cut`.
fn pipeline_of(runner: &Runner, p: Pipeline, cut: bool) -> Result<wgpu::ComputePipeline, GpuError> {
    if cut { runner.pipeline(&format!("{}.cut", p.name), &PROPAGATE_CUT_WGSL, p.entry) } else { p.on(runner) }
}

/// The pipelines of the propagation's kernels ([`super::prepare`] compiles them before a task
/// holds the device).
pub(super) const PIPELINES: [Pipeline; 6] = [START, REFINE, PROPAGATE, PROPAGATE_JOINT, FILL, FINAL_REFINE];

/// The mips of an atlas the kernel addresses at most.
const MAX_MIPS: usize = 12;
/// The WGSL's stand-in for no cost.
const BIG: f32 = 3.0e38;
/// The atlas texel that is not valid, and the grey steps of the others (`GREY` of the WGSL is one
/// over it): the codes of [`GreyView::codes`], so mip 0 has the view's own values and the coarser
/// mips are within half a step, 7.6e-6 of the grey range.
const MASKED: u16 = NO_GREY;
const GREYS: f32 = GREY_STEPS;

/// The GPU memory of one task whose largest view has `map_pixels` pixels at the map size, with
/// 16 neighbours, reading images of `s` × `s` pixels a map pixel (2 below the photo's size, 1 at
/// it): the atlas, 17 layers of 1.5 times the pixels of the images it reads at 2 bytes, written
/// as the images are read, with less than [`STAGING_BYTES`] and one more layer staged at a time
/// ([`DeviceImages`]; staging is device memory on a GPU of shared memory); per map pixel 72
/// bytes (two states, the interval, the prior, the download); and 16 MiB for the uniforms and
/// the buffers' size classes. 1.8 GB for a 12 MP photo at full size, 1.2 GB for one at 1/2,
/// 2.0 GB for a 24 MP one at 1/2 (the whole atlas staged at once took the atlas twice: 2.1, 1.5
/// and 2.9 GB, pxc-diy0): the reservation grows with the photo, or a GPU of shared memory runs
/// out with eight such tasks in flight (pxc-bojt).
pub fn gpu_memory(map_pixels: u64, s: u32) -> u64 {
    gpu_memory_with(map_pixels, s, 72)
}

/// [`gpu_memory`] of a task whose finest level runs in bands ([`crate::propagate::Tiles::quarters`]):
/// the whole atlas, and the states of a band, at most 2/5 of the map's pixels (the level before
/// runs whole, a quarter of them), in place of the level's.
pub fn gpu_memory_in_bands(map_pixels: u64, s: u32) -> u64 {
    gpu_memory_with(map_pixels, s, (72u64 * 2).div_ceil(5))
}

fn gpu_memory_with(map_pixels: u64, s: u32, states: u64) -> u64 {
    let per_pixel = (2 + MAX_NEIGHBOURS as u64) * 3 * u64::from(s * s) + states;
    per_pixel.saturating_mul(map_pixels).saturating_add((16 << 20) + STAGING_BYTES)
}

/// The GPU memory of one pass B task: its atlas as pass A's ([`DeviceImages`]), the resolved maps
/// of 16 neighbours at 16 bytes a pixel each, written one at a time as they are resolved, with
/// less than [`STAGING_BYTES`] and one more map staged (its largest staged layer: a map's 16
/// bytes a pixel against an image's 3 at most), and 72 bytes a map pixel for the states as pass
/// A. Before (pxc-mg9v) the atlas and the maps were each staged whole beside their textures: 992
/// bytes a map pixel at 1/2, 686 at full size, where this is 548 and 395.
pub fn pass_b_gpu_memory(map_pixels: u64, s: u32) -> u64 {
    pass_b_gpu_memory_with(map_pixels, s, 72)
}

/// [`pass_b_gpu_memory`] of a task whose map size runs in bands
/// ([`crate::propagate::Tiles::quarters`]): the states of a band, at most 2/5 of the map's pixels,
/// in place of the map's.
pub fn pass_b_gpu_memory_in_bands(map_pixels: u64, s: u32) -> u64 {
    pass_b_gpu_memory_with(map_pixels, s, (72u64 * 2).div_ceil(5))
}

fn pass_b_gpu_memory_with(map_pixels: u64, s: u32, states: u64) -> u64 {
    let layers = 1 + MAX_NEIGHBOURS as u64;
    let per_pixel = layers * 3 * u64::from(s * s) + layers * 16 + states;
    per_pixel.saturating_mul(map_pixels).saturating_add((16 << 20) + STAGING_BYTES)
}

/// The place of each mip in an atlas layer (x0, y0, width, height), and the layer's size.
type Layout = (Vec<[u32; 4]>, (u32, u32));

/// How the atlas of each image is cut into layers of the texture array (`piece` of
/// propagate.wgsl): `nx` × `ny` pieces, piece (c, r) from texel (c · `sx`, r · `sy`) of the
/// atlas, one layer each and `width` × `height` at most. An atlas within the device's texture side is one
/// piece, its layer as large as the largest atlas, so the texture and its reads are those of an
/// atlas that is not cut. One cut wider or taller (a 53 MP photo's atlas at 1/2 is 8448 × 9504
/// texels, the baseline side 8192, pxc-diy0) overlaps the next by a texel, so the four texels of
/// a gather are always in one piece: the same texels, the same result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pieces {
    nx: u32,
    ny: u32,
    sx: u32,
    sy: u32,
    width: u32,
    height: u32,
}

impl Pieces {
    /// The fewest pieces of at most `side` texels a side for atlases of at most `size`; None
    /// where no cut fits.
    fn within(size: (u32, u32), side: u32) -> Option<Self> {
        // The count, step and length of the pieces of a side of `len` texels.
        let cut = |len: u32| {
            let len = len.max(1);
            (1..=len).find_map(|n| {
                let step = len.div_ceil(n);
                let piece = if n == 1 { len } else { step + 1 };
                (piece <= side).then_some((n, step, piece))
            })
        };
        let ((nx, sx, width), (ny, sy, height)) = (cut(size.0)?, cut(size.1)?);
        Some(Self { nx, ny, sx, sy, width, height })
    }

    /// The layers of one image.
    fn per_image(&self) -> u32 {
        self.nx * self.ny
    }

    /// Piece `k` (row by row) of an atlas of `size`: its x0, y0, width and height; 0 wide or
    /// high where the atlas does not reach it.
    fn rect(&self, k: u32, size: (u32, u32)) -> [u32; 4] {
        let (x0, y0) = ((k % self.nx) * self.sx, (k / self.nx) * self.sy);
        [x0, y0, self.width.min(size.0.saturating_sub(x0)), self.height.min(size.1.saturating_sub(y0))]
    }

    /// The texels (2 bytes each, rows of the atlas's width) of `rect` of an atlas `width` wide.
    fn cut(texels: &[u8], width: u32, [x0, y0, w, h]: [u32; 4]) -> Vec<u8> {
        let (width, x0, w) = (width as usize, x0 as usize, w as usize);
        let mut out = Vec::with_capacity(2 * w * h as usize);
        for y in y0 as usize..(y0 + h) as usize {
            let at = 2 * (y * width + x0);
            out.extend_from_slice(&texels[at..at + 2 * w]);
        }
        out
    }
}

/// The atlas layout of mips.
fn layout(mips: &Mips) -> Layout {
    let mut places = Vec::new();
    let (mut x, mut size) = (0u32, (1u32, 1u32));
    for (m, (_, w, h)) in mips.levels.iter().take(MAX_MIPS).enumerate() {
        let place = if m == 0 { [0, 0, *w, *h] } else { [x, mips.levels[0].2, *w, *h] };
        if m > 0 {
            x += w;
        }
        size = (size.0.max(place[0] + w), size.1.max(place[1] + h));
        places.push(place);
    }
    (places, size)
}

/// The texel of a grey value in [0, 1] (NaN: not valid).
fn texel(v: f32) -> u16 {
    if v.is_nan() { MASKED } else { (v * GREYS + 0.5).min(GREYS) as u16 }
}

/// The texels of an atlas layer of `size`, as little-endian bytes.
fn atlas_texels(mips: &Mips, places: &[[u32; 4]], size: (u32, u32)) -> Vec<u8> {
    // Every byte of `MASKED` is 0xff.
    let mut bytes = vec![0xffu8; 2 * size.0 as usize * size.1 as usize];
    for ((values, w, h), [x0, y0, _, _]) in mips.levels.iter().zip(places) {
        let w = *w as usize;
        for y in 0..*h as usize {
            let at = 2 * ((*y0 as usize + y) * size.0 as usize + *x0 as usize);
            let row = &values[y * (w + 1)..y * (w + 1) + w];
            for (t, v) in bytes[at..at + 2 * w].as_chunks_mut::<2>().0.iter_mut().zip(row) {
                *t = texel(*v).to_le_bytes();
            }
        }
    }
    bytes
}

/// An image as the device reads it: the layer of its view in the atlas (the view and its mips, as
/// [`atlas_texels`] lays them out). A view is packed once and kept (the pipeline's scratch cache):
/// each of the tasks that read it (about eleven on `phone-28`) then only stages the bytes, where it
/// made the view's mips and texels again (pxc-qvx0).
#[derive(Clone, Debug, PartialEq)]
pub struct PackedView {
    view: DepthView,
    range: f32,
    texels: Vec<u8>,
}

impl PackedView {
    /// The layer of a view.
    pub fn of(view: &GreyView) -> Self {
        let mips = Mips::new(view);
        let (places, size) = layout(&mips);
        Self { view: view.view, range: view.range, texels: atlas_texels(&mips, &places, size) }
    }

    /// The layer of `view` from its parts ([`PackedView::range`], [`PackedView::texels`]); None
    /// for texels of another size.
    pub fn from_parts(view: DepthView, range: f32, texels: Vec<u8>) -> Option<Self> {
        let (_, (w, h)) = layout(&Mips::sizes(view.width, view.height));
        (texels.len() == 2 * w as usize * h as usize).then_some(Self { view, range, texels })
    }

    /// The grey range of the valid pixels.
    pub fn range(&self) -> f32 {
        self.range
    }

    /// The texels of the layer, row by row, two little-endian bytes each.
    pub fn texels(&self) -> &[u8] {
        &self.texels
    }

    /// Which pixels of the view have a grey value: the reference's mask of a GPU pass A
    /// ([`GroupImages::images`]).
    pub fn valid_mask(&self) -> Vec<bool> {
        Image::mask(self)
    }

    /// The view itself, as [`GreyView::stepped`] has it.
    pub fn grey(&self) -> GreyView {
        GreyView::of_codes(self.view, self.range, self.codes())
    }

    /// The codes of the view's pixels ([`GreyView::codes`]): the view is at the origin of the layer.
    fn codes(&self) -> impl Iterator<Item = u16> + '_ {
        let (_, (width, _)) = layout(&self.mips());
        let (w, h) = (self.view.width as usize, self.view.height as usize);
        let rows = self.texels.chunks_exact(2 * width.max(1) as usize).take(h);
        rows.flat_map(move |row| row.as_chunks::<2>().0[..w].iter().map(|t| u16::from_le_bytes(*t)))
    }
}

impl Image for PackedView {
    fn view(&self) -> DepthView {
        self.view
    }

    fn range(&self) -> f32 {
        self.range
    }

    fn mask(&self) -> Vec<bool> {
        let mut mask = Vec::with_capacity(self.view.pixels());
        self.codes().for_each(|code| mask.push(code != MASKED));
        mask
    }

    fn mips(&self) -> Mips {
        Mips::sizes(self.view.width, self.view.height)
    }
}

/// The mip places of each atlas layer (layer 0 the reference, then the neighbours; empty:
/// absent).
type Places = Vec<Vec<[u32; 4]>>;

/// The images on the device: the texture array, the sampler of its gathers, how each image's
/// atlas is cut into its layers, and the most bytes one binding of a pixel buffer may hold.
struct Atlas {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    corner: wgpu::Sampler,
    pieces: Pieces,
    binding: u64,
}

/// What the host code of a GPU pass A reads of an image whose texels are on the device
/// ([`DeviceImages`]): its view, its grey range and, for the reference, its mask (the levels'
/// masks come from it; a neighbour's is never read, so it keeps none). Its mips are sizes only, as
/// a [`PackedView`]'s.
#[derive(Clone, Debug)]
struct Head {
    view: DepthView,
    range: f32,
    mask: Vec<bool>,
}

impl Image for Head {
    fn view(&self) -> DepthView {
        self.view
    }

    fn range(&self) -> f32 {
        self.range
    }

    fn mask(&self) -> Vec<bool> {
        self.mask.clone()
    }

    fn mips(&self) -> Mips {
        Mips::sizes(self.view.width, self.view.height)
    }
}

/// The device limits that a GPU pass A task cuts its work to: the side of a texture layer (the
/// atlas's pieces, [`Pieces`]) and the bytes of one pixel buffer, within one binding and one
/// buffer of the device (its row regions, [`Regions`]). The device's own; smaller in the tests of
/// the cuts.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fit {
    pub side: u32,
    pub binding: u64,
}

impl Fit {
    pub(crate) fn of(runner: &Runner) -> Self {
        let limits = runner.limits();
        Self {
            side: limits.max_texture_dimension_2d,
            binding: limits.max_storage_buffer_binding_size.min(limits.max_buffer_size),
        }
    }
}

/// The images of a GPU pass A task on the device: the atlas (the reference, then neighbour j; each
/// image's pieces, [`Pieces`]), each layer written as its image is read, so the host never holds
/// the task's images at once: the reader's images in flight, one layer staged, and the staging
/// freed every [`STAGING_BYTES`] (pxc-diy0: on `gopro-415` at 1/2 a task held its 17 packed views
/// and their staged copy, 2.8 GB of the 4.0 GB it used). The host code keeps only each image's
/// [`Head`].
pub struct DeviceImages {
    atlas: Arc<Atlas>,
    places: Places,
    /// The first layer of each image's atlas (the reference, then neighbour j): its place times
    /// the pieces of an image in a task's own texture, its slot's in a group's ([`GroupImages`]).
    first: Vec<u32>,
    reference: Head,
    neighbours: Vec<Option<Head>>,
}

impl std::fmt::Debug for DeviceImages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceImages")
            .field("reference", &self.reference.view)
            .field(
                "neighbours",
                &self.neighbours.iter().map(|n| n.as_ref().map(|n| n.view)).collect::<Vec<_>>(),
            )
            .finish_non_exhaustive()
    }
}

impl DeviceImages {
    /// The images through `views` (the reference first, then the planned neighbours in the
    /// plan's order; None: absent), each given by `read` once, in order: `Ok(None)` is an image
    /// absent after all (its layers stay unwritten and the kernel does not read them); the
    /// reference must be given. An atlas past the device's texture side is cut into pieces
    /// ([`Pieces`]); more than 16 neighbours, or more layers than the device holds, is
    /// [`GpuError::TooLarge`] before any read: the CPU variant takes the task.
    pub fn read<E: From<GpuError>>(
        runner: &Runner,
        views: &[Option<DepthView>],
        read: impl FnMut(usize) -> Result<Option<PackedView>, E>,
    ) -> Result<Self, E> {
        Self::read_within(runner, views, read, Fit::of(runner))
    }

    /// [`DeviceImages::read`] cut to `fit`.
    pub(crate) fn read_within<E: From<GpuError>>(
        runner: &Runner,
        views: &[Option<DepthView>],
        mut read: impl FnMut(usize) -> Result<Option<PackedView>, E>,
        fit: Fit,
    ) -> Result<Self, E> {
        if views.len() > 1 + MAX_NEIGHBOURS {
            return Err(too_large(format!("{PROPAGATE_KERNEL}: {} neighbours", views.len() - 1)).into());
        }
        let laid: Vec<Option<Layout>> =
            views.iter().map(|v| v.map(|v| layout(&Mips::sizes(v.width, v.height)))).collect();
        let atlas_sizes: Vec<Option<(u32, u32)>> = laid.iter().map(|l| l.as_ref().map(|l| l.1)).collect();
        let largest = atlas_sizes.iter().flatten().fold((1, 1), |(w, h), (lw, lh)| (w.max(*lw), h.max(*lh)));
        let pieces = Pieces::within(largest, fit.side)
            .ok_or_else(|| too_large(format!("{PROPAGATE_KERNEL}: a texture side of {}", fit.side)))?;
        let per = pieces.per_image();
        let layers = views.len() as u64 * u64::from(per);
        let most = runner.limits().max_texture_array_layers;
        if layers > u64::from(most) {
            return Err(too_large(format!(
                "{PROPAGATE_KERNEL}: {layers} layers of {} × {}, where the device holds {most}",
                pieces.width, pieces.height
            ))
            .into());
        }
        // Layer k is piece k % per of image k / per; one of no texels is left unwritten.
        let sizes: Vec<(u32, u32)> = atlas_sizes
            .iter()
            .flat_map(|size| {
                (0..per).map(move |k| match size.map(|size| pieces.rect(k, size)) {
                    Some([_, _, w, h]) if w > 0 && h > 0 => (w, h),
                    _ => (1, 1),
                })
            })
            .collect();
        let mut places: Places = laid.into_iter().map(|l| l.map(|l| l.0).unwrap_or_default()).collect();
        let mut heads: Vec<Option<Head>> = vec![None; views.len()];
        let mut failed: Option<E> = None;
        // The texels of the image whose pieces are being written, and its atlas's size.
        let mut current: Option<(Vec<u8>, (u32, u32))> = None;
        let written = tracing::info_span!("pa.atlas").in_scope(|| {
            runner.texture_array("mvs.propagate.atlas", wgpu::TextureFormat::R16Uint, &sizes, |k| {
                if failed.is_some() {
                    return None;
                }
                let (z, piece) = (k / per as usize, k as u32 % per);
                if piece == 0 {
                    current = None;
                    match read(z) {
                        Ok(Some(p))
                            if views[z]
                                .is_some_and(|v| (v.width, v.height) == (p.view.width, p.view.height)) =>
                        {
                            let mask = if z == 0 { p.mask() } else { Vec::new() };
                            heads[z] = Some(Head { view: p.view, range: p.range, mask });
                            current = atlas_sizes[z].map(|size| (p.texels, size));
                        }
                        Ok(Some(p)) => {
                            failed = Some(
                                GpuError::Kernel(format!(
                                    "{PROPAGATE_KERNEL}: image {z} read as {} × {}, not its planned view",
                                    p.view.width, p.view.height
                                ))
                                .into(),
                            );
                            return None;
                        }
                        Ok(None) => return None,
                        Err(e) => {
                            failed = Some(e);
                            return None;
                        }
                    }
                }
                // One piece: the image's texels as they are.
                if per == 1 {
                    return current.take().map(|(texels, _)| texels);
                }
                let (texels, size) = current.as_ref()?;
                let rect = pieces.rect(piece, *size);
                let out = (rect[2] > 0 && rect[3] > 0).then(|| Pieces::cut(texels, size.0, rect));
                if piece + 1 == per {
                    current = None;
                }
                out
            })
        });
        let (texture, view) = written.map_err(E::from)?;
        if let Some(e) = failed {
            return Err(e);
        }
        for (p, h) in places.iter_mut().zip(&heads) {
            if h.is_none() {
                p.clear();
            }
        }
        let mut heads = heads.into_iter();
        let Some(Some(reference)) = heads.next() else {
            return Err(GpuError::Kernel(format!("{PROPAGATE_KERNEL}: no reference image")).into());
        };
        let corner = super::corner_sampler(runner).map_err(E::from)?;
        Ok(Self {
            atlas: Arc::new(Atlas { texture, view, corner, pieces, binding: fit.binding }),
            places,
            first: (0u32..).take(views.len()).map(|z| z * per).collect(),
            reference,
            neighbours: heads.collect(),
        })
    }

    /// The images of packed views at hand (the self-test's check).
    pub fn of(
        runner: &Runner,
        reference: &PackedView,
        neighbours: &[Option<&PackedView>],
    ) -> Result<Self, GpuError> {
        let mut all = vec![Some(reference)];
        all.extend_from_slice(neighbours);
        let views: Vec<Option<DepthView>> = all.iter().map(|v| v.map(|v| v.view)).collect();
        Self::read(runner, &views, |z| Ok(all[z].cloned()))
    }
}

/// The images of a group of reference images on the device (plans/fv/jobs.md §4.4 "Depth tasks
/// are groups", §4.7 "Depth working sets"; pxc-diy0): one texture of a number of slots, each the
/// atlas of one image (its pieces, as [`DeviceImages`] cuts them), into which the task writes an
/// image when a reference of the group first reads it and where the image stays while later
/// references read it. Which image goes to which slot is the caller's (the stage plans it from
/// the reads of all its references). With as many slots as one reference reads at most, the
/// device memory is that of [`DeviceImages`] ([`gpu_memory`]), and on `gopro-415` at 1/2 a group
/// of 13 references reads each image about 6 times less often than its references alone would.
/// The kernel's result is the same: each reference reads the same texels at the same places of
/// their atlases, only from other layers.
pub struct GroupImages {
    atlas: Arc<Atlas>,
    /// The size of each slot's atlas when written, and the image it holds (the caller's key).
    held: Vec<Option<Held>>,
}

/// An image in a slot of [`GroupImages`].
#[derive(Clone, Debug)]
struct Held {
    key: usize,
    view: DepthView,
    range: f32,
    places: Vec<[u32; 4]>,
}

impl std::fmt::Debug for GroupImages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GroupImages")
            .field("held", &self.held.iter().map(|h| h.as_ref().map(|h| h.key)).collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

impl GroupImages {
    /// Room for `slots` images of the views `views` (every view the group reads; each image's
    /// atlas as large as the largest of theirs), cut to the device's limits as
    /// [`DeviceImages::read`] cuts them. More layers than the device holds is
    /// [`GpuError::TooLarge`]: the CPU variant takes the task.
    pub fn new(runner: &Runner, slots: usize, views: &[DepthView]) -> Result<Self, GpuError> {
        Self::new_within(runner, slots, views, Fit::of(runner))
    }

    /// [`GroupImages::new`] cut to `fit`.
    pub(crate) fn new_within(
        runner: &Runner,
        slots: usize,
        views: &[DepthView],
        fit: Fit,
    ) -> Result<Self, GpuError> {
        let largest = views
            .iter()
            .map(|v| layout(&Mips::sizes(v.width, v.height)).1)
            .fold((1, 1), |(w, h), (lw, lh)| (w.max(lw), h.max(lh)));
        let pieces = Pieces::within(largest, fit.side)
            .ok_or_else(|| too_large(format!("{PROPAGATE_KERNEL}: a texture side of {}", fit.side)))?;
        let layers = slots as u64 * u64::from(pieces.per_image());
        let most = runner.limits().max_texture_array_layers;
        let count = u32::try_from(layers).ok().filter(|l| *l <= most).ok_or_else(|| {
            too_large(format!(
                "{PROPAGATE_KERNEL}: {layers} layers of {} × {}, where the device holds {most}",
                pieces.width, pieces.height
            ))
        })?;
        let (texture, view) = tracing::info_span!("pa.atlas").in_scope(|| {
            runner.empty_texture_array(
                "mvs.propagate.atlas",
                wgpu::TextureFormat::R16Uint,
                (pieces.width, pieces.height, count),
            )
        })?;
        let corner = super::corner_sampler(runner)?;
        Ok(Self {
            atlas: Arc::new(Atlas { texture, view, corner, pieces, binding: fit.binding }),
            held: vec![None; slots],
        })
    }

    /// The number of slots.
    pub fn slots(&self) -> usize {
        self.held.len()
    }

    /// Writes `image` (the caller's key `key`) to `slot`, in place of what it held; the copies
    /// run before the next work of the runner, after the work submitted so far.
    pub fn put(
        &mut self,
        runner: &Runner,
        slot: usize,
        key: usize,
        image: &PackedView,
    ) -> Result<(), GpuError> {
        if slot >= self.held.len() {
            return Err(GpuError::Kernel(format!("{PROPAGATE_KERNEL}: slot {slot} of {}", self.held.len())));
        }
        let (places, size) = layout(&image.mips());
        let pieces = self.atlas.pieces;
        if size.0 > pieces.nx * pieces.sx + 1 || size.1 > pieces.ny * pieces.sy + 1 {
            return Err(GpuError::Kernel(format!(
                "{PROPAGATE_KERNEL}: an atlas of {} × {} past the group's slots",
                size.0, size.1
            )));
        }
        let per = pieces.per_image();
        let first = slot as u32 * per;
        let rects: Vec<[u32; 5]> = (0..per)
            .map(|k| {
                let [_, _, w, h] = pieces.rect(k, size);
                [first + k, 0, 0, w, h]
            })
            .collect();
        // One piece is the texels themselves: no copy of them before wgpu's own into its staging.
        tracing::info_span!("pa.atlas").in_scope(|| {
            runner.write_texture_layers("mvs.propagate.atlas", &self.atlas.texture, &rects, |k| {
                let [_, _, _, w, h] = rects[k];
                (w > 0 && h > 0).then(|| {
                    if per == 1 {
                        std::borrow::Cow::Borrowed(image.texels())
                    } else {
                        std::borrow::Cow::Owned(Pieces::cut(
                            image.texels(),
                            size.0,
                            pieces.rect(k as u32, size),
                        ))
                    }
                })
            })
        })?;
        self.held[slot] = Some(Held { key, view: image.view, range: image.range, places });
        Ok(())
    }

    /// The images of one reference: `slots[z]` holds image z (the reference first, then its
    /// planned neighbours in the plan's order; None: absent) as (the caller's key, its slot);
    /// `mask` is the reference's ([`Image::mask`] of its packed view). A slot that does not
    /// hold the key the caller names is an error of the caller's plan.
    pub fn images(
        &self,
        slots: &[Option<(usize, usize)>],
        mask: Vec<bool>,
    ) -> Result<DeviceImages, GpuError> {
        let per = self.atlas.pieces.per_image();
        let held = |z: usize| -> Result<Option<(&Held, u32)>, GpuError> {
            let Some((key, slot)) = slots.get(z).copied().flatten() else { return Ok(None) };
            match self.held.get(slot).and_then(Option::as_ref) {
                Some(h) if h.key == key => Ok(Some((h, slot as u32 * per))),
                _ => Err(GpuError::Kernel(format!(
                    "{PROPAGATE_KERNEL}: slot {slot} does not hold image {key}"
                ))),
            }
        };
        let Some((reference, _)) = held(0)? else {
            return Err(GpuError::Kernel(format!("{PROPAGATE_KERNEL}: no reference image")));
        };
        if mask.len() != reference.view.pixels() {
            return Err(GpuError::Kernel(format!(
                "{PROPAGATE_KERNEL}: a mask of another size than the reference"
            )));
        }
        let (mut places, mut first, mut neighbours) = (Vec::new(), Vec::new(), Vec::new());
        for z in 0..slots.len() {
            let h = held(z)?;
            places.push(h.map(|(h, _)| h.places.clone()).unwrap_or_default());
            first.push(h.map_or(0, |(_, f)| f));
            if z > 0 {
                neighbours.push(h.map(|(h, _)| Head { view: h.view, range: h.range, mask: Vec::new() }));
            }
        }
        Ok(DeviceImages {
            atlas: Arc::clone(&self.atlas),
            places,
            first,
            reference: Head { view: reference.view, range: reference.range, mask },
            neighbours,
        })
    }
}

/// Pass B's geometric term on the device (`geo` and `nbmaps` of propagate.wgsl): its uniform and
/// the resolved pass A maps of the planned neighbours ([`Resolved`]), one layer each, written
/// before the task holds the device. Pass A has the term off and one 1 × 1 layer.
struct GeoDevice {
    uniform: Vec<u8>,
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
}

impl GeoDevice {
    /// The term off (pass A).
    fn off(runner: &Runner) -> Result<Self, GpuError> {
        let mut u = Words::default();
        u.f(&[0.0; 8]);
        u.f(&[0.0; 20 * MAX_NEIGHBOURS]);
        let (texture, view) = runner.stage_texture_array(
            "mvs.propagate.geo",
            wgpu::TextureFormat::Rgba32Uint,
            &[(1, 1)],
            |_| Some(vec![0; 16]),
        )?;
        Ok(Self { uniform: u.0, _texture: texture, view })
    }

    /// The term `g` with the resolved maps of the planned neighbours: layer j, of `sizes[j]`, is
    /// neighbour j's map, which `maps(j)` resolves as the layer is written (plan order, each the
    /// maps of the image's views; empty: absent), so the host holds one at a time, and the
    /// staging of the layers is freed as it passes [`STAGING_BYTES`]. A neighbour image of
    /// several views (the owner rule of a fisheye image) is [`GpuError::TooLarge`]: the CPU
    /// variant takes the task.
    fn streamed<E: From<GpuError>>(
        runner: &Runner,
        g: &Term,
        sizes: &[(u32, u32)],
        maps: &mut dyn FnMut(usize) -> Result<Vec<Resolved>, E>,
    ) -> Result<Self, E> {
        if sizes.len() > MAX_NEIGHBOURS {
            return Err(too_large(format!("{PASS_B_KERNEL}: {} neighbours", sizes.len())).into());
        }
        // Per neighbour whose map was written, its words of the uniform: its frame from the
        // reference's and its view.
        let mut heads: Vec<Option<[f64; 20]>> = vec![None; sizes.len()];
        let mut failed: Option<E> = None;
        let layers: Vec<(u32, u32)> = if sizes.is_empty() { vec![(1, 1)] } else { sizes.to_vec() };
        let written =
            runner.texture_array("mvs.pass_b.maps", wgpu::TextureFormat::Rgba32Uint, &layers, |j| {
                if failed.is_some() || j >= sizes.len() {
                    return None;
                }
                let resolved = match maps(j) {
                    Ok(r) => r,
                    Err(e) => {
                        failed = Some(e);
                        return None;
                    }
                };
                match resolved.as_slice() {
                    [] => None,
                    [r] if (r.view.width, r.view.height) == sizes[j] => {
                        let ((m, t), v) = (&r.rel, &r.view);
                        heads[j] = Some([
                            m[(0, 0)],
                            m[(0, 1)],
                            m[(0, 2)],
                            t[0],
                            m[(1, 0)],
                            m[(1, 1)],
                            m[(1, 2)],
                            t[1],
                            m[(2, 0)],
                            m[(2, 1)],
                            m[(2, 2)],
                            t[2],
                            v.fx,
                            v.fy,
                            v.skew,
                            v.cx,
                            v.cy,
                            f64::from(v.width),
                            f64::from(v.height),
                            1.0,
                        ]);
                        Some(pixel_words(r.depth.len(), 4, |i| {
                            let code = r.normal[i];
                            [
                                r.depth[i].to_bits(),
                                r.radius[i].to_bits(),
                                u32::from(code[0] as u16) | (u32::from(code[1] as u16) << 16),
                                0,
                            ]
                        }))
                    }
                    [r] => {
                        failed = Some(
                            GpuError::Kernel(format!(
                                "{PASS_B_KERNEL}: neighbour {j}'s map is {} × {}, not its planned view",
                                r.view.width, r.view.height
                            ))
                            .into(),
                        );
                        None
                    }
                    _ => {
                        failed = Some(
                            too_large(format!("{PASS_B_KERNEL}: a neighbour image of several views")).into(),
                        );
                        None
                    }
                }
            });
        let (texture, view) = written.map_err(E::from)?;
        if let Some(e) = failed {
            return Err(e);
        }
        let mut u = Words::default();
        u.f(&[1.0, g.weight, g.tolerance, 1.0 / g.planned]);
        u.f(&[g.cos_normal, g.reprojection, g.footprint, 0.0]);
        for j in 0..MAX_NEIGHBOURS {
            u.f(&heads.get(j).copied().flatten().unwrap_or([0.0; 20]));
        }
        Ok(Self { uniform: u.0, _texture: texture, view })
    }
}

/// The uniform of a level (`Params` of propagate.wgsl): `first` is the first layer of each image
/// (the reference, then neighbour j), `places` its mips.
fn level_uniform(work: &Work<'_>, places: &[Vec<[u32; 4]>], first: &[u32], pieces: Pieces) -> Vec<u8> {
    let level = work.level;
    let (m, i) = (&level.map, &level.image_view);
    let mut u = Words::default();
    u.f(&[m.fx, m.fy, m.skew, m.cx]);
    u.f(&[m.cy, work.prop.flat, 0.1 * work.prop.flat, work.ref_scale]);
    u.f(&[i.fx, i.fy, i.skew, i.cx]);
    u.f(&[i.cy, f64::from(level.s), work.prop.perturb_normal, work.prop.depth_step]);
    u.u(&[m.width, m.height, work.planned.min(MAX_NEIGHBOURS) as u32, work.seed]);
    u.u(&places[0].get(level.j).copied().unwrap_or([0, 0, 1, 1]));
    // The size of a layer of the texture array: that of its largest piece.
    let (w, h) = (pieces.width, pieces.height);
    let prior = if work.prior.is_empty() { 0.0 } else { 1.0 };
    u.f(&[work.cos_init, prior, 1.0 / f64::from(w), 1.0 / f64::from(h)]);
    u.u(&[pieces.nx, pieces.ny, pieces.sx, pieces.sy]);
    u.u(&[first.first().copied().unwrap_or(0), 0, 0, 0]);
    // The first layer of neighbour j's atlas.
    let first = |j: usize| first.get(j + 1).copied().unwrap_or(0);
    for j in 0..MAX_NEIGHBOURS {
        match work.neighbours.get(j).and_then(Option::as_ref) {
            Some(nb) => {
                for r in 0..3 {
                    u.f(&[nb.r[(r, 0)], nb.r[(r, 1)], nb.r[(r, 2)], nb.t[r]]);
                }
                let v = &nb.view;
                u.f(&[v.fx, v.fy, v.skew, v.cx]);
                u.f(&[v.cy, nb.scale, if crate::view::is_wide(v) { 1.0 } else { 0.0 }, 0.0]);
                let places = &places[j + 1];
                u.u(&[places.len() as u32, first(j), 0, 0]);
                for k in 0..MAX_MIPS {
                    u.u(&places.get(k).copied().unwrap_or([0, 0, 1, 1]));
                }
            }
            None => {
                u.f(&[0.0; 20]);
                u.u(&[0, first(j), 0, 0]);
                u.u(&[0; 4 * MAX_MIPS]);
            }
        }
    }
    u.0
}

/// The state words of a level's start.
fn state_words(start: &[Hyp]) -> Vec<u8> {
    pixel_words(start.len(), 4, |i| {
        let h = &start[i];
        if h.z > 0.0 && h.z.is_finite() {
            let code = encode_normal([h.n.x, h.n.y, h.n.z]);
            let cost = if h.cost.is_finite() { h.cost as f32 } else { BIG };
            [
                (h.z as f32).to_bits(),
                u32::from(code[0] as u16) | (u32::from(code[1] as u16) << 16),
                cost.to_bits(),
                u32::from(h.inliers),
            ]
        } else {
            [0, 0, BIG.to_bits(), 0]
        }
    })
}

/// The little-endian words of `n` pixels, the first `k` (at most 4) of `word(i)` for pixel `i`;
/// blocks of pixels in parallel (a level is up to millions of pixels, packed on the path of the
/// task).
fn pixel_words(n: usize, k: usize, word: impl Fn(usize) -> [u32; 4] + Sync) -> Vec<u8> {
    use rayon::prelude::*;
    const BLOCK: usize = 4096;
    let mut out = vec![0u8; n * 4 * k];
    out.par_chunks_mut(4 * k * BLOCK).enumerate().for_each(|(b, block)| {
        for (j, px) in block.chunks_mut(4 * k).enumerate() {
            let w = word(b * BLOCK + j);
            for (dst, v) in px.chunks_mut(4).zip(&w[..k]) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
        }
    });
    out
}

/// The states of downloaded words (four little-endian words a pixel), pixels in parallel.
fn hyps_of(bytes: &[u8], n: usize) -> Result<Vec<Hyp>, GpuError> {
    use rayon::prelude::*;
    let states = bytes.as_chunks::<16>().0;
    if states.len() < n {
        return Err(GpuError::Kernel(format!("{PROPAGATE_KERNEL}: a state of another size than {n}")));
    }
    Ok(states[..n]
        .par_iter()
        .map(|b| {
            let w: [u32; 4] = std::array::from_fn(|k| {
                u32::from_le_bytes([b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]])
            });
            let z = f32::from_bits(w[0]);
            if !(z > 0.0 && z.is_finite()) {
                return NONE;
            }
            let n = decode_normal([(w[1] & 0xffff) as u16 as i16, (w[1] >> 16) as u16 as i16]);
            let c = f32::from_bits(w[2]);
            // The cost word of a level's result is photometric (pass B's last step writes the
            // photometric cost of its winner there).
            let cost = if c < 1.0e38 { f64::from(c) } else { f64::INFINITY };
            Hyp { z: f64::from(z), n: Vector3::from(n), cost, inliers: w[3] as u16, photo: cost }
        })
        .collect())
}

/// What a level, or a band of it, writes to the device, made before the task holds it: its
/// uniform, intervals, prior and start state.
struct LevelWords {
    /// The level's size.
    size: (u32, u32),
    /// The rows of the level that the words hold (from-to): the whole level, or a band.
    rows: (u32, u32),
    uniform: Vec<u8>,
    intervals: Vec<u8>,
    prior: Vec<u8>,
    state: Vec<u8>,
    /// The propagation step ranks by the joint view selection (its own entry).
    joint_views: bool,
}

impl LevelWords {
    fn of(work: &Work<'_>, places: &[Vec<[u32; 4]>], first: &[u32], pieces: Pieces, start: &[Hyp]) -> Self {
        let bits = |v: f64| (v as f32).to_bits();
        // A pixel outside the level's mask has no interval: the CPU's pixel test.
        let offset = work.rows.0 as usize * work.level.map.width as usize;
        let n = work.intervals.len().min(work.level.mask.len().saturating_sub(offset));
        let intervals = pixel_words(n, 4, |i| match work.intervals[i] {
            Some(v) if work.level.mask[offset + i] => [bits(v.za), bits(v.zb), bits(v.lo), bits(v.hi)],
            _ => [bits(1.0), 0, 0, 0],
        });
        let prior = if work.prior.is_empty() {
            pixel_words(1, 2, |_| [0; 4])
        } else {
            pixel_words(work.prior.len().min(work.tol.len()), 2, |i| {
                [bits(work.prior[i]), bits(work.tol[i]), 0, 0]
            })
        };
        Self {
            size: (work.level.map.width, work.level.map.height),
            rows: work.rows,
            uniform: level_uniform(work, places, first, pieces),
            intervals,
            prior,
            state: state_words(start),
            joint_views: work.prop.joint_views,
        }
    }
}

/// The rows that a step of the propagation reads above and below its own: 17 grid steps of the
/// propagation's farthest position (`POSITIONS` of propagate.wgsl) at the coarser grid step, 2.
const REACH: u64 = 17 * 2;

/// The row regions of a level's pixel buffers (`pc.base` of propagate.wgsl). A level whose
/// buffers of 16 bytes a pixel pass one binding or one buffer of the device runs in regions of
/// rows, each step region by region, and each region has buffers of its own: its rows and REACH
/// rows above and below them (its halo), so no buffer holds more than the device binds. A step
/// reads its pixels' states, intervals and priors within REACH rows and writes its own; before
/// each step, the halo rows of each region's state are copied from the regions that own them
/// ([`Regions::halo_copies`]), so a step reads what one buffer of the level would hold, and the
/// result is the same. A level whose buffers fit is one region of the whole level, as before. A
/// 53 MP photo's map at 1/2 is 13.4 MP, 214 MB of states against the baseline's 128 MiB binding;
/// a 24 MP photo's at full size is 384 MB against its 256 MiB buffer (pxc-diy0).
#[derive(Debug, PartialEq, Eq)]
struct Regions {
    /// Per region: its rows (from, to), and the rows of its buffers (lo, hi).
    rows: Vec<((u32, u32), (u32, u32))>,
}

impl Regions {
    /// The regions of the rows `lo` to `hi` of a level `w` wide (the whole level, or a band of
    /// it) whose buffers of 16 bytes a pixel hold at most `bytes`; None where a region of one row
    /// with its halo does not fit.
    fn of(w: u32, (lo, hi): (u32, u32), bytes: u64) -> Option<Self> {
        let (w64, n) = (u64::from(w), u64::from(w) * u64::from(hi.saturating_sub(lo)));
        if n * 16 <= bytes {
            return Some(Self { rows: vec![((lo, hi), (lo, hi))] });
        }
        let rows = (bytes / 16 / w64.max(1)).checked_sub(2 * REACH)?;
        let rows = u32::try_from(rows).ok().filter(|r| *r > 0)?;
        let reach = REACH as u32;
        let rows = (0..(hi - lo).div_ceil(rows))
            .map(|k| {
                let (from, to) = (lo + k * rows, (lo + (k + 1) * rows).min(hi));
                ((from, to), (from.saturating_sub(reach).max(lo), to.saturating_add(reach).min(hi)))
            })
            .collect();
        Some(Self { rows })
    }

    /// The copies that bring each region's halo up to date from the regions that own its rows:
    /// (the owner, the region, the first row, the rows).
    fn halo_copies(&self) -> Vec<(usize, usize, u32, u32)> {
        let mut out = Vec::new();
        for (r, (_, (lo, hi))) in self.rows.iter().enumerate() {
            for (q, ((from, to), _)) in self.rows.iter().enumerate() {
                let (a, b) = (*from.max(lo), *to.min(hi));
                if q != r && a < b {
                    out.push((q, r, a, b - a));
                }
            }
        }
        out
    }
}

/// The buffers of one region of a level: two states (the step reads one and writes the other),
/// the intervals, and the prior (None where the level has none: one pixel is bound whole), each
/// of the region's buffer rows.
struct Region {
    states: [Buffer; 2],
    intervals: Buffer,
    prior: Option<Buffer>,
    /// The first pixel of its buffers in the level (`pc.base`).
    base: u32,
    /// The bytes of a state buffer.
    bytes: u64,
}

/// The bytes `bytes` a pixel of rows `lo` to `hi` of a level `w` wide, in `words`.
fn rows_of(words: &[u8], w: u32, bytes: u64, (lo, hi): (u32, u32)) -> Result<&[u8], GpuError> {
    let at = |row: u32| usize::try_from(u64::from(row) * u64::from(w) * bytes).unwrap_or(usize::MAX);
    words.get(at(lo)..at(hi)).ok_or_else(|| {
        GpuError::Kernel(format!("{PROPAGATE_KERNEL}: rows {lo} to {hi} past the level's words"))
    })
}

/// A kernel of a level: its pipeline, and per region its bind groups with the state in either
/// buffer.
type Kernel = (wgpu::ComputePipeline, Vec<[wgpu::BindGroup; 2]>);

/// One level of the method made on the device by a task that need not hold it ([`stage_level`]):
/// its buffers made, its words written to the device's staging (their copies run with its first
/// pass) and its kernels bound. [`Staged::run`] runs its steps and copies its states out under the
/// task's hold of the device; [`Copied::read`] reads them on the host after it. So the hold is the
/// level's copies and passes, not the host work of its uploads and download: on gopro-415 at 1/2
/// that work was 21 to 30 % of pass A's holds, while a hold of the device was wanted 80 % of
/// pass A's time (pxc-mg9v).
struct Staged {
    /// The level's width and height.
    size: (u32, u32),
    /// The level's rows that it computes: the whole level, or a band.
    band: (u32, u32),
    regions: Regions,
    buffers: Vec<Region>,
    pass: Buffer,
    /// The other buffers its bind groups use (the parameters, the geometric term's, a prior of
    /// one pixel): a buffer goes back to the pool when it is dropped ([`Buffer`]), so they stay
    /// with the level.
    _bound: [Option<Buffer>; 3],
    steps: Vec<crate::propagate::Step>,
    windows: Vec<(u32, u32)>,
    /// The kernels of the random start, the refinement, the propagation, the fill and the final
    /// refinement.
    kernels: [Kernel; 5],
    finest: bool,
}

/// One level of the method on the device without its hold: the level's words written and its
/// kernels bound ([`Staged`]).
fn stage_level(
    runner: &Runner,
    atlas: &Atlas,
    geo: &GeoDevice,
    words: LevelWords,
    sched: Schedule,
) -> Result<Staged, GpuError> {
    let (w, h) = words.size;
    // The band's rows, and its pixels.
    let band = words.rows;
    let n = w as usize * band.1.saturating_sub(band.0) as usize;
    let limits = runner.limits();
    if w == 0 || h == 0 || n == 0 {
        return Err(GpuError::Kernel(format!("{PROPAGATE_KERNEL}: an empty view")));
    }
    if w.div_ceil(GROUP) > limits.max_compute_workgroups_per_dimension {
        return Err(too_large(format!("{PROPAGATE_KERNEL}: a {w} × {h} map")));
    }
    let regions = Regions::of(w, band, atlas.binding)
        .ok_or_else(|| too_large(format!("{PROPAGATE_KERNEL}: a {w} wide map")))?;
    // The words hold the band's rows: a region's rows among them.
    let of_band = |(lo, hi): (u32, u32)| (lo - band.0, hi - band.0);
    let uniform = wgpu::BufferUsages::UNIFORM;
    let params = runner.upload("mvs.propagate.params", &words.uniform, uniform)?;
    let geo_params = runner.upload("mvs.propagate.geo", &geo.uniform, uniform)?;
    let pass = runner.buffer("mvs.propagate.pass", 32, uniform | wgpu::BufferUsages::COPY_DST)?;
    let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    // The prior of a level with none is one pixel, never read: bound whole.
    let prior_one = if words.prior.len() < n * 8 {
        Some(runner.upload("mvs.propagate.prior", &words.prior, storage)?)
    } else {
        None
    };
    let buffers = regions
        .rows
        .iter()
        .map(|(_, rows)| {
            let state = rows_of(&words.state, w, 16, of_band(*rows))?;
            let prior = match prior_one {
                Some(_) => None,
                None => Some(runner.upload(
                    "mvs.propagate.prior",
                    rows_of(&words.prior, w, 8, of_band(*rows))?,
                    storage,
                )?),
            };
            Ok(Region {
                states: [
                    runner.upload("mvs.propagate.state.a", state, storage)?,
                    runner.buffer("mvs.propagate.state.b", state.len() as u64, storage)?,
                ],
                intervals: runner.upload(
                    "mvs.propagate.intervals",
                    rows_of(&words.intervals, w, 16, of_band(*rows))?,
                    storage,
                )?,
                prior,
                base: rows.0 * w,
                bytes: state.len() as u64,
            })
        })
        .collect::<Result<Vec<_>, GpuError>>()?;
    let steps = crate::propagate::steps(sched, sched.start);
    let windows = crate::propagate::windows(&steps, band, h);
    let propagate_pipeline = if words.joint_views { PROPAGATE_JOINT } else { PROPAGATE };
    drop(words);
    // A level in row regions or a band past its first row (buffers from another pixel than the
    // level's first: `pc.base`), or with its atlas in pieces, runs the cut pipelines.
    let cut = regions.rows.len() > 1 || band.0 > 0 || atlas.pieces.per_image() > 1;
    let kernel = |p: Pipeline, with_in: bool| -> Result<Kernel, GpuError> {
        let (pipeline, entry) = (pipeline_of(runner, p, cut)?, p.entry);
        let bind = |region: &Region, a: usize| -> Result<wgpu::BindGroup, GpuError> {
            let prior = region
                .prior
                .as_ref()
                .or(prior_one.as_ref())
                .ok_or_else(|| GpuError::Kernel("no prior".into()))?;
            let mut entries = vec![
                (0, params.binding()),
                (1, pass.binding()),
                (2, wgpu::BindingResource::TextureView(&atlas.view)),
                (4, region.states[1 - a].binding()),
                (5, prior.binding()),
                (6, region.intervals.binding()),
            ];
            // The steps that evaluate (all but the random start) sample the neighbours and
            // read the geometric term.
            if with_in {
                entries.push((3, region.states[a].binding()));
                entries.push((7, geo_params.binding()));
                entries.push((8, wgpu::BindingResource::TextureView(&geo.view)));
                entries.push((9, wgpu::BindingResource::Sampler(&atlas.corner)));
            }
            bind_group(runner, &format!("mvs.propagate.{entry}"), &pipeline, 0, &entries)
        };
        let binds =
            buffers.iter().map(|r| Ok([bind(r, 0)?, bind(r, 1)?])).collect::<Result<Vec<_>, GpuError>>()?;
        Ok((pipeline, binds))
    };
    let kernels = [
        kernel(START, false)?,
        kernel(REFINE, true)?,
        kernel(propagate_pipeline, true)?,
        kernel(FILL, true)?,
        kernel(FINAL_REFINE, true)?,
    ];
    Ok(Staged {
        size: (w, h),
        band,
        regions,
        buffers,
        pass,
        _bound: [Some(params), Some(geo_params), prior_one],
        steps,
        windows,
        kernels,
        finest: sched.finest,
    })
}

impl Staged {
    /// The level's device part, by a task that holds the device through `runner`: its steps, and
    /// the copies of each region's state out, finished.
    fn run(
        self,
        runner: &Runner,
        passes: Passes,
        cancel: &AtomicBool,
    ) -> Result<(Copied, PassStats), GpuError> {
        let passes_span = tracing::info_span!("pa.passes").entered();
        let w = self.size.0;
        let (regions, buffers, pass) = (&self.regions, &self.buffers, &self.pass);
        let halo = regions.halo_copies();
        let [start_k, refine_k, propagate_k, fill_k, final_k] = &self.kernels;
        // `cur`: the buffer that holds the state.
        let mut cur = 0usize;
        let mut stats = PassStats::default();
        let mut step = |k: &Kernel,
                        label: &str,
                        words: [u32; 4],
                        by_colour: bool,
                        (win_from, win_to): (u32, u32),
                        cur: &mut usize|
         -> Result<(), GpuError> {
            let g = words[1];
            // A step of one colour has a thread for every second pixel of a row.
            let gw = w.div_ceil(g).div_ceil(if by_colour { 2 } else { 1 });
            let from = *cur;
            // Region by region: the grid rows whose pixel rows are the region's, in the step's
            // window (`crate::propagate::windows`).
            let grid = |r: usize| {
                let ((from_row, to_row), _) = regions.rows[r];
                let (from_row, to_row) = (from_row.max(win_from), to_row.min(win_to));
                (from_row.div_ceil(g), to_row.max(from_row).div_ceil(g))
            };
            // The first region with rows to compute brings the states up to date; a step with
            // none computes nothing and leaves the state where it is.
            let Some(lead) = (0..regions.rows.len()).find(|r| grid(*r).0 < grid(*r).1) else { return Ok(()) };
            for r in lead..regions.rows.len() {
                let (first, end) = grid(r);
                if first >= end {
                    continue;
                }
                let bind = &k.1[r][*cur];
                let base = buffers[r].base;
                let s = row_passes(runner, label, (gw, end - first), passes, cancel, |encoder, rows| {
                    if r == lead && rows.start == 0 {
                        // The halos of the state that the step reads, from their owners, then
                        // all of it into the state that it writes: the pixels it does not write.
                        for &(q, t, row, count) in &halo {
                            let at = |region: &Region, row: u32| {
                                (u64::from(row) * u64::from(w) - u64::from(region.base)) * 16
                            };
                            let (src, dst) = (&buffers[q], &buffers[t]);
                            encoder.copy_buffer_to_buffer(
                                src.states[from].wgpu(),
                                at(src, row),
                                dst.states[from].wgpu(),
                                at(dst, row),
                                u64::from(count) * u64::from(w) * 16,
                            );
                        }
                        for region in buffers {
                            let (src, dst) = (&region.states[from], &region.states[1 - from]);
                            encoder.copy_buffer_to_buffer(src.wgpu(), 0, dst.wgpu(), 0, region.bytes);
                        }
                    }
                    let (row0, count) = (first + rows.start as u32, (rows.end - rows.start) as u32);
                    let [kk, g, colour, all] = words;
                    runner.queue().write_buffer(
                        pass.wgpu(),
                        0,
                        &Words::default().u(&[row0, count, kk, g, colour, all, base, 0]).0,
                    );
                    let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("mvs.propagate"),
                        timestamp_writes: None,
                    });
                    cp.set_pipeline(&k.0);
                    cp.set_bind_group(0, bind, &[]);
                    cp.dispatch_workgroups(gw.div_ceil(GROUP), count.div_ceil(GROUP), 1);
                    Ok(())
                })?;
                stats = stats + s;
            }
            *cur = 1 - *cur;
            Ok(())
        };
        // The steps of the CPU's order (`crate::propagate::steps`), each on its window; the pass
        // of the steps and the colour of the next propagation step as there.
        use crate::propagate::Step;
        let (mut k, mut colour) = (0u32, 0u32);
        for (s, window) in self.steps.iter().zip(&self.windows) {
            let window = *window;
            match *s {
                Step::Start => step(start_k, "mvs.propagate.start", [0, 1, 0, 0], false, window, &mut cur)?,
                Step::Refine(g) => {
                    let label = if g == 2 { "mvs.propagate.refine.2" } else { "mvs.propagate.refine.1" };
                    step(refine_k, label, [k, g, 0, 0], false, window, &mut cur)?;
                }
                Step::Propagate(g) => {
                    let label =
                        if g == 2 { "mvs.propagate.propagate.2" } else { "mvs.propagate.propagate.1" };
                    step(propagate_k, label, [k, g, colour, 0], true, window, &mut cur)?;
                    colour = 1 - colour;
                    if colour == 0 {
                        k += 1;
                    }
                }
                Step::Fill => step(fill_k, "mvs.propagate.fill", [k, 1, 0, 0], false, window, &mut cur)?,
                Step::Final => {
                    step(
                        final_k,
                        "mvs.propagate.final",
                        [k, 1, 0, u32::from(self.finest)],
                        false,
                        window,
                        &mut cur,
                    )?;
                }
            }
        }
        drop(passes_span);
        // Each region's state through a staging of its own (one staging of the level's states
        // could pass the device's buffer).
        let copies = tracing::info_span!("pa.copy").in_scope(|| {
            buffers
                .iter()
                .map(|region| runner.copy_for_download(&[&region.states[cur]]))
                .collect::<Result<Vec<_>, GpuError>>()
        })?;
        let copied = Copied { width: w, band: self.band, rows: self.regions.rows.clone(), copies };
        Ok((copied, stats))
    }
}

/// The states of a level's regions copied out on the device ([`Staged::run`]), not read yet.
struct Copied {
    width: u32,
    band: (u32, u32),
    /// Per region: its rows, and the rows of its buffers ([`Regions`]).
    rows: Vec<((u32, u32), (u32, u32))>,
    copies: Vec<Downloads>,
}

impl Copied {
    /// The level's state words, each region's own rows in order, read on the host: no device
    /// time, so after the task's hold.
    fn read(self, runner: &Runner) -> Result<Vec<u8>, GpuError> {
        let _span = tracing::info_span!("pa.download").entered();
        let n = self.width as usize * self.band.1.saturating_sub(self.band.0) as usize;
        let mut out = Vec::with_capacity(n * 16);
        for (copied, ((from_row, to_row), (lo, _))) in self.copies.into_iter().zip(&self.rows) {
            runner.read_downloads_with(copied, |parts| {
                let state = parts.first().ok_or_else(|| GpuError::Kernel("download: no bytes".into()))?;
                out.extend_from_slice(rows_of(state, self.width, 16, (from_row - lo, to_row - lo))?);
                Ok(())
            })?;
        }
        Ok(out)
    }
}

/// Pass A by propagation of one reference image on the GPU: the same inputs and the same result
/// as [`crate::propagate::pass_a`], within the band of [`super::check`]. What the WGSL does not
/// hold (more than 16 neighbours, a level past the baseline) is [`GpuError::TooLarge`]: the CPU
/// variant takes the task. The task holds the device for each level's device part only: `hold`
/// gives `runner` to it (plans/speed.md §S3 "Who holds the GPU when"), for the level's uploads,
/// steps and download. The images are on the device already ([`DeviceImages::read`], without
/// it), and each level's words are made, and its checks and seed run, without it, beside another
/// task's passes.
#[allow(clippy::too_many_arguments)]
pub fn pass_a<L, E>(
    runner: &Runner,
    hold: &mut dyn FnMut() -> Result<L, E>,
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    images: &DeviceImages,
    absent: Vec<Absent>,
    params: &DepthParams,
    passes: Passes,
    cancel: &AtomicBool,
) -> Result<(DepthEstimate, SweepCounts, PassStats), E>
where
    L: std::ops::Deref<Target = Runner>,
    E: From<GpuError>,
{
    pass_a_in(runner, hold, plan, view_plan, images, absent, params, Tiles::Whole, passes, cancel)
}

/// [`pass_a`] with the finest level run as `tiles` says ([`crate::propagate`] "Bands"): the same
/// estimate, with the host and device memory of a band's states in place of the level's. The
/// device holds a band's states, intervals and prior while its steps run; the images stay whole.
#[allow(clippy::too_many_arguments)]
pub fn pass_a_in<L, E>(
    runner: &Runner,
    hold: &mut dyn FnMut() -> Result<L, E>,
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    images: &DeviceImages,
    absent: Vec<Absent>,
    params: &DepthParams,
    tiles: Tiles,
    passes: Passes,
    cancel: &AtomicBool,
) -> Result<(DepthEstimate, SweepCounts, PassStats), E>
where
    L: std::ops::Deref<Target = Runner>,
    E: From<GpuError>,
{
    let neighbours: Vec<Option<&Head>> = images.neighbours.iter().map(Option::as_ref).collect();
    let mut stats = PassStats::default();
    let geo = GeoDevice::off(runner).map_err(E::from)?;
    let (estimate, counts) = pass_a_with(
        plan,
        view_plan,
        &images.reference,
        &neighbours,
        absent,
        params,
        tiles,
        &mut |work, start, sched| -> Result<Vec<Hyp>, E> {
            let pack = tracing::info_span!("pa.pack").entered();
            let words = LevelWords::of(work, &images.places, &images.first, images.atlas.pieces, &start);
            drop(start);
            drop(pack);
            // The level's buffers are made and its words staged before the hold, and its states
            // read after it ([`Staged`]).
            let staged = tracing::info_span!("pa.upload")
                .in_scope(|| stage_level(runner, &images.atlas, &geo, words, sched))?;
            let lease = hold()?;
            let (copied, s) = staged.run(&lease, passes, cancel)?;
            drop(lease);
            stats = stats + s;
            let bytes = copied.read(runner)?;
            Ok(tracing::info_span!("pa.decode").in_scope(|| hyps_of(&bytes, work.pixels()))?)
        },
    )?;
    Ok((estimate, counts, stats))
}

/// Pass B on the GPU: the same inputs and the same result as [`crate::pass_b::pass_b`], within
/// the band of [`super::check`], the map size run as `tiles` says (the same estimate either way;
/// in bands, the device and the host hold a band's states). The checks and the map are the CPU's
/// own code ([`crate::pass_b::pass_b_with`]); the GPU solves the map size with the geometric term
/// read from the neighbours' resolved maps on the device. The images are on the device already
/// ([`DeviceImages::read`]); `maps(j)` resolves the maps of planned neighbour image j (plan
/// order; empty: absent) as the device's layer of it is written, so the host never holds them at
/// once. A neighbour image of several views (the owner rule of a fisheye image) or more than 16
/// neighbours is [`GpuError::TooLarge`]: the CPU variant takes the task. The task holds the
/// device for each band's device part only, as [`pass_a`].
#[allow(clippy::too_many_arguments)]
pub fn pass_b<L, E>(
    runner: &Runner,
    hold: &mut dyn FnMut() -> Result<L, E>,
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    images: &DeviceImages,
    absent: Vec<Absent>,
    own: &DepthEstimate,
    maps: &mut dyn FnMut(usize) -> Result<Vec<Resolved>, E>,
    params: &DepthParams,
    tiles: Tiles,
    passes: Passes,
    cancel: &AtomicBool,
) -> Result<(DepthEstimate, SweepCounts, PassStats), E>
where
    L: std::ops::Deref<Target = Runner>,
    E: From<GpuError>,
{
    // Each neighbour's layer has the size of its planned map view.
    let sizes: Vec<(u32, u32)> = view_plan
        .neighbours
        .iter()
        .map(|n| plan.view_of(n.image).map_or((1, 1), |v| (v.view.width, v.view.height)))
        .collect();
    let term = Term::new(view_plan.view, sizes.len(), params);
    let geo = tracing::info_span!("pb.maps").in_scope(|| GeoDevice::streamed(runner, &term, &sizes, maps))?;
    let neighbours: Vec<Option<&Head>> = images.neighbours.iter().map(Option::as_ref).collect();
    let mut stats = PassStats::default();
    let (estimate, counts) = crate::pass_b::pass_b_with(
        plan,
        view_plan,
        &images.reference,
        &neighbours,
        absent,
        own,
        None,
        params,
        tiles,
        &mut |work, start, sched| -> Result<Vec<Hyp>, E> {
            let pack = tracing::info_span!("pb.pack").entered();
            let words = LevelWords::of(work, &images.places, &images.first, images.atlas.pieces, &start);
            drop(start);
            drop(pack);
            // The band's buffers are made and its words staged before the hold, and its states
            // read after it ([`Staged`]).
            let staged = tracing::info_span!("pb.upload")
                .in_scope(|| stage_level(runner, &images.atlas, &geo, words, sched))?;
            let lease = hold()?;
            let (copied, s) = staged.run(&lease, passes, cancel)?;
            drop(lease);
            stats = stats + s;
            let bytes = copied.read(runner)?;
            Ok(tracing::info_span!("pb.decode").in_scope(|| hyps_of(&bytes, work.pixels()))?)
        },
    )?;
    Ok((estimate, counts, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::plane_scene;

    /// The task's host code takes its mip sizes, range and reference mask from the packed view:
    /// they, and the view the CPU unpacks, are those of the grey view it was made from, also at
    /// odd sizes and with a hole in the mask.
    #[test]
    fn a_packed_view_is_its_grey_view() -> Result<(), String> {
        let scene = plane_scene(1, 0.25, 10.0, 0.3, (203, 131), 180.0);
        let mut view = scene.grey(0, 0).map_err(|e| e.to_string())?.stepped();
        let w = view.view.width as usize;
        for i in [0, 5 * w + 7, view.mask.len() - 1] {
            (view.mask[i], view.grey[i]) = (false, 0.0);
        }
        let of = PackedView::of(&view);
        let packed = PackedView::from_parts(view.view, of.range(), of.texels().to_vec()).ok_or("size")?;
        assert_eq!(packed, of);
        let sizes = |m: &Mips| m.levels.iter().map(|(_, w, h)| (*w, *h)).collect::<Vec<_>>();
        assert_eq!(sizes(&packed.mips()), sizes(&Mips::new(&view)));
        assert_eq!((packed.mask(), packed.range().to_bits()), (view.mask.clone(), view.range.to_bits()));
        let grey = packed.grey();
        assert_eq!((&grey.grey, &grey.mask), (&view.grey, &view.mask));
        assert!(PackedView::from_parts(view.view, of.range(), vec![0; 2]).is_none(), "another size");
        Ok(())
    }

    /// An atlas past the texture side is cut into pieces within it, and the four texels of every
    /// gather are in the piece of their corner (propagate.wgsl `piece`), as in the atlas; an atlas
    /// within the side is one piece of its own size, so its texture is the one of an atlas not cut.
    #[test]
    fn atlas_pieces_hold_every_gather() {
        // The cut pipelines are the cut variant: else a cut level would read the plain layout.
        assert!(
            PROPAGATE_CUT_WGSL.contains("const CUT: bool = true;")
                && PROPAGATE_WGSL.contains("const CUT: bool = false;")
        );
        assert_eq!(
            Pieces::within((37, 23), 40),
            Some(Pieces { nx: 1, ny: 1, sx: 37, sy: 23, width: 37, height: 23 })
        );
        assert_eq!(Pieces::within((37, 23), 1), None);
        for (size, side) in [((37, 23), 16), ((37, 23), 30), ((64, 9), 33), ((5, 70), 6), ((96, 96), 32)] {
            let pieces = Pieces::within(size, side).expect("a cut");
            assert!(pieces.width <= side && pieces.height <= side, "{size:?} in {side}: {pieces:?}");
            let (w, h) = size;
            let value = |x: u32, y: u32| (y * w + x) as u16;
            let texels: Vec<u8> =
                (0..h).flat_map(|y| (0..w).flat_map(move |x| value(x, y).to_le_bytes())).collect();
            let cut: Vec<([u32; 4], Vec<u8>)> = (0..pieces.per_image())
                .map(|k| (pieces.rect(k, size), Pieces::cut(&texels, w, pieces.rect(k, size))))
                .collect();
            for (y, x) in (0..h - 1).flat_map(|y| (0..w - 1).map(move |x| (y, x))) {
                let (c, r) = ((x / pieces.sx).min(pieces.nx - 1), (y / pieces.sy).min(pieces.ny - 1));
                let ([_, _, pw, ph], bytes) = &cut[(r * pieces.nx + c) as usize];
                let (lx, ly) = (x - c * pieces.sx, y - r * pieces.sy);
                assert!(
                    lx + 1 < *pw && ly + 1 < *ph,
                    "{size:?} in {side}: ({x}, {y}) at the edge of its piece"
                );
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let at = 2 * ((ly + dy) * pw + lx + dx) as usize;
                    let got = u16::from_le_bytes([bytes[at], bytes[at + 1]]);
                    assert_eq!(got, value(x + dx, y + dy), "{size:?} in {side}: ({x}, {y}) + ({dx}, {dy})");
                }
            }
        }
    }

    /// The row regions of a level past one buffer cover the level's rows; each region's buffers
    /// hold its rows and REACH rows above and below (within the level), and no more than the
    /// buffer; the halo copies bring each row of a region's halo, once, from the region that
    /// owns it. A level that fits is one region of the whole level, with no copies.
    #[test]
    fn row_regions_hold_each_region_and_its_reach() {
        let whole = Regions::of(100, (0, 50), 100 * 50 * 16);
        assert_eq!(whole, Some(Regions { rows: vec![((0, 50), (0, 50))] }));
        assert_eq!(whole.map(|r| r.halo_copies()), Some(Vec::new()));
        assert_eq!(Regions::of(100_000, (0, 10), 1 << 20), None, "a row with its reach past the buffer");
        let reach = REACH as u32;
        for (w, h, rows) in [(37u32, 1000u32, 200u64), (128, 96, 88), (128, 96, 69), (5664, 4248, 1481)] {
            let bytes = rows * u64::from(w) * 16;
            let regions = Regions::of(w, (0, h), bytes).expect("regions");
            assert!(regions.rows.len() > 1, "{w} × {h}");
            let mut next = 0;
            for ((from, to), (lo, hi)) in &regions.rows {
                assert_eq!(*from, next, "{w} × {h}: the regions are the rows");
                next = *to;
                assert_eq!((*lo, *hi), (from.saturating_sub(reach), (to + reach).min(h)), "{w} × {h}");
                assert!(u64::from(hi - lo) * u64::from(w) * 16 <= bytes, "{w} × {h}");
            }
            assert_eq!(next, h);
            let copies = regions.halo_copies();
            for (r, ((from, to), (lo, hi))) in regions.rows.iter().enumerate() {
                let mut got: Vec<u32> = copies
                    .iter()
                    .filter(|c| c.1 == r)
                    .flat_map(|&(q, _, row, count)| {
                        let (owner, _) = regions.rows[q];
                        assert!(
                            q != r && owner.0 <= row && row + count <= owner.1,
                            "{w} × {h}: an owner's rows"
                        );
                        row..row + count
                    })
                    .collect();
                got.sort_unstable();
                let want: Vec<u32> = (*lo..*from).chain(*to..*hi).collect();
                assert_eq!(got, want, "{w} × {h}: the halo of region {r}");
            }
        }
    }
}
