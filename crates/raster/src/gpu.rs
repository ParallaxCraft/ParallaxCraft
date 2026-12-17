//! The colour task of C10 with its ray tests on the device (plans/speed.md §S4 "C10 plan-view
//! orthomosaic"): the kernel `raster.colour`, the GPU variant of the colour task, its registry
//! entry and its check row. The pass itself is [`crate::colour::tiles_geometry_with`] with
//! [`Rays::Device`]: the device answers the front hits of the plan rays and the segments of the
//! candidate cameras (`parallaxcraft_visibility::gpu`), the CPU decides the close ones and does
//! everything else in `f64`, so the top faces, the layer counts, the chosen images (and the
//! second valid sources of the blend), the reasons and the colours equal the CPU path's bit for
//! bit.

use std::sync::atomic::AtomicBool;

use parallaxcraft_gpu::check::{KernelCheck, Output, Run, Tolerance, Values};
use parallaxcraft_gpu::runner::Runner;
use parallaxcraft_gpu::{
    ExecutionProfile, GpuError, KernelEntry, KernelId, KernelVariant, NumericClass, RegistryError,
    ResourceRequest,
};
use parallaxcraft_visibility::SurfaceIndex;
use parallaxcraft_visibility::gpu::GpuRays;

use crate::blend::Second;
use crate::colour::{Image, Rays, Sources, tiles_geometry_with};
use crate::grid::{Grid, Pixels, Reason, plan_extent};
use crate::surface::{Camera, Scene, TopSurface};
use crate::testkit::{Kit, Material, rotation_q};

/// The kernel id of the GPU variant of the colour task.
pub const KERNEL_ID: &str = "raster.colour";
/// The kernel version. 2: the walks look for the second valid source of the blend. 3: the second
/// source is the image across the nearest seam (the ring's selection, then the targets' walks).
pub const KERNEL_VERSION: u32 = 3;

/// The CPU slots of the GPU variant: the CPU work of each round of the geometry pass (the
/// candidates' tests, the confirmations) and the photo reads run on them. A task holds the device
/// for each round's batch only, so 8 tasks in flight (one GPU place each) on 2 slots each beat 4
/// on 8 while each tile walked its own rounds (pxc-bu25, plans/speed.md §S4 "C10"). With the
/// rounds shared by the task's tiles, 4 slots beat 2: a region of `gopro-415` in 125.3 s against
/// 146.8 s, 13.7 cores against 9.9, the same product (pxc-9y7v).
pub const GPU_CPU_SLOTS: u32 = 4;

/// The registry entry: the GPU variant (the surface index on the device and the queries of a
/// tile's round in one batch: under 200 MB for a tile of 256 × 256 pixels with 17 queries
/// each, besides the index) and the CPU variant.
pub fn entry() -> Result<KernelEntry, RegistryError> {
    let gpu = ResourceRequest { cpu_slots: GPU_CPU_SLOTS, ..ResourceRequest::gpu(1 << 30, 1 << 30) };
    Ok(KernelEntry {
        id: KernelId::new(KERNEL_ID)?,
        version: KERNEL_VERSION,
        class: NumericClass::Tolerant,
        variants: vec![
            KernelVariant { profile: ExecutionProfile::gpu(), resources: gpu },
            KernelVariant { profile: ExecutionProfile::cpu(), resources: ResourceRequest::cpu(512 << 20) },
        ],
    })
}

/// The cases of the check row: the scenes of the stage tests (crate `tests`), in small form.
pub(crate) const CASES: &[&str] = &[
    "a floor with a hole of one cell, four cameras above",
    "a roof facing up (an overhang: two layers, an outline) and one facing down (an occluder)",
    "a mask edge across the floor in every camera, and a camera below the floor",
    "a coarse pixel: footprints of several photo pixels, sub-samples near the roof's outline",
    "the topmost rule: a roof facing down seen by a camera under it, over the floor",
];

/// The scene and the pixel size of case `k` of [`CASES`].
pub(crate) fn case(k: usize) -> (Kit, f64) {
    let mut kit = Kit::default();
    kit.floor(0, 10, 0, 8, 0.0, |x, y| k == 0 && (x, y) == (5, 4));
    for (x, y) in [(2.5, 2.0), (7.5, 2.0), (2.5, 6.0), (7.5, 6.0)] {
        kit.camera([x, y, 12.0], [x + 0.3, y - 0.2, 0.0]);
    }
    match k {
        0 => (kit, 0.25),
        2 => {
            for c in &mut kit.cameras {
                c.mask = Some([2.0, 2.0, 3.5, 3.0]);
            }
            kit.camera([5.5, 4.5, -6.0], [5.5, 4.4, 0.0]);
            (kit, 0.25)
        }
        4 => {
            kit.quad([4.0, 3.0, 3.0], [4.0, 5.0, 3.0], [6.0, 5.0, 3.0], [6.0, 3.0, 3.0], Material::Roof);
            kit.camera([5.0, 4.0, 0.5], [5.0, 4.0, 3.0]);
            (kit, 0.25)
        }
        _ => {
            kit.quad([4.0, 3.0, 3.0], [6.0, 3.0, 3.0], [6.0, 5.0, 3.0], [4.0, 5.0, 3.0], Material::Roof);
            kit.quad([1.0, 5.0, 2.0], [1.0, 7.0, 2.0], [3.0, 7.0, 2.0], [3.0, 5.0, 2.0], Material::Roof);
            (kit, if k == 1 { 0.25 } else { 0.7 })
        }
    }
}

/// A check case made: the kit, its pixel size, its index, cameras and photos.
pub(crate) struct Made {
    kit: Kit,
    pixel: f64,
    top_surface: TopSurface,
    pub index: SurfaceIndex,
    cameras: Vec<Camera>,
    photos: Vec<Vec<u8>>,
}

/// Case `k` of [`CASES`], made.
pub(crate) fn made(k: usize) -> Made {
    let (kit, pixel) = case(k);
    let top_surface = if k == 4 { TopSurface::Topmost } else { TopSurface::FrontFacing };
    let (index, cameras, photos) = kit.render(&rotation_q());
    Made { kit, pixel, top_surface, index, cameras, photos }
}

/// The walks of a round of the check: fewer than a tile's pixels, so that walks of the next tiles
/// join the rounds of a tile's last ones.
const CHECK_WINDOW: usize = 97;

/// The whole raster of a case in tiles of `tile` pixels with the ray tests of `rays`, all tiles in
/// one pass of [`tiles_geometry_with`] with rounds of [`CHECK_WINDOW`] walks: the pixels, and for
/// each pixel its top face (`u32::MAX`: none), its layer count, the image it took and its
/// second valid source (`u32::MAX`: none).
pub(crate) fn raster(m: &Made, tile: u32, rays: Rays<'_>) -> Result<Colours, GpuError> {
    let (kit, cameras, photos) = (&m.kit, &m.cameras, &m.photos);
    let q = rotation_q();
    let volume = Kit::volume(&q, [-1.0, -1.0, -1.0], [13.0, 13.0, 5.0]);
    let scene = Scene::new(&m.index, Kit::frame(&q), volume, cameras).with_top_surface(m.top_surface);
    let fail = |e: String| GpuError::Kernel(format!("{KERNEL_ID}: {e}"));
    let extent = plan_extent(&kit.internal_positions(&q), &scene.frame, &volume)
        .ok_or_else(|| fail("no extent".into()))?;
    let grid = Grid::new(&extent, m.pixel).map_err(|e| fail(e.to_string()))?;
    let n = grid.width as usize * grid.height as usize;
    let mut out = Colours {
        pixels: Pixels::empty(grid.width, grid.height, Reason::None),
        faces: vec![u32::MAX; n],
        layers: vec![0; n],
        images: vec![u32::MAX; n],
        seconds: vec![u32::MAX; n],
        second: Second::none(n),
    };
    let (nx, ny) = grid.tiles(tile);
    let rects: Vec<_> = (0..ny)
        .flat_map(|ty| (0..nx).map(move |tx| (tx, ty)))
        .map(|(tx, ty)| grid.tile_rect(tile, tx, ty))
        .collect();
    let geometries = tiles_geometry_with(&scene, &grid, &rects, rays, CHECK_WINDOW, Sources::Two, None)?;
    for (r, mut g) in rects.iter().zip(geometries) {
        for (p, (top, (image, second))) in g.tops.iter().zip(g.chosen()).enumerate() {
            let at =
                (r.y0 + p as u32 / r.w) as usize * grid.width as usize + (r.x0 + p as u32 % r.w) as usize;
            if let Some((face, layers)) = top {
                out.faces[at] = *face;
                out.layers[at] = *layers;
            }
            out.images[at] = image.map_or(u32::MAX, |c| cameras[c].image as u32);
            out.seconds[at] = second.map_or(u32::MAX, |c| cameras[c].image as u32);
        }
        for c in g.cameras() {
            let (w, h) = kit.cameras[c].size;
            let image = Image { width: w, height: h, bands: 3, data: &photos[c] };
            // In small tiles each photo is read from the part its tile needs, as a colour task
            // does: the colours of the whole photo.
            let sampled = match g.photo_part(c, (w, h)).filter(|_| tile != u32::MAX) {
                Some(part) => {
                    let (crop, image) = crop(&image, part);
                    g.sample_part(c, (w, h), &Image { data: &crop, ..image }, (part[0], part[1]))
                }
                None => g.sample(c, (w, h), &image),
            };
            if !sampled {
                return Err(fail(format!("the photo of camera {c} is not {w} × {h}")));
            }
        }
        let (px, second) = g.into_layers();
        out.pixels.blit(r.x0, r.y0, &px);
        out.second.blit(grid.width, r.x0, r.y0, &second, r.w);
    }
    Ok(out)
}

/// The pixels of `[x0, y0, x1, y1]` of a photo, and the image of that size.
fn crop<'a>(image: &Image<'a>, [x0, y0, x1, y1]: [u32; 4]) -> (Vec<u8>, Image<'a>) {
    let b = usize::from(image.bands);
    let w = image.width as usize;
    let data = (y0..y1)
        .flat_map(|y| &image.data[(y as usize * w + x0 as usize) * b..(y as usize * w + x1 as usize) * b])
        .copied()
        .collect();
    (data, Image { width: x1 - x0, height: y1 - y0, ..*image })
}

/// The raster of a check case and what each pixel decided.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Colours {
    pub pixels: Pixels,
    pub faces: Vec<u32>,
    pub layers: Vec<u32>,
    pub images: Vec<u32>,
    pub seconds: Vec<u32>,
    pub second: Second,
}

/// The outputs of a case: the CPU raster in one tile against `gpu`.
pub(crate) fn outputs(cpu: Colours, gpu: Colours) -> Vec<Output> {
    let decision = |name, cpu: Vec<u32>, gpu: Vec<u32>| Output {
        name,
        values: Values::Decision { cpu, gpu },
        valid: None,
    };
    let bytes = |v: &[u8]| v.iter().map(|&b| u32::from(b)).collect::<Vec<u32>>();
    vec![
        decision("top face", cpu.faces, gpu.faces),
        decision("layers", cpu.layers, gpu.layers),
        decision("image", cpu.images, gpu.images),
        decision("second image", cpu.seconds, gpu.seconds),
        decision("state", bytes(&cpu.pixels.state), bytes(&gpu.pixels.state)),
        decision("reason", bytes(&cpu.pixels.reason), bytes(&gpu.pixels.reason)),
        Output {
            name: "colour",
            values: Values::U32 { cpu: bytes(&cpu.pixels.rgb), gpu: bytes(&gpu.pixels.rgb) },
            valid: None,
        },
        Output {
            name: "second colour",
            values: Values::U32 { cpu: bytes(&cpu.second.rgb), gpu: bytes(&gpu.second.rgb) },
            valid: None,
        },
    ]
}

/// The tile of the GPU side of a check case: small, so that a case has many tiles and a tile
/// edge crosses the roofs (two tile groupings, plans/speed.md §S4 "C10", check).
const CHECK_TILE: u32 = 13;

/// The check row of the kernel.
#[derive(Debug)]
pub struct Check;

/// The check row of the kernel, for the table.
pub static CHECK: Check = Check;

impl KernelCheck for Check {
    fn kernel(&self) -> &'static str {
        KERNEL_ID
    }

    /// The decisions and the colours of the GPU path are those of the CPU path bit for bit: the
    /// device answers ray queries only, confirmed on the CPU.
    fn tolerance(&self) -> Tolerance {
        Tolerance { abs: 0.0, ulps: 0 }
    }

    fn invariants(&self) -> &'static str {
        "for every pixel the top face, the layer count, the chosen image and its second valid \
         source, the state, the reason and both colours equal the CPU path's, the CPU raster made in one tile and the GPU raster in \
         small tiles: every ray answer of the device is the CPU operation's (visibility.rays), \
         and the score order, the footprint, the mask and the colour are the CPU's; a phone-28 \
         raster is checked by the C10 test with the GPU on"
    }

    fn cases(&self) -> &'static [&'static str] {
        CASES
    }

    fn pass_sizes(&self) -> [u64; 2] {
        [7, 4096]
    }

    /// The raster of the case on the CPU in one tile and with the device's ray answers in small
    /// tiles.
    fn run(&self, runner: &Runner, case_index: usize, pass_items: u64) -> Result<Run, GpuError> {
        let m = made(case_index);
        let cancel = AtomicBool::new(false);
        let cpu = raster(&m, u32::MAX, Rays::Cpu)?;
        let device = GpuRays::new(runner, &m.index, pass_items, &cancel)?;
        let gpu = raster(&m, CHECK_TILE, Rays::Device(&device))?;
        let stats = device.counts().stats.unwrap_or_default();
        Ok(Run { outputs: outputs(cpu, gpu), stats })
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use parallaxcraft_visibility::rays::{
        Facing, FirstAnswer, FrontAnswer, Mirror, OrientedBox, Ray, RayService, Segment, SegmentAnswer,
    };

    use super::*;

    /// The mirror, except that every other call it answers with the CPU deciding every query (a
    /// C10 colour round that the device was held for, pxc-2qe1).
    struct Mixed {
        mirror: Mirror,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl Mixed {
        fn close_now(&self) -> bool {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 2 == 1
        }
    }

    impl RayService for Mixed {
        fn segments(&self, q: &[Segment]) -> Result<Vec<SegmentAnswer>, GpuError> {
            if self.close_now() { Ok(vec![SegmentAnswer::Close; q.len()]) } else { self.mirror.segments(q) }
        }
        fn first_hits(&self, rays: &[Ray]) -> Result<Vec<FirstAnswer>, GpuError> {
            if self.close_now() {
                Ok(vec![FirstAnswer::Close; rays.len()])
            } else {
                self.mirror.first_hits(rays)
            }
        }
        fn front_hits(
            &self,
            rays: &[Ray],
            volume: &OrientedBox,
            merge: f64,
            facing: Facing,
        ) -> Result<Vec<FrontAnswer>, GpuError> {
            if self.close_now() {
                Ok(vec![FrontAnswer::Close; rays.len()])
            } else {
                self.mirror.front_hits(rays, volume, merge, facing)
            }
        }
    }

    /// Guards the device path's rounds and the face target of its segments: with the kernel's
    /// `f32` mirror as the device, every case gives the CPU raster, the CPU made in one tile and
    /// the device path in small tiles (two tile groupings), with some answers clear (the device
    /// decides) on every case. So does a device path whose every other round the CPU answers
    /// (C10's rounds that waited too long for the device, pxc-2qe1): the bytes do not depend on
    /// which rounds had the device.
    #[test]
    fn device_path_gives_the_cpu_raster() {
        for (k, name) in CASES.iter().enumerate() {
            let m = made(k);
            let cpu = raster(&m, u32::MAX, Rays::Cpu).unwrap();
            let mirror = Mirror::new(&m.index).unwrap();
            let gpu = raster(&m, CHECK_TILE, Rays::Device(&mirror)).unwrap();
            let mixed = Mixed { mirror: mirror.clone(), calls: Default::default() };
            let half = raster(&m, CHECK_TILE, Rays::Device(&mixed)).unwrap();
            assert!(mixed.calls.into_inner() > 2, "{name}: too few rounds to mix");
            for (cpu, gpu) in [(cpu.clone(), gpu), (cpu, half)] {
                for o in outputs(cpu, gpu) {
                    match o.values {
                        Values::Decision { cpu, gpu } | Values::U32 { cpu, gpu } => {
                            let wrong = cpu.iter().zip(&gpu).filter(|(a, b)| a != b).count();
                            assert_eq!(
                                wrong,
                                0,
                                "{name}: {} differs at {wrong} of {} pixels",
                                o.name,
                                cpu.len()
                            );
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    /// Guards the part check of `sample_part`: a part one column or one row short of what the
    /// samples read colours nothing (it would repeat its border instead of the photo's pixels).
    #[test]
    fn a_part_short_of_the_samples_is_refused() {
        let m = made(3);
        let q = rotation_q();
        let volume = Kit::volume(&q, [-1.0, -1.0, -1.0], [13.0, 13.0, 5.0]);
        let scene = Scene::new(&m.index, Kit::frame(&q), volume, &m.cameras).with_top_surface(m.top_surface);
        let extent = plan_extent(&m.kit.internal_positions(&q), &scene.frame, &volume).unwrap();
        let grid = Grid::new(&extent, m.pixel).unwrap();
        let rect = grid.tile_rect(u32::MAX, 0, 0);
        let g = crate::colour::tile_geometry(&scene, &grid, rect, Sources::Two, None);
        let c = g.cameras()[0];
        let size = m.kit.cameras[c].size;
        let image = Image { width: size.0, height: size.1, bands: 3, data: &m.photos[c] };
        let part = g.photo_part(c, size).unwrap();
        for short in [[part[0] + 1, part[1], part[2], part[3]], [part[0], part[1], part[2], part[3] - 1]] {
            let (data, cut) = crop(&image, short);
            assert!(!g.clone().sample_part(c, size, &Image { data: &data, ..cut }, (short[0], short[1])));
        }
        let (data, cut) = crop(&image, part);
        assert!(g.clone().sample_part(c, size, &Image { data: &data, ..cut }, (part[0], part[1])));
    }

    /// Guards the photo-major colour of C10 (pxc-rlzv): the requests of several rectangles
    /// joined and sampled once, from the part under all of them, give each rectangle the pixels
    /// it gets sampling the whole photo alone, so the colours do not depend on how the windows
    /// group the requests.
    #[test]
    fn joined_requests_colour_each_rectangle_as_alone() {
        let m = made(3);
        let q = rotation_q();
        let volume = Kit::volume(&q, [-1.0, -1.0, -1.0], [13.0, 13.0, 5.0]);
        let scene = Scene::new(&m.index, Kit::frame(&q), volume, &m.cameras).with_top_surface(m.top_surface);
        let extent = plan_extent(&m.kit.internal_positions(&q), &scene.frame, &volume).unwrap();
        let grid = Grid::new(&extent, m.pixel).unwrap();
        let side = grid.width.max(grid.height).div_ceil(3);
        let (nx, ny) = grid.tiles(side);
        let rects: Vec<_> = (0..ny)
            .flat_map(|ty| (0..nx).map(move |tx| (tx, ty)))
            .map(|(tx, ty)| grid.tile_rect(side, tx, ty))
            .collect();
        let geometries: Vec<_> = rects
            .iter()
            .map(|&r| crate::colour::tile_geometry(&scene, &grid, r, Sources::Two, None))
            .collect();
        let (mut joined, mut alone) = (geometries.clone(), geometries.clone());
        let mut shared = 0;
        for c in 0..m.cameras.len() {
            let size = m.kit.cameras[c].size;
            let image = Image { width: size.0, height: size.1, bands: 3, data: &m.photos[c] };
            let requests: Vec<_> = geometries.iter().map(|g| g.request(c)).collect();
            shared += usize::from(requests.iter().filter(|r| !r.is_empty()).count() > 1);
            let mut all = crate::colour::Request::default();
            for r in &requests {
                all.append(r);
            }
            let Some(part) = all.part(size) else { continue };
            let (data, cut) = crop(&image, part);
            let mut colours =
                all.colours(size, &Image { data: &data, ..cut }, (part[0], part[1])).unwrap().into_iter();
            for ((g, a), r) in joined.iter_mut().zip(&mut alone).zip(&requests) {
                let mine: Vec<_> = colours.by_ref().take(r.len()).collect();
                assert!(g.set_colours(c, &mine));
                assert!(a.sample(c, size, &image));
            }
        }
        assert!(shared > 0, "no photo is chosen in two rectangles: the case guards nothing");
        for (g, a) in joined.into_iter().zip(alone) {
            assert_eq!(g.into_layers(), a.into_layers());
        }
    }
}
