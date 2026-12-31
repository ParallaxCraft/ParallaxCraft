//! The view drawn to an image with no window (app subplan §3.5: an agent looks at what a view
//! shows). The same [`Renderer`] as the GUI's 3D view draws the composed layers into an
//! offscreen target with a depth buffer; the pixels come back as RGBA and go to a PNG file.
//!
//! The device is opened once per process through craft-gpu-device: the GPU when there is one,
//! else a software adapter (drawing needs no compute GPU), and kept for the next image. Where the
//! GPU is off (`--gpu off`) the image is drawn on a software adapter.

use std::path::Path;
use std::sync::{Mutex, OnceLock};

use parallaxcraft_commands::view::{CutPlane, SurfaceDisplay, ViewCamera};

use crate::camera::RenderCamera;
use crate::camera::{FAR_PART, NEAR_PART};
use crate::layer::Composition;
use crate::render::{Renderer, draw_list};

/// The background: the GUI's dark view, so that a drawn pixel is told from it.
pub const BACKGROUND: [u8; 4] = [30, 30, 34, 255];

/// The largest side of an image.
pub const MAX_SIDE: u32 = 4096;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// A drawn image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    /// Row after row, 4 bytes a pixel.
    pub rgba: Vec<u8>,
    /// The adapter that drew it.
    pub adapter: String,
    /// The time from the submission of the frame to its pixels, its vertices uploaded before: a
    /// frame of a view whose buffers the GPU holds, with the copy of its pixels.
    pub frame: std::time::Duration,
}

impl Image {
    /// The pixels that something was drawn on.
    pub fn drawn_pixels(&self) -> u64 {
        self.rgba.as_chunks::<4>().0.iter().filter(|p| **p != BACKGROUND).count() as u64
    }

    /// Writes it as a PNG file.
    pub fn write_png(&self, path: &Path) -> Result<(), String> {
        let mut bytes = Vec::new();
        craft_png::write_8bit(&mut bytes, self.width, self.height, craft_png::Layout::Rgba, &self.rgba)
            .map_err(|e| format!("cannot encode the image: {e}"))?;
        std::fs::write(path, bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))
    }
}

/// The render camera of a view camera, with the GUI's near and far planes.
pub fn render_camera(camera: &ViewCamera, aspect: f64) -> Option<RenderCamera> {
    let distance = (0..3).map(|i| (camera.target[i] - camera.eye[i]).powi(2)).sum::<f64>().sqrt();
    RenderCamera::new(camera, aspect, distance * NEAR_PART, distance * FAR_PART)
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: String,
    /// One image at a time: the renderer and the targets are made per image.
    lock: Mutex<()>,
}

fn gpu(software: bool) -> Result<&'static Gpu, String> {
    static GPU: OnceLock<Result<Gpu, String>> = OnceLock::new();
    static SOFTWARE: OnceLock<Result<Gpu, String>> = OnceLock::new();
    let (cell, preference) = if software {
        (&SOFTWARE, craft_gpu_device::Preference::Software)
    } else {
        (&GPU, craft_gpu_device::Preference::Auto)
    };
    cell.get_or_init(|| {
        let instance = craft_gpu_device::native_instance().map_err(|e| format!("no GPU instance: {e}"))?;
        let request = craft_gpu_device::Request { label: Some("parallaxcraft-view3d"), ..Default::default() };
        let opened = craft_gpu_device::open(&instance, None, &preference, &request)
            .map_err(|e| format!("no adapter can draw the view: {e}"))?;
        Ok(Gpu {
            device: opened.device,
            queue: opened.queue,
            adapter: opened.candidate.name,
            lock: Mutex::new(()),
        })
    })
    .as_ref()
    .map_err(Clone::clone)
}

/// Draws the drawn layers of `composition` seen by `camera`, cut by `cut`, their faces in the mode
/// `surface`, into an image of `width` × `height`, on a software adapter when `software` (the
/// GPU is off).
pub fn render(
    composition: &Composition<'_>,
    camera: &ViewCamera,
    (cut, surface): (Option<CutPlane>, SurfaceDisplay),
    width: u32,
    height: u32,
    software: bool,
) -> Result<Image, String> {
    render_with(composition, camera, (cut, surface), (width, height), software, None, 1.0)
}

/// [`render`] with chunks of at most `chunk_bytes` and the first `fraction` of each point batch
/// drawn (as the GUI's view draws while it moves).
pub(crate) fn render_with(
    composition: &Composition<'_>,
    camera: &ViewCamera,
    (cut, surface): (Option<CutPlane>, SurfaceDisplay),
    (width, height): (u32, u32),
    software: bool,
    chunk_bytes: Option<u64>,
    fraction: f32,
) -> Result<Image, String> {
    if !(1..=MAX_SIDE).contains(&width) || !(1..=MAX_SIDE).contains(&height) {
        return Err(format!("the image must be 1 to {MAX_SIDE} pixels on each side, not {width} × {height}"));
    }
    let view = render_camera(camera, f64::from(width) / f64::from(height)).ok_or_else(|| {
        "the camera is degenerate (its eye is on its target, or its up is along the view)".to_string()
    })?;
    let gpu = gpu(software)?;
    let _one = gpu.lock.lock().map_err(|_| "an earlier image failed while drawing".to_string())?;
    let (device, queue) = (&gpu.device, &gpu.queue);
    let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
    let texture = |format, usage| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("view3d offscreen"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    };
    let target = texture(FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC);
    let depth = texture(DEPTH, wgpu::TextureUsages::RENDER_ATTACHMENT);
    let mut renderer = Renderer::new(device, FORMAT, Some(DEPTH));
    if let Some(bytes) = chunk_bytes {
        renderer.set_chunk_bytes(device, bytes);
    }
    let anchor = crate::render::view_anchor(&composition.drawn, &[]);
    let small = std::sync::Arc::default();
    let mut list = draw_list(anchor, &composition.drawn, small, &mut |_, g| {
        Some(std::sync::Arc::new(crate::render::batch_bytes(g, anchor)))
    });
    list.cut = cut;
    list.surface = surface;
    renderer.prepare(device, queue, &view, &list);
    // Rows of the copy are padded to the copy alignment.
    let row = width * 4;
    let padded = row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("view3d offscreen read"),
        size: u64::from(padded) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let colour = |v: u8| f64::from(v) / 255.0;
    let clear =
        wgpu::Color { r: colour(BACKGROUND[0]), g: colour(BACKGROUND[1]), b: colour(BACKGROUND[2]), a: 1.0 };
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("view3d offscreen") });
    {
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("view3d offscreen"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        renderer.paint(&mut pass, fraction);
    }
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &target,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(height),
            },
        },
        size,
    );
    let finish = || {
        let done = device.poll(wgpu::PollType::wait_indefinitely());
        done.map(|_| ()).map_err(|e| format!("the GPU did not finish the image: {e}"))
    };
    queue.submit([]);
    finish()?;
    let start = std::time::Instant::now();
    queue.submit([encoder.finish()]);
    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    finish()?;
    let frame = start.elapsed();
    let mapped = slice.get_mapped_range().map_err(|e| format!("cannot read the image back: {e}"))?;
    let mut rgba = Vec::with_capacity((row * height) as usize);
    for line in mapped.chunks(padded as usize).take(height as usize) {
        rgba.extend_from_slice(&line[..row as usize]);
    }
    drop(mapped);
    buffer.unmap();
    Ok(Image { width, height, rgba, adapter: gpu.adapter.clone(), frame })
}

#[cfg(test)]
mod tests {
    use parallaxcraft_commands::view::ShownProduct;

    use super::*;
    use crate::layer::{Geometry, Layer, Topology, Vertex};

    struct Cloud(ShownProduct, Vec<Geometry>);

    impl Layer for Cloud {
        fn product(&self) -> &ShownProduct {
            &self.0
        }
        fn geometry(&self) -> &[Geometry] {
            &self.1
        }
    }

    /// A cloud over many vertex buffers is drawn whole: each point on a pixel of its own, in
    /// three batches spread over chunks of 1,200 vertices, lights its pixel; while the view
    /// moves, the first quarter of each batch is drawn.
    #[test]
    fn a_cloud_larger_than_one_buffer_is_drawn_whole() {
        let side = 256u32;
        let grid = 120usize;
        // Seen from 10 units with a field of view of 90°: x = (pixel − 128) · 10 / 128.
        let at = |i: usize| (8.5 + 2.0 * i as f64 - f64::from(side) / 2.0) * 10.0 / (f64::from(side) / 2.0);
        let vertices: Vec<Vertex> = (0..grid * grid)
            .map(|i| Vertex { position: [at(i % grid), at(i / grid), 0.0], colour: [250, 200, 20, 255] })
            .collect();
        let batches = vertices.chunks(4_800).map(|c| Geometry::plain(Topology::Points, c.to_vec())).collect();
        let shown = ShownProduct { header: "c".into(), kind: "dense_cloud".into(), frame: "f".into() };
        let cloud = Cloud(shown, batches);
        let composition = Composition { drawn: vec![&cloud as &dyn Layer], held_back: Vec::new() };
        let camera =
            ViewCamera { eye: [0.0, 0.0, 10.0], target: [0.0; 3], up: [0.0, 1.0, 0.0], fov_deg: 90.0 };
        let draw = |fraction| {
            render_with(
                &composition,
                &camera,
                (None, SurfaceDisplay::Plain),
                (side, side),
                false,
                Some(1_200 * 16),
                fraction,
            )
            .map(|image| image.drawn_pixels())
        };
        let n = (grid * grid) as u64;
        assert_eq!(draw(1.0), Ok(n), "every point of every buffer");
        let quarter = draw(0.25).unwrap_or(0);
        assert!((n / 4..n / 4 + 24).contains(&quarter), "{quarter} of {n}");
    }

    fn count(image: &Image, colour: [u8; 4]) -> usize {
        image.rgba.as_chunks::<4>().0.iter().filter(|p| **p == colour).count()
    }

    /// A section cut facing the view hides the points between the eye and its plane and keeps
    /// those behind it; the box and handles (small geometry) are never cut. The same on the GPU and
    /// on a software adapter.
    #[test]
    fn a_section_cut_hides_the_points_in_front_of_its_plane() {
        let (front, back) = ([250, 40, 40, 255], [40, 250, 40, 255]);
        let grid = |z: f64, colour, shift: f64| {
            (0..400).map(move |i| Vertex {
                position: [f64::from(i % 20) * 0.4 - 4.0 + shift, f64::from(i / 20) * 0.4 - 4.0, z],
                colour,
            })
        };
        let vertices: Vec<Vertex> = grid(5.0, front, 0.0).chain(grid(0.0, back, 0.2)).collect();
        let shown = ShownProduct { header: "c".into(), kind: "dense_cloud".into(), frame: "f".into() };
        let cloud = Cloud(shown, vec![Geometry::plain(Topology::Points, vertices)]);
        let composition = Composition { drawn: vec![&cloud as &dyn Layer], held_back: Vec::new() };
        let camera =
            ViewCamera { eye: [0.0, 0.0, 10.0], target: [0.0, 0.0, 2.5], up: [0.0, 1.0, 0.0], fov_deg: 90.0 };
        for software in [false, true] {
            let draw = |cut| {
                render(&composition, &camera, (cut, SurfaceDisplay::Plain), 128, 128, software)
                    .unwrap_or_else(|e| panic!("{e}"))
            };
            let whole = draw(None);
            assert!(count(&whole, front) > 300 && count(&whole, back) > 300);
            let cut = draw(CutPlane::facing(&camera));
            assert_eq!(count(&cut, front), 0, "the points in front of the plane are hidden: {}", cut.adapter);
            assert!(count(&cut, back) > 300, "those behind it are kept");
        }
    }

    /// The inside view: from a camera inside a closed box of faces, every pixel shows an inner
    /// face (both sides of a face are drawn, and the near plane does not cut the walls away).
    #[test]
    fn the_inside_view_shows_the_inner_faces_of_a_closed_box() {
        let corner = |m: u32| [1, 2, 4].map(|bit| if m & bit == 0 { -1.0 } else { 1.0 });
        // Two triangles per face, wound outward; seen from inside each is a back face.
        let faces: [[u32; 4]; 6] =
            [[0, 2, 6, 4], [1, 5, 7, 3], [0, 4, 5, 1], [2, 3, 7, 6], [0, 1, 3, 2], [4, 6, 7, 5]];
        let mut vertices = Vec::new();
        for (k, f) in faces.iter().enumerate() {
            let colour = [60 + 30 * k as u8, 200, 120, 255];
            for i in [0, 1, 2, 0, 2, 3] {
                vertices.push(Vertex { position: corner(f[i]), colour });
            }
        }
        let shown = ShownProduct { header: "s".into(), kind: "surface".into(), frame: "f".into() };
        let surface = Cloud(shown, vec![Geometry::plain(Topology::Triangles, vertices)]);
        let composition = Composition { drawn: vec![&surface as &dyn Layer], held_back: Vec::new() };
        let mut state = parallaxcraft_commands::view::ViewState {
            camera: ViewCamera {
                eye: [0.2, -5.0, 0.1],
                target: [0.2, 0.0, 0.1],
                up: [0.0, 0.0, 1.0],
                fov_deg: 100.0,
            },
            ..Default::default()
        };
        state.apply(parallaxcraft_commands::view::ViewAction::Inside { on: true });
        let image = render(&composition, &state.camera, (None, SurfaceDisplay::Plain), 64, 64, false)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(image.drawn_pixels(), 64 * 64, "every pixel is an inner face");
    }

    /// The display modes of a surface (app subplan §6.6): plain draws each face in its vertex
    /// colour; shaded lights it from the camera with its vertex normals, so the part that faces
    /// the eye is brighter than the slope and none is brighter than its colour; wire darkens the
    /// edges of the faces in front, and a dense surface hidden behind them changes no pixel. The same
    /// on the GPU and on a software adapter.
    #[test]
    fn a_surface_draws_plain_shaded_and_wire() {
        let colour = [200, 160, 120, 255];
        let quad = |a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], colour| {
            [a, b, c, a, c, d].map(|position| Vertex { position, colour })
        };
        // A roof seen from above: a flat half toward the eye and a slope of 45°.
        let mut roof =
            quad([-4.0, -4.0, 1.0], [0.0, -4.0, 1.0], [0.0, 4.0, 1.0], [-4.0, 4.0, 1.0], colour).to_vec();
        roof.extend(quad([0.0, -4.0, 1.0], [4.0, -4.0, -3.0], [4.0, 4.0, -3.0], [0.0, 4.0, 1.0], colour));
        // Behind it, a dense grid of faces in another colour: its edges are all hidden.
        let mut grid = Vec::new();
        for i in 0..32 {
            for j in 0..32 {
                let (x, y) = (f64::from(i) * 0.5 - 8.0, f64::from(j) * 0.5 - 8.0);
                grid.extend(quad(
                    [x, y, -6.0],
                    [x + 0.5, y, -6.0],
                    [x + 0.5, y + 0.5, -6.0],
                    [x, y + 0.5, -6.0],
                    [40, 90, 200, 255],
                ));
            }
        }
        let shown = |h: &str| ShownProduct { header: h.into(), kind: "surface".into(), frame: "f".into() };
        let front = Cloud(shown("r"), vec![Geometry::plain(Topology::Triangles, roof).with_normals()]);
        let back = Cloud(shown("g"), vec![Geometry::plain(Topology::Triangles, grid).with_normals()]);
        let camera =
            ViewCamera { eye: [0.0, 0.0, 10.0], target: [0.0; 3], up: [0.0, 1.0, 0.0], fov_deg: 90.0 };
        let px = |image: &Image, col: usize, row: usize| {
            let at = (row * 128 + col) * 4;
            [image.rgba[at], image.rgba[at + 1], image.rgba[at + 2], image.rgba[at + 3]]
        };
        // The roof's inside on the screen: columns 40 to 80, rows 50 to 78.
        let inside = |image: &Image| -> Vec<[u8; 4]> {
            (50..=78)
                .flat_map(|row| (40..=80).map(move |col| (col, row)))
                .map(|(c, r)| px(image, c, r))
                .collect()
        };
        for software in [false, true] {
            let draw = |layers: Vec<&dyn Layer>, mode| {
                let composition = Composition { drawn: layers, held_back: Vec::new() };
                render(&composition, &camera, (None, mode), 128, 128, software)
                    .unwrap_or_else(|e| panic!("{e}"))
            };
            let plain = draw(vec![&front, &back], SurfaceDisplay::Plain);
            assert!(inside(&plain).iter().all(|p| *p == colour), "plain: the vertex colour, unlit");
            let shaded = draw(vec![&front, &back], SurfaceDisplay::Shaded);
            let (flat, slope) = (px(&shaded, 43, 64), px(&shaded, 80, 64));
            assert!(
                flat[0] > slope[0] + 20,
                "the part toward the eye is brighter: {flat:?} {slope:?}, {}",
                shaded.adapter
            );
            assert!(
                inside(&shaded).iter().all(|p| (0..3).all(|i| p[i] <= colour[i])),
                "never brighter than its colour"
            );
            let alone = draw(vec![&front], SurfaceDisplay::Wire);
            let over = draw(vec![&front, &back], SurfaceDisplay::Wire);
            let dark = inside(&alone).iter().filter(|p| p[0] < 100).count();
            assert!(dark > 20, "the edges of the roof are drawn: {dark} dark pixels");
            assert!(
                inside(&alone).iter().filter(|p| **p == colour).count() > 600,
                "the faces keep their colour"
            );
            assert_eq!(inside(&alone), inside(&over), "no hidden edge shows through");
        }
    }
}
