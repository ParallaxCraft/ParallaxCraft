//! The first renderer: points, lines and triangles with a colour per vertex, eye-relative in
//! `f32`, depth-tested when the host gives a depth buffer.
//!
//! Vertices are offsets from an anchor near the geometry (its first vertex, in `f64`; only the
//! offset goes to `f32`), so their bytes do not change when the camera moves; each frame sends
//! only the view-projection, which moves the anchor to its place from the eye
//! ([`RenderCamera::view_proj_from`]).
//!
//! **No fixed count** (owner ruling 2026-12-08; pxc-6mnp). The product layers of a view are
//! held in vertex buffers of their own, chunks of at most [`CHUNK_BYTES`] (or the device's
//! `max_buffer_size`), filled batch by batch as the pages come ([`draw_list`]): a page is made
//! into bytes and uploaded once and alone, never the whole view again. How many vertices a view
//! holds follows the machine's memory ([`crate::memory`]). Small geometry (a work volume box, a
//! selection) is one buffer made again when it changes ([`vertex_bytes`]).
//!
//! **Smooth while it moves.** The points of each batch are uploaded in bit-reversal order
//! ([`spread_order`]), so the first part of every batch is an even sample of it:
//! [`Renderer::paint`] draws that part of each batch (`fraction`) while the camera moves, at the
//! density the view measures to keep its frame time, and everything once it stops.
//!
//! [`Renderer::paint`] draws into a render pass that the host (the GUI's paint callback) gives.
//! GPU checks are tier 1; the CPU parts are what tier 0 covers.

use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, PoisonError};

use parallaxcraft_commands::view::{CutPlane, SurfaceDisplay};

use crate::camera::RenderCamera;
use crate::layer::{Geometry, Layer, Topology};

/// The bytes of one vertex of points and lines: position (3 × f32) and colour (4 × u8).
pub const VERTEX_BYTES: u64 = 16;

/// The bytes of one vertex of faces: position (3 × f32), colour (4 × u8) and normal (4 × i8,
/// [`Geometry::normals`]; zero for faces with none, which stay unlit). The most bytes of a
/// vertex: the memory budget counts every vertex at this size.
pub const FACE_VERTEX_BYTES: u64 = 20;

/// The bytes of one vertex of `topology`.
pub fn stride(topology: Topology) -> u64 {
    match topology {
        Topology::Triangles => FACE_VERTEX_BYTES,
        Topology::Points | Topology::Lines => VERTEX_BYTES,
    }
}

/// The most bytes of one vertex buffer of a product layer (the device's `max_buffer_size` when
/// that is lower): 4 M vertices, so a page touches one buffer and a cloud of 12 M points is four.
pub const CHUNK_BYTES: u64 = 64 << 20;

/// The bytes of the uniform: the view-projection, then the section cut (its point as an offset
/// from the anchor, and its normal with `w` 1 when the cut is on), then the light of the faces
/// (its direction, toward the light, with the surface display mode in `w`: 0 plain, 1 shaded,
/// 2 wire).
const UNIFORM_BYTES: u64 = 112;

/// The uniform buffer holds two blocks this far apart (the largest offset alignment a device may
/// ask for): the product layers' at 0, then the small geometry's, never cut and plain. One bind
/// group with a dynamic offset serves both: the software adapter of Windows 10 reads the bind
/// group made last, whichever is set, so with a group for each the cut and the mode are lost.
const UNIFORM_STRIDE: u64 = 256;

const SHADER: &str = r"
struct Camera { view_proj: mat4x4<f32>, cut_point: vec4<f32>, cut_normal: vec4<f32>, light: vec4<f32> };
@group(0) @binding(0) var<uniform> camera: Camera;
fn cut_away(local: vec3<f32>) -> bool {
    return camera.cut_normal.w > 0.5 && dot(local - camera.cut_point.xyz, camera.cut_normal.xyz) < 0.0;
}
struct Out {
    @builtin(position) clip: vec4<f32>,
    @location(0) colour: vec4<f32>,
    @location(1) local: vec3<f32>,
};
@vertex fn vs(@location(0) position: vec3<f32>, @location(1) colour: vec4<f32>) -> Out {
    var out: Out;
    out.clip = camera.view_proj * vec4<f32>(position, 1.0);
    out.colour = colour;
    out.local = position;
    return out;
}
@fragment fn fs(input: Out) -> @location(0) vec4<f32> {
    if cut_away(input.local) {
        discard;
    }
    return input.colour;
}
struct FaceOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) colour: vec4<f32>,
    @location(1) local: vec3<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) corner: vec3<f32>,
};
// The faces are lists of three vertices each, every list starting at a whole face: the vertex
// index modulo 3 is the corner, whose barycentric weights give the distance to the edges.
@vertex fn vs_face(
    @builtin(vertex_index) index: u32,
    @location(0) position: vec3<f32>,
    @location(1) colour: vec4<f32>,
    @location(2) normal: vec4<f32>,
) -> FaceOut {
    var out: FaceOut;
    out.clip = camera.view_proj * vec4<f32>(position, 1.0);
    out.colour = colour;
    out.local = position;
    out.normal = normal.xyz;
    let c = index % 3u;
    out.corner = vec3<f32>(select(0.0, 1.0, c == 0u), select(0.0, 1.0, c == 1u), select(0.0, 1.0, c == 2u));
    return out;
}
@fragment fn fs_face(input: FaceOut) -> @location(0) vec4<f32> {
    // Derivatives first, in uniform control flow: the width of a pixel in corner weights.
    let pixel = fwidth(input.corner);
    if cut_away(input.local) {
        discard;
    }
    var rgb = input.colour.rgb;
    let mode = camera.light.w;
    if mode > 0.5 && mode < 1.5 {
        // Shaded: both sides lit alike, so a face seen from behind is not dark.
        let n = input.normal;
        if length(n) > 0.25 {
            let lambert = abs(dot(normalize(n), camera.light.xyz));
            rgb = rgb * (0.25 + 0.75 * lambert);
        }
    } else if mode > 1.5 {
        // Wire: about one pixel on each edge, dark over the face colour.
        let near = smoothstep(vec3<f32>(0.0), pixel * 1.25, input.corner);
        let edge = 1.0 - min(min(near.x, near.y), near.z);
        rgb = mix(rgb, vec3<f32>(0.06, 0.06, 0.07), edge * 0.85);
    }
    return vec4<f32>(rgb, input.colour.a);
}
";

/// The light of the faces in the uniform: its direction (toward it) and the mode of `surface`.
fn light_of(camera: &RenderCamera, surface: SurfaceDisplay) -> [f32; 4] {
    let mode = match surface {
        SurfaceDisplay::Plain => 0.0,
        SurfaceDisplay::Shaded => 1.0,
        SurfaceDisplay::Wire => 2.0,
    };
    let l = camera.light;
    [l[0] as f32, l[1] as f32, l[2] as f32, mode]
}

/// The uniform bytes of a camera's view-projection from `anchor`, of the cut (none: off) and of
/// the light of the faces.
fn uniform_bytes(
    view_proj: &crate::camera::Mat4,
    anchor: [f64; 3],
    cut: Option<&CutPlane>,
    light: [f32; 4],
) -> Vec<u8> {
    let mut bytes: Vec<u8> = view_proj.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    let (point, normal) = match cut {
        Some(c) => (
            [c.point[0] - anchor[0], c.point[1] - anchor[1], c.point[2] - anchor[2], 0.0],
            [c.normal[0], c.normal[1], c.normal[2], 1.0],
        ),
        None => ([0.0; 4], [0.0; 4]),
    };
    for v in point.into_iter().chain(normal) {
        bytes.extend_from_slice(&(v as f32).to_le_bytes());
    }
    for v in light {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// The vertices a primitive of `topology` takes.
fn per(topology: Topology) -> usize {
    match topology {
        Topology::Points => 1,
        Topology::Lines => 2,
        Topology::Triangles => 3,
    }
}

/// The small geometry of a view (a work volume box, a selection), by topology, as offsets from
/// `anchor`; `key` names its content (equal keys: equal bytes), so the renderer uploads it once.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VertexBytes {
    pub key: u64,
    pub anchor: [f64; 3],
    pub points: Vec<u8>,
    pub lines: Vec<u8>,
    pub triangles: Vec<u8>,
}

/// The anchor of layers: their first vertex, or the origin when they have none.
pub fn anchor_of(layers: &[&dyn Layer]) -> [f64; 3] {
    let mut vertices = layers.iter().flat_map(|l| l.geometry()).flat_map(|g| &g.vertices);
    vertices.next().map_or([0.0; 3], |v| v.position)
}

/// Appends the whole primitives of `g` to `bytes` as offsets from `anchor` (the subtraction in
/// `f64`, only the offset in `f32`), in the order `order` gives; a face vertex with its normal.
fn push_vertices(bytes: &mut Vec<u8>, g: &Geometry, anchor: [f64; 3], order: impl Iterator<Item = usize>) {
    let faces = g.topology == Topology::Triangles;
    for i in order {
        let v = &g.vertices[i];
        let p = v.position;
        for c in [p[0] - anchor[0], p[1] - anchor[1], p[2] - anchor[2]] {
            bytes.extend_from_slice(&(c as f32).to_le_bytes());
        }
        bytes.extend_from_slice(&v.colour);
        if faces {
            let n = g.normals.get(i).copied().unwrap_or([0; 4]);
            bytes.extend_from_slice(&n.map(|c| c.to_le_bytes()[0]));
        }
    }
}

/// The vertices of `g` that make whole primitives (an incomplete line or face at its end is
/// left out).
fn whole(g: &Geometry) -> usize {
    g.vertices.len() - g.vertices.len() % per(g.topology)
}

/// The bytes of the small geometry of `layers`, by topology, as offsets from `anchor`.
pub fn vertex_bytes(key: u64, anchor: [f64; 3], layers: &[&dyn Layer]) -> VertexBytes {
    let mut out = VertexBytes { key, anchor, ..VertexBytes::default() };
    for g in layers.iter().flat_map(|l| l.geometry()) {
        let bytes = match g.topology {
            Topology::Points => &mut out.points,
            Topology::Lines => &mut out.lines,
            Topology::Triangles => &mut out.triangles,
        };
        let n = whole(g);
        bytes.reserve(n * stride(g.topology) as usize);
        push_vertices(bytes, g, anchor, 0..n);
    }
    out
}

/// The indices `0..n` in bit-reversal order (the van der Corput sequence over the next power
/// of two, those past `n` left out): every first part of it is an even sample of `0..n`, the
/// first `2^k` of it one index in each run of `2^(b-k)` (`2^b` the next power of two).
pub fn spread_order(n: usize) -> impl Iterator<Item = usize> {
    let bits = n.next_power_of_two().trailing_zeros();
    let p = if n == 0 { 0 } else { 1usize << bits };
    (0..p)
        .map(move |i| if bits == 0 { i } else { i.reverse_bits() >> (usize::BITS - bits) })
        .filter(move |&i| i < n)
}

/// The bytes of a batch of a product layer as offsets from `anchor`: its whole primitives, the
/// points in [`spread_order`] (lines and faces in their order).
pub fn batch_bytes(g: &Geometry, anchor: [f64; 3]) -> Vec<u8> {
    let n = whole(g);
    let mut bytes = Vec::with_capacity(n * stride(g.topology) as usize);
    match g.topology {
        Topology::Points => push_vertices(&mut bytes, g, anchor, spread_order(n)),
        Topology::Lines | Topology::Triangles => push_vertices(&mut bytes, g, anchor, 0..n),
    }
    bytes
}

/// One batch of a product layer: its key, its whole vertices, and its bytes ([`batch_bytes`])
/// while the renderer does not hold it.
#[derive(Clone, Debug)]
pub struct BatchDraw {
    pub key: u64,
    pub topology: Topology,
    pub vertices: u32,
    pub bytes: Option<Arc<Vec<u8>>>,
}

/// A product layer to draw: its id (product and anchor) and its batches in order. The batches
/// of a `tiled` layer are each a part of the product by its key ([`Layer::batch_key`]), held in a
/// buffer of its own and freed when the list no longer names it; else they are pages that only
/// grow, packed into shared buffers.
#[derive(Clone, Debug)]
pub struct LayerDraw {
    pub id: u64,
    pub batches: Vec<BatchDraw>,
    pub tiled: bool,
}

/// What a view draws: the product layers batch by batch and the small geometry, the section
/// cut of the product layers (the small geometry, a box and its handles, is never cut), and how
/// the faces of the product layers are drawn (the small geometry's are plain).
#[derive(Clone, Debug, Default)]
pub struct DrawList {
    pub anchor: [f64; 3],
    pub layers: Vec<LayerDraw>,
    pub small: Arc<VertexBytes>,
    pub cut: Option<CutPlane>,
    pub surface: SurfaceDisplay,
}

impl DrawList {
    /// The points of the product layers.
    pub fn points(&self) -> u64 {
        let points = self.layers.iter().flat_map(|l| &l.batches).filter(|b| b.topology == Topology::Points);
        points.map(|b| u64::from(b.vertices)).sum()
    }
}

/// The bytes of a batch by its key, none when the renderer holds it ([`draw_list`]).
pub type BytesOf<'a> = dyn FnMut(u64, &Geometry) -> Option<Arc<Vec<u8>>> + 'a;

/// The anchor of a view: the first vertex of its product layers, else of its small geometry.
pub fn view_anchor(products: &[&dyn Layer], small: &[&dyn Layer]) -> [f64; 3] {
    if products.iter().any(|l| l.geometry().iter().any(|g| !g.vertices.is_empty())) {
        anchor_of(products)
    } else {
        anchor_of(small)
    }
}

/// The draw list of `products` (product layers, held batch by batch) at `anchor`
/// ([`view_anchor`]), with the bytes of the small geometry. `bytes` gives the bytes of a batch
/// by its key, or none when the renderer holds it already ([`Renderer::held`]); a batch filled
/// from pages never changes, so its key (layer, place, topology, length, first vertex) names its
/// bytes.
pub fn draw_list(
    anchor: [f64; 3],
    products: &[&dyn Layer],
    small: Arc<VertexBytes>,
    bytes: &mut BytesOf<'_>,
) -> DrawList {
    let hash = |f: &dyn Fn(&mut std::collections::hash_map::DefaultHasher)| {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        f(&mut h);
        h.finish()
    };
    let layers = products
        .iter()
        .map(|layer| {
            let id = hash(&|h| {
                layer.product().header.hash(h);
                layer.colour_key().hash(h);
                anchor.map(f64::to_bits).hash(h);
            });
            let tiled = layer.batch_key(0).is_some();
            let batches = layer
                .geometry()
                .iter()
                .enumerate()
                .filter(|(_, g)| whole(g) > 0)
                .map(|(i, g)| {
                    let key = hash(&|h| {
                        match layer.batch_key(i) {
                            Some(tile) => (id, tile, per(g.topology), g.vertices.len()).hash(h),
                            None => (id, i, per(g.topology), g.vertices.len()).hash(h),
                        }
                        g.vertices[0].position.map(f64::to_bits).hash(h);
                    });
                    let vertices = u32::try_from(whole(g)).unwrap_or(u32::MAX);
                    BatchDraw { key, topology: g.topology, vertices, bytes: bytes(key, g) }
                })
                .collect();
            LayerDraw { id, batches, tiled }
        })
        .collect();
    DrawList { anchor, layers, small, cut: None, surface: SurfaceDisplay::default() }
}

/// A part of a batch placed in a chunk: the chunk (an index past the chunks a layer has: a new
/// one of `new_capacity` vertices), the first vertex there and the count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Piece {
    chunk: usize,
    new_capacity: Option<u32>,
    start: u32,
    count: u32,
}

/// A chunk as [`place`] sees it: its topology, capacity and the vertices it holds.
#[derive(Clone, Copy, Debug)]
struct ChunkRoom {
    topology: Topology,
    capacity: u32,
    used: u32,
}

/// Where a batch of `vertices` (whole primitives) of `topology` goes among a layer's `chunks`:
/// pieces of whole primitives, first into the room of the last chunk of its topology, then into
/// new chunks. A new chunk holds twice what the layer holds of the topology with the batch (at
/// least the rest of the batch), at most `max` vertices (a multiple of 6), so a layer of `n`
/// vertices takes about `log n` chunks and leaves at most half of its last chunk empty.
fn place(chunks: &[ChunkRoom], topology: Topology, vertices: u32, max: u32) -> Vec<Piece> {
    let k = per(topology) as u32;
    let mut rooms: Vec<ChunkRoom> = chunks.to_vec();
    let mut pieces = Vec::new();
    let mut rest = vertices - vertices % k;
    while rest > 0 {
        let last = rooms.iter().rposition(|c| c.topology == topology);
        let room = last.map_or(0, |i| {
            let free = rooms[i].capacity - rooms[i].used;
            free - free % k
        });
        let (chunk, new_capacity) = match last {
            Some(i) if room > 0 => (i, None),
            _ => {
                let held: u64 =
                    rooms.iter().filter(|c| c.topology == topology).map(|c| u64::from(c.used)).sum();
                let want = (2 * (held + u64::from(rest))).next_multiple_of(6);
                let capacity = u32::try_from(want).unwrap_or(u32::MAX).min(max).max(rest.min(max));
                rooms.push(ChunkRoom { topology, capacity, used: 0 });
                (rooms.len() - 1, Some(capacity))
            }
        };
        let free = rooms[chunk].capacity - rooms[chunk].used;
        let count = rest.min(free - free % k);
        pieces.push(Piece { chunk, new_capacity, start: rooms[chunk].used, count });
        rooms[chunk].used += count;
        rest -= count;
    }
    pieces
}

/// The shared set of the batch keys a renderer holds on its device: the host reads it to send
/// the bytes of a batch only until it is held ([`draw_list`]).
pub type Held = Arc<Mutex<HashSet<u64>>>;

/// A vertex buffer of a product layer.
#[derive(Debug)]
struct Chunk {
    topology: Topology,
    buffer: wgpu::Buffer,
    capacity: u32,
    used: u32,
}

/// A batch on the device: its key, topology and its pieces (chunk, first vertex, count).
#[derive(Debug)]
struct HeldBatch {
    key: u64,
    topology: Topology,
    pieces: Vec<(usize, u32, u32)>,
}

/// A product layer on the device. In a tiled layer, batch `i` is in chunk `i`, alone.
#[derive(Debug)]
struct HeldLayer {
    id: u64,
    chunks: Vec<Chunk>,
    batches: Vec<HeldBatch>,
    tiled: bool,
}

/// The GPU resources of one view.
#[derive(Debug)]
pub struct Renderer {
    points: wgpu::RenderPipeline,
    lines: wgpu::RenderPipeline,
    triangles: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    bind: wgpu::BindGroup,
    /// The buffer of the small geometry and its points, lines and triangles: the byte offset
    /// of each part and its vertex count.
    small: Option<(wgpu::Buffer, [(u64, u32); 3])>,
    /// The key of the small geometry uploaded.
    small_key: Option<u64>,
    /// The product layers held, in the order of the last draw list.
    layers: Vec<HeldLayer>,
    /// The most vertices of one chunk: [`CHUNK_BYTES`] or the device's `max_buffer_size`.
    chunk_vertices: u32,
    held: Held,
}

impl Renderer {
    /// The pipelines for a target of `format`, depth-tested (nearer wins) in a depth buffer of
    /// `depth` when the host's render pass has one; with none, drawn in order.
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        depth: Option<wgpu::TextureFormat>,
    ) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("view3d"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("view3d camera"),
            size: UNIFORM_STRIDE + UNIFORM_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let block = wgpu::BufferSize::new(UNIFORM_BYTES);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("view3d camera"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: block,
                },
                count: None,
            }],
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("view3d camera"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform,
                    offset: 0,
                    size: block,
                }),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("view3d"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let attributes = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm8x4, offset: 12, shader_location: 1 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Snorm8x4, offset: 16, shader_location: 2 },
        ];
        let pipeline = |topology| {
            let faces = topology == wgpu::PrimitiveTopology::TriangleList;
            let (vs, fs, stride, attributes) = if faces {
                ("vs_face", "fs_face", FACE_VERTEX_BYTES, &attributes[..])
            } else {
                ("vs", "fs", VERTEX_BYTES, &attributes[..2])
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("view3d"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(vs),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: stride,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes,
                    })],
                },
                primitive: wgpu::PrimitiveState { topology, ..wgpu::PrimitiveState::default() },
                depth_stencil: depth.map(|format| wgpu::DepthStencilState {
                    format,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(format.into())],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        Self {
            points: pipeline(wgpu::PrimitiveTopology::PointList),
            lines: pipeline(wgpu::PrimitiveTopology::LineList),
            triangles: pipeline(wgpu::PrimitiveTopology::TriangleList),
            uniform,
            bind,
            small: None,
            small_key: None,
            layers: Vec::new(),
            chunk_vertices: chunk_vertices(device.limits().max_buffer_size.min(CHUNK_BYTES)),
            held: Held::default(),
        }
    }

    /// The set of the batch keys this renderer holds, shared with the host.
    pub fn held(&self) -> Held {
        Arc::clone(&self.held)
    }

    /// Chunks of at most `bytes` (and the device's `max_buffer_size`): a test of a layer over
    /// several buffers.
    pub fn set_chunk_bytes(&mut self, device: &wgpu::Device, bytes: u64) {
        self.chunk_vertices = chunk_vertices(device.limits().max_buffer_size.min(bytes));
    }

    /// Uploads the view-projection of the camera from the list's anchor; the small geometry when
    /// its key is not the one uploaded last; and of each product layer the batches it does not
    /// hold, after those it holds. A layer the list no longer names is freed; a layer whose held
    /// batches are not the first of the list (read again) is made again. A batch the renderer
    /// does not hold and whose bytes the list does not carry waits, with those after it, for a
    /// list that carries them.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &RenderCamera,
        list: &DrawList,
    ) {
        let view_proj = camera.view_proj_from(list.anchor);
        let light = light_of(camera, list.surface);
        queue.write_buffer(
            &self.uniform,
            0,
            &uniform_bytes(&view_proj, list.anchor, list.cut.as_ref(), light),
        );
        let plain = light_of(camera, SurfaceDisplay::Plain);
        queue.write_buffer(
            &self.uniform,
            UNIFORM_STRIDE,
            &uniform_bytes(&view_proj, list.anchor, None, plain),
        );
        if self.small_key != Some(list.small.key) {
            self.small_key = Some(list.small.key);
            self.small = upload_small(device, queue, &list.small);
        }
        let mut before = std::mem::take(&mut self.layers);
        for draw in &list.layers {
            let held = before.iter().position(|l| l.id == draw.id).map(|i| before.swap_remove(i));
            if draw.tiled {
                let old = held.filter(|l| l.tiled);
                self.layers.push(tiled_layer(device, queue, draw, old));
                continue;
            }
            let mut layer = match held.filter(|l| !l.tiled) {
                Some(l) => l,
                None => HeldLayer { id: draw.id, chunks: Vec::new(), batches: Vec::new(), tiled: false },
            };
            let same = layer.batches.len() <= draw.batches.len()
                && layer.batches.iter().zip(&draw.batches).all(|(h, d)| h.key == d.key);
            if !same {
                layer = HeldLayer { id: draw.id, chunks: Vec::new(), batches: Vec::new(), tiled: false };
            }
            for batch in &draw.batches[layer.batches.len()..] {
                let Some(bytes) = &batch.bytes else { break };
                upload_batch(device, queue, &mut layer, batch, bytes, self.chunk_vertices);
            }
            self.layers.push(layer);
        }
        let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        held.clear();
        held.extend(self.layers.iter().flat_map(|l| &l.batches).map(|b| b.key));
    }

    /// Draws what [`Renderer::prepare`] uploaded: triangles first, then lines and points. Of the
    /// points of the product layers, the first `fraction` of each batch (an even sample of it,
    /// [`spread_order`]): 1 draws them all. The product layers are cut by the list's cut, the
    /// small geometry is not.
    pub fn paint(&self, pass: &mut wgpu::RenderPass<'_>, fraction: f32) {
        let fraction = fraction.clamp(0.0, 1.0);
        for (topology, pipeline) in [
            (Topology::Triangles, &self.triangles),
            (Topology::Lines, &self.lines),
            (Topology::Points, &self.points),
        ] {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.bind, &[0]);
            for layer in &self.layers {
                if topology == Topology::Points && fraction < 1.0 {
                    for batch in layer.batches.iter().filter(|b| b.topology == topology) {
                        for &(chunk, start, count) in &batch.pieces {
                            let part = ((count as f32 * fraction).ceil() as u32).min(count);
                            if part > 0 {
                                pass.set_vertex_buffer(0, layer.chunks[chunk].buffer.slice(..));
                                pass.draw(start..start + part, 0..1);
                            }
                        }
                    }
                    continue;
                }
                for chunk in layer.chunks.iter().filter(|c| c.topology == topology && c.used > 0) {
                    pass.set_vertex_buffer(0, chunk.buffer.slice(..));
                    pass.draw(0..chunk.used, 0..1);
                }
            }
            if let Some((buffer, parts)) = &self.small {
                pass.set_bind_group(0, &self.bind, &[UNIFORM_STRIDE as u32]);
                let i = match topology {
                    Topology::Points => 0,
                    Topology::Lines => 1,
                    Topology::Triangles => 2,
                };
                let (offset, count) = parts[i];
                if count > 0 {
                    pass.set_vertex_buffer(
                        0,
                        buffer.slice(offset..offset + u64::from(count) * stride(topology)),
                    );
                    pass.draw(0..count, 0..1);
                }
            }
        }
    }
}

/// The tiled layer of `draw` on the device: the batches `old` holds that the list names stay
/// where they are, the others of `old` are freed, and each new batch whose bytes the list carries
/// goes into a buffer of its own (one without bytes waits for a list that carries them).
fn tiled_layer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    draw: &LayerDraw,
    old: Option<HeldLayer>,
) -> HeldLayer {
    let mut held: Vec<Option<(Chunk, HeldBatch)>> = match old {
        Some(l) => l.chunks.into_iter().zip(l.batches).map(Some).collect(),
        None => Vec::new(),
    };
    let mut layer = HeldLayer { id: draw.id, chunks: Vec::new(), batches: Vec::new(), tiled: true };
    for batch in &draw.batches {
        let kept = held.iter().position(|h| h.as_ref().is_some_and(|(_, b)| b.key == batch.key));
        let (chunk, count) = match (kept.and_then(|k| held[k].take()), &batch.bytes) {
            (Some((chunk, b)), _) => {
                let count = b.pieces.iter().map(|p| p.2).sum();
                (chunk, count)
            }
            (None, Some(bytes)) => {
                let size = stride(batch.topology);
                let count = batch.vertices.min(u32::try_from(bytes.len() as u64 / size).unwrap_or(u32::MAX));
                if count == 0 {
                    continue;
                }
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("view3d tile vertices"),
                    size: u64::from(count) * size,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                queue.write_buffer(&buffer, 0, &bytes[..(u64::from(count) * size) as usize]);
                (Chunk { topology: batch.topology, buffer, capacity: count, used: count }, count)
            }
            (None, None) => continue,
        };
        let at = layer.chunks.len();
        layer.chunks.push(chunk);
        layer.batches.push(HeldBatch {
            key: batch.key,
            topology: batch.topology,
            pieces: vec![(at, 0, count)],
        });
    }
    layer
}

/// The vertices of a chunk of at most `bytes` at the largest vertex size: whole lines and faces
/// (a multiple of 6).
fn chunk_vertices(bytes: u64) -> u32 {
    let n = (bytes / FACE_VERTEX_BYTES) / 6 * 6;
    u32::try_from(n).unwrap_or(u32::MAX / 6 * 6).max(6)
}

/// The buffer of the small geometry and its points, lines and triangles (the byte offset and
/// the vertex count of each); none when it has no vertex.
fn upload_small(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bytes: &VertexBytes,
) -> Option<(wgpu::Buffer, [(u64, u32); 3])> {
    let parts = [&bytes.points, &bytes.lines, &bytes.triangles];
    let strides = [Topology::Points, Topology::Lines, Topology::Triangles].map(stride);
    let mut at = 0u64;
    let mut placed = [(0u64, 0u32); 3];
    for (i, part) in parts.iter().enumerate() {
        placed[i] = (at, u32::try_from(part.len() as u64 / strides[i]).unwrap_or(u32::MAX));
        at += part.len() as u64;
    }
    if placed.iter().all(|(_, n)| *n == 0) {
        return None;
    }
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("view3d small geometry"),
        size: parts.iter().map(|b| b.len() as u64).sum(),
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut offset = 0;
    for part in parts {
        if !part.is_empty() {
            queue.write_buffer(&buffer, offset, part);
        }
        offset += part.len() as u64;
    }
    Some((buffer, placed))
}

/// Uploads a batch after those `layer` holds, in the pieces [`place`] gives.
fn upload_batch(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layer: &mut HeldLayer,
    batch: &BatchDraw,
    bytes: &[u8],
    max: u32,
) {
    let rooms: Vec<ChunkRoom> = layer
        .chunks
        .iter()
        .map(|c| ChunkRoom { topology: c.topology, capacity: c.capacity, used: c.used })
        .collect();
    let size = stride(batch.topology);
    let vertices = batch.vertices.min(u32::try_from(bytes.len() as u64 / size).unwrap_or(u32::MAX));
    let mut held = HeldBatch { key: batch.key, topology: batch.topology, pieces: Vec::new() };
    let mut from = 0usize;
    for piece in place(&rooms, batch.topology, vertices, max) {
        if let Some(capacity) = piece.new_capacity {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("view3d product vertices"),
                size: u64::from(capacity) * size,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            layer.chunks.push(Chunk { topology: batch.topology, buffer, capacity, used: 0 });
        }
        let to = from + (u64::from(piece.count) * size) as usize;
        let chunk = &mut layer.chunks[piece.chunk];
        queue.write_buffer(&chunk.buffer, u64::from(piece.start) * size, &bytes[from..to]);
        chunk.used = piece.start + piece.count;
        held.pieces.push((piece.chunk, piece.start, piece.count));
        from = to;
    }
    layer.batches.push(held);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A layer larger than one buffer is placed whole: batch after batch, its pieces cover each
    /// vertex once, in whole primitives, no chunk past its capacity or the most a chunk holds,
    /// and the chunks grow so that their count stays small and their room is mostly used.
    #[test]
    fn a_layer_over_many_buffers_is_placed_whole() {
        for (topology, max, batches) in [
            (Topology::Points, 1_002, vec![65_536u32, 262_144, 262_144, 7, 100_000]),
            (Topology::Triangles, 600, vec![3, 999, 30_000]),
            (Topology::Points, 4 << 20, vec![65_536; 200]),
        ] {
            let k = per(topology) as u32;
            let mut chunks: Vec<ChunkRoom> = Vec::new();
            let mut covered: Vec<Vec<bool>> = Vec::new();
            for &n in &batches {
                let mut placed = 0;
                for p in place(&chunks, topology, n, max) {
                    if let Some(capacity) = p.new_capacity {
                        assert_eq!(p.chunk, chunks.len());
                        assert!(capacity <= max && capacity % k == 0, "{capacity}");
                        chunks.push(ChunkRoom { topology, capacity, used: 0 });
                        covered.push(vec![false; capacity as usize]);
                    }
                    let c = &mut chunks[p.chunk];
                    assert_eq!(p.start, c.used, "a piece follows what its chunk holds");
                    assert!(p.count % k == 0 && p.start + p.count <= c.capacity);
                    for v in p.start..p.start + p.count {
                        assert!(!std::mem::replace(&mut covered[p.chunk][v as usize], true));
                    }
                    c.used += p.count;
                    placed += p.count;
                }
                assert_eq!(placed, n - n % k);
            }
            let total: u64 = batches.iter().map(|&n| u64::from(n - n % k)).sum();
            let capacity: u64 = chunks.iter().map(|c| u64::from(c.capacity)).sum();
            assert_eq!(chunks.iter().map(|c| u64::from(c.used)).sum::<u64>(), total);
            assert!(capacity < 2 * total + u64::from(max), "{capacity} for {total}");
            let full_chunks = total.div_ceil(u64::from(max));
            assert!(chunks.len() as u64 <= full_chunks + 64, "{} chunks", chunks.len());
        }
    }

    /// Every first part of the spread order is an even sample: each index once, and the first
    /// `m` leave no gap wider than about `2n/m`.
    #[test]
    fn every_first_part_of_the_spread_order_is_an_even_sample() {
        assert_eq!(spread_order(0).count(), 0);
        assert_eq!(spread_order(1).collect::<Vec<_>>(), [0]);
        for n in [5usize, 1_000, 65_536, 100_003] {
            let order: Vec<usize> = spread_order(n).collect();
            let mut seen = vec![false; n];
            for &i in &order {
                assert!(!std::mem::replace(&mut seen[i], true));
            }
            assert_eq!(order.len(), n);
            for m in [n / 64, n / 7, n / 2].into_iter().filter(|m| *m >= 2) {
                let mut first: Vec<usize> = order[..m].to_vec();
                first.sort_unstable();
                let gap = first.windows(2).map(|w| w[1] - w[0]).chain([first[0], n - first[m - 1]]).max();
                assert!(gap.unwrap_or(0) <= 2 * n.div_ceil(m) + 1, "n {n}, m {m}, gap {gap:?}");
            }
        }
    }
}
