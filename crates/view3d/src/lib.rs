#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The renderer of the 3D view (plans/fv/platform.md §3.3 row `parallaxcraft-view3d`; app
//! subplan §6.6). It holds only presentation state, pending reads, and GPU resources: it reads
//! the view state of `parallaxcraft-commands` and defines none. No egui: the GUI hosts it.
//!
//! - [`camera`]: the camera offset in `f64`; only the offset from the eye goes to `f32`, so a
//!   model frame far from its origin keeps its precision.
//! - [`layer`]: one interface for every viewer layer. A layer is bound to its product id and
//!   frame; layers are drawn together only when the engine says that their frames agree.
//! - [`reader`]: bounded parts of committed products, read off the UI thread, with a bounded
//!   queue and a memory budget. The view says when it shows less than the product holds.
//! - [`memory`]: the memory budget of a view: the vertices it holds follow the GPU and CPU
//!   memory of the machine, never a fixed count.
//! - [`products`]: the drawn form of each product kind a view shows, read page by page.
//! - [`lod`]: a surface drawn by the levels of detail of its display tree, and a dense cloud by
//!   those of its octree: the nodes the screen needs within the memory budget; the level rule is
//!   written there.
//! - [`select`]: the item under a screen point or in a rectangle, by its key, and the drawn form
//!   of a selection.
//! - [`scene`]: the view commands of a client with no window (the CLI and MCP).
//! - `offscreen`: the view drawn to an image with no window (not in the web build).
//! - [`render`]: the first wgpu renderer: points, lines and triangles with a colour per vertex,
//!   each product in vertex buffers of its own filled page by page.
//!
//! A stage package adds a viewer layer by implementing [`layer::Layer`] for its product kind
//! (see the crate document of `parallaxcraft-ui`); it makes no viewer of its own.

pub mod camera;
pub mod gizmo;
pub mod layer;
pub mod lod;
pub mod memory;
#[cfg(not(target_arch = "wasm32"))]
pub mod offscreen;
pub mod products;
pub mod reader;
pub mod render;
pub mod scene;
pub mod select;
