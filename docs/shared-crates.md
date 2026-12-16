# Our crates and the shared Craft crates

Owner, 2026-12-07: use the shared Craft crates (craft-libs, the rev in the root `Cargo.toml`)
wherever one covers the need; write our own only for what is specific to photogrammetry or where
the plan decides otherwise (`plans/fv/platform.md` §3.3 names the shared crates each of our
crates uses). This table is the audit of bead pxc-219, at craft-libs rev `9d80423`. Keep it
current: a crate that starts or stops using a shared crate changes its row.

Verdicts: **uses** (the shared crate is in use), **switched** (moved to the shared crate by
pxc-219), **keep** (our own, with the reason), **open** (a switch that waits on other work, with
its bead).

## The UI (layers 6 and 7)

| Need | Our code | Shared crate | Verdict |
| --- | --- | --- | --- |
| Runtime, contract, fonts, install, close rule | `crates/app` | craft-ui (`runtime`, `shell::embed`) | uses |
| Docking, panes, the default layout | `ui/panes.rs` | craft-ui `docking`, `patterns::dock`; craft-behavior `dock` | uses |
| Dialog frames, sections, footer buttons | `ui/progress.rs`, `ui/panes.rs` | craft-ui `dialog`, `sections` | uses |
| Translations | `ui/tr.rs` | craft-i18n | uses |
| Settings file (layout, remembered values) | `app/main.rs` | craft-settings | uses |
| Menu bar: model, platform layouts, macOS system bar, mnemonics, help search | `ui/menus.rs` | craft-menu (`MenuBar`, `layout`, `MenuBarUi`, `mac::install`) | switched |
| Key bindings: the 3D view's keys, the menu shortcuts, user changes | `ui/view.rs`, `ui/menus.rs` | craft-keymap through craft-ui's command runtime (`AppCatalog`, `CommandDef`) | switched |
| Icons | `ui/icons.rs`, the drawings of `brand/icons/svg` | craft-ui `primitives` (the icon catalogue, `AppIcons`, `register_app_icons`); craft-keymap `CommandDef::with_icon` | uses (pxc-uao5): the catalogue for the generic actions and the warning state; our own drawn set, registered beside it, only for what is photogrammetry |
| Toolbar | `ui/menus.rs` | craft-ui `bars` (`Bar`, `BarItems`) | switched (pxc-uao5): each button is the face of a menu command; one Tab stop, a "More" menu when the window is narrow |
| Log pane: levels, filter, repeats counted | `ui/log.rs`, `ui/panes.rs` | craft-ui `list::LogEvent`, `EventLog`, `EventList` (console layout) | switched; the text filter is ours (craft-ui filters by level only) |
| Project tree: context menu | `ui/tree.rs` | craft-menu `context::rows` with craft-ui `menu::Menu::context` | switched: the rows are the main menus' own commands |
| Project tree (rows, open and closed groups) | `ui/tree.rs` | craft-ui `list::List` as a tree of `ListRow`s, `OpenSet` | switched (pxc-8t7): keyboard tree navigation, named rows; Enter or a double click shows a product; the context menu opens from the list's request |
| Images pane as a table | `ui/image_table.rs` | craft-ui `table::Table` | keep for now (pxc-8t7): the Use check box of a row is off for an image ingest could not use and while a job runs, each with its reason, and craft-ui's `ToggleCell` has no per-row enabled state (`ItemSource::enabled` turns the whole row off, so it can no longer be selected); `images.list` sorts lowest first only, while a `Table` sort press flips the direction; the thumbnail is a column of its own (UI-001), a `ListRow` thumb sits in the label column. Switch once craft-ui has a per-row toggle state with a tip |
| Native file and folder pickers | `ui/paths.rs` | craft-dialogs | uses (pxc-nyu) |
| Window frame, title bar per desktop | eframe viewport in `app/main.rs` | craft-window (through craft-ui `shell`) | keep for now: the system frame is what the reference layout shows; craft-window's app-drawn frame is a look choice for the owner |
| Theme: colours, sizes, type roles | craft-ui's default theme; a pane's own paint through `ui/ink.rs` | craft-theme tokens (through craft-ui `StyleCx`) | switched: no fixed colours in the panes |
| Platform services (single instance, open-file events) | none yet | craft-platform | keep: nothing to switch; the plan's later work (opening a project from the desktop) starts there |
| 3D view: wgpu renderer of points, meshes, cameras | `crates/view3d` | none fits: raster3d is a CPU rasterizer for still renders; craft-ui-canvas is 2D | keep (plan `fv/app.md` §6.6: wgpu with `glam`, camera-relative `f64` origins) |
| 3D navigation (trackball, pan, zoom to pointer) | `ui/navigate.rs` | craft-mesh-ops `camera` (an orbit camera) | keep: the reference's conventions (UI-006, UI-064) differ from an orbit camera: trackball about a pivot, zoom to the pointer, axis views |
| Raster view (orthomosaic tiles, zoom) | `ui/raster.rs`, `ui/raster_pane.rs` | craft-ui-canvas (a document canvas with tools) | open: a canvas view of a tiled raster; after pxc-xxc's speed work on C10 |
| Web build | `crates/web` | craft-web-host, craft-web-api | keep for now: the web build is a stub until M12 |

## The engine, jobs and storage (layers 1, 3, 4, 5)

| Our crate | Shared crate | Verdict |
| --- | --- | --- |
| `artifact` (container, chunks, checksums) | none | keep: our format (`docs/artifact-format.md`) |
| `store`, `project`, `coord`, `worker` (durable publication) | craft-atomic | keep `crates/shared/atomic-publish`: craft-atomic at the rev has no publish-without-replacement or directory sync (platform §3.3 row `parallaxcraft-store`); it moves to craft-libs as a craft-atomic extension |
| `jobs`, `proto` | craft-jsonrpc (plan: transport envelopes) | keep for now: FV uses the memory transport; the network transport (M2) takes craft-jsonrpc |
| `pipeline`, `commands`, `client`, `engine` | none | keep: our workflow model and command registry |
| `cli` | craft-mcp, craft-mcp-server, craft-jpeg | uses |
| `gpu` | craft-gpu, craft-gpu-device, craft-gpu-wgpu | open: pxc-xxc's SP-00 (pxc-0ru) builds the GPU base on them |

## The methods and the formats (layers 0 to 2, dev)

| Our crate | Shared crate | Verdict |
| --- | --- | --- |
| `types`, `camera`, `geometry`, `ba`, `sfm`, `match`, `features`, `mvs`, `fusion`, `pointcloud`, `surface`, `frame`, `raster`, `texture` | none | keep: photogrammetry methods (the plan's own code) |
| `visibility` (face index, rays) | craft-mesh-ops `Bvh` | keep: `Bvh` is `f32`; the index works in the `f64` internal frame with the plan's tie rules (dense §5.13) |
| `meshproc` (quadric decimation, intersections) | craft-mesh-ops (normals, welding) | keep: the decimation is ours (dense §5.12); `vertex_normals` in `formats` is the export's area rule |
| `image` (decode) | craft-jpeg; craft-tiff, craft-image-codecs | uses craft-jpeg; TIFF and PNG input come with their packages through craft-tiff and craft-image-codecs |
| `meta` (Exif) | craft-metadata, craft-tiff | uses |
| `formats`: PNG, JPEG, TIFF encoders | craft-png, craft-jpeg, craft-tiff | uses |
| `formats`: COLMAP text model | craft-colmap (`crates/shared/colmap`, offered to craft-libs) | uses |
| `formats`: surface writers PLY, OBJ, glTF, GLB | craft-mesh (OBJ and GLB writers, readers of all four) | keep the writers: craft-mesh has no PLY writer and no `.gltf` with an external buffer, and its OBJ writer has no digits setting (our `precision` setting, formats §7.5). The export's own precision check re-reads the bytes by the plan's layout (keep); craft-mesh's readers are the independent readers of the tests (pxc-8t7; PLY is read by a spec-only reader in the tests, pxc-a75x) |
| `formats`: point PLY | craft-mesh (PLY reader only) | keep |
| `synth` (CPU render of the synthetic scenes) | craft-raster3d | keep: exact truth needs the analytic scene, not a shaded raster |
| `eval` | craft-render-parity (image comparison), craft-testkit | keep for now; render-parity is for photo renders, not geometry |
