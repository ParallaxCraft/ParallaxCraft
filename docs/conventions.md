# Conventions

This document is the single source for the conventions of ParallaxCraft (`plans/plan.md` §3.8).
Each conversion at a boundary has a test with a scene that has no symmetry. Code that does not
follow this document is wrong, also when its results look right.

## Frames and geometry

| Item | Convention | Where it is tested |
| --- | --- | --- |
| Number type | All coordinates and transforms are `f64`. | |
| Scene frames | Two right-handed frames for each component: the internal frame (all geometry is stored in it) and the world frame (the world side of the block-to-world similarity). The world frame is the model frame while it has no scale. | |
| Units | Stored geometry is in block units. A length in metres is made only through the transform. A value with no known scale is never labelled as metres. Radians in code. | |
| Camera frame | x to the right, y down, z forward (the viewing direction). | `parallaxcraft-camera`: `conventions_survive_every_boundary` |
| Camera pose | The transform from the scene to the camera: `x_camera = R · x_scene + t`. The rotation is a unit quaternion (w, x, y, z), written `q = [w, x, y, z]`; the translation is `t = [x, y, z]`. The camera centre is derived: `C = −Rᵀ t`. | `parallaxcraft-camera`: `conventions_survive_every_boundary` |
| Similarity | `x_world = s · R · x_internal + t`, with `s > 0`. Written `{ s, q, t }`. | |
| Back-projection | A unit ray with its origin, never a vector scaled to z = 1. A ray at or past 90° from the axis has no frame projection; it has a fisheye projection when it is inside the checked disc. | `parallaxcraft-camera`: `distortion_roundtrip_is_identity` |
| Projection results | Three results: a pixel in the raster, a valid projection outside the raster, or no valid projection (behind the camera for the frame model, outside the valid region, at the camera centre, not finite). |
| Field angle and visibility | The field angle of a point is `atan2(√(X² + Y²), Z)`, never a value from X/Z and Y/Z. A point is in front of the camera when its distance along the unit ray of its observation is positive; for the fisheye model this holds past 90°. | `parallaxcraft-camera`: `conventions_survive_every_boundary` (fisheye case) |
| Virtual views | Six faces on the signed axes of the camera frame, in the order +z, +x, −x, +y, −y, −z, each with a fixed right-handed view frame (`camera::ViewFace::rotation`); a view keeps the physical image id, and views of one image never count as independent support. | `parallaxcraft-camera`: `conventions_survive_every_boundary`, `virtual_views_keep_detail_and_stay_in_budget` | `parallaxcraft-camera`: `distortion_roundtrip_is_identity` |

## Pixels and images

| Item | Convention |
| --- | --- |
| Pixel position | x to the right, y down. The centre of the first pixel is (0, 0). The raster is `[−0.5, w − 0.5) × [−0.5, h − 0.5)`. |
| Principal point | `(w/2 − 0.5 + cx, h/2 − 0.5 + cy)`: `cx` and `cy` are offsets from the image centre, in pixels. |
| Image orientation | All processing uses the pixel grid as stored in the file. The Exif orientation is stored and used only for display. One camera held upright and level keeps one sensor and one calibration. |
| Pyramid levels | Level L has the scale `s = 2^L`. A pixel `(x, y)` at level L is at `((x + 0.5) · s − 0.5, (y + 0.5) · s − 0.5)` in the full image. The linear terms in pixels (`f`, `b1`, `b2`) are divided by `s`. The level principal point is `((px + 0.5)/s − 0.5, …)`, so `cx_L = cx/s + (w/s − w_L)/2` (the same for y). Terms with no unit do not change. |

## The frame camera model (13 terms)

Distortion acts in normalised camera coordinates `(x, y) = (X/Z, Y/Z)`, with `r² = x² + y²`:

```text
radial   L  = 1 + k1·r² + k2·r⁴ + k3·r⁶ + k4·r⁸
x'       = x·L + (p1·(r² + 2x²) + 2·p2·x·y) · (1 + p3·r² + p4·r⁴)
y'       = y·L + (p2·(r² + 2y²) + 2·p1·x·y) · (1 + p3·r² + p4·r⁴)
u        = w/2 − 0.5 + cx + x'·(f + b1) + y'·b2
v        = h/2 − 0.5 + cy + y'·f
```

`p1` pairs with x. `f`, `cx`, `cy`, `b1`, and `b2` are in pixels; the other terms have no unit.
The default free set is `f, cx, cy, k1, k2, k3, p1, p2`; `k4, p3, p4, b1, b2` are fixed by
default. Each calibration has a checked valid radius (the disc where `r·L(r)` grows, the
Jacobian determinant stays positive and the image of the edge does not cross itself, all proved
by bounds over cells, not samples); outside it there is no projection.

## The fisheye camera model (model id `fisheye`)

Kannala and Brandt, equidistant with a polynomial on the field angle. For a point `(X, Y, Z)`:

```text
θ        = atan2(√(X² + Y²), Z)                  (0 to π)
(x, y)   = θ · (X, Y) / √(X² + Y²)               ((0, 0) on the forward axis)
```

then the steps of the frame model with `r² = θ²` and `p3 = p4 = 0`, so the image radius is
`θ·(1 + k1·θ² + k2·θ⁴ + k3·θ⁶ + k4·θ⁸)` in model units. Terms: `f, cx, cy, k1 to k4, p1, p2, b1,
b2` (a calibration that sets `p3` or `p4` is refused) and a stated maximum field angle in (0, π),
default 120°. The rear axis (θ = π) is always outside the domain. The default free set is
`f, cx, cy, k1, k2, k3, p1, p2`; `k4, b1, b2` are fixed by default. The checked valid radius is
in θ.

## Values in files and messages

| Item | Convention |
| --- | --- |
| Ids | 64-bit persistent ids for images, sensors, markers, components, and frames; an id is never used again. In JSON and TOML they are decimal strings (they can pass 2^53). Feature and track ids are local to their artifact. A component or frame that a job makes has a content-local id (`u32`); the publication record maps it to a persistent id. |
| Counts and offsets | 64-bit in files and in the protocol; decimal strings in JSON and TOML when they can pass 2^53. |
| Decimal strings | Digits only, no sign, no leading zero (except `"0"`). Other forms are refused. |
| Hashes | BLAKE3, 256 bits, 64 lower-case hex digits. Upper case is refused. |
| Canonical JSON | RFC 8785: members sorted by UTF-16 code units, ECMAScript number form, minimal escapes, no white space. Numbers that are not finite, and integers above 2^53, are refused. Defaults are written out. Task parameters and canonical content are hashed in this form. |
| Time | UTC in files. Intervals on one computer use its monotonic clock. |
| File names | UTF-8 NFC for names that the app makes. A source keeps its exact path in the form of its platform; a Unix path that is not UTF-8 is written as its bytes in hex (`unix_bytes_hex`). |
| Text formats | TOML for project records and manifests (`docs/project-format.md`); canonical JSON inside artifacts that are hashed (`docs/artifact-format.md`). |

## Fixed values

The values that MVP-00 fixed, with the constant that holds each. A change of one is a change of
this document. The formats' own values (sizes, magic words, versions) are in
`docs/artifact-format.md` and `docs/project-format.md`.

| Value | Constant | Meaning |
| --- | --- | --- |
| 1e-3 | `camera::RADIAL_DERIVATIVE_MARGIN` | The lowest accepted derivative of `r·L(r)` inside the valid disc. |
| 1e-3 | `camera::DETERMINANT_MARGIN` | The lowest accepted Jacobian determinant of the forward mapping inside the valid disc. |
| 0.01 | `camera::RADIUS_STEP` | The step of the valid radius search, in model units (r, or θ in radians). |
| 360 | `camera::RING_SAMPLES` | Segments of the image of the disc edge before refinement. |
| 2880 | `camera::MAX_RING_SAMPLES` | The most segments of the edge image after refinement. |
| 64 | `camera::ANNULUS_CELLS` | Angular cells of each annulus of the radius search before subdivision. |
| 2 000 000 | `camera::REGION_WORK_LIMIT` | Cell and segment bounds of one region search; a part not decided is "validity not established". |
| 1e6 | `camera::AFFINE_CONDITION_LIMIT` | The largest condition number of the affine map `[[f + b1, b2], [0, f]]`. |
| 120° | `camera::FISHEYE_DEFAULT_MAX_FIELD_ANGLE` | The maximum field angle of a fisheye calibration that states none. |
| 8, 9 | `camera::SUBDIVISION_ROUNDS`, `camera::SUBDIVISION_GRID` | Rounds and grid side of the subdivision fallback of back-projection. |
| 60°, 80° | `camera::views::ONE_VIEW_MAX_ANGLE`, `camera::views::MAX_VIEW_ANGLE` | All usable rays within 60° of the axis get one view; no view reaches past 80° from its axis. |
| 1.02, 33 | `camera::views::FOCAL_SAFETY`, `camera::views::VIEW_GRID_SAMPLES` | The factor on the sampled stretch in a view's focal length, and the grid side of its check. |
| 16 | `camera::views::MAX_TILES_PER_SIDE` | The most tiles per side of a split view. |
| 2 px | `camera::COVER_MARGIN_PX` | The margin by which the image of the valid disc must cover the image area. |
| 10 | `camera::FRAME_MAX_RADIUS` | The domain limit of the frame model's radius search (tan 84.3°). |
| 1e-12 | `camera::BACK_PROJECT_TOLERANCE` | The residual, in model units, at which back-projection has converged. |
| 100 | `camera::BACK_PROJECT_MAX_ITERATIONS` | The step limit of back-projection from one start. |
| 3 | `jobs::RETRY_LIMIT` | Error ends of one variant in one budget generation before a task ends by its rule (split, skip, or pause). |
| 3 | `jobs::NODE_SIDE_LIMIT` | Node-side resource ends of one variant in one budget generation (the first run and 2 more). |
| 5 | `jobs::LOST_LIMIT` | Lost attempts of one logical task in one budget generation before the job pauses. |
| 64 | `pipeline::stages::c01_ingest::BATCH` | Files per ingest read task. |
| 32 | `pipeline::stages::c01_ingest::MAX_DEPTH` | The folder depth of the ingest walk; deeper is the error `walk_limit`, never a smaller image set. |
| 200 000 | `pipeline::stages::c01_ingest::MAX_ENTRIES` | Entries of one ingest walk; more is the error `walk_limit`. |
| 1 GiB | `pipeline::stages::c01_ingest::MAX_FILE_BYTES` | The largest source file that ingest reads. |
| `jpg`, `jpeg` | `pipeline::stages::c01_ingest::IMAGE_EXTENSIONS` | The file extensions that the MVP ingest reads (case ignored). Hidden files (a name that starts with `.`) and links are not read. |
| 1 | `proto::RUNNER_PROTOCOL` | The version of the worker–runner protocol: one JSON object per line on the runner's standard input and output. |
| 16 MiB | `proto::MAX_LINE` | The longest line of a runner's answer. The line of a task has no fixed limit: the runner reads it within `store::READ_BUDGET`. |
| crate name and version | `worker::BUILD` | The build a runner must report in its handshake; another build is not given tasks. |
| 1 | `pipeline::workflow::PIPELINE_FILE_VERSION` | The version of the pipeline file. |
| 1 to 255 | `types::ConfidenceThreshold::{MIN, MAX}` | The saved confidence threshold: a minimum support count, a whole number. 0 and 256 are refused before any edit. A point at the value is kept. |
| 3 | `types::ConfidenceThreshold::DEFAULT` | The threshold of a project that has none saved: a point that three physical images support. Ours; to be tested on the synthetic scenes of M4. |
| `dense.confidence_threshold` | `types::CONFIDENCE_THRESHOLD_KEY` | The name of the saved threshold in the settings of block 1 of a revision (canonical decimal text). |
| 10 000 | `pointcloud::page::MAX_PAGE` | The most points in one page of a cloud query. |

The values of the evaluator and the generator (dev crates, MVP-00e). A change of one is a change
of the evaluator or generator version.

| Value | Constant | Meaning |
| --- | --- | --- |
| `parallaxcraft-eval/1` | `eval::EVALUATOR_VERSION` | Written into every result record; a changed measure, alignment, or truth reader changes it. |
| 1e-9 | `eval::truth` `ROTATION_TOLERANCE` | The largest ‖RᵀR − I‖ and \|det R − 1\| of a truth rotation that the readers accept. |
| −0.5 px | `eval::truth` `PIXEL_SHIFT` | From the frozen fixtures' pixels (0 at the corner of the first pixel) to ours. |
| 1e-9 | `eval::align::SPREAD_EPSILON` | Result centres whose spread is below this share of their size cannot fix a scale. |
| `parallaxcraft-synth/1` | `synth::GENERATOR_VERSION` | Written into each generator manifest. |
| 0.005 mm | `synth::exif::PIXEL_PITCH_MM` | The pixel pitch of the synthetic sensor: Exif focal length and focal-plane resolution. |
| 92 | `synth::JPEG_QUALITY` | The JPEG quality of generated photos (baseline, 4:4:4). |
| `PXCDEPTH` | `synth::render::Render::depth_file` | A depth map file: magic, width and height (u32 LE), then z along the camera axis (f32 LE) row by row, NaN with no surface. |
