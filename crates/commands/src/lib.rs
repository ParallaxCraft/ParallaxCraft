#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The command registry and the one definition of command and result types
//! (plans/fv/platform.md §3.3 row `parallaxcraft-commands`; app subplan §3.5; plans/plan.md
//! §3.5 "Results are structured").
//!
//! [`COMMANDS`] lists the commands; the CLI takes its subcommands from it.
//! No stub stage is a registered command (D12.2): a stage package adds its entry when its
//! method is there. [`CommandResult`] is the result object that the GUI, the CLI, and MCP show.

use std::collections::BTreeMap;
use std::path::PathBuf;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub mod enabled;
pub mod estimate;
pub mod moves;
pub mod review;
pub mod speed;
pub mod view;

/// A registered command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommandInfo {
    /// The command id (`pipeline.run`).
    pub id: &'static str,
    /// The CLI subcommand path.
    pub cli: &'static [&'static str],
    pub summary: &'static str,
    /// It changes the project (needs write authority; `unsupported` in a read-only process).
    pub edits: bool,
}

/// Every command, one entry each (a stage package adds its own entry).
pub static COMMANDS: &[CommandInfo] = &[
    CommandInfo {
        id: "project.create",
        cli: &["project", "create"],
        summary: "Make a new project",
        edits: true,
    },
    CommandInfo {
        id: "project.open",
        cli: &["project", "open"],
        summary: "Open a project and show its state",
        edits: false,
    },
    CommandInfo {
        id: "images.add",
        cli: &["images", "add"],
        summary: "Add a folder of photos to the block",
        edits: true,
    },
    CommandInfo {
        id: "images.relink",
        cli: &["images", "relink"],
        summary: "Locate moved photos: find them in a folder by their content and point the project at them",
        edits: true,
    },
    CommandInfo {
        id: "images.use_changed",
        cli: &["images", "use-changed"],
        summary: "Use the changed photos: accept the other bytes now at the path of photos marked 'source changed'; the next run computes again what came from them",
        edits: true,
    },
    CommandInfo {
        id: "images.ingest",
        cli: &["images", "ingest"],
        summary: "Read the photos of the source folders into the image inventory",
        edits: true,
    },
    CommandInfo {
        id: "images.quality",
        cli: &["images", "quality"],
        summary: "Measure the sharpness and the blur width of the photos for the review (the optional image quality step; no other step needs it)",
        edits: true,
    },
    CommandInfo {
        id: "images.exclude",
        cli: &["images", "exclude"],
        summary: "Exclude images from the steps after ingest, by label or below a sharpness score (which the image quality step measures); they keep their features",
        edits: true,
    },
    CommandInfo {
        id: "images.include",
        cli: &["images", "include"],
        summary: "Include excluded images again, by label or all of them",
        edits: true,
    },
    CommandInfo {
        id: "images.masks",
        cli: &["images", "masks"],
        summary: "Import masks: a folder of mask files, one per photo by a name pattern with {filename} (valid above 128, in the stored pixel frame); or clear them",
        edits: true,
    },
    CommandInfo {
        id: "sensors.split",
        cli: &["sensors", "split"],
        summary: "Split a sensor by folder, by a key field, or by a list of images; each new sensor starts with its start values and term states",
        edits: true,
    },
    CommandInfo {
        id: "sensors.merge",
        cli: &["sensors", "merge"],
        summary: "Merge sensors into one; refused for another camera model or image size",
        edits: true,
    },
    CommandInfo {
        id: "sensors.assign",
        cli: &["sensors", "assign"],
        summary: "Assign images to a sensor; refused for another image size or camera model",
        edits: true,
    },
    CommandInfo {
        id: "sensors.set",
        cli: &["sensors", "set"],
        summary: "Set the camera model, start values, term states (fixed or free), pixel size, or lens preset of a sensor",
        edits: true,
    },
    CommandInfo {
        id: "images.match",
        cli: &["images", "match"],
        summary: "Find features, match all pairs of images, and build the tie points (detection size, feature limit, tie-point minimum per image)",
        edits: true,
    },
    CommandInfo {
        id: "images.orient",
        cli: &["images", "orient"],
        summary: "Orient the images: camera poses, calibration, and tie points from the matches",
        edits: true,
    },
    CommandInfo {
        id: "model_frame.set",
        cli: &["model-frame", "set"],
        summary: "Set the model frame from the work volume of a component of the orientation: the box axes become X, Y, and Z, up is the box's third axis (the saved box of the user, else the automatic one)",
        edits: true,
    },
    CommandInfo {
        id: "model_frame.orient",
        cli: &["model-frame", "orient"],
        summary: "Set the model frame of a component by hand: a turn of the frame of its work volume box (a quaternion, or angles about X, Y and Z in degrees), or reset to the box's frame; saved in the project, it holds on every model frame step until reset, moves the world coordinates only, and makes the orthomosaics out of date",
        edits: true,
    },
    CommandInfo {
        id: "work_volume.set",
        cli: &["work-volume", "set"],
        summary: "Give the work volume of a component by numbers: centre, side lengths, and rotation in its world frame; it never changes the model frame",
        edits: true,
    },
    CommandInfo {
        id: "cameras.export",
        cli: &["cameras", "export"],
        summary: "Export the oriented cameras of a component in the model frame: camera JSON, and COLMAP text when the camera model maps exactly",
        edits: true,
    },
    CommandInfo {
        id: "depth_maps.build",
        cli: &["depth-maps", "build"],
        summary: "Build the depth maps of the oriented images in the model frame (size: full, 1/2, 1/4, 1/8, 1/16; filter strength; neighbour images per map)",
        edits: true,
    },
    CommandInfo {
        id: "orthomosaic.make",
        cli: &["orthomosaic", "make"],
        summary: "Make the plan-view orthomosaic of a surface in the model frame (pixel size: auto or model units, or a largest side in pixels; a plan region; the hole fill: holes, gaps or off; the top surface: front-facing or topmost)",
        edits: true,
    },
    CommandInfo {
        id: "dense_cloud.make",
        cli: &["dense-cloud", "make"],
        summary: "Make the dense cloud of a component from its depth maps (the dense cloud step)",
        edits: true,
    },
    CommandInfo {
        id: "points.export",
        cli: &["points", "export"],
        summary: "Export a dense cloud (the points at or above the saved threshold, with colour and confidence) or the tie points as a PLY or text file and a side file with the frame, to a new folder",
        edits: true,
    },
    CommandInfo {
        id: "orthomosaic.export",
        cli: &["orthomosaic", "export"],
        summary: "Export an orthomosaic as a PNG, JPEG, or TIFF (compression, tiles or strips, BigTIFF) with a mask file and a side file with the grid (and on request a smaller copy and a world file), to a new folder",
        edits: true,
    },
    CommandInfo {
        id: "surface.make",
        cli: &["surface", "make"],
        summary: "Make the surface of a component with a colour per vertex from its depth maps, or a height field from its dense cloud (the mesh step)",
        edits: true,
    },
    CommandInfo {
        id: "surface.decimate",
        cli: &["surface", "decimate"],
        summary: "Make a second surface with at most a face budget of faces and new vertex colours from a surface (the decimation step); the full surface is kept",
        edits: true,
    },
    CommandInfo {
        id: "surface.export",
        cli: &["surface", "export"],
        summary: "Export a surface with vertex colours as a PLY, OBJ, glTF, or GLB file with a side file, to a new folder (normals, colours, confidence each on or off; digits of a text format; a glTF has an assumed scale, for viewing only)",
        edits: true,
    },
    CommandInfo {
        id: "pipeline.run",
        cli: &["pipeline", "run"],
        summary: "Run a pipeline file",
        edits: true,
    },
    CommandInfo {
        id: "estimate",
        cli: &["estimate"],
        summary: "Estimate a pipeline file or a job command before it runs: tasks, cache hits, time, disk space, memory, and what is missing; it changes nothing",
        edits: false,
    },
    CommandInfo {
        id: "doctor",
        cli: &["doctor"],
        summary: "Check this workstation: GPUs and kernels, the project, data and scratch folders (local or network, free space, writable), the workstation record, and versions; optionally write a diagnostic bundle",
        edits: false,
    },
    CommandInfo {
        id: "job.again",
        cli: &["job", "again"],
        summary: "Show what the next run of a job's request would run again on the current project, and why; it changes nothing",
        edits: false,
    },
    CommandInfo {
        id: "job.status",
        cli: &["job", "status"],
        summary: "Show a job and its result",
        edits: false,
    },
    CommandInfo { id: "job.cancel", cli: &["job", "cancel"], summary: "Cancel a job", edits: true },
    CommandInfo {
        id: "job.pause",
        cli: &["job", "pause"],
        summary: "Pause a job: the work that runs ends, and the job can continue later",
        edits: true,
    },
    CommandInfo {
        id: "job.resume",
        cli: &["job", "resume"],
        summary: "Continue a paused job and run it until it ends or pauses again",
        edits: true,
    },
    CommandInfo {
        id: "images.list",
        cli: &["images", "list"],
        summary: "Show a page of the images of the image inventory",
        edits: false,
    },
    CommandInfo {
        id: "images.sensors",
        cli: &["images", "sensors"],
        summary: "Show the sensors of the image inventory: the start of each, its source, and why a sensor has no focal length",
        edits: false,
    },
    CommandInfo {
        id: "images.files",
        cli: &["images", "files"],
        summary: "Show a page of the file report of the image inventory: every listed file once, with its outcome or reason",
        edits: false,
    },
    CommandInfo {
        id: "images.thumbnail",
        cli: &["images", "thumbnail"],
        summary: "Give the thumbnail of an image (a JPEG in the display orientation)",
        edits: false,
    },
    CommandInfo {
        id: "orthomosaic.region",
        cli: &["orthomosaic", "region"],
        summary: "Show the grid of an orthomosaic and, when asked, one bounded region of a level: colours and pixel states",
        edits: false,
    },
    CommandInfo {
        id: "products.list",
        cli: &["products", "list"],
        summary: "Show the finished products of the block and the jobs of the project",
        edits: false,
    },
    CommandInfo {
        id: "products.pin",
        cli: &["products", "pin"],
        summary: "Pin a product so that no clean-up removes it, or take its pin away",
        edits: true,
    },
    CommandInfo {
        id: "products.make_current",
        cli: &["products", "make-current"],
        summary: "Make a product current for its kind (for example the full or the decimated surface), so that later steps read it",
        edits: true,
    },
    CommandInfo {
        id: "project.clean",
        cli: &["project", "clean"],
        summary: "Remove the stored data that nothing needs any more, and show the size it frees",
        edits: true,
    },
    CommandInfo {
        id: "threshold.save",
        cli: &["threshold", "save"],
        summary: "Save the confidence threshold: the minimum support count of a point",
        edits: true,
    },
    CommandInfo {
        id: "cloud.histogram",
        cli: &["cloud", "histogram"],
        summary: "Show the support-count histogram of a dense cloud and what a threshold keeps",
        edits: false,
    },
    CommandInfo {
        id: "cloud.points",
        cli: &["cloud", "points"],
        summary: "Show a page of the points of a dense cloud that a threshold keeps",
        edits: false,
    },
    CommandInfo {
        id: "cloud.levels",
        cli: &["cloud", "levels"],
        summary: "Show the octree of a dense cloud for the 3D view's levels of detail, or the points of one node",
        edits: false,
    },
    CommandInfo {
        id: "surface.mesh",
        cli: &["surface", "mesh"],
        summary: "Show a page of the faces of a surface with their vertex positions and colours",
        edits: false,
    },
    CommandInfo {
        id: "surface.tiles",
        cli: &["surface", "tiles"],
        summary: "Show the display tree of a surface for the 3D view's levels of detail, or the faces of one node",
        edits: false,
    },
    CommandInfo {
        id: "orientation.points",
        cli: &["orientation", "points"],
        summary: "Show the cameras and a page of the tie points of one component of an orientation",
        edits: false,
    },
    // The review of an orientation (M1-10, pxc-ruj0): the Review pane of the GUI.
    CommandInfo {
        id: "orientation.review",
        cli: &["orientation", "review"],
        summary: "Show the review of one component of an orientation: calibration per sensor, errors, the last solve",
        edits: false,
    },
    CommandInfo {
        id: "orientation.cameras",
        cli: &["orientation", "cameras"],
        summary: "Show a page of the camera error table of one component of an orientation, sorted by a column",
        edits: false,
    },
    CommandInfo {
        id: "orientation.quality",
        cli: &["orientation", "quality"],
        summary: "Show the histogram and percentiles of one tie-point value of a component of an orientation",
        edits: false,
    },
    CommandInfo {
        id: "work_volume.show",
        cli: &["work-volume", "show"],
        summary: "Show the work volume of a component of the orientation, and the axes of its model frame",
        edits: false,
    },
    // The view actions and reads (app subplan §3.5 "Each view action has a command"): the
    // MCP session keeps its own view; a CLI call takes the view state and returns the new one.
    CommandInfo {
        id: "view.show",
        cli: &["view", "show"],
        summary: "Show a product in a view (it does not become current)",
        edits: false,
    },
    CommandInfo {
        id: "view.hide",
        cli: &["view", "hide"],
        summary: "Stop showing a product in a view",
        edits: false,
    },
    CommandInfo {
        id: "view.camera",
        cli: &["view", "camera"],
        summary: "Set the camera of a view",
        edits: false,
    },
    CommandInfo {
        id: "view.orbit",
        cli: &["view", "orbit"],
        summary: "Turn the model of a view about its target by degrees",
        edits: false,
    },
    CommandInfo {
        id: "view.zoom",
        cli: &["view", "zoom"],
        summary: "Move the camera of a view toward its target",
        edits: false,
    },
    CommandInfo {
        id: "view.axis",
        cli: &["view", "axis"],
        summary: "Turn a view to a fixed axis view",
        edits: false,
    },
    CommandInfo {
        id: "view.fit",
        cli: &["view", "fit"],
        summary: "Frame the products a view draws",
        edits: false,
    },
    CommandInfo {
        id: "view.select",
        cli: &["view", "select"],
        summary: "Set the selection of a view",
        edits: false,
    },
    CommandInfo {
        id: "view.mode",
        cli: &["view", "mode"],
        summary: "Colour the points of a view by colour (dense clouds and tie points), confidence or height (dense clouds)",
        edits: false,
    },
    CommandInfo {
        id: "view.cut",
        cli: &["view", "cut"],
        summary: "Set or remove the section cut of a view",
        edits: false,
    },
    CommandInfo {
        id: "view.inside",
        cli: &["view", "inside"],
        summary: "Turn the inside view of a view on or off (the camera inside a closed shape)",
        edits: false,
    },
    CommandInfo {
        id: "view.state",
        cli: &["view", "state"],
        summary: "Show a view and what it draws of each product",
        edits: false,
    },
    CommandInfo {
        id: "view.render",
        cli: &["view", "render"],
        summary: "Render a view to a PNG image",
        edits: false,
    },
];

/// A command with its parameters. The tag of each variant is its registry id with `_` in place
/// of `.` (`pipeline_run`), the name of its MCP tool; the tool's input schema is the variant's
/// part of the generated schema ([`command_schema`]).
// A command is made once per request and moved a few times: the size of its largest variant (the
// step settings of the orthomosaic, flat for the tool's schema) costs nothing worth boxing them.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "command", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    ProjectCreate {
        path: PathBuf,
        request_id: String,
    },
    ProjectOpen {
        path: PathBuf,
    },
    /// The whole folder, or only `files` (relative paths in it).
    ImagesAdd {
        project: PathBuf,
        folder: PathBuf,
        #[serde(default)]
        files: Vec<String>,
        request_id: String,
    },
    /// Locates moved photos (plans/fv/platform.md §3.4 "Relink", D14.11): searches `folder` for
    /// the images named by label, or with none named for every image whose bytes are not at
    /// their recorded location, accepts a file only when its content hash is the stored one, and
    /// writes one revision that points the project at the found files. Nothing is computed
    /// again.
    ImagesRelink {
        project: PathBuf,
        folder: PathBuf,
        #[serde(default)]
        images: Vec<String>,
        request_id: String,
    },
    /// Uses the changed photos (plans/fv/app.md §2.10 W10; a setup edit): the images named by
    /// label, or with none named every image that the image list marks "source changed", take
    /// the bytes that the last ingest found at their path; every current product becomes out of
    /// date, and the next ingest reads exactly those bytes as the image's (same id and label).
    /// Other bytes there stay "source changed". A running or paused job keeps its pinned bytes.
    /// `expected_revision` is the revision the caller saw: an image list that changed since is
    /// a conflict. Estimated, it plans again the newest run with an ingest after the edit.
    ImagesUseChanged {
        project: PathBuf,
        #[serde(default)]
        images: Vec<String>,
        #[serde(default)]
        expected_revision: Option<String>,
        request_id: String,
    },
    /// Runs the ingest step (C1) on the source folders of the block: a job with one step.
    /// `xmp_calibration` (`on`, the default, or `off`): a full start calibration of the XMP (DJI
    /// DewarpData and the like) is a provisional start; `xmp_accuracy` (`off`, the default, or
    /// `on`): the position accuracy of the XMP is kept.
    ImagesIngest {
        project: PathBuf,
        #[serde(default)]
        xmp_calibration: Option<String>,
        #[serde(default)]
        xmp_accuracy: Option<String>,
        request_id: String,
    },
    /// Runs the optional image quality step on the current image inventory of the block: a job with
    /// one step. It measures the sharpness score and the blur width of every eligible photo, which
    /// `images.list` shows and `below_sharpness` of `images.exclude` compares. No other step reads
    /// them. A photo already measured is not measured again.
    ImagesQuality {
        project: PathBuf,
        request_id: String,
    },
    /// Imports masks (a setup edit): `folder` (absolute) holds one mask file per photo, named by
    /// `pattern` with the field `{filename}` (the photo's file name without its extension; default
    /// `{filename}_mask.png`). A mask is in the stored pixel frame of its photo, valid above 128
    /// (16-bit values rounded to 8 bits first; alpha by the same rule); a mask of another size is
    /// refused. `clear` removes the import. The next ingest reads them.
    ImagesMasks {
        project: PathBuf,
        #[serde(default)]
        folder: Option<PathBuf>,
        #[serde(default)]
        pattern: Option<String>,
        #[serde(default)]
        clear: bool,
        request_id: String,
    },
    /// Splits a sensor of the image inventory (a setup edit): `by` a folder (`folder`) or a key
    /// field (`lens_serial`, `focal_length_mm`, ...), or the images named in `images` to a new
    /// sensor. Each new sensor starts with the start values and term states of the sensor it
    /// was split from. The next ingest applies it; the orientation is out of date.
    SensorsSplit {
        project: PathBuf,
        sensor: String,
        #[serde(default)]
        by: Option<String>,
        #[serde(default)]
        images: Vec<String>,
        request_id: String,
    },
    /// Merges sensors into the sensor `into` (a setup edit), which keeps its start and term
    /// states; refused for another camera model or image size.
    SensorsMerge {
        project: PathBuf,
        sensors: Vec<String>,
        into: String,
        request_id: String,
    },
    /// Assigns images (labels) to a sensor (a setup edit); refused for another image size or
    /// camera model.
    SensorsAssign {
        project: PathBuf,
        images: Vec<String>,
        sensor: String,
        request_id: String,
    },
    /// Sets the user setup of a sensor (a setup edit; each given value changes it, `clear`
    /// starts from none): `model` (`frame` or `fisheye`), `values` (`term=value`; f, cx, cy, b1, b2 in pixels
    /// of the stored grid, the terms f, cx, cy, k1 to k4, p1 to p4, b1, b2), `fixed` and `free`
    /// (term names), `focal_mm` (with the pixel size), `pixel_mm` (`x,y` or one value),
    /// `lens_preset` with `lens_fov` (its name and diagonal field of view in degrees: a start
    /// when no metadata gives one). A value the user gives is free from it unless fixed.
    SensorsSet {
        project: PathBuf,
        sensor: String,
        #[serde(default)]
        clear: bool,
        #[serde(default)]
        model: Option<String>,
        #[serde(default)]
        values: Vec<String>,
        #[serde(default)]
        fixed: Vec<String>,
        #[serde(default)]
        free: Vec<String>,
        #[serde(default)]
        focal_mm: Option<String>,
        #[serde(default)]
        pixel_mm: Option<String>,
        #[serde(default)]
        lens_preset: Option<String>,
        #[serde(default)]
        lens_fov: Option<String>,
        request_id: String,
    },
    /// Excludes images of the block (a setup edit): the images named by label, and with
    /// `below_sharpness` also every eligible image of the current inventory whose sharpness
    /// score is below that value (a positive number in text; no default, the user picks it). The
    /// scores come from the image quality step (`images.quality`): refused when it has not run,
    /// and an image with no score is not compared, with a warning.
    /// The images stay in the inventory with their features; the match, depth, and orthomosaic
    /// steps leave them out.
    ImagesExclude {
        project: PathBuf,
        #[serde(default)]
        images: Vec<String>,
        #[serde(default)]
        below_sharpness: Option<String>,
        request_id: String,
    },
    /// Includes excluded images again (a setup edit): the images named by label, or with `all`
    /// every excluded image.
    ImagesInclude {
        project: PathBuf,
        #[serde(default)]
        images: Vec<String>,
        #[serde(default)]
        all: bool,
        request_id: String,
    },
    /// Runs the match step (C2) on the current image inventory of the block: a job with one
    /// step. `size` is the detection size (`2x`, an upscale, `full`, `1/2`, `1/4`, `1/8` of the photo side);
    /// `feature_limit` is `auto` or a whole number; `tie_point_limit` is the minimum of tie points
    /// per image (0 keeps all). An absent value has its default (`1/2`, `auto`, 4,000).
    /// `feature_limit_per_mpx` is the rate of `auto` in key points per megapixel (default 1,000;
    /// only with `auto`). `pair_selection` is `all`: every pair, `list`: only the pairs of
    /// `pairs_file`, an absolute path to a text file with one pair of image labels per line,
    /// `order`: a window in capture order per camera body, `position`: the nearest cameras by
    /// GNSS position, `similarity`: the most similar images by global descriptor, or `combined`
    /// (the default): the union of order, position and similarity. With a selective mode: `pair_neighbours` (the
    /// window, or the k nearest; default 48) and `pair_budget` (the most proposals of one image;
    /// default 64); with `similarity` and `combined`: `pair_rescue` (when the pairs leave the images
    /// in separate parts, or in parts joined by weak links alone, the most pairs to other parts that
    /// one image proposes; default 64, 0 for none); with `order` and `combined`: `pair_loop` (`open`, the default, or `closed`);
    /// with `combined`: the shares of the budget in percent, `pair_share_order`,
    /// `pair_share_position` (together below 100; similarity has the rest) and
    /// `pair_share_outside_window` (of similarity's share, for images outside the order window).
    /// `guided_matching` (`on`, the default, or `off`): a second matching pass in the band of
    /// each verified pair's geometry. `stationary_filter` (`on`, the default, or `off`): mark the
    /// tracks that stay at one image position. `local_contrast` (`off`, the default, or `on`):
    /// local contrast equalisation before detection. `mask_keypoints` and `mask_tie_points`
    /// (`off`, the default, or `on`): the imported masks act in detection, and on the tie points.
    ImagesMatch {
        project: PathBuf,
        #[serde(default)]
        size: Option<String>,
        #[serde(default)]
        feature_limit: Option<String>,
        #[serde(default)]
        tie_point_limit: Option<u64>,
        #[serde(default)]
        feature_limit_per_mpx: Option<u64>,
        #[serde(default)]
        pair_selection: Option<String>,
        #[serde(default)]
        pairs_file: Option<PathBuf>,
        #[serde(default)]
        pair_neighbours: Option<u64>,
        #[serde(default)]
        pair_loop: Option<String>,
        #[serde(default)]
        pair_budget: Option<u64>,
        #[serde(default)]
        pair_rescue: Option<u64>,
        #[serde(default)]
        pair_share_order: Option<u64>,
        #[serde(default)]
        pair_share_position: Option<u64>,
        #[serde(default)]
        pair_share_outside_window: Option<u64>,
        #[serde(default)]
        guided_matching: Option<Switch>,
        #[serde(default)]
        stationary_filter: Option<Switch>,
        #[serde(default)]
        local_contrast: Option<Switch>,
        #[serde(default)]
        mask_keypoints: Option<Switch>,
        #[serde(default)]
        mask_tie_points: Option<Switch>,
        request_id: String,
    },
    /// Runs the orient step (C3) on the current image inventory and matches of the block: a job
    /// with one step.
    /// The settings are those of the C3 step schema in canonical text: `terms` the calibration
    /// terms to adjust for every sensor (words joined by commas, `none` for none; absent: each
    /// sensor keeps its saved states), `auto_terms` (`on`, `off`), `min_track_length` (2 to
    /// 1000), `principal_point` (`sensor`, `photo`), `focal_length` (`sensor`, `photo`),
    /// `focal_length_prior` (percent of the sensor's f), `start` (`new`; `continue`: orient the
    /// images that the current orientation has no pose for on it, the base), `base` (under
    /// `continue`: `keep` holds the base's cameras, calibrations and points, `adjust` adjusts
    /// every image from them), `partition` (`auto`, `on`, `off`), `submodel_size` (`auto` or a
    /// count of images), `global_adjustment` (`on`, `off`: the sub-model review mode). Absent
    /// values take the step defaults.
    ImagesOrient {
        project: PathBuf,
        #[serde(default)]
        terms: Option<String>,
        #[serde(default)]
        auto_terms: Option<String>,
        #[serde(default)]
        min_track_length: Option<u32>,
        #[serde(default)]
        principal_point: Option<String>,
        #[serde(default)]
        focal_length: Option<String>,
        #[serde(default)]
        focal_length_prior: Option<String>,
        #[serde(default)]
        start: Option<String>,
        #[serde(default)]
        base: Option<String>,
        #[serde(default)]
        partition: Option<String>,
        #[serde(default)]
        submodel_size: Option<String>,
        #[serde(default)]
        global_adjustment: Option<String>,
        request_id: String,
    },
    /// Runs the C4 step alone on the current orientation of the block: a job with one step that
    /// sets the model frame from the work volume of a component. `component` is the local id of
    /// the component; with none the largest one (most oriented photos, the lowest id on a
    /// tie), and the result lists the others with their photos. `expected_revision` is the revision the caller saw: an orientation
    /// that changed since is a conflict. The box is the saved box of `work_volume.set` for this
    /// orientation, else the automatic one. `box_points` is what the automatic box holds: `most`
    /// (the default: all tie points but the few far ones) or `all`; `work_volume.show` says how
    /// many lie outside. `up` is where the automatic box's up comes from: `gravity` (the default:
    /// the direction of gravity that the photos stored, else the ground plane, else the points),
    /// `plane` (the ground plane, else the points), or `points` (the axis of least spread).
    ModelFrameSet {
        project: PathBuf,
        #[serde(default)]
        component: Option<u32>,
        #[serde(default)]
        box_points: Option<String>,
        #[serde(default)]
        up: Option<String>,
        #[serde(default)]
        expected_revision: Option<String>,
        request_id: String,
    },
    /// Sets the model frame of a component by hand (pxc-gx1b): `rotation` turns the frame of the
    /// component's work volume box into the model frame wanted, as `w,x,y,z` or as three angles
    /// `x,y,z` in degrees about X, then Y, then Z (the model turns by it in the frame of the
    /// box); `reset` goes back to the frame of the box (give one of the two). It is a setup edit
    /// saved in the project, and holds on every model frame step until it is reset. It is a part
    /// of the transform to the world: it moves the world coordinates only and computes nothing
    /// again; the steps that work along the model frame (the orthomosaic, the exports) take it,
    /// and the current orthomosaics become out of date. Refused when the model frame is not set
    /// for the component (`model_frame.set` first); a change of the orientation or of the model
    /// frame after `expected_revision` is a conflict.
    ModelFrameOrient {
        project: PathBuf,
        #[serde(default)]
        component: Option<u32>,
        #[serde(default)]
        rotation: Option<String>,
        #[serde(default)]
        reset: bool,
        #[serde(default)]
        expected_revision: Option<String>,
        request_id: String,
    },
    /// Saves the work volume of a component by numbers (a setup edit), in the world frame of the
    /// component at `expected_revision`: `centre` is `x,y,z`, `extents` the three side lengths
    /// `lx,ly,lz` along the box axes (positive), and `rotation` the unit quaternion
    /// `w,x,y,z` of the box in the world frame (default `1,0,0,0`: the box axes are the world
    /// axes). The numbers are text because the type has no `Eq`. The component must be in the
    /// current orientation; a change of the orientation or of the model frame after
    /// `expected_revision` is a conflict. It does not change the model frame: run `model_frame.set`
    /// for that. A saved box belongs to the orientation it was set on: after a new orientation
    /// it is not used, and the result of the C4 step says that it must be placed again.
    WorkVolumeSet {
        project: PathBuf,
        component: u32,
        centre: String,
        extents: String,
        #[serde(default)]
        rotation: Option<String>,
        #[serde(default)]
        expected_revision: Option<String>,
        request_id: String,
    },
    /// Runs the depth step (C5) alone: a job with one step that reads the current image
    /// inventory, the current orientation, and the model frame of the block (refused when the
    /// block has no orientation or no model frame). The other fields are the step parameters of
    /// C5, checked by their specs; one not given is the stage's default: `size` is `full`, `1/2`
    /// (the default), `1/4`, `1/8`, or `1/16` of the photo side; `filter` is the strength of
    /// small-region removal (`off`, `keep_detail` (the default), `balanced`, `remove_more`);
    /// `neighbours` is the neighbour images per depth map, 1 to 16 (default 16); `method` is the
    /// depth method, `propagation` (the default: a few hypotheses per pixel, spread from its
    /// neighbours) or `sweep` (every depth tested); `passes` multiplies the propagation's
    /// passes per level, 1 to 8 (default 1); `variant` is the estimation: `a` (the default: one
    /// estimation, then the filter) or `a_b` (a second estimation that also checks each depth
    /// against the neighbours' maps, about twice the time; needs the propagation); `masks` is
    /// whether the imported masks and image circles act (`on`, the default: a masked pixel gets
    /// no depth and gives no support) or not (`off`).
    /// `expected_revision` is the revision the caller saw: an orientation or a model frame that
    /// changed since is a conflict.
    DepthMapsBuild {
        project: PathBuf,
        #[serde(default)]
        size: Option<String>,
        #[serde(default)]
        filter: Option<String>,
        #[serde(default)]
        neighbours: Option<u64>,
        #[serde(default)]
        method: Option<String>,
        #[serde(default)]
        passes: Option<u64>,
        #[serde(default)]
        variant: Option<String>,
        #[serde(default)]
        masks: Option<String>,
        #[serde(default)]
        expected_revision: Option<String>,
        request_id: String,
    },
    /// Runs the orthomosaic step (C10) alone: a job with one step that reads the current image
    /// inventory, the model frame, and one current surface of the block. `surface` is `full`
    /// (the mesh of C8) or `decimated` (C9); absent, the decimated surface when the block has
    /// one, else the full one. `pixel_size` is `auto` (the default) or a positive number in
    /// model units; `long_side` (at least 2) sets the largest side in pixels instead of a numeric
    /// pixel size; `region` (`min_x,min_y,max_x,max_y` in model units) clips the raster to a
    /// plan rectangle (default: the whole work volume); `fill` is which enclosed holes the fill
    /// closes: `holes` (the default: surface gaps, occlusion and no valid image), `gaps` (surface
    /// gaps only, each with the plane and camera checks) or `off`; `blend` is `pyramid` (the
    /// default: the photos' colours mixed across the seams by a pyramid) or `off` (each pixel
    /// from one photo alone); `seams` is `score` (the default: each pixel from its best photo by
    /// the score) or `content` (the seams moved where the photos agree), which alone takes
    /// `seam_scale` (`full`, `1/2`, `1/4` the default, `1/8`: the map the seams move on) and
    /// `seam_stay` (a number of at least 0, default 1: how strongly a pixel stays with its best
    /// photo), given as text; `top_surface` is `front_facing` (the highest face that faces up) or
    /// `topmost` (the highest face whatever its facing); `projection` is the side the raster is
    /// seen from: `top` (the default), `bottom`, `front`, `back`, `left` or `right` of the model
    /// frame, or `view`, whose `view` is the rotation `w,x,y,z` with the view's right, up and
    /// backward directions in the model frame as the columns of its matrix (the GUI gives its
    /// 3D view's). `colour_enhancement` is `off` (the default) or `on`: the colour enhancement of
    /// the raster, with its strengths `enhancement_contrast` (0 to 1), `enhancement_brightness`
    /// (`auto`, `keep`, or the lightness of the median from 0.2 to 0.8), `enhancement_shadows`
    /// (0 to 1) and `enhancement_saturation` (0 to 1), given as text; only `on` takes them.
    /// `ghosting_filter` is `off` (the default) or `on`: samples that disagree with most of the
    /// best photos (a car or a person in only some photos) are left out of the seams and the
    /// blend, with `ghosting_size` (`full`, `1/2`, `1/4` the default, `1/8`: the size at which
    /// the photos are compared), `ghosting_tolerance` (0.01 to 5, default 0.15) and
    /// `ghosting_views` (the photos that vote, at least 3, default 5); only `on` takes them.
    OrthomosaicMake {
        project: PathBuf,
        #[serde(default)]
        surface: Option<String>,
        #[serde(default)]
        pixel_size: Option<String>,
        #[serde(default)]
        long_side: Option<u64>,
        #[serde(default)]
        region: Option<String>,
        #[serde(default)]
        fill: Option<String>,
        #[serde(default)]
        blend: Option<String>,
        #[serde(default)]
        seams: Option<String>,
        #[serde(default)]
        seam_scale: Option<String>,
        #[serde(default)]
        seam_stay: Option<String>,
        #[serde(default)]
        top_surface: Option<String>,
        #[serde(default)]
        projection: Option<String>,
        #[serde(default)]
        view: Option<String>,
        #[serde(default)]
        colour_enhancement: Option<String>,
        #[serde(default)]
        enhancement_contrast: Option<String>,
        #[serde(default)]
        enhancement_brightness: Option<String>,
        #[serde(default)]
        enhancement_shadows: Option<String>,
        #[serde(default)]
        enhancement_saturation: Option<String>,
        #[serde(default)]
        ghosting_filter: Option<String>,
        #[serde(default)]
        ghosting_size: Option<String>,
        #[serde(default)]
        ghosting_tolerance: Option<String>,
        #[serde(default)]
        ghosting_views: Option<String>,
        request_id: String,
    },
    /// Runs the dense cloud step (C6) on a depth product: `depth` names its header, else the one
    /// current depth product of the block. The parameters are the step parameters of C6
    /// (density in percent, partial input, the component, point colours `on` or `off`, the
    /// cap on the images that check a point), checked by their specs.
    DenseCloudMake {
        project: PathBuf,
        #[serde(default)]
        depth: Option<String>,
        #[serde(default)]
        density: Option<u64>,
        #[serde(default)]
        partial_input: bool,
        /// `on` (default) or `off`: off reads no photo and the cloud has no colour.
        #[serde(default)]
        colours: Option<String>,
        /// `none` (default: every image of a point checks it) or 1 to 255: the most images that
        /// check one point, those of the largest sample weight; the support count is at most it.
        #[serde(default)]
        max_check_images: Option<String>,
        #[serde(default)]
        component: Option<u32>,
        request_id: String,
    },
    /// Runs the point export step (C11) alone: a job with one step that exports a dense cloud
    /// (`cloud` names its header, else the one current dense cloud of the block) with the
    /// model frame of the block and the saved threshold, to the folder `output`. The stage
    /// stages the files; the engine publishes them (no replacement unless `replace`). The other
    /// fields are the step parameters of C11, checked by their specs; one not given is the
    /// stage's default.
    PointsExport {
        project: PathBuf,
        #[serde(default)]
        cloud: Option<String>,
        output: PathBuf,
        #[serde(default)]
        replace: bool,
        /// `ply` (the default) or `text` (one point a line; the side file names the columns).
        #[serde(default)]
        format: Option<String>,
        /// `binary` (the default) or `ascii`, for `ply` only.
        #[serde(default)]
        ply_encoding: Option<String>,
        /// `on` (the default: written when the cloud holds it) or `off`.
        #[serde(default)]
        normals: Option<String>,
        /// `on` (the default: written when the cloud holds it) or `off`.
        #[serde(default)]
        colours: Option<String>,
        /// `on` (the default) or `off`.
        #[serde(default)]
        confidence: Option<String>,
        /// `x,y,z` in file units, subtracted from every coordinate (default `0,0,0`).
        #[serde(default)]
        shift: Option<String>,
        /// `dense_cloud` (the default) or `tie_points`: the tie points of the orientation that
        /// the model frame of the block belongs to (`cloud` is then not given).
        #[serde(default)]
        source: Option<String>,
        request_id: String,
    },
    /// Runs the mesh step (C8) on a depth product: `depth` names its header, else the one
    /// current depth product of the block. The parameters are the step parameters of C8 (an
    /// explicit threshold that overrides the saved one, partial input, the vertex colours `on`
    /// or `off` (default `on`), the method `a` or `d`, the detail tolerance: how far the detail
    /// reduction may move the surface, RMS, as a share of the local sample size, or `none` for
    /// every extracted face; the component), checked by their specs. With `surface_type =
    /// height_field` it reads a dense cloud instead (`cloud` names its header, else the one
    /// current dense cloud of the block) and the block's model frame, with the cell rule
    /// (`robust`, `highest`) and the cell size (`auto` or a number in model units).
    SurfaceMake {
        project: PathBuf,
        #[serde(default)]
        depth: Option<String>,
        /// The dense cloud of a height field (its product header).
        #[serde(default)]
        cloud: Option<String>,
        /// `any` (the default) or `height_field`.
        #[serde(default)]
        surface_type: Option<String>,
        #[serde(default)]
        cell_rule: Option<String>,
        #[serde(default)]
        cell_size: Option<String>,
        #[serde(default)]
        threshold: Option<u64>,
        #[serde(default)]
        partial_input: bool,
        #[serde(default)]
        colours: Option<String>,
        #[serde(default)]
        method: Option<String>,
        #[serde(default)]
        detail_tolerance: Option<String>,
        /// `on` (the default) or `off`: method D joins its small pockets to the larger component
        /// beside them.
        #[serde(default)]
        specks: Option<String>,
        #[serde(default)]
        component: Option<u32>,
        request_id: String,
    },
    /// Runs the decimation step (C9) on a full surface: `surface` names its product header,
    /// else the one current surface of the block. `budget` is the face budget (required, 1 to
    /// 2^31). At or below the budget the step gives the surface back: no reduction was
    /// necessary. `method` is `tiled` (the default: tiles on every CPU slot, each to a share of
    /// the budget, then one ordered pass to it), `ordered` (one total order of collapses) or
    /// `parallel` (rounds of collapses that are each the cheapest in their neighbourhood, on
    /// every CPU slot); the same rules, other surfaces.
    SurfaceDecimate {
        project: PathBuf,
        #[serde(default)]
        surface: Option<String>,
        budget: u64,
        #[serde(default)]
        method: Option<String>,
        request_id: String,
    },
    /// Runs the raster export step (C13) alone: a job with one step that exports an orthomosaic
    /// (`orthomosaic` names its product header, else the one current orthomosaic of the block)
    /// with the model frame of the block, to the new folder `output`. The other fields are the
    /// step parameters of the raster export, checked by their specs before the project is
    /// opened (the defaults are ours, written in the parameter schema). The stage stages the
    /// files; the engine publishes them (no replacement unless `replace`).
    OrthomosaicExport {
        project: PathBuf,
        #[serde(default)]
        orthomosaic: Option<String>,
        output: PathBuf,
        #[serde(default)]
        replace: bool,
        /// `png`, `jpeg`, or `tiff`.
        #[serde(default)]
        format: Option<String>,
        /// 1 to 100, for `jpeg`, and for `tiff` with `tiff_compression` = `jpeg`.
        #[serde(default)]
        jpeg_quality: Option<u64>,
        /// `black` or `white`: the colour under no data.
        #[serde(default)]
        background: Option<String>,
        /// The long side of a smaller copy, in pixels (at least 1); none: no copy.
        #[serde(default)]
        copy_long_side: Option<u64>,
        /// `none` (the default), `lzw`, `deflate`, or `jpeg` (lossy, no alpha: the pixel states are
        /// in the mask file only), for `tiff` only.
        #[serde(default)]
        tiff_compression: Option<String>,
        /// `auto` (the default: tiled), `tiled`, or `strips`, for `tiff` only.
        #[serde(default)]
        tiff_layout: Option<String>,
        /// `auto` (the default: BigTIFF only when classic TIFF cannot hold the image) or `on`, for
        /// `tiff` only.
        #[serde(default)]
        bigtiff: Option<String>,
        /// `off` (the default) or `on`: a world file beside each image.
        #[serde(default)]
        world_file: Option<String>,
        request_id: String,
    },
    /// Runs the surface export step (C13) alone: a job with one step that exports a surface
    /// with vertex colours (`surface`: `full` (C8) or `decimated` (C9), else the decimated
    /// surface when the block has one) with the model frame of the block, to the new folder
    /// `output`. `gltf_scale` is required for `gltf` and `glb` (an assumed scale, for viewing
    /// only) and refused for the other formats.
    SurfaceExport {
        project: PathBuf,
        #[serde(default)]
        surface: Option<String>,
        output: PathBuf,
        #[serde(default)]
        replace: bool,
        /// `ply`, `obj`, `gltf`, or `glb` (the glTF scene in one file).
        #[serde(default)]
        format: Option<String>,
        /// `binary` or `ascii`, for `ply` only.
        #[serde(default)]
        ply_encoding: Option<String>,
        /// A positive number in text (`1`, `2.5`); the type has no `Eq`, so it is text.
        #[serde(default)]
        gltf_scale: Option<String>,
        /// `off` (the default) or `on`: vertex normals, computed from the faces when the surface
        /// holds none.
        #[serde(default)]
        normals: Option<String>,
        /// `on` (the default: written when the surface holds them) or `off`.
        #[serde(default)]
        colours: Option<String>,
        /// The support count of each vertex, the confidence of a surface: `on` (the default:
        /// written when the surface holds it) or `off`.
        #[serde(default)]
        confidence: Option<String>,
        /// Digits after the decimal point of a position, `auto` (the default: the digits that give
        /// the value back) or 0 to 17, for `obj` and ASCII `ply` only.
        #[serde(default)]
        precision: Option<String>,
        /// `x,y,z` in file units, subtracted from every position before the cast (default `0,0,0`).
        #[serde(default)]
        shift: Option<String>,
        request_id: String,
    },
    /// Runs the camera export step (C12) alone on the current image inventory, orientation,
    /// and model frame of the block: a new folder at `output` with the camera JSON and, when the
    /// camera model maps exactly, the COLMAP text model. The stage stages the files; the engine
    /// publishes them (no replacement unless `replace`). The other fields are the step
    /// parameters of C12, checked by their specs: `mode` (`original_photos`) has no default;
    /// `names` is `file` (default: COLMAP image names are relative to `image_root`, which then
    /// has no default) or `label` (the image labels; no `image_root`); `tie_points` is `on`
    /// (default) or `off` (the COLMAP model with no point and no observation); `shift` is `x,y,z`
    /// in file units (default `0,0,0`); `component` names a local id, else the component of
    /// the model frame (the largest by default). `settings` holds the others: `colmap_encoding` is `text` (default) or `binary`. `mode =
    /// undistorted_images` writes every oriented photo again as pinhole images (no `names`, no
    /// `image_root`), with its own settings: `principal_point` (`kept` | `centred`), `pixels`
    /// (`kept` | `square`), `views` (`cover` | `one_cropped`), `image_format` (`png` | `jpeg` |
    /// `tiff`) and `jpeg_quality` (1 to 100).
    CamerasExport {
        project: PathBuf,
        output: PathBuf,
        #[serde(default)]
        replace: bool,
        #[serde(default)]
        mode: Option<String>,
        #[serde(default)]
        names: Option<String>,
        #[serde(default)]
        image_root: Option<PathBuf>,
        #[serde(default)]
        tie_points: Option<String>,
        #[serde(default)]
        shift: Option<String>,
        #[serde(default)]
        component: Option<u32>,
        /// The other C12 settings by key, checked by their specs.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        settings: BTreeMap<String, String>,
        request_id: String,
    },
    /// Runs a workflow (a pipeline file, or its JSON form) to its end: the project, the setup
    /// edits, and one job.
    PipelineRun {
        workflow: WorkflowSource,
        request_id: String,
    },
    JobStatus {
        project: PathBuf,
        job: String,
    },
    JobCancel {
        project: PathBuf,
        job: String,
    },
    /// Pauses a job. In the process that runs it, the pause is given to the run; in another
    /// process it is written to the project. The answer comes when the pause is durable.
    JobPause {
        project: PathBuf,
        job: String,
    },
    /// Resumes a paused job and runs it in this process until it ends or pauses again.
    JobResume {
        project: PathBuf,
        job: String,
    },
    /// Pins a product (`product`: the id of its header, as `products.list` shows it): no
    /// clean-up removes it or what it needs. With `unpin` the pin is taken away.
    ProductsPin {
        project: PathBuf,
        product: String,
        #[serde(default)]
        unpin: bool,
    },
    /// Makes a product current for its kind (`product`: the id of its header, as `products.list`
    /// shows it): later steps that take the current product of the kind read it, and a job
    /// requested before this choice publishes its product of the kind as not current. An edit
    /// with the revision the caller saw (`expected_revision`): refused when the products of the
    /// kind changed since. `component`, when given, is the component the caller works on: a
    /// product of another component is refused. An out-of-date product is refused. Showing a
    /// product in a view never does this.
    ProductsMakeCurrent {
        project: PathBuf,
        product: String,
        expected_revision: String,
        #[serde(default)]
        component: Option<u32>,
        request_id: String,
    },
    /// Removes the stored data of the project that nothing needs any more: what no retained
    /// revision, unfinished job, open export, or pin reaches (plans/fv/jobs.md §4.5 "Lifetime and
    /// clean-up"). Matches and depth maps that a product holds stay. An unneeded artifact goes
    /// only when the grace period has passed since this program first listed it (`grace`: `0s`,
    /// `30m`, `24h`, `2d`; default `24h`); a released depth layer goes at once. With `dry_run` it
    /// removes nothing and shows what it would. The counts: `clean.removable` and
    /// `clean.removable_bytes` (what the scan found), `clean.removed` and `clean.freed_bytes`,
    /// `clean.waiting` and `clean.waiting_bytes` (in their grace period), `clean.kept`. A
    /// reference list that cannot be read removes nothing; the reason says which.
    ProjectClean {
        project: PathBuf,
        #[serde(default)]
        grace: Option<String>,
        #[serde(default)]
        dry_run: bool,
    },
    /// Saves the confidence threshold (C7). `value` is checked to be 1 to 255 before any edit.
    /// `max` is the optional upper bound (1 to 255, at least `value`) that the point export
    /// and the cloud view apply (never the surface); the two are saved as a whole, so a save
    /// without `max` clears a saved one.
    /// `expected_revision` is the revision the caller saw: a head that has moved is accepted
    /// when the saved value has not changed since, else the command is refused.
    #[serde(rename = "threshold_save")]
    ConfidenceThresholdSave {
        project: PathBuf,
        value: u64,
        #[serde(default)]
        max: Option<u64>,
        #[serde(default)]
        expected_revision: Option<String>,
        request_id: String,
    },
}

/// The workflow of a `pipeline.run`. A workflow that comes as text names the folder that its
/// relative paths are relative to; the current folder of the client is never used in its place
/// (app subplan §2.7). The same workflow from any source is the same request content.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "format", rename_all = "snake_case", deny_unknown_fields)]
pub enum WorkflowSource {
    /// A pipeline file, absolute: TOML, or the JSON form when its name ends in `.json`. Its
    /// relative paths are relative to its folder.
    File { path: PathBuf },
    /// The text of a pipeline file (TOML) and its base folder, absolute.
    Toml { text: String, base: PathBuf },
    /// The JSON form of a pipeline file and its base folder, absolute.
    Json { text: String, base: PathBuf },
}

impl Command {
    /// The registry id of the command (`pipeline.run`).
    pub fn id(&self) -> &'static str {
        match self {
            Command::ProjectCreate { .. } => "project.create",
            Command::ProjectOpen { .. } => "project.open",
            Command::ImagesAdd { .. } => "images.add",
            Command::ImagesRelink { .. } => "images.relink",
            Command::ImagesUseChanged { .. } => "images.use_changed",
            Command::ImagesIngest { .. } => "images.ingest",
            Command::ImagesQuality { .. } => "images.quality",
            Command::ImagesExclude { .. } => "images.exclude",
            Command::ImagesInclude { .. } => "images.include",
            Command::ImagesMasks { .. } => "images.masks",
            Command::SensorsSplit { .. } => "sensors.split",
            Command::SensorsMerge { .. } => "sensors.merge",
            Command::SensorsAssign { .. } => "sensors.assign",
            Command::SensorsSet { .. } => "sensors.set",
            Command::DenseCloudMake { .. } => "dense_cloud.make",
            Command::ImagesMatch { .. } => "images.match",
            Command::ImagesOrient { .. } => "images.orient",
            Command::ModelFrameSet { .. } => "model_frame.set",
            Command::ModelFrameOrient { .. } => "model_frame.orient",
            Command::WorkVolumeSet { .. } => "work_volume.set",
            Command::DepthMapsBuild { .. } => "depth_maps.build",
            Command::OrthomosaicMake { .. } => "orthomosaic.make",
            Command::PointsExport { .. } => "points.export",
            Command::SurfaceMake { .. } => "surface.make",
            Command::SurfaceDecimate { .. } => "surface.decimate",
            Command::OrthomosaicExport { .. } => "orthomosaic.export",
            Command::SurfaceExport { .. } => "surface.export",
            Command::CamerasExport { .. } => "cameras.export",
            Command::PipelineRun { .. } => "pipeline.run",
            Command::JobStatus { .. } => "job.status",
            Command::JobCancel { .. } => "job.cancel",
            Command::JobPause { .. } => "job.pause",
            Command::JobResume { .. } => "job.resume",
            Command::ProductsPin { .. } => "products.pin",
            Command::ProductsMakeCurrent { .. } => "products.make_current",
            Command::ProjectClean { .. } => "project.clean",
            Command::ConfidenceThresholdSave { .. } => "threshold.save",
        }
    }
}

/// The JSON Schema of every command (a `oneOf` of its variants, tagged by `command`), generated
/// from [`Command`].
pub fn command_schema() -> serde_json::Value {
    schemars::schema_for!(Command).to_value()
}

/// The JSON Schema of every query (tagged by `query`), generated from [`Query`].
pub fn query_schema() -> serde_json::Value {
    schemars::schema_for!(Query).to_value()
}

/// The threshold of a cloud query: a value that the caller gives, a range (a minimum and a
/// maximum, both kept), or the one saved in a revision (the head when none is named; with its
/// saved maximum, when there is one).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "from", rename_all = "snake_case", deny_unknown_fields)]
pub enum ThresholdChoice {
    Value { value: u64 },
    Range { min: u64, max: u64 },
    Saved { revision: Option<String> },
}

/// An even sample of a dense cloud, for a viewer that holds fewer points than the cloud: the
/// points whose spread rank is in `first_rank..end_rank`. The spread rank of the point at
/// `index` in its block is the bit reversal of `index mod stride` (`stride` a power of two, 1 to
/// 65,536), so any rank range is an even sample of the whole object, and the ranges `0..1`,
/// `1..2`, `2..4`, ... fill it in at twice the density each, each point once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CloudSpread {
    pub stride: u64,
    pub first_rank: u64,
    pub end_rank: u64,
}

/// A read-only query of the engine (app subplan §3.5: a query that can return many items
/// returns bounded pages).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "query", rename_all = "snake_case", deny_unknown_fields)]
pub enum Query {
    /// The support histogram of a published dense cloud, with the counts for a threshold.
    CloudHistogram { project: PathBuf, cloud: String, threshold: ThresholdChoice },
    /// A page of the points that a threshold keeps. `from` is the key of the first point (the
    /// `next` of the page before); `limit` is 1 to 262,144. With `spread`, only an even sample of
    /// the cloud ([`CloudSpread`]); without it, every kept point.
    CloudPoints {
        project: PathBuf,
        cloud: String,
        threshold: ThresholdChoice,
        #[serde(default)]
        from: Option<String>,
        limit: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        spread: Option<CloudSpread>,
    },
    /// The octree of a published dense cloud for the 3D view's levels of detail (app §6.6;
    /// `parallaxcraft-pointcloud`, `levels`): with no `node`, its nodes (box, children, error,
    /// count); with `node`, the points of that node, each a point of the cloud. A point's key here
    /// is `point:` and the hash of its stored bytes, the same in every node that holds it. A level
    /// is for display: counts, thresholds and exports read the stored cloud (`cloud.points`). A
    /// cloud made without an octree is refused.
    CloudLevels {
        project: PathBuf,
        cloud: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        node: Option<u32>,
    },
    /// A page of the images of the current image inventory of the block, in the order `sort`
    /// (by id unless asked). `from` is the index of the first image in that order (the `next`
    /// of the page before); `limit` is 1 to 10,000.
    ImagesList {
        project: PathBuf,
        #[serde(default)]
        from: Option<String>,
        limit: u64,
        #[serde(default)]
        sort: ImageSort,
    },
    /// The sensors of the current image inventory of the block.
    ImagesSensors { project: PathBuf },
    /// A page of the file report of the current image inventory: every file of the listing
    /// once. `from` is the index of the first file (the `next` of the page before); `limit` is 1
    /// to 10,000.
    ImagesFiles {
        project: PathBuf,
        #[serde(default)]
        from: Option<String>,
        limit: u64,
    },
    /// The thumbnail of an image of the current image inventory, by image id.
    ImagesThumbnail { project: PathBuf, image: String },
    /// The grid of a published orthomosaic (`orthomosaic` names its product header): its levels,
    /// pixel size, unit and pixel counts; with `region`, also one rectangle of a level, read
    /// tile by tile (at most [`MAX_REGION_PIXELS`] pixels; never the whole raster).
    OrthomosaicRegion {
        project: PathBuf,
        orthomosaic: String,
        #[serde(default)]
        region: Option<RegionAsk>,
    },
    /// The products of the head revision (only durable records in a read-only process) and the
    /// jobs of the project.
    ProductsList { project: PathBuf },
    /// A page of the faces of a published surface (C8, or a decimated surface of C9): each face
    /// with the positions and the colours of its three vertices. `from` is the index of the first face (the `next` of the
    /// page before); `limit` is 1 to 100,000. With `spread`, only an even sample of the faces, the ranks of
    /// [`CloudSpread`] taken over the faces (a viewer that holds fewer faces than the surface), and `from`
    /// counts the faces of that sample.
    SurfaceMesh {
        project: PathBuf,
        surface: String,
        #[serde(default)]
        from: Option<String>,
        limit: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        spread: Option<CloudSpread>,
    },
    /// The display tree of a published surface (C8, or a decimated surface of C9) for the 3D
    /// view's levels of detail (app §6.6; `parallaxcraft-meshproc`, `display`): with no `node`, its
    /// nodes (box, children, error, counts), or `making` while the engine makes it the first time
    /// (ask again); with `node`, the faces of that node, each with the positions and colours of its
    /// vertices. A display level is never a product: counts, checks, exports and picks read the
    /// stored surface (`surface.mesh`).
    SurfaceTiles {
        project: PathBuf,
        surface: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        node: Option<u32>,
    },
    /// The cameras and a page of the tie points of one component of a published orientation
    /// (C3), in the internal frame of that component. `component` is its local id; absent, the
    /// component with the most cameras (the one the product row names as shown). The first page
    /// (no `from`) gives every camera of the component and no tie point; the next pages give the
    /// tie points, from index 0. `from` is the index of the first tie point (the `next` of the
    /// page before); `limit` is 1 to 100,000 tie points.
    ///
    /// With `colouring`, each page of tie points gives the chosen value of each point
    /// (`point_values`) and only the points of its shown range, with their indices
    /// (`tie_point_ids`). Coloured by `photo`, it gives the colour of each point in the photos
    /// (`tie_point_colours`) and every point; `photo_colours` says whether they are there: the
    /// first ask starts making them and the page comes without (ask again).
    OrientationPoints {
        project: PathBuf,
        orientation: String,
        #[serde(default)]
        component: Option<u32>,
        #[serde(default)]
        from: Option<String>,
        limit: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        colouring: Option<review::PointColouring>,
    },
    /// The review of one component of a published orientation (C3), read from the stored
    /// adjustment records: per sensor the terms with their states and standard deviations, the
    /// correlations, the valid region, the residual grid and radial profile with the radial
    /// warning, and the distortion of the terms; the component's error numbers, camera precision
    /// datum and last solve. `component` is its local id; absent, the one with the most cameras.
    OrientationReview {
        project: PathBuf,
        orientation: String,
        #[serde(default)]
        component: Option<u32>,
    },
    /// A page of the camera error table of one component of a published orientation, sorted by
    /// `sort` (by image id unless asked; `descending` puts the largest first). `from` is the
    /// index of the first row in that order (the `next` of the page before); `limit` is 1 to
    /// 10,000.
    OrientationCameras {
        project: PathBuf,
        orientation: String,
        #[serde(default)]
        component: Option<u32>,
        #[serde(default)]
        sort: review::CameraSort,
        #[serde(default)]
        descending: bool,
        #[serde(default)]
        from: Option<String>,
        limit: u64,
    },
    /// The histogram (`bins` of equal width, 1 to 1,000, default 40) and the percentiles of one
    /// tie-point value over every tie point of a component of a published orientation, the
    /// count without the value, and the count a shown range (`min`, `max`) keeps.
    OrientationQuality {
        project: PathBuf,
        orientation: String,
        #[serde(default)]
        component: Option<u32>,
        #[serde(default)]
        value: review::PointValue,
        #[serde(default)]
        min: Option<String>,
        #[serde(default)]
        max: Option<String>,
        #[serde(default)]
        bins: Option<u32>,
    },
    /// The work volume of one component of the current orientation: the box that the C4 step
    /// takes now (the saved box of the user, else the automatic one), and the axes of the model
    /// frame when it is set for that component. `component` is its local id; absent, the
    /// component with the most cameras. The numbers are those of `work_volume.set` at the
    /// revision of the answer.
    WorkVolumeShow {
        project: PathBuf,
        #[serde(default)]
        component: Option<u32>,
    },
    /// The preflight estimate of a job command (a pipeline run or a step): the command is
    /// planned with the code of its run on a dry copy of the project, which nothing writes.
    Estimate { command: Box<Command> },
    /// What the next run of the request of job `job` (its id or request id) runs again on the
    /// current head, and why: planned as [`Query::Estimate`] plans.
    JobAgain { project: PathBuf, job: String },
    /// The checks of this workstation (plans/fv/jobs.md §4.12 `doctor`): the GPUs of the
    /// node's GPU setting, the storage of `project` (when given), of the data and of the
    /// scratch folders, the workstation record, and versions. With `bundle`, a diagnostic
    /// bundle (the report, the speed history and the workstation record) is written into a new
    /// folder in it.
    Doctor {
        #[serde(default)]
        project: Option<PathBuf>,
        #[serde(default)]
        bundle: Option<PathBuf>,
    },
}

/// The frame id of the internal coordinates of a component of an orientation (its header): the
/// products that share it are drawn together (app subplan §6.6). A component of another
/// orientation is another frame.
pub fn component_frame(orientation: &str, component: u32) -> String {
    format!("orientation:{orientation:.12}/component:{component}/internal")
}

impl StatusView {
    /// The status of a revision (`revision`, its id) from its product rows: the frame, the
    /// solution and the component of `orientation` (the current one of the block for the
    /// head; the product a view shows when it is older), the revision with the products out of
    /// date, and the unit. The engine fills it for the head in `products.list`; a front end
    /// gives it the row of an older orientation that a view shows. No orientation: the frame,
    /// solution and component are none ("not known").
    pub fn of(revision: Option<&str>, orientation: Option<&ProductRow>, products: &[ProductRow]) -> Self {
        let mut status = StatusView {
            revision: revision.map(|r| {
                let stale = products.iter().filter(|p| p.current && p.out_of_date.is_some()).count();
                match stale {
                    0 => format!("{r:.12}, up to date"),
                    1 => format!("{r:.12}, 1 product out of date"),
                    n => format!("{r:.12}, {n} products out of date"),
                }
            }),
            // No step sets a scale yet: every frame is in model units (plans/plan.md §3.4).
            unit: Some("model units".into()),
            ..StatusView::default()
        };
        let Some(o) = orientation else { return status };
        let frame = match o.settings.get(enabled::MODEL_FRAME_SETTING) {
            Some(c) => format!("model frame of component {c}, from its work volume; scale not known"),
            None => "the internal frame of each component; scale not known".to_string(),
        };
        status.frame = Some(frame);
        status.limit = Some("no scale: lengths are in model units, not for measurement".into());
        let count = |k: &str| o.counts.get(k).copied();
        let mut solution = o.settings.get("status").cloned().unwrap_or_else(|| "not known".into());
        if let (Some(done), Some(not)) = (count("oriented_images"), count("not_oriented")) {
            solution.push_str(&format!(", {done} of {} images oriented", done + not));
        }
        if let Some(n) = count("components") {
            solution.push_str(&format!(", {n} component{}", if n == 1 { "" } else { "s" }));
        }
        if let Some(why) = &o.out_of_date {
            solution.push_str(&format!("; out of date: {why}"));
        }
        status.solution = Some(solution);
        status.component = o.settings.get("shown_component").map(|c| {
            let size = o.settings.get("component_list").and_then(|list| {
                list.split("; ").find_map(|part| part.strip_prefix(&format!("{c}: ")).map(str::to_string))
            });
            match size {
                Some(size) => format!("{c} ({size})"),
                None => c.clone(),
            }
        });
        status
    }

    /// The status of the head revision from its product rows ([`StatusView::of`] with the
    /// current orientation of the block).
    pub fn of_head(revision: &str, products: &[ProductRow]) -> Self {
        let orientation =
            products.iter().find(|p| p.kind == "orientation" && p.current && p.scope == "block");
        Self::of(Some(revision), orientation, products)
    }
}

/// A box in the internal frame of its component, and its numbers in the world frame of that
/// component.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VolumeNumbers {
    /// The centre in the internal frame.
    pub centre: [f64; 3],
    /// The unit axes X, Y, Z of the box in the internal frame.
    pub axes: [[f64; 3]; 3],
    /// Half the side length along each axis, in the internal frame.
    pub half_extents: [f64; 3],
    /// The centre, the side lengths and the rotation (w, x, y, z) as `work_volume.set` takes
    /// them: in the model frame when it is set for the component, else in its internal frame.
    pub world_centre: [f64; 3],
    pub world_extents: [f64; 3],
    pub world_rotation: [f64; 4],
    /// The world frame of those numbers from the internal frame: x_w = s R x_i + t, the scale
    /// `s`, the rotation `R` (w, x, y, z) and the translation `t`. A box edited in the view (in
    /// the internal frame) is sent in world numbers through it.
    pub world_scale: f64,
    pub world_frame_rotation: [f64; 4],
    pub world_translation: [f64; 3],
}

/// The answer of `work_volume.show`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkVolumeView {
    /// The frame of the box ([`component_frame`]).
    pub frame: String,
    /// The component ids of the orientation.
    pub components: Vec<u32>,
    /// The box, or none: the automatic method finds none.
    #[serde(default)]
    pub volume: Option<VolumeNumbers>,
    /// Why there is no box.
    #[serde(default)]
    pub no_box: Option<String>,
    /// The user gave the box by numbers (else it is the automatic one).
    #[serde(default)]
    pub by_numbers: bool,
    /// What an automatic box holds (`most` or `all`): the setting of the last C4 step of this
    /// component, else the default.
    #[serde(default)]
    pub box_points: String,
    /// The accepted tie points of the component (0: there is no box).
    #[serde(default)]
    pub points: u64,
    /// Those of them that lie outside the box: the dense steps leave them out.
    #[serde(default)]
    pub points_outside: u64,
    /// A box of the user was saved for an older orientation and is not used.
    #[serde(default)]
    pub user_box_stale: bool,
    /// The axes X, Y, Z of the model frame in the internal frame, when the frame is set for this
    /// component. They come from the axes of a work volume, whose up is the direction of gravity
    /// that the photos stored, when they stored one ([`UpView`]).
    #[serde(default)]
    pub model_axes: Option<[[f64; 3]; 3]>,
    /// The model frame was set from another box than this one.
    #[serde(default)]
    pub frame_of_other_box: bool,
    /// How the automatic box found up; absent for a box given by numbers.
    #[serde(default)]
    pub up: Option<UpView>,
    /// The model frame is the one the user set by hand (`model_frame.orient`), not the box's.
    #[serde(default)]
    pub frame_by_hand: bool,
    /// The axes that the frame of the box of the model frame gives, as `model_axes`: the frame
    /// that a turn of `model_frame.orient` starts from (the model axes are these turned).
    #[serde(default)]
    pub box_axes: Option<[[f64; 3]; 3]>,
    /// A frame set by hand for this component was saved on another orientation: not used.
    #[serde(default)]
    pub hand_frame_stale: bool,
}

/// How the automatic box found up (the C4 setting `up`: gravity, else the ground plane, else the
/// axis of least spread of the points).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UpView {
    /// The setting the chain started from: `gravity`, `level`, `plane` or `points`.
    pub rule: String,
    /// What set up: `gravity`, `level`, `plane`, `points`, or `reference_camera` (the points do
    /// not define it).
    pub source: String,
    /// The photos with a stored direction of gravity, and those kept in their mean.
    #[serde(default)]
    pub gravity_views: u32,
    #[serde(default)]
    pub gravity_used: u32,
    /// The median and the largest angle of the kept directions to their mean, in degrees.
    #[serde(default)]
    pub gravity_median_deg: Option<f64>,
    #[serde(default)]
    pub gravity_max_deg: Option<f64>,
    /// The angle from up by gravity to the up of its check (the level cameras, else a ground
    /// plane), in degrees, and whether the check refused gravity (then the check's source set up).
    #[serde(default)]
    pub gravity_check_deg: Option<f64>,
    #[serde(default)]
    pub gravity_refused: bool,
    /// The photos held level that the level rule kept (0 when it did not look), their median
    /// roll from its up, and the angle from its up to the ground plane when both held, in degrees.
    #[serde(default)]
    pub level_used: u32,
    #[serde(default)]
    pub level_roll_median_deg: Option<f64>,
    #[serde(default)]
    pub level_to_plane_deg: Option<f64>,
    /// The share of the tie points on the ground plane, when the chain looked for one.
    #[serde(default)]
    pub plane_share: Option<f64>,
    /// The angle from up to the up of the points rule (the rule before gravity), in degrees.
    #[serde(default)]
    pub to_points_deg: f64,
}

/// A step setting that is on or off (`"on"` or `"off"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Switch {
    On,
    Off,
}

impl Switch {
    /// The setting's value: `on` or `off`.
    pub fn as_str(self) -> &'static str {
        match self {
            Switch::On => "on",
            Switch::Off => "off",
        }
    }

    /// The switch of a setting's value; none for another value.
    pub fn parse(value: &str) -> Option<Switch> {
        match value {
            "on" => Some(Switch::On),
            "off" => Some(Switch::Off),
            _ => None,
        }
    }
}

/// The order of the image list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ImageSort {
    /// By image id.
    #[default]
    Id,
    /// By sharpness score, lowest first (then by id); an image with no score first.
    Sharpness,
}

/// The most pixels of one region of `orthomosaic.region`.
pub const MAX_REGION_PIXELS: u64 = 512 * 512;

/// A rectangle of a level of a raster: level 0 is the full raster, each level after it half the
/// size of the one before.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RegionAsk {
    pub level: u32,
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub h: u32,
}

/// The grid of a raster product (`orthomosaic.region`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RasterInfo {
    /// The width and height of each level, level 0 (the full raster) first.
    pub levels: Vec<[u32; 2]>,
    /// The pixel size of level 0, in `unit`.
    pub pixel_size: f64,
    /// The length unit of the model frame (`model units` when the frame has no scale).
    pub unit: String,
    /// Pixels of level 0 by state.
    pub observed: u64,
    pub filled: u64,
    pub empty: u64,
}

/// One region of a level (`orthomosaic.region`): 8-bit sRGB, 3 bytes a pixel in row order, and
/// the state of each pixel (0 empty, 1 filled by the gap fill, 2 observed).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RasterRegion {
    pub ask: RegionAsk,
    pub rgb: Vec<u8>,
    pub state: Vec<u8>,
}

/// What the image quality step says about an image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageQuality {
    /// The step has not run on this block.
    #[default]
    NotRun,
    /// The step ran, and this image has no score: it was added later, or could not be measured.
    NotMeasured,
    Measured,
}

/// One image of the image inventory (a row of the image list).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImageRow {
    /// The image id.
    pub id: String,
    pub label: String,
    /// The source path, relative to its source folder.
    pub path: String,
    pub width: u32,
    pub height: u32,
    /// Ingest found it usable (its bytes were read and checked).
    pub eligible: bool,
    /// The user excluded it: it keeps its features, and the steps after ingest leave it out.
    #[serde(default)]
    pub excluded: bool,
    /// The mark "source not found": the last ingest or relink did not find its bytes ("Locate
    /// photos" looks for it).
    #[serde(default)]
    pub source_missing: bool,
    /// The ingest outcome of the image (`ok`, or why it is not used).
    pub outcome: String,
    /// The sensor id of the image.
    #[serde(default)]
    pub sensor: String,
    /// Whether the image quality step measured the image. Without a measurement `sharpness` and
    /// `blur_px` are none: not known, never 0.
    #[serde(default)]
    pub quality: ImageQuality,
    /// The sharpness score: the median Laplacian variance of the cells.
    #[serde(default)]
    pub sharpness: Option<f64>,
    /// The blur width σ in pixels, or none: not measured, or the image has too few edges to tell.
    #[serde(default)]
    pub blur_px: Option<f64>,
    /// The content hash of the thumbnail (for `images.thumbnail` and a cache).
    #[serde(default)]
    pub thumbnail: String,
}

/// One sensor of the image inventory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SensorRow {
    /// The sensor id.
    pub id: String,
    /// Make and model, as the metadata gives them.
    pub name: String,
    /// The images of the sensor.
    pub images: u64,
    /// Where the start came from (`exif focal length and sensor size`, `no focal length`, ...).
    pub start_source: String,
    /// The focal length of the start, in pixels, or none: no focal length.
    pub f_px: Option<f64>,
    /// The pixel size of the start, millimetres, x and y, when it is known.
    pub pixel_mm: Option<[f64; 2]>,
    /// Why the sensor has no focal length, when it has none.
    pub no_focal: Option<String>,
    /// The notes of the start.
    pub notes: Vec<String>,
    /// The key fields that split this sensor from another of the same make and model.
    pub split_by: Vec<String>,
    /// The label of the sensor, unique in the project: the sensor commands name it.
    #[serde(default)]
    pub label: String,
    /// The camera model (`frame` or `fisheye`).
    #[serde(default)]
    pub model: String,
    /// The terms other than f that have a given start value, with its source
    /// (`k1: a start calibration from metadata`).
    #[serde(default)]
    pub given: Vec<String>,
    /// The sensor a split made this one from, when it was.
    #[serde(default)]
    pub made_from: Option<String>,
    /// The sensor this one is merged into: it has no images.
    #[serde(default)]
    pub merged_into: Option<String>,
    /// The image circle of the sensor, or why none is used, in words.
    #[serde(default)]
    pub circle: Option<String>,
    /// The stored pixel grid of its images, width and height (0: not known).
    #[serde(default)]
    pub width: u32,
    #[serde(default)]
    pub height: u32,
    /// The terms of its camera model, in their stored order: the start value, the saved state
    /// with its source, and what the user set (applied at the next ingest).
    #[serde(default)]
    pub terms: Vec<TermRow>,
    /// The user setup saved for the sensor, which the next ingest applies: the camera model,
    /// the focal length and pixel size in millimetres, and the lens preset with its field of
    /// view (none: not set).
    #[serde(default)]
    pub setup: SensorSetupRow,
}

/// One calibration term of a sensor (`images.sensors`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TermRow {
    /// The term (`f`, `cx`, ... `b2`).
    pub term: String,
    /// The start value of the last ingest (f, cx, cy, b1, b2 in pixels of the stored grid).
    pub value: f64,
    /// The saved state: `free`, `free_from_given_start`, `fixed_by_user`, `fixed_by_default`.
    pub state: String,
    /// Where the value came from, in words: the user, a start calibration from metadata, a
    /// start rule, or the default.
    pub source: String,
    /// The value the user set for the next ingest, if any.
    #[serde(default)]
    pub user_value: Option<f64>,
    /// The state the user set for the next ingest (`fixed` or `free`), if any.
    #[serde(default)]
    pub user_state: Option<String>,
}

/// The saved user setup of a sensor other than its terms (`images.sensors`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SensorSetupRow {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub focal_mm: Option<f64>,
    #[serde(default)]
    pub pixel_mm: Option<[f64; 2]>,
    #[serde(default)]
    pub lens_preset: Option<String>,
    #[serde(default)]
    pub lens_fov: Option<f64>,
}

/// The status of the head revision of a project (`products.list`; app subplan §6.5 "Status
/// area"): what the status area shows. A value that is not known is none, never a guess.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusView {
    /// The frame of the current results, in words, with its source (`internal frame of
    /// component 0, no scale`, `model frame of component 0, from its work volume`).
    #[serde(default)]
    pub frame: Option<String>,
    /// A limit on metric use, shown next to the frame (no scale, a medium not known).
    #[serde(default)]
    pub limit: Option<String>,
    /// The solution: the oriented share, the state of the adjustment, the components.
    #[serde(default)]
    pub solution: Option<String>,
    /// The component the results are shown in (its local id and size).
    #[serde(default)]
    pub component: Option<String>,
    /// The head revision (short id) and whether a product is out of date.
    #[serde(default)]
    pub revision: Option<String>,
    /// The length unit: `model units` while no scale is set.
    #[serde(default)]
    pub unit: Option<String>,
}

/// One file of the file report of the image inventory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRow {
    pub root: String,
    /// Relative to the root, with `/`.
    pub path: String,
    /// `image`, `duplicate`, `changed`, `error`, `not_supported`, `excluded` or `skipped`.
    pub outcome: String,
    /// The image, the reason or the error, in words.
    pub detail: String,
}

/// One finished product of the block (a row of the project tree).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProductRow {
    /// The product header.
    pub header: String,
    /// The product kind (`image_list`, `dense_cloud`, ...).
    pub kind: String,
    /// `block`, or `component:<id>`.
    pub scope: String,
    pub current: bool,
    /// Why it is out of date, when it is.
    #[serde(default)]
    pub out_of_date: Option<String>,
    /// The job that published it.
    pub job: String,
    /// The usable-content counts of its header (`verified_pairs`, `eligible_images`, ...).
    #[serde(default)]
    pub counts: BTreeMap<String, u64>,
    /// Its limits, each as `code: detail` (partial results name what they lack).
    #[serde(default)]
    pub limits: Vec<String>,
    /// The key settings of its header that are not counts, in canonical text (a dense cloud:
    /// `spacing`, `density`, `footprint`, `bounds`, the fusion counts).
    #[serde(default)]
    pub settings: BTreeMap<String, String>,
}

/// One job of the project (a row of the Jobs pane).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobRow {
    pub job: String,
    pub request_id: String,
    pub status: Status,
}

/// The status of a result (plans/plan.md §3.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Ok,
    Partial,
    /// The job is not finished and can resume; the result names the job and the reason.
    Paused,
    /// The job runs (a status query during a run).
    Running,
    Unsupported,
    Cancelled,
    Failed,
    /// The request was refused before any edit (a parse or validation error).
    Refused,
}

/// The outcome of one stage of a job.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageReport {
    /// The step id.
    pub step: String,
    /// The stage package id.
    pub stage: String,
    /// `ok`, `partial`, `no_valid_solution`, `dependency_unusable`, `stopped_by_policy`, or
    /// `not_run` (no end yet).
    pub outcome: String,
    /// The published product header, state value, or exported artifact.
    pub published: Option<String>,
    pub reason: Option<String>,
    pub tasks: u64,
    pub committed: u64,
    /// Of the committed tasks, those whose result came from the cache (the same key in an
    /// earlier job): they did not run. A changed input runs again only what depends on it.
    #[serde(default)]
    pub hits: u64,
    pub skipped: u64,
    /// Logical tasks with failed attempts, counted apart.
    pub with_failed_attempts: u64,
    /// The stage reused the result of an earlier stage with the same effective inputs,
    /// settings, and method (`<job>/<step>` of the stage that computed it): no task ran, and
    /// the result was published again for this job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reused: Option<String>,
    /// The files an export stage published: their real paths, in name order (a format
    /// fallback shows as its real name, `orthomosaic.tif` for a JPEG too large).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<String>,
    /// Where its tasks ran (plans/speed.md §S2 rule 3, §S3): `gpu (<device>)`, `cpu`, or both
    /// with their counts; a stage with a GPU kernel that ran on the CPU says why. `None`: no
    /// task committed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ran_on: Option<String>,
    /// The times of the stage, when it ran in the process that gives this result (a run
    /// report, [`speed`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<speed::StageSpeed>,
    /// The statistics of its tasks, summed over the committing attempts (counters by name, as
    /// the tasks gave them beside their results: `visibility.rays.queries`, ...).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub stats: BTreeMap<String, u64>,
    /// The fully resolved settings the stage ran with (pxc-kq0w: a measure record compares
    /// them): its saved settings and step parameters with every typed default filled in, and
    /// the values each task kind computes with that no parameter names, as `<kind>:<name>`
    /// (the method values of its stage key). Present when the job planned in this process.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub settings: BTreeMap<String, String>,
}

/// A setup edit of a request: what it made.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditReport {
    /// The step id (a pipeline file) or the command id.
    pub step: String,
    /// `add_images`, `exclude_images`, `include_images`, `confidence_threshold`, `work_volume`,
    /// `import_masks`, `split_sensor`, `merge_sensors`, `assign_images`, `set_sensor`, or
    /// `current_product`.
    pub kind: String,
    /// The revision that holds the edit: the new one, or the head when nothing changed.
    pub revision: String,
    /// False when the value was the saved one already: no revision was made.
    pub changed: bool,
    /// The saved value, for a setting (for the excluded images: how many are excluded).
    pub value: Option<String>,
    /// The saved upper bound of C7, when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<String>,
}

/// The result object of every command.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandResult {
    pub status: Status,
    pub command: String,
    #[serde(default)]
    pub request_id: Option<String>,
    #[serde(default)]
    pub job: Option<String>,
    #[serde(default)]
    pub stages: Vec<StageReport>,
    /// Counts; for a job, also the usable-content counts of each published product, as
    /// `<step>.<count>` (`ingest.eligible_images`).
    #[serde(default)]
    pub counts: BTreeMap<String, u64>,
    /// Reasons, with their field path where there is one (`step[3].inputs: ...`).
    #[serde(default)]
    pub reasons: Vec<String>,
    #[serde(default)]
    pub warnings: Vec<String>,
    /// Artifact ids the result names.
    #[serde(default)]
    pub artifacts: Vec<String>,
    /// The setup edits of the request, in order.
    #[serde(default)]
    pub edits: Vec<EditReport>,
    /// The checked file sets of the export steps (published when the step ended `ok` or
    /// `partial`).
    #[serde(default)]
    pub exports: Vec<ExportReport>,
    /// The three lists of `images.relink`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relink: Option<RelinkReport>,
    /// What a running job waits for, once ready tasks have had no free slot of their class for
    /// the set time (plans/fv/jobs.md §4.7 "Waiting is shown"): `waiting for a GPU slot (task
    /// ...)`, memory, scratch space. Absent when nothing waits or the job does not run here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waiting: Option<String>,
    /// The time of a running job: the whole run, used and left (an estimate, not a promise), and
    /// under its own name the step that runs. Absent when the job does not run here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time: Option<Box<estimate::RunTime>>,
    /// What the run of the job had (pxc-kq0w): the GPU setting and device, the node's CPU slots,
    /// memory and GPU-memory budgets, and where each came from (`budget.memory.source`:
    /// `setting` or `machine`; GPU memory: `setting`, `probe` or `table`). Present when the job
    /// ran in this process.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub run_settings: BTreeMap<String, String>,
}

/// The result lists of `images.relink` (plans/fv/platform.md §3.4 "Relink"): the images found
/// (with the new path in the folder), not found (every candidate in the folder was excluded),
/// and not checked (with the reason: a file or folder that could not be read, or a limit).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelinkReport {
    /// The searched folder.
    pub folder: String,
    /// Label and new relative path.
    pub found: Vec<(String, String)>,
    pub not_found: Vec<String>,
    /// Label and reason.
    pub not_checked: Vec<(String, String)>,
}

/// What an export step wrote (plans/fv/formats.md §7.2: the result names every published file,
/// and states the frame and the shift).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportReport {
    /// The step id.
    pub step: String,
    /// The file names inside the destination.
    pub files: Vec<String>,
    /// Facts of the export: `frame`, `shift`, `component`, a refused part (`colmap`), ...
    pub facts: BTreeMap<String, String>,
}

impl CommandResult {
    /// A result with no job.
    pub fn new(command: &str, status: Status) -> Self {
        Self {
            status,
            command: command.into(),
            request_id: None,
            job: None,
            stages: Vec::new(),
            counts: BTreeMap::new(),
            reasons: Vec::new(),
            warnings: Vec::new(),
            artifacts: Vec::new(),
            edits: Vec::new(),
            exports: Vec::new(),
            relink: None,
            waiting: None,
            time: None,
            run_settings: BTreeMap::new(),
        }
    }

    /// A refused or failed result with one reason.
    pub fn refused(command: &str, status: Status, reason: impl Into<String>) -> Self {
        let mut r = Self::new(command, status);
        r.reasons.push(reason.into());
        r
    }
}

/// The counts of a cloud for a threshold: `below + kept + above = total`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupportCounts {
    pub total: u64,
    /// Points with a support count at or above the threshold.
    pub kept: u64,
    /// Points with a support count below it.
    pub below: u64,
    /// Points with a support count above the maximum (0 with no maximum).
    #[serde(default)]
    pub above: u64,
}

/// One point of a page.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CloudPoint {
    /// The place in the cloud, `block:index`; for a point of a node of the octree
    /// (`cloud.levels`), `point:` and the 16 hexadecimal digits of the hash of its stored bytes.
    pub key: String,
    /// The position in the internal frame of the component.
    pub position: [f64; 3],
    pub normal: [f32; 3],
    /// None for a cloud made without colours (C6 `colours = off`): a viewer draws such a
    /// point by its support count.
    pub colour: Option<[u8; 3]>,
    pub support: u8,
}

/// One face of a surface page: its three vertices, in the order of the face.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfaceFace {
    /// The positions in the internal frame of the component.
    pub positions: [[f64; 3]; 3],
    /// The sRGB colour of each vertex, or none: not observed (no valid colour sample) or an
    /// uncoloured surface. A viewer shows such a vertex as unobserved, never as a measured colour.
    pub colours: [Option<[u8; 3]>; 3],
}

/// The count of a dense cloud's product row that gives the nodes of its octree (`cloud.levels`);
/// absent for a cloud made without one.
pub const LEVEL_NODES: &str = "level_nodes";

/// The octree of a dense cloud (`cloud.levels`): node 0 is the root.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CloudLevels {
    /// The points of the stored cloud.
    pub stored_points: u64,
    pub nodes: Vec<CloudLevelNode>,
}

/// One node of the octree of a dense cloud: a leaf holds every point of its cube, another node an
/// even sample of the points in it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CloudLevelNode {
    /// The cube, in the internal frame of the component.
    pub lo: [f64; 3],
    pub hi: [f64; 3],
    /// Its children (each a later node), none for a leaf.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<u32>,
    /// The size of the detail it leaves out, in model units: the cell of its sample grid; 0 for a
    /// leaf.
    pub error: f64,
    pub points: u64,
}

/// The display tree of a surface (`surface.tiles`): node 0 is the root.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SurfaceTiles {
    /// The engine is making the tree (the first view of this surface): no nodes yet.
    pub making: bool,
    /// The faces of the stored surface.
    pub stored_faces: u64,
    /// The version of the level rule the tree was made by.
    pub rule: u32,
    pub nodes: Vec<SurfaceTileNode>,
}

/// One node of a display tree: a tile of the surface at one level of detail.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfaceTileNode {
    /// The box of its faces and of its descendants', in the internal frame of the component.
    pub lo: [f64; 3],
    pub hi: [f64; 3],
    /// Its two children (finer tiles of its part), none for a leaf (the stored faces).
    pub children: Option<[u32; 2]>,
    /// The size of the detail it shows, in model units: 0 for a leaf, else at least its
    /// children's.
    pub error: f64,
    pub faces: u64,
    pub vertices: u64,
}

/// One oriented camera of a component (`orientation.points`), in the internal frame of the
/// component.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrientedCamera {
    /// The image id.
    pub image: u64,
    /// The centre of projection.
    pub centre: [f64; 3],
    /// The camera axes x (right in the image), y (down) and z (the viewing direction).
    pub axes: [[f64; 3]; 3],
    /// Half the image width and height over the focal length (the frustum at depth 1), or none
    /// when the calibration gives no positive focal length.
    pub half_extent: Option<[f64; 2]>,
}

/// The result of a query. A field that a query does not give is empty.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QueryResult {
    pub status: Status,
    pub query: String,
    #[serde(default)]
    pub reasons: Vec<String>,
    /// The cloud (the product header) that the query names.
    #[serde(default)]
    pub cloud: Option<String>,
    /// The revision whose saved threshold was used, when the query asked for it; for a page of
    /// `images.list`, the head revision it was read on (a choice made from it names it).
    #[serde(default)]
    pub revision: Option<String>,
    /// The threshold used.
    #[serde(default)]
    pub threshold: Option<u8>,
    /// The maximum used, when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold_max: Option<u8>,
    /// The counts, or none: "not known" (the cloud has no stored histogram), never 0.
    #[serde(default)]
    pub counts: Option<SupportCounts>,
    /// The histogram: index 0 is support count 1 (255 values), or none: "not known".
    #[serde(default)]
    pub histogram: Option<Vec<u64>>,
    /// A page of points, in the order of the cloud.
    #[serde(default)]
    pub points: Vec<CloudPoint>,
    /// The key of the first point of the next page, when there is one.
    #[serde(default)]
    pub next: Option<String>,
    /// A page of the faces of a surface (`surface.mesh`).
    #[serde(default)]
    pub faces: Vec<SurfaceFace>,
    /// The display tree of a surface (`surface.tiles` with no node).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_tiles: Option<Box<SurfaceTiles>>,
    /// The octree of a dense cloud (`cloud.levels` with no node).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cloud_levels: Option<Box<CloudLevels>>,
    /// The component shown (`orientation.points`): its local id.
    #[serde(default)]
    pub component: Option<u32>,
    /// The cameras of the component, on the first page alone (`orientation.points`).
    #[serde(default)]
    pub cameras: Vec<OrientedCamera>,
    /// A page of tie point positions (`orientation.points`), in track order.
    #[serde(default)]
    pub tie_points: Vec<[f64; 3]>,
    /// With a colouring (`orientation.points`): the index of each tie point of the page, and
    /// its value (none: not available).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tie_point_ids: Vec<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub point_values: Vec<Option<f64>>,
    /// Coloured by `photo` (`orientation.points`): the sRGB colour of each tie point of the page,
    /// and whether the colours are there.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tie_point_colours: Vec<[u8; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub photo_colours: Option<review::PhotoColours>,
    /// The colour scale of a coloured page (`orientation.points`): the value at the first and
    /// the last colour.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub colour_scale: Option<[f64; 2]>,
    /// The review of a component (`orientation.review`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review: Option<Box<review::ReviewView>>,
    /// A page of the camera table (`orientation.cameras`), and its number of rows.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub camera_rows: Vec<review::CameraRow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera_total: Option<u64>,
    /// The histogram of a tie-point value (`orientation.quality`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality: Option<Box<review::QualityView>>,
    /// A page of images (`images.list`).
    #[serde(default)]
    pub images: Vec<ImageRow>,
    /// The number of images in the inventory, or none: "not known" (no inventory yet).
    #[serde(default)]
    pub image_total: Option<u64>,
    /// The sensors of the inventory (`images.sensors`).
    #[serde(default)]
    pub sensors: Vec<SensorRow>,
    /// A page of the file report (`images.files`).
    #[serde(default)]
    pub files: Vec<FileRow>,
    /// The number of files in the report, or none: "not known" (no inventory yet).
    #[serde(default)]
    pub file_total: Option<u64>,
    /// The thumbnail JPEG (`images.thumbnail`).
    #[serde(default)]
    pub thumbnail: Option<Vec<u8>>,
    /// The grid of a raster (`orthomosaic.region`).
    #[serde(default)]
    pub raster: Option<Box<RasterInfo>>,
    /// A region of a raster (`orthomosaic.region`, when one was asked).
    #[serde(default)]
    pub region: Option<Box<RasterRegion>>,
    /// The products of the block (`products.list`).
    #[serde(default)]
    pub products: Vec<ProductRow>,
    /// The jobs of the project (`products.list`).
    #[serde(default)]
    pub jobs: Vec<JobRow>,
    /// The pinned artifacts of the project, by id (`products.list`): no clean-up removes them.
    #[serde(default)]
    pub pinned: Vec<String>,
    /// The status of the head revision (`products.list`): frame, solution, component,
    /// revision and unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_status: Option<Box<StatusView>>,
    /// Why the project is read-only, when it is (the engine's reason).
    #[serde(default)]
    pub read_only: Option<String>,
    /// The work volume of a component (`work_volume.show`).
    #[serde(default)]
    pub work_volume: Option<Box<WorkVolumeView>>,
    /// The estimate (`estimate`, `job.again`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimate: Option<Box<estimate::EstimateReport>>,
    /// The report of `doctor`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doctor: Option<Box<DoctorReport>>,
}

/// The report of `doctor` (plans/fv/jobs.md §4.12).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DoctorReport {
    /// The GPU part: devices, the chosen adapter against the baseline, the self-test, the
    /// kernels offered, the GPU-memory budget and its source.
    pub gpu: serde_json::Value,
    /// The project, data and scratch folders.
    pub storage: Vec<StorageCheck>,
    /// The workstation record (reservations of the processes of this workstation).
    pub record: Option<StorageCheck>,
    /// Build, kernel and format versions.
    pub versions: Versions,
    /// The folder of the diagnostic bundle, when one was written.
    pub bundle: Option<String>,
    /// What needs the user: a folder that cannot be written, a network file system for
    /// scratch, a record that cannot be read, no usable GPU.
    pub problems: Vec<String>,
}

/// One checked folder or file.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageCheck {
    /// `project`, `data`, `scratch`, `workstation record`.
    pub role: String,
    pub path: String,
    pub exists: bool,
    /// `local`, `network (<type>)`; absent: not known on this system.
    pub file_system: Option<String>,
    /// Free bytes for this user; absent: not known.
    pub free_bytes: Option<u64>,
    /// A file can be made and removed there (a folder), or read (a file).
    pub usable: bool,
    /// Why it is not usable, or a note.
    pub note: Option<String>,
}

/// The versions `doctor` reports.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Versions {
    /// The program version.
    pub build: String,
    /// Each task kind with its version, and `gpu` where it has a GPU kernel: `c05.depth 3 gpu`.
    pub kernels: Vec<String>,
    /// The formats this build writes: `project records 1`, ...
    pub formats: Vec<String>,
}

impl QueryResult {
    pub fn new(query: &str, status: Status) -> Self {
        Self {
            status,
            query: query.into(),
            reasons: Vec::new(),
            cloud: None,
            revision: None,
            threshold: None,
            threshold_max: None,
            counts: None,
            histogram: None,
            points: Vec::new(),
            next: None,
            faces: Vec::new(),
            surface_tiles: None,
            cloud_levels: None,
            component: None,
            cameras: Vec::new(),
            tie_points: Vec::new(),
            tie_point_ids: Vec::new(),
            point_values: Vec::new(),
            tie_point_colours: Vec::new(),
            photo_colours: None,
            colour_scale: None,
            review: None,
            camera_rows: Vec::new(),
            camera_total: None,
            quality: None,
            images: Vec::new(),
            image_total: None,
            sensors: Vec::new(),
            files: Vec::new(),
            file_total: None,
            thumbnail: None,
            raster: None,
            region: None,
            products: Vec::new(),
            jobs: Vec::new(),
            pinned: Vec::new(),
            head_status: None,
            read_only: None,
            work_volume: None,
            estimate: None,
            doctor: None,
        }
    }

    /// A refused or failed result with one reason.
    pub fn refused(query: &str, status: Status, reason: impl Into<String>) -> Self {
        let mut r = Self::new(query, status);
        r.reasons.push(reason.into());
        r
    }
}
