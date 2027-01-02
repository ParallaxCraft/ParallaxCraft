//! `parallaxcraft-cli`: the command line client (app subplan §3.5). Each subcommand is a
//! command of the registry (`parallaxcraft-commands`); it prints the result object as JSON on
//! standard output. The exit code: 0 for `ok` and `partial`; 1 for `paused`, `cancelled`,
//! `failed`, `running`; 2 for `refused` and `unsupported`.
//!
//! `mcp` serves the same commands as MCP tools ([`mcp`]).
//!
//! `runner` is internal: the worker starts it from this same program (never one found on the
//! `PATH`) and talks to it over its standard input and output.

use std::io::IsTerminal;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use clap::{Args, Parser, Subcommand};
use parallaxcraft_client::{
    Command, EngineClient, ImageSort, JobControl, Query, Status, Switch, ThresholdChoice, WorkflowSource,
};
use parallaxcraft_engine::{Execution, InProcessClient};
use parallaxcraft_gpu::GpuSetting;
use parallaxcraft_worker::RunnerCommand;

mod mcp;
mod view;

/// A step setting that is `on` or `off`.
fn switch(value: &str) -> Result<Switch, String> {
    Switch::parse(value).ok_or_else(|| format!("`{value}` is not `on` or `off`"))
}

#[derive(Debug, Parser)]
#[command(name = "parallaxcraft-cli", version, about = "ParallaxCraft on the command line")]
struct Cli {
    #[command(subcommand)]
    command: Top,
    /// CPU slots of this workstation: at most this many runner processes, and the threads of
    /// the tasks together (default: the cores of the machine).
    #[arg(long, global = true)]
    slots: Option<usize>,
    /// System memory for the tasks of this workstation, in GiB (a fraction allowed), or `auto`:
    /// it lowers the budget, never raises it past the machine's (default: the machine's memory
    /// less room for the system; also `PARALLAXCRAFT_MEMORY_GIB`).
    #[arg(long, global = true, value_name = "GIB")]
    memory_gib: Option<String>,
    /// The GPU of the run: `auto` (a real GPU when there is one, discrete first), `off` (the
    /// CPU only), a device by the name or id that `doctor` lists, or several at once, separated
    /// by commas (one GPU slot each). It holds over the `gpu` of a pipeline file (default: the
    /// file's, else `auto`). Whether the CPU may take a GPU step's task beside busy GPUs is the
    /// node setting `PARALLAXCRAFT_CPU_IN_GPU_STEPS` (on, off; default on).
    #[arg(long, global = true)]
    gpu: Option<GpuSetting>,
    /// Write a trace of the run to this file (trace-event JSON: open it in ui.perfetto.dev):
    /// spans of the job, its stages, each task attempt, and the phases inside the hot tasks
    /// (plans/fv/platform.md §3.10 rule 7). Also `PARALLAXCRAFT_TRACE`. A developer option: off
    /// by default, and it changes no result.
    #[arg(long, global = true, value_name = "FILE")]
    trace: Option<PathBuf>,
}

/// The variable that asks for a trace, as `--trace` does.
const TRACE_VARIABLE: &str = "PARALLAXCRAFT_TRACE";

/// The spans a trace records: this program's own crates.
const TRACE_TARGETS: &[&str] = &["parallaxcraft"];

#[derive(Debug, Subcommand)]
enum Top {
    /// Projects.
    Project {
        #[command(subcommand)]
        command: ProjectCommand,
    },
    /// Source images.
    Images {
        #[command(subcommand)]
        command: ImagesCommand,
    },
    /// The sensors of the image inventory: split, merge, assign images, and the user setup.
    Sensors {
        #[command(subcommand)]
        command: SensorsCommand,
    },
    /// Camera exports.
    Cameras {
        #[command(subcommand)]
        command: CamerasCommand,
    },
    /// The plan-view orthomosaic.
    Orthomosaic {
        #[command(subcommand)]
        command: OrthomosaicCommand,
    },
    /// Pipeline files.
    Pipeline {
        #[command(subcommand)]
        command: PipelineCommand,
    },
    /// Jobs.
    Job {
        #[command(subcommand)]
        command: JobCommand,
    },
    /// The saved confidence threshold (the minimum support count of a point).
    Threshold {
        #[command(subcommand)]
        command: ThresholdCommand,
    },
    /// The model frame: set it from the work volume of a component.
    ModelFrame {
        #[command(subcommand)]
        command: ModelFrameCommand,
    },
    /// The work volume of a component, by numbers.
    WorkVolume {
        #[command(subcommand)]
        command: WorkVolumeCommand,
    },
    /// The depth step (the depth maps of the oriented images).
    DepthMaps {
        #[command(subcommand)]
        command: DepthMapsCommand,
    },
    /// The dense cloud step.
    DenseCloud {
        #[command(subcommand)]
        command: DenseCloudCommand,
    },
    /// Export the points of a dense cloud.
    Points {
        #[command(subcommand)]
        command: PointsCommand,
    },
    /// The mesh step (the surface with vertex colours) and the decimation step.
    Surface {
        #[command(subcommand)]
        command: SurfaceCommand,
    },
    /// The products and jobs of a project (read-only).
    Products {
        #[command(subcommand)]
        command: ProductsCommand,
    },
    /// Dense clouds (read-only queries).
    Cloud {
        #[command(subcommand)]
        command: CloudCommand,
    },
    /// Orientations (read-only queries).
    Orientation {
        #[command(subcommand)]
        command: OrientationCommand,
    },
    /// A view of the products of a project, with no window: show and hide products, move the
    /// camera, and render the view to an image. Each call takes the view state (`--state`) and
    /// prints the new one.
    View {
        #[command(subcommand)]
        command: view::ViewCli,
    },
    /// Serve the commands as MCP tools on standard input and output, with file access only
    /// inside the roots (both kinds are required).
    Mcp {
        /// A folder that the tools may read (repeat for more).
        #[arg(long = "automation-read-root", required = true)]
        read_roots: Vec<PathBuf>,
        /// A folder that the tools may write (repeat for more).
        #[arg(long = "automation-write-root", required = true)]
        write_roots: Vec<PathBuf>,
    },
    /// Estimate a run before it starts, and change nothing (plans/fv/jobs.md §4.12): tasks,
    /// cache hits, time, disk space per file system, memory per task class against this
    /// workstation, and what is missing. A pipeline file, or a job command after `--`
    /// (`estimate -- depth-maps build <project> --size 1/4`). A value that is not known says
    /// so.
    Estimate {
        /// The pipeline file.
        file: Option<PathBuf>,
        /// A job command, as its own call would give it.
        #[arg(last = true)]
        command: Vec<String>,
    },
    /// Check this workstation: its GPUs (the devices, the one that `--gpu` chooses, its limits
    /// against the baseline profile, the self-test of each GPU kernel with the cold and warm
    /// start, the GPU-memory budget), the project, data and scratch folders (local or network,
    /// free space, writable), the workstation record, and versions. Exit code 1 when no GPU is
    /// usable.
    Doctor {
        /// A project whose folder is checked too.
        #[arg(long)]
        project: Option<PathBuf>,
        /// Write a diagnostic bundle (the report, the speed history, the workstation record)
        /// into a new folder in this folder.
        #[arg(long)]
        bundle: Option<PathBuf>,
    },
    /// The command list: every registered command (its id, CLI words, summary, and whether it
    /// edits the project), and the step kinds of the pipeline file with their parameters (key,
    /// default, whether required, and the group a dialog shows it in). Changes nothing.
    Commands,
    /// Internal: a runner process of the worker.
    #[command(hide = true)]
    Runner,
}

/// The command list of `commands`.
fn command_list() -> serde_json::Value {
    use parallaxcraft_pipeline::info::INFOS;
    let commands: Vec<serde_json::Value> = parallaxcraft_commands::COMMANDS
        .iter()
        .map(|c| serde_json::json!({ "id": c.id, "cli": c.cli, "summary": c.summary, "edits": c.edits }))
        .collect();
    let steps: Vec<serde_json::Value> = INFOS
        .iter()
        .map(|info| {
            let params: Vec<serde_json::Value> = info
                .params
                .iter()
                .map(|p| {
                    serde_json::json!({
                        "key": p.key,
                        "default": p.default,
                        "required": p.required(),
                        "group": info.group_of(p.key),
                    })
                })
                .collect();
            serde_json::json!({ "kind": info.name, "stage": info.id, "params": params })
        })
        .collect();
    serde_json::json!({ "commands": commands, "steps": steps })
}

#[derive(Debug, Subcommand)]
enum ThresholdCommand {
    /// Save the confidence threshold, a whole number from 1 to 255. A point is kept when its
    /// support count is at or above it (and at most `--max`, when given).
    Save {
        project: PathBuf,
        /// The threshold, 1 to 255 (a value outside this range is refused before any edit).
        #[arg(long)]
        value: u64,
        /// An upper bound, 1 to 255 and at least the threshold, for the point export and the
        /// cloud view (to look at or export only the weak points); the surface never reads it.
        /// Left out: no upper bound (a saved one is cleared).
        #[arg(long)]
        max: Option<u64>,
        /// The revision that you saw: a project that has moved on is accepted when the
        /// threshold has not changed since.
        #[arg(long)]
        expected_revision: Option<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum SensorsCommand {
    /// Split a sensor: --by folder or a key field (lens_serial, focal_length_mm, ...), or the
    /// images named to a new sensor. Each new sensor starts with the start values and term
    /// states of the sensor it was split from.
    Split {
        project: PathBuf,
        /// The sensor label, as `images sensors` shows it.
        sensor: String,
        /// Image labels to move to a new sensor.
        images: Vec<String>,
        #[arg(long)]
        by: Option<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
    /// Merge sensors into one (--into), which keeps its start and term states; refused for
    /// another camera model or image size.
    Merge {
        project: PathBuf,
        sensors: Vec<String>,
        #[arg(long)]
        into: String,
        #[arg(long)]
        request_id: Option<String>,
    },
    /// Assign images to a sensor; refused for another image size or camera model.
    Assign {
        project: PathBuf,
        /// The sensor label.
        sensor: String,
        /// Image labels.
        images: Vec<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
    /// Set the user setup of a sensor: camera model, start values, fixed and free terms, pixel
    /// size, lens preset. A value you give is free from it unless you fix the term.
    Set {
        project: PathBuf,
        /// The sensor label.
        sensor: String,
        /// Start from no user setup.
        #[arg(long)]
        clear: bool,
        /// `frame` or `fisheye`.
        #[arg(long)]
        model: Option<String>,
        /// A start value, `term=value` (f, cx, cy, b1, b2 in pixels); repeat for more.
        #[arg(long = "value")]
        values: Vec<String>,
        /// A term to fix; repeat for more.
        #[arg(long = "fix")]
        fixed: Vec<String>,
        /// A term to free; repeat for more.
        #[arg(long = "free")]
        free: Vec<String>,
        /// The focal length in millimetres (needs the pixel size).
        #[arg(long)]
        focal_mm: Option<String>,
        /// The pixel size in millimetres: `x,y`, or one value.
        #[arg(long)]
        pixel_mm: Option<String>,
        /// A lens preset name, with --lens-fov.
        #[arg(long)]
        lens_preset: Option<String>,
        /// The diagonal field of view of the lens preset, degrees.
        #[arg(long)]
        lens_fov: Option<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum ModelFrameCommand {
    /// Set the model frame from the work volume of a component of the orientation: the box axes
    /// become X, Y, and Z and the third is up. The box is the one saved with `work-volume set`
    /// for this orientation, else the automatic one. With more than one component and none
    /// named, the largest (most oriented photos) is taken and the others are listed.
    Set {
        project: PathBuf,
        /// The local id of the component (shown by the orientation report).
        #[arg(long)]
        component: Option<u32>,
        /// What the automatic box holds: `most` (the default: all tie points but the few far
        /// ones) or `all`. `work-volume show` says how many lie outside.
        #[arg(long)]
        box_points: Option<String>,
        /// Where up comes from: `gravity` (the default: the direction of gravity that the photos
        /// stored, else the cameras held level, else the ground plane, else the points), `level`,
        /// `plane`, or `points`.
        #[arg(long)]
        up: Option<String>,
        /// The revision that you saw: an orientation that changed since is a conflict.
        #[arg(long)]
        expected_revision: Option<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
    /// Set the model frame of a component by hand: `--rotation` turns the frame of its work
    /// volume box into the frame wanted (`W,X,Y,Z`, or three angles `X,Y,Z` in degrees about X,
    /// then Y, then Z), `--reset` goes back to the box's frame. It is saved in the project and
    /// holds on every `model-frame set` until reset; it moves the world coordinates only and
    /// computes nothing again, and the orthomosaics become out of date. Needs a model frame set
    /// for the component.
    Orient {
        project: PathBuf,
        /// The local id of the component (default: the one of the model frame).
        #[arg(long)]
        component: Option<u32>,
        #[arg(long, allow_hyphen_values = true, conflicts_with = "reset", required_unless_present = "reset")]
        rotation: Option<String>,
        #[arg(long)]
        reset: bool,
        /// The revision that you saw: an orientation or a model frame that changed since is a
        /// conflict.
        #[arg(long)]
        expected_revision: Option<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum WorkVolumeCommand {
    /// Show the work volume of a component of the orientation: the box that `model-frame set`
    /// takes now, its numbers as `work-volume set` takes them, and the axes of the model frame.
    Show {
        project: PathBuf,
        /// The local id of the component (default: the one with the most cameras).
        #[arg(long)]
        component: Option<u32>,
    },
    /// Give the work volume of a component by numbers, in its world frame (the model frame, when
    /// it is set for that component, else the frame of the orientation). It never changes the
    /// model frame: run `model-frame set` for that. A new orientation drops the box: place it
    /// again.
    Set {
        project: PathBuf,
        /// The local id of the component.
        #[arg(long)]
        component: u32,
        /// The centre of the box, `X,Y,Z`.
        #[arg(long, allow_hyphen_values = true)]
        centre: String,
        /// The three side lengths along the box axes, `LX,LY,LZ` (positive).
        #[arg(long, allow_hyphen_values = true)]
        extents: String,
        /// The unit quaternion `W,X,Y,Z` of the box in the world frame (default `1,0,0,0`: the
        /// box axes are the world axes).
        #[arg(long, allow_hyphen_values = true)]
        rotation: Option<String>,
        /// The revision in whose frame the numbers are: a change of the orientation or of the
        /// model frame after it is a conflict.
        #[arg(long)]
        expected_revision: Option<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
}

/// Which threshold a cloud query uses.
#[derive(Debug, clap::Args)]
struct ThresholdArgs {
    /// Use this threshold, 1 to 255 (else the saved one).
    #[arg(long, conflicts_with = "revision")]
    value: Option<u64>,
    /// With `--value`: keep only points with a support count at most this, 1 to 255.
    #[arg(long, requires = "value")]
    max: Option<u64>,
    /// Use the threshold (and maximum) saved in this revision (else the current one).
    #[arg(long)]
    revision: Option<String>,
}

impl ThresholdArgs {
    fn choice(self) -> ThresholdChoice {
        match (self.value, self.max) {
            (Some(min), Some(max)) => ThresholdChoice::Range { min, max },
            (Some(value), None) => ThresholdChoice::Value { value },
            (None, _) => ThresholdChoice::Saved { revision: self.revision },
        }
    }
}

#[derive(Debug, Subcommand)]
enum CloudCommand {
    /// Show the support-count histogram of a dense cloud, and what a threshold keeps.
    Histogram {
        project: PathBuf,
        /// The product header of the cloud.
        cloud: String,
        #[command(flatten)]
        threshold: ThresholdArgs,
    },
    /// Show a page of the points that a threshold keeps, in the order of the cloud.
    Points {
        project: PathBuf,
        cloud: String,
        #[command(flatten)]
        threshold: ThresholdArgs,
        /// The key of the first point (the `next` of the page before).
        #[arg(long)]
        from: Option<String>,
        /// Points in the page, 1 to 262144.
        #[arg(long, default_value_t = 1000)]
        limit: u64,
    },
    /// Show the octree of a dense cloud for the 3D view's levels of detail, or with `--node` the
    /// points of one node.
    Levels {
        project: PathBuf,
        /// The product header of the cloud.
        cloud: String,
        /// The node whose points to show.
        #[arg(long)]
        node: Option<u32>,
    },
}

#[derive(Debug, Subcommand)]
enum ProjectCommand {
    /// Make a new project: the head file `<name>.pxc` (the path) and its folder `<name>.files`
    /// beside it.
    Create {
        path: PathBuf,
        #[arg(long)]
        request_id: Option<String>,
    },
    /// Open a project and show its state (read-only).
    Open { path: PathBuf },
    /// Remove the stored data that nothing needs any more (no retained revision, unfinished
    /// job, open export, or pin reaches it), and show the size it frees. Matches and depth maps
    /// that a product holds stay.
    Clean {
        project: PathBuf,
        /// Only data that this program listed at least this long ago goes: `0s`, `30m`, `24h`,
        /// `2d` (default `24h`; each run of this program starts the period again, so a run on
        /// its own removes only with a shorter one, such as `0s`).
        #[arg(long)]
        grace: Option<String>,
        /// Remove nothing: show what would go and its size.
        #[arg(long)]
        dry_run: bool,
    },
}

/// The terms of `images orient` that a photo may have of its own.
#[derive(Debug, Args)]
struct OwnTermArgs {
    /// One principal point per sensor (`sensor`) or one per photo, the focal length and
    /// distortion shared (`photo`: for phones with sensor-shift stabilisation).
    #[arg(long)]
    principal_point: Option<String>,
    /// One focal length per sensor (`sensor`) or one per photo under a prior about its
    /// sensor's, the principal point and distortion shared (`photo`: for photos taken at
    /// another focus).
    #[arg(long)]
    focal_length: Option<String>,
    /// Under `--focal-length photo`: the standard deviation of a photo's focal length about
    /// its sensor's, percent (default 0.1).
    #[arg(long)]
    focal_length_prior: Option<String>,
}

#[derive(Debug, Subcommand)]
enum ImagesCommand {
    /// Add a folder of photos to the block: the whole folder, or only the files named after it.
    Add {
        project: PathBuf,
        folder: PathBuf,
        /// Files in the folder (relative paths); none adds the whole folder.
        files: Vec<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
    /// Locate moved photos: search a folder for the images whose bytes are not at their
    /// recorded location (or for the images named), by content hash, and point the project at
    /// the files found. The result lists the images found, not found, and not checked.
    Relink {
        project: PathBuf,
        /// The folder to search (its subfolders too).
        folder: PathBuf,
        /// Image labels to look for; none: every image whose source is not found.
        images: Vec<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
    /// Use the changed photos: accept the other bytes that the last ingest found at the path of
    /// the images marked "source changed" (or of the images named). The current products become
    /// out of date, and the next run computes again what came from them.
    UseChanged {
        project: PathBuf,
        /// Image labels; none: every image marked "source changed".
        images: Vec<String>,
        /// The revision the choice was made on: an image list that changed since is refused.
        #[arg(long)]
        expected_revision: Option<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
    /// Read the photos of the source folders into the image inventory (the ingest step).
    Ingest {
        project: PathBuf,
        /// `on` (the default): a full start calibration in the XMP (drone DewarpData and the
        /// like) is a provisional start of its sensor; `off`: not used.
        #[arg(long)]
        xmp_calibration: Option<String>,
        /// `on`: keep the position accuracy of the XMP (RTK standard deviations); `off` (the
        /// default): not used.
        #[arg(long)]
        xmp_accuracy: Option<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
    /// Measure the sharpness and the blur width of the photos for the review (the image quality
    /// step). Optional: no other step needs it. `images list` shows the values, and `images
    /// exclude --below-sharpness` compares them.
    Quality {
        project: PathBuf,
        #[arg(long)]
        request_id: Option<String>,
    },
    /// Import masks: one mask file per photo in a folder, named by a pattern; or --clear. A
    /// mask is in the stored pixel frame of its photo and valid above 128. The next ingest
    /// reads them.
    Masks {
        project: PathBuf,
        /// The mask folder.
        folder: Option<PathBuf>,
        /// The name of the mask of a photo, with `{filename}` for the file name of the photo
        /// without its extension (default `{filename}_mask.png`).
        #[arg(long)]
        pattern: Option<String>,
        /// Remove the mask import.
        #[arg(long)]
        clear: bool,
        #[arg(long)]
        request_id: Option<String>,
    },
    /// Exclude images from the steps after ingest (match, depth, orthomosaic): by label, and
    /// with --below-sharpness every image whose sharpness score is below the value. They stay
    /// in the inventory with their features.
    Exclude {
        project: PathBuf,
        /// Image labels, as the image list shows them.
        images: Vec<String>,
        /// Also exclude every eligible image with a sharpness score below this value (see
        /// `images list --sort sharpness`; there is no default value). Needs the scores of
        /// `images quality`; an image with no score is not excluded.
        #[arg(long)]
        below_sharpness: Option<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
    /// Include excluded images again: by label, or --all.
    Include {
        project: PathBuf,
        /// Image labels.
        images: Vec<String>,
        /// Include every excluded image.
        #[arg(long)]
        all: bool,
        #[arg(long)]
        request_id: Option<String>,
    },
    /// Find features in the eligible images, match all pairs, verify them, and build the tie
    /// points (the match step).
    Match(MatchArgs),
    /// Orient the images from the matches: camera poses, one calibration per sensor, and the
    /// tie points (the orient step).
    Orient {
        project: PathBuf,
        /// The calibration terms to adjust for every sensor, words joined by commas (f, cx, cy,
        /// k1 to k4, p1 to p4, b1, b2), or `none` (else each sensor keeps its saved states).
        #[arg(long)]
        terms: Option<String>,
        /// The automatic choice of terms that the images cannot determine: on (the default) or off.
        #[arg(long)]
        auto_terms: Option<String>,
        /// The fewest images that support a published tie point, 2 to 1000 (default 2).
        #[arg(long)]
        min_track_length: Option<u32>,
        #[command(flatten)]
        own: OwnTermArgs,
        /// `new` (the default) orients every image again; `continue` orients the images that the
        /// current orientation has no pose for on it (with none, a new orientation).
        #[arg(long)]
        start: Option<String>,
        /// Under `--start continue`: `keep` (the default) holds the current orientation's
        /// cameras, calibrations and points; `adjust` adjusts every image from them.
        #[arg(long)]
        base: Option<String>,
        /// Overlapping sub-models: `auto` (the default: where a set does not fit one piece), `on`
        /// or `off`.
        #[arg(long)]
        partition: Option<String>,
        /// The most own images of a sub-model: `auto` (the default: from the node's memory) or a
        /// count.
        #[arg(long)]
        submodel_size: Option<String>,
        /// `on` (the default) or `off`: the sub-model review mode, each sub-model apart with one
        /// held calibration per sensor (dense matching refuses it).
        #[arg(long)]
        global_adjustment: Option<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
    /// Show a page of the images of the image inventory.
    List {
        project: PathBuf,
        /// The index of the first image (the `next` of the page before).
        #[arg(long)]
        from: Option<String>,
        /// Images in the page, 1 to 10,000.
        #[arg(long, default_value_t = 1000)]
        limit: u64,
        /// The order: `id`, or `sharpness` (lowest first).
        #[arg(long, value_parser = parse_sort, default_value = "id")]
        sort: ImageSort,
    },
    /// Show the sensors of the image inventory: the start of each, its source, and why a sensor
    /// has no focal length.
    Sensors { project: PathBuf },
    /// Show a page of the file report of the image inventory: every listed file once.
    Files {
        project: PathBuf,
        /// The index of the first file (the `next` of the page before).
        #[arg(long)]
        from: Option<String>,
        /// Files in the page, 1 to 10,000.
        #[arg(long, default_value_t = 1000)]
        limit: u64,
    },
    /// Give the thumbnail of an image (a JPEG in the display orientation, as bytes).
    Thumbnail {
        project: PathBuf,
        /// The image id.
        image: String,
    },
}

/// The options of `images match` (their own arguments struct: the parser of `ImagesCommand` stays
/// small).
#[derive(Debug, Args)]
struct MatchArgs {
    project: PathBuf,
    /// The image size of detection: `2x` (an upscale), `full`, `1/2` (the default), `1/4` or `1/8` of the photo
    /// side; positions stay in full-image pixels.
    #[arg(long)]
    size: Option<String>,
    /// Key points per image: `auto` (1,000 per megapixel, at least 8,000, at most 40,000)
    /// or a whole number; 0 keeps all.
    #[arg(long)]
    feature_limit: Option<String>,
    /// Tie points per image: a minimum, with a bounded surplus (default 4,000); 0 keeps all.
    #[arg(long)]
    tie_point_limit: Option<u64>,
    /// The rate of `--feature-limit auto`: key points per megapixel (default 1,000).
    #[arg(long)]
    feature_limit_per_mpx: Option<u64>,
    /// The pairs to match: `all` (every pair), `list` (the pairs of `--pairs-file`), `order`
    /// (a window in capture order per camera body), `position` (the nearest cameras by GNSS
    /// position), `similarity` (the most similar images by global descriptor) or `combined`
    /// (the default: the union of order, position and similarity, each with its share of the
    /// budget).
    #[arg(long)]
    pair_selection: Option<String>,
    /// With `--pair-selection list`: a text file with one pair of image labels per line (two
    /// labels split by a comma or by white space; `#` starts a comment line).
    #[arg(long)]
    pairs_file: Option<PathBuf>,
    /// With a selective mode: the pairs each image proposes: the window in capture order
    /// (half on each side), or the k nearest (default 48).
    #[arg(long)]
    pair_neighbours: Option<u64>,
    /// With `order` or `combined`: `open` (the default) or `closed` (the last and first
    /// images are neighbours: orbits, turntables).
    #[arg(long)]
    pair_loop: Option<String>,
    /// With a selective mode: the most pairs one image proposes (default 64).
    #[arg(long)]
    pair_budget: Option<u64>,
    /// With `similarity` or `combined`: when the matched pairs leave the images in separate
    /// parts, or in parts joined by weak links alone, the most pairs to other parts that one
    /// image proposes for a second look (default 64; 0 turns it off).
    #[arg(long)]
    pair_rescue: Option<u64>,
    /// With `combined`: the percent of the budget for the window in capture order (default
    /// 25; with `--pair-share-position` below 100: similarity has the rest).
    #[arg(long)]
    pair_share_order: Option<u64>,
    /// With `combined`: the percent of the budget for the nearest cameras by position
    /// (default 25; unused when the images have no position).
    #[arg(long)]
    pair_share_position: Option<u64>,
    /// With `combined`: the percent of similarity's share kept for images outside the window
    /// in capture order, for loop closures (default 25).
    #[arg(long)]
    pair_share_outside_window: Option<u64>,
    /// Guided matching: `on` (the default) matches each verified pair a second time near
    /// its geometry, `off` keeps the first matches only.
    #[arg(long, value_parser = switch)]
    guided_matching: Option<Switch>,
    /// Tie points that stay fixed in the image (dust, overlays): `on` (the default) marks
    /// them so the orientation leaves them out until it checks them; `off`.
    #[arg(long, value_parser = switch)]
    stationary_filter: Option<Switch>,
    /// Local contrast equalisation before detection, for dark scenes: `off` (the default) or
    /// `on`.
    #[arg(long, value_parser = switch)]
    local_contrast: Option<Switch>,
    /// The imported masks in detection: `off` (the default) or `on` (no key point from a
    /// masked pixel).
    #[arg(long, value_parser = switch)]
    mask_keypoints: Option<Switch>,
    /// The imported masks on tie points: `off` (the default) or `on` (no tie point
    /// observation on a masked pixel).
    #[arg(long, value_parser = switch)]
    mask_tie_points: Option<Switch>,
    #[arg(long)]
    request_id: Option<String>,
}

#[derive(Debug, Subcommand)]
enum CamerasCommand {
    /// Export the oriented cameras of a component in the model frame to a new folder: the camera
    /// JSON (paths relative to the folder), and the COLMAP text model when the camera model maps
    /// exactly (the export_cameras step).
    Export {
        project: PathBuf,
        /// The folder to make (its parent must exist; it must not exist unless --replace).
        output: PathBuf,
        /// Replace an earlier export of this project in that folder.
        #[arg(long)]
        replace: bool,
        /// `original_photos` or `undistorted_images` (no default).
        #[arg(long)]
        mode: Option<String>,
        /// How COLMAP names an image: `file` (its path under --image-root; default) or `label`.
        #[arg(long)]
        names: Option<String>,
        /// The folder that COLMAP image names are relative to (no default; with --names file
        /// only).
        #[arg(long)]
        image_root: Option<PathBuf>,
        /// Write the tie points with the cameras: `on` (default) or `off` (a COLMAP model with no
        /// point and no observation).
        #[arg(long)]
        tie_points: Option<String>,
        /// A shift subtracted after the frame transform, `x,y,z` in file units (default `0,0,0`).
        #[arg(long, allow_hyphen_values = true)]
        shift: Option<String>,
        /// The component, when the orientation has several.
        #[arg(long)]
        component: Option<u32>,
        /// The COLMAP model: `text` (default) or `binary`.
        #[arg(long)]
        colmap_encoding: Option<String>,
        /// The file beside cameras.json: `colmap` (default) or `xml`, the camera XML that the
        /// reference app imports (original photos only; cameras named by label).
        #[arg(long)]
        format: Option<String>,
        /// Undistorted images: the principal point of a written pinhole, `kept` (default) or `centred`.
        #[arg(long)]
        principal_point: Option<String>,
        /// Undistorted images: `kept` (default; fx and fy as calibrated) or `square` (fx = fy).
        #[arg(long)]
        pixels: Option<String>,
        /// Undistorted images: `cover` (default; every usable pixel, in several views when one pinhole cannot hold a photo) or `one_cropped` (one view of the photo's size).
        #[arg(long)]
        views: Option<String>,
        /// Undistorted images: `png` (default), `jpeg` or `tiff`.
        #[arg(long)]
        image_format: Option<String>,
        /// Undistorted images: the JPEG quality, 1 to 100 (default 90).
        #[arg(long)]
        jpeg_quality: Option<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
}

// Parsed once per call: the step settings of `make`, flat for clap, cost nothing worth boxing.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Subcommand)]
enum OrthomosaicCommand {
    /// Make the plan-view orthomosaic of a surface: looking down the up axis of the model frame,
    /// coloured from the photos (the orthomosaic step).
    Make {
        project: PathBuf,
        /// The surface: `full` (the mesh) or `decimated`; else the decimated surface when there
        /// is one, else the full one.
        #[arg(long)]
        surface: Option<String>,
        /// The ground pixel: `auto` (the default, from the photo resolution on the surface) or
        /// a positive number in model units.
        #[arg(long)]
        pixel_size: Option<String>,
        /// The largest side of the raster in pixels (at least 2), in place of a numeric pixel
        /// size: the pixel is set so that the longer side has at most this many pixels.
        #[arg(long, conflicts_with = "pixel_size")]
        long_side: Option<u64>,
        /// A rectangle of the plan in model units, `MIN_X,MIN_Y,MAX_X,MAX_Y`: the raster covers
        /// only this part (default: the whole work volume).
        #[arg(long, allow_hyphen_values = true)]
        region: Option<String>,
        /// Which enclosed holes the fill closes from their borders: `holes` (the default: gaps of
        /// the surface and parts no photo sees), `gaps` (gaps of the surface only, each with its
        /// plane and camera checks) or `off`.
        #[arg(long)]
        fill: Option<String>,
        /// The blend of the photos' colours across the seams: `pyramid` (the default) or `off`
        /// (each pixel from one photo alone).
        #[arg(long)]
        blend: Option<String>,
        /// The seams between the photos: `score` (the default: each pixel from its best photo by
        /// the score) or `content` (the seams moved to where the photos agree, round what differs
        /// between them).
        #[arg(long)]
        seams: Option<String>,
        /// With `--seams content`: the size of the map the seams move on, `full`, `1/2`, `1/4`
        /// (the default) or `1/8` of the raster per side.
        #[arg(long)]
        seam_scale: Option<String>,
        /// With `--seams content`: how strongly a pixel stays with its best photo by the score, a
        /// number of at least 0 (default 1; 0 leaves the choice to the image content).
        #[arg(long)]
        seam_stay: Option<String>,
        /// Which face of a vertical line is the surface: `front_facing` (the highest face that
        /// faces up) or `topmost` (the highest face whatever its facing; the default).
        #[arg(long)]
        top_surface: Option<String>,
        /// The side the raster is seen from: `top` (the default), `bottom`, `front`, `back`,
        /// `left`, `right` of the model frame, or `view` (with `--view`).
        #[arg(long)]
        projection: Option<String>,
        /// The view of `--projection view`: the rotation `W,X,Y,Z` whose matrix has as columns
        /// the view's right, up and backward (towards the viewer) directions in the model frame.
        #[arg(long, allow_hyphen_values = true)]
        view: Option<String>,
        /// The colour enhancement: `off` (the default) or `on` (dark parts lifted, the
        /// brightness evened, colours a little stronger; the product is then no source of colour measurements).
        #[arg(long)]
        colour_enhancement: Option<String>,
        /// With the enhancement on: how far the levels stretch to the full range, 0 to 1 (default
        /// 0; for a veiled scene).
        #[arg(long)]
        enhancement_contrast: Option<String>,
        /// With the enhancement on: the lightness of the median, `auto` (the default: half way to
        /// 0.53), `keep`, or a number from 0.2 to 0.8.
        #[arg(long)]
        enhancement_brightness: Option<String>,
        /// With the enhancement on: how strongly dark parts are lifted, 0 to 1 (default 0.5).
        #[arg(long)]
        enhancement_shadows: Option<String>,
        /// With the enhancement on: how much stronger the colours get, 0 to 1 (default 0.4).
        #[arg(long)]
        enhancement_saturation: Option<String>,
        /// The ghosting filter: `off` (the default) or `on` (samples that disagree with most of
        /// the best photos, such as a car in only some photos, are left out of the seams and the
        /// blend).
        #[arg(long)]
        ghosting_filter: Option<String>,
        /// With the filter on: the size at which the photos are compared, `full`, `1/2`, `1/4`
        /// (the default) or `1/8` of the output pixel.
        #[arg(long)]
        ghosting_size: Option<String>,
        /// With the filter on: the difference of contrast that is no ghost, 0.01 to 5 (default
        /// 0.15).
        #[arg(long)]
        ghosting_tolerance: Option<String>,
        /// With the filter on: the photos that vote, at least 3 (default 5).
        #[arg(long)]
        ghosting_views: Option<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
    /// Export an orthomosaic as a PNG, JPEG, or TIFF with a mask file (no data, filled, observed)
    /// and a side file with the full grid in the model frame, to a new folder of that name. The
    /// grid has no scale: the side file says "scale not known".
    Export {
        project: PathBuf,
        /// The folder to make (its parent must exist; it must not exist unless --replace).
        output: PathBuf,
        /// The product header of the orthomosaic (else the one current orthomosaic of the block).
        #[arg(long)]
        orthomosaic: Option<String>,
        /// Replace an earlier export of this project in that folder.
        #[arg(long)]
        replace: bool,
        /// `png` (the default), `jpeg`, or `tiff`. A JPEG side over 65,500 pixels is written as a
        /// TIFF, with a warning.
        #[arg(long)]
        format: Option<String>,
        /// The JPEG quality, 1 to 100 (the default is 90); for `jpeg`, and for `tiff` with
        /// `--tiff-compression jpeg`.
        #[arg(long)]
        jpeg_quality: Option<u64>,
        /// The colour under no data: `black` (the default) or `white`.
        #[arg(long)]
        background: Option<String>,
        /// Also write a smaller copy with this long side in pixels (at least 1).
        #[arg(long)]
        copy_long_side: Option<u64>,
        /// The compression of a TIFF: `none` (the default), `lzw`, `deflate`, or `jpeg` (lossy,
        /// no alpha: the pixel states are in the mask file only); for `tiff` only.
        #[arg(long)]
        tiff_compression: Option<String>,
        /// The layout of a TIFF: `auto` (the default: tiled), `tiled`, or `strips`; for `tiff` only.
        #[arg(long)]
        tiff_layout: Option<String>,
        /// `auto` (the default: BigTIFF only when classic TIFF cannot hold the image) or `on`; for
        /// `tiff` only.
        #[arg(long)]
        bigtiff: Option<String>,
        /// A world file beside each image (`.pgw`, `.jgw`, `.tfw`; the grid in six lines, for a
        /// raster parallel to the XY plane of the model frame): `off` (the default) or `on`.
        #[arg(long)]
        world_file: Option<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
    /// Show the grid of an orthomosaic (levels, pixel size, unit, pixel counts) and, with
    /// `--region`, one rectangle of a level: its colours and pixel states (0 empty, 1 filled,
    /// 2 observed).
    Region {
        project: PathBuf,
        /// The product header of the orthomosaic.
        orthomosaic: String,
        /// `level,x0,y0,w,h`: level 0 is the full raster; at most 512 × 512 pixels.
        #[arg(long, value_parser = region_ask)]
        region: Option<parallaxcraft_client::RegionAsk>,
    },
}

#[derive(Debug, Subcommand)]
enum DepthMapsCommand {
    /// Build the depth maps of the oriented images in the model frame, from the current image
    /// list, orientation, and model frame of the block.
    Build {
        project: PathBuf,
        /// The depth map size, a fraction of the photo side: `full`, `1/2` (the default), `1/4`,
        /// `1/8`, or `1/16`.
        #[arg(long)]
        size: Option<String>,
        /// The strength of small-region removal: `off`, `keep_detail` (the default), `balanced`,
        /// or `remove_more`.
        #[arg(long)]
        filter: Option<String>,
        /// The neighbour images of each depth map, 1 to 16 (the default is 16).
        #[arg(long)]
        neighbours: Option<u64>,
        /// The depth method: `propagation` (the default: a few hypotheses per pixel, spread from
        /// its neighbours) or `sweep` (every depth tested).
        #[arg(long)]
        method: Option<String>,
        /// The propagation's passes per level times this, 1 to 8 (the default is 1).
        #[arg(long)]
        passes: Option<u64>,
        /// The estimation: `a` (the default: one estimation, then the filter) or `a_b` (a second
        /// estimation that also checks each depth against the neighbours' maps; about twice the
        /// time; needs the propagation).
        #[arg(long)]
        variant: Option<String>,
        /// Whether the imported masks and image circles act: `on` (the default: a masked pixel
        /// gets no depth and gives no support) or `off`.
        #[arg(long)]
        masks: Option<String>,
        /// The revision that you saw: an orientation or a model frame that changed since is a
        /// conflict.
        #[arg(long)]
        expected_revision: Option<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum DenseCloudCommand {
    /// Make the dense cloud of a component from its depth maps.
    Make {
        project: PathBuf,
        /// The header of the depth product (else the one current depth product of the block).
        #[arg(long)]
        depth: Option<String>,
        /// The density in percent, 1 to 400 (default 100): the point spacing is the depth
        /// footprint divided by the square root of density/100.
        #[arg(long)]
        density: Option<u64>,
        /// Fuse a partial depth product (the cloud is then partial).
        #[arg(long)]
        partial_input: bool,
        /// Point colours, `on` (default) or `off`: off reads no photo, which saves time, and
        /// the cloud and its export have no colour.
        #[arg(long, value_parser = ["on", "off"])]
        colours: Option<String>,
        /// The most images that check one point, `none` (default: every image that gives the
        /// point a sample) or 1 to 255 (those with the largest sample weight); the confidence
        /// of a point is then at most this.
        #[arg(long)]
        max_check_images: Option<String>,
        /// The local component id that the depth product must be of.
        #[arg(long)]
        component: Option<u32>,
        #[arg(long)]
        request_id: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum PointsCommand {
    /// Export a dense cloud as a PLY or text file (the points in the range of the saved
    /// confidence filter; normals, colours and confidence by default) with a side file of the
    /// frame, to a new folder of that name.
    Export {
        project: PathBuf,
        /// The folder to make (its parent must exist; it must not exist unless --replace).
        output: PathBuf,
        /// The header of the dense cloud (else the one current dense cloud of the block).
        #[arg(long)]
        cloud: Option<String>,
        /// Replace an earlier export of this project in that folder.
        #[arg(long)]
        replace: bool,
        /// `ply` (the default) or `text` (one point a line; the side file names the columns).
        #[arg(long)]
        format: Option<String>,
        /// `binary` (the default) or `ascii`; for `ply` only.
        #[arg(long)]
        ply_encoding: Option<String>,
        /// Normals, `on` (the default) or `off`.
        #[arg(long)]
        normals: Option<String>,
        /// Colours, `on` (the default: when the cloud has them) or `off`.
        #[arg(long)]
        colours: Option<String>,
        /// The confidence (support count) of each point, `on` (the default) or `off`.
        #[arg(long)]
        confidence: Option<String>,
        /// A shift subtracted from every coordinate, `x,y,z` in model units (default `0,0,0`).
        #[arg(long, allow_hyphen_values = true)]
        shift: Option<String>,
        /// `dense_cloud` (the default) or `tie_points` (the tie points of the orientation of the
        /// model frame: no confidence, no normals, not filtered by the saved threshold).
        #[arg(long)]
        source: Option<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum OrientationCommand {
    /// Show the cameras and a page of the tie points of one component of an orientation, in
    /// its internal frame.
    Points {
        project: PathBuf,
        /// The product header of the orientation.
        orientation: String,
        /// The local id of the component (else the one with the most cameras).
        #[arg(long)]
        component: Option<u32>,
        /// The index of the first tie point (the `next` of the page before).
        #[arg(long)]
        from: Option<String>,
        /// Tie points in the page, 1 to 100000.
        #[arg(long, default_value_t = 1000)]
        limit: u64,
        /// Give each tie point of the page this value (`max_error_px`, `max_error_normalised`,
        /// `images`, `angle_deg`, `mean_scale_px`, `uncertainty_ratio`), and only the points
        /// whose value is in `--min`..`--max`, with their indices.
        /// `photo` gives each its colour in the photos, as the point export writes it.
        #[arg(long, value_parser = tie_point_colour)]
        colour_by: Option<parallaxcraft_commands::review::TiePointColour>,
        /// The smallest value shown (with --colour-by).
        #[arg(long, requires = "colour_by")]
        min: Option<String>,
        /// The largest value shown (with --colour-by).
        #[arg(long, requires = "colour_by")]
        max: Option<String>,
    },
    /// Show the review of one component of an orientation, read from the stored adjustment
    /// records: per sensor the terms with their states and standard deviations, the strong
    /// correlations, the valid region, the residual grid and radial profile with the radial
    /// warning, the distortion of the terms; the error numbers, the camera precision datum and
    /// the last solve.
    Review {
        project: PathBuf,
        /// The product header of the orientation.
        orientation: String,
        /// The local id of the component (else the one with the most cameras).
        #[arg(long)]
        component: Option<u32>,
    },
    /// Show a page of the camera error table of one component of an orientation.
    Cameras {
        project: PathBuf,
        /// The product header of the orientation.
        orientation: String,
        /// The local id of the component (else the one with the most cameras).
        #[arg(long)]
        component: Option<u32>,
        /// The column of the order: `image`, `projections`, `rms_px`, `mean_px`, `p95_px`,
        /// `max_px`, `rms_normalised`, `max_normalised`, `position_sigma`, `rotation_sigma`.
        #[arg(long, value_parser = snake::<parallaxcraft_commands::review::CameraSort>, default_value = "image")]
        sort: parallaxcraft_commands::review::CameraSort,
        /// The largest first.
        #[arg(long)]
        descending: bool,
        /// The index of the first row in that order (the `next` of the page before).
        #[arg(long)]
        from: Option<String>,
        /// Rows in the page, 1 to 10000.
        #[arg(long, default_value_t = 1000)]
        limit: u64,
    },
    /// Show the histogram and the percentiles of one tie-point value over a component of an
    /// orientation, and how many points a range keeps.
    Quality {
        project: PathBuf,
        /// The product header of the orientation.
        orientation: String,
        /// The local id of the component (else the one with the most cameras).
        #[arg(long)]
        component: Option<u32>,
        /// The value (`max_error_px`, `max_error_normalised`, `images`, `angle_deg`,
        /// `mean_scale_px`, `uncertainty_ratio`).
        #[arg(long, value_parser = snake::<parallaxcraft_commands::review::PointValue>, default_value = "max_error_px")]
        value: parallaxcraft_commands::review::PointValue,
        /// The smallest value of the range.
        #[arg(long)]
        min: Option<String>,
        /// The largest value of the range.
        #[arg(long)]
        max: Option<String>,
        /// The histogram bins, 1 to 1000 (default 40).
        #[arg(long)]
        bins: Option<u32>,
    },
}

#[derive(Debug, Subcommand)]
enum SurfaceCommand {
    /// Make the surface of a component with a colour per vertex from its depth maps, or a height
    /// field from its dense cloud (`--surface-type height_field`).
    Make {
        project: PathBuf,
        /// The header of the depth product (else the one current depth product of the block).
        #[arg(long)]
        depth: Option<String>,
        /// The minimum support count of a surface patch, 1 to 255, for this run only (else the
        /// saved confidence threshold).
        #[arg(long)]
        threshold: Option<u64>,
        /// Use a partial depth product (the surface is then partial).
        #[arg(long)]
        partial_input: bool,
        /// The vertex colours: `on` (default) or `off` (the surface is made without colours).
        #[arg(long)]
        colours: Option<String>,
        /// The method: `a` (truncated signed distance on voxel bricks) or `d` (histogram fusion
        /// with a TGV regulariser on an adaptive octree); else the step's default.
        #[arg(long)]
        method: Option<String>,
        /// How far the detail reduction may move the surface from the extracted one: RMS, as a
        /// share of the local sample size (smaller keeps more faces), or `none` for every
        /// extracted face; else the step's default.
        #[arg(long)]
        detail_tolerance: Option<String>,
        /// Method d joins the small pockets of its solved field to the larger component beside
        /// them: `on` (default) or `off`.
        #[arg(long)]
        specks: Option<String>,
        /// The local component id that the depth product must be of.
        #[arg(long)]
        component: Option<u32>,
        /// The surface type: `any` (default; from the depth maps) or `height_field` (one height
        /// per cell of a plan grid along the model frame's up axis, from the dense cloud: for
        /// vertical aerial blocks and terrain).
        #[arg(long)]
        surface_type: Option<String>,
        /// The dense cloud of a height field (its product header; else the one current dense
        /// cloud of the block).
        #[arg(long)]
        cloud: Option<String>,
        /// The cell rule of a height field: `robust` (default; the median point of the cell) or
        /// `highest` (the highest point: roofs and canopy).
        #[arg(long)]
        cell_rule: Option<String>,
        /// The cell size of a height field: `auto` (default; the cloud's spacing) or a number in
        /// model units.
        #[arg(long)]
        cell_size: Option<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
    /// Show a page of the faces of a surface: the positions and colours of their vertices.
    Mesh {
        project: PathBuf,
        /// The product header of the surface.
        surface: String,
        /// The index of the first face (the `next` of the page before).
        #[arg(long)]
        from: Option<String>,
        /// Faces in the page, 1 to 100000.
        #[arg(long, default_value_t = 1000)]
        limit: u64,
    },
    /// Show the display tree of a surface for the 3D view's levels of detail (made the first time
    /// it is asked: ask again while it says making), or with `--node` the faces of one node.
    Tiles {
        project: PathBuf,
        /// The product header of the surface.
        surface: String,
        /// The node whose faces to show.
        #[arg(long)]
        node: Option<u32>,
    },
    /// Export a surface with vertex colours as a PLY, OBJ, or glTF file with a side file, to a
    /// new folder of that name. The positions are in the model frame (glTF: Y up); the scale is
    /// not known.
    Export {
        project: PathBuf,
        /// The folder to make (its parent must exist; it must not exist unless --replace).
        output: PathBuf,
        /// The surface: `full` (the mesh) or `decimated`; else the decimated surface when there
        /// is one, else the full one.
        #[arg(long)]
        surface: Option<String>,
        /// Replace an earlier export of this project in that folder.
        #[arg(long)]
        replace: bool,
        /// `ply` (the default), `obj`, `gltf`, or `glb` (the glTF scene in one file).
        #[arg(long)]
        format: Option<String>,
        /// `binary` (the default) or `ascii`; for `ply` only.
        #[arg(long)]
        ply_encoding: Option<String>,
        /// A positive number: the assumed scale of a glTF, for viewing only. Required for
        /// `gltf` and `glb` (1 keeps the model units).
        #[arg(long)]
        gltf_scale: Option<String>,
        /// Normals, `off` (the default) or `on` (computed from the faces when the surface holds
        /// none).
        #[arg(long)]
        normals: Option<String>,
        /// Colours, `on` (the default: when the surface has them) or `off`.
        #[arg(long)]
        colours: Option<String>,
        /// The confidence (support count) of each vertex, `on` (the default: when the surface has
        /// it) or `off`.
        #[arg(long)]
        confidence: Option<String>,
        /// Digits after the decimal point of a position, 0 to 17 (default: the digits that give
        /// the value back); for `obj` and ASCII `ply` only.
        #[arg(long)]
        precision: Option<String>,
        /// A shift subtracted from every position, `x,y,z` in model units (default `0,0,0`).
        #[arg(long, allow_hyphen_values = true)]
        shift: Option<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
    /// Make a second surface with at most a face budget of faces, with new vertex colours; the
    /// full surface is kept. At or below the budget the surface is given back unchanged.
    Decimate {
        project: PathBuf,
        /// The face budget: the decimated surface has at most this many faces (required).
        #[arg(long)]
        budget: u64,
        /// The header of the full surface (else the one current surface of the block).
        #[arg(long)]
        surface: Option<String>,
        /// The method: `tiled` (default; tiles on every CPU thread, each to a share of the
        /// budget, then one ordered pass to it), `ordered` (one total order of collapses) or
        /// `parallel` (rounds of collapses that are each the cheapest in their neighbourhood, on
        /// every CPU thread); the same rules, other surfaces.
        #[arg(long)]
        method: Option<String>,
        #[arg(long)]
        request_id: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum PipelineCommand {
    /// Run a pipeline file (TOML, version 1; its JSON form when the name ends in .json) to its
    /// end.
    Run {
        file: PathBuf,
        #[arg(long)]
        request_id: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum JobCommand {
    /// Show a job and its result.
    Status { project: PathBuf, job: String },
    /// Cancel a job.
    Cancel { project: PathBuf, job: String },
    /// Pause a job; it can continue later (`job resume`).
    Pause { project: PathBuf, job: String },
    /// Continue a paused job, and run it in this process until it ends or pauses again.
    Resume { project: PathBuf, job: String },
    /// What the next run of a job's request would run again on the current project, and why
    /// (the job by its id or request id); it changes nothing.
    Again { project: PathBuf, job: String },
}

#[derive(Debug, Subcommand)]
enum ProductsCommand {
    /// Show the finished products of the block and the jobs of the project.
    List { project: PathBuf },
    /// Pin a product (by its id, as `products list` shows it): no clean-up removes it or what
    /// it needs.
    Pin {
        project: PathBuf,
        product: String,
        /// Take the pin away instead.
        #[arg(long)]
        unpin: bool,
    },
    /// Make a product current for its kind (by its id, as `products list` shows it), for
    /// example the full or the decimated surface: later steps that take the current product of
    /// the kind read it. Showing a product never makes it current.
    MakeCurrent {
        project: PathBuf,
        product: String,
        /// The revision that you saw (`products list`): refused when the products of the kind
        /// changed since.
        #[arg(long)]
        expected_revision: String,
        /// The component you work on: a product of another component is refused.
        #[arg(long)]
        component: Option<u32>,
        #[arg(long)]
        request_id: Option<String>,
    },
}

/// A request id when the user gives none: a retry of this call is then a new request.
fn new_request_id() -> String {
    let nanos =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    format!("cli-{}-{nanos}", std::process::id())
}

/// `level,x0,y0,w,h` as a region of a raster level.
fn region_ask(text: &str) -> Result<parallaxcraft_client::RegionAsk, String> {
    let n: Vec<u32> = text
        .split(',')
        .map(|t| t.trim().parse::<u32>().map_err(|_| format!("{t:?} is not a whole number")))
        .collect::<Result<_, _>>()?;
    let [level, x0, y0, w, h] = n[..] else { return Err("give level,x0,y0,w,h".into()) };
    Ok(parallaxcraft_client::RegionAsk { level, x0, y0, w, h })
}

/// A choice given by its snake-case name (the name of the JSON schema).
fn snake<T: serde::de::DeserializeOwned>(text: &str) -> Result<T, String> {
    serde_json::from_value(serde_json::Value::String(text.to_string())).map_err(|e| e.to_string())
}

/// What `orientation points --colour-by` colours by.
fn tie_point_colour(text: &str) -> Result<parallaxcraft_commands::review::TiePointColour, String> {
    snake(text).map_err(|_| format!("{text:?} is not `photo` or the name of a value"))
}

/// The order of `images list --sort`.
fn parse_sort(text: &str) -> Result<ImageSort, String> {
    match text {
        "id" => Ok(ImageSort::Id),
        "sharpness" => Ok(ImageSort::Sharpness),
        _ => Err(format!("{text:?} is not an order: id or sharpness")),
    }
}

/// The arguments of a runner process: with the trace of the run, when one is written.
fn runner_args(trace: Option<&std::path::Path>) -> Vec<String> {
    let mut args = vec!["runner".to_string()];
    if let Some(path) = trace {
        args.push("--trace".into());
        args.push(path.display().to_string());
    }
    args
}

fn absolute(path: PathBuf) -> PathBuf {
    std::path::absolute(&path).unwrap_or(path)
}

/// What one call of the program asks of the engine.
// Made once per call (a [`Command`]'s size: `parallaxcraft_commands::Command`).
#[allow(clippy::large_enum_variant)]
enum Request {
    Command(Command),
    Query(Query),
    Mcp {
        read: Vec<PathBuf>,
        write: Vec<PathBuf>,
    },
    /// `doctor`: a query whose exit code says whether a GPU is usable.
    Doctor(Query),
    View(parallaxcraft_commands::view::ViewCommand),
}

/// The request of a subcommand, or the exit code of a call that never reaches the engine.
fn request_of(top: Top) -> Result<Request, ExitCode> {
    let command = match top {
        Top::View { command } => {
            return view::command_of(command).map(Request::View).map_err(|e| {
                eprintln!("{e}");
                ExitCode::from(2)
            });
        }
        Top::Runner => {
            return Err(ExitCode::from(u8::try_from(parallaxcraft_worker::runner_main()).unwrap_or(2)));
        }
        Top::Commands => {
            print_json(&command_list());
            return Err(ExitCode::SUCCESS);
        }
        Top::Project { command: ProjectCommand::Create { path, request_id } } => Command::ProjectCreate {
            path: absolute(path),
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::Project { command: ProjectCommand::Open { path } } => {
            Command::ProjectOpen { path: absolute(path) }
        }
        Top::Project { command: ProjectCommand::Clean { project, grace, dry_run } } => {
            Command::ProjectClean { project: absolute(project), grace, dry_run }
        }
        Top::Products { command: ProductsCommand::Pin { project, product, unpin } } => {
            Command::ProductsPin { project: absolute(project), product, unpin }
        }
        Top::Products {
            command:
                ProductsCommand::MakeCurrent { project, product, expected_revision, component, request_id },
        } => Command::ProductsMakeCurrent {
            project: absolute(project),
            product,
            expected_revision,
            component,
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::Images { command: ImagesCommand::Add { project, folder, files, request_id } } => {
            Command::ImagesAdd {
                project: absolute(project),
                folder: absolute(folder),
                files,
                request_id: request_id.unwrap_or_else(new_request_id),
            }
        }
        Top::Images { command: ImagesCommand::Relink { project, folder, images, request_id } } => {
            Command::ImagesRelink {
                project: absolute(project),
                folder: absolute(folder),
                images,
                request_id: request_id.unwrap_or_else(new_request_id),
            }
        }
        Top::Images {
            command: ImagesCommand::UseChanged { project, images, expected_revision, request_id },
        } => Command::ImagesUseChanged {
            project: absolute(project),
            images,
            expected_revision,
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::Images { command: ImagesCommand::Exclude { project, images, below_sharpness, request_id } } => {
            Command::ImagesExclude {
                project: absolute(project),
                images,
                below_sharpness,
                request_id: request_id.unwrap_or_else(new_request_id),
            }
        }
        Top::Images { command: ImagesCommand::Include { project, images, all, request_id } } => {
            Command::ImagesInclude {
                project: absolute(project),
                images,
                all,
                request_id: request_id.unwrap_or_else(new_request_id),
            }
        }
        Top::Images {
            command: ImagesCommand::Ingest { project, xmp_calibration, xmp_accuracy, request_id },
        } => Command::ImagesIngest {
            project: absolute(project),
            xmp_calibration,
            xmp_accuracy,
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::Images { command: ImagesCommand::Quality { project, request_id } } => Command::ImagesQuality {
            project: absolute(project),
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::Images { command: ImagesCommand::Masks { project, folder, pattern, clear, request_id } } => {
            Command::ImagesMasks {
                project: absolute(project),
                folder: folder.map(absolute),
                pattern,
                clear,
                request_id: request_id.unwrap_or_else(new_request_id),
            }
        }
        Top::Sensors { command: SensorsCommand::Split { project, sensor, images, by, request_id } } => {
            Command::SensorsSplit {
                project: absolute(project),
                sensor,
                by,
                images,
                request_id: request_id.unwrap_or_else(new_request_id),
            }
        }
        Top::Sensors { command: SensorsCommand::Merge { project, sensors, into, request_id } } => {
            Command::SensorsMerge {
                project: absolute(project),
                sensors,
                into,
                request_id: request_id.unwrap_or_else(new_request_id),
            }
        }
        Top::Sensors { command: SensorsCommand::Assign { project, sensor, images, request_id } } => {
            Command::SensorsAssign {
                project: absolute(project),
                images,
                sensor,
                request_id: request_id.unwrap_or_else(new_request_id),
            }
        }
        Top::Sensors {
            command:
                SensorsCommand::Set {
                    project,
                    sensor,
                    clear,
                    model,
                    values,
                    fixed,
                    free,
                    focal_mm,
                    pixel_mm,
                    lens_preset,
                    lens_fov,
                    request_id,
                },
        } => Command::SensorsSet {
            project: absolute(project),
            sensor,
            clear,
            model,
            values,
            fixed,
            free,
            focal_mm,
            pixel_mm,
            lens_preset,
            lens_fov,
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::Images {
            command:
                ImagesCommand::Match(MatchArgs {
                    project,
                    size,
                    feature_limit,
                    tie_point_limit,
                    feature_limit_per_mpx,
                    pair_selection,
                    pairs_file,
                    pair_neighbours,
                    pair_loop,
                    pair_budget,
                    pair_rescue,
                    pair_share_order,
                    pair_share_position,
                    pair_share_outside_window,
                    guided_matching,
                    stationary_filter,
                    local_contrast,
                    mask_keypoints,
                    mask_tie_points,
                    request_id,
                }),
        } => Command::ImagesMatch {
            project: absolute(project),
            size,
            feature_limit,
            tie_point_limit,
            feature_limit_per_mpx,
            pair_selection,
            pairs_file: pairs_file.map(absolute),
            pair_neighbours,
            pair_loop,
            pair_budget,
            pair_rescue,
            pair_share_order,
            pair_share_position,
            pair_share_outside_window,
            guided_matching,
            stationary_filter,
            local_contrast,
            mask_keypoints,
            mask_tie_points,
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::Images {
            command:
                ImagesCommand::Orient {
                    project,
                    terms,
                    auto_terms,
                    min_track_length,
                    own: OwnTermArgs { principal_point, focal_length, focal_length_prior },
                    start,
                    base,
                    partition,
                    submodel_size,
                    global_adjustment,
                    request_id,
                },
        } => Command::ImagesOrient {
            project: absolute(project),
            terms,
            auto_terms,
            min_track_length,
            principal_point,
            focal_length,
            focal_length_prior,
            start,
            base,
            partition,
            submodel_size,
            global_adjustment,
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::Orthomosaic { command: OrthomosaicCommand::Region { project, orthomosaic, region } } => {
            return Ok(Request::Query(Query::OrthomosaicRegion {
                project: absolute(project),
                orthomosaic,
                region,
            }));
        }
        Top::Cameras {
            command:
                CamerasCommand::Export {
                    project,
                    output,
                    replace,
                    mode,
                    names,
                    image_root,
                    tie_points,
                    shift,
                    component,
                    colmap_encoding,
                    format,
                    principal_point,
                    pixels,
                    views,
                    image_format,
                    jpeg_quality,
                    request_id,
                },
        } => Command::CamerasExport {
            project: absolute(project),
            output: absolute(output),
            replace,
            mode,
            names,
            image_root: image_root.map(absolute),
            tie_points,
            shift,
            component,
            settings: [
                ("colmap_encoding", colmap_encoding),
                ("format", format),
                ("principal_point", principal_point),
                ("pixels", pixels),
                ("views", views),
                ("image_format", image_format),
                ("jpeg_quality", jpeg_quality),
            ]
            .into_iter()
            .filter_map(|(k, v)| v.map(|v| (k.to_string(), v)))
            .collect(),
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::Orthomosaic {
            command:
                OrthomosaicCommand::Make {
                    project,
                    surface,
                    pixel_size,
                    long_side,
                    region,
                    fill,
                    blend,
                    seams,
                    seam_scale,
                    seam_stay,
                    top_surface,
                    projection,
                    view,
                    colour_enhancement,
                    enhancement_contrast,
                    enhancement_brightness,
                    enhancement_shadows,
                    enhancement_saturation,
                    ghosting_filter,
                    ghosting_size,
                    ghosting_tolerance,
                    ghosting_views,
                    request_id,
                },
        } => Command::OrthomosaicMake {
            project: absolute(project),
            surface,
            pixel_size,
            long_side,
            region,
            fill,
            blend,
            seams,
            seam_scale,
            seam_stay,
            top_surface,
            projection,
            view,
            colour_enhancement,
            enhancement_contrast,
            enhancement_brightness,
            enhancement_shadows,
            enhancement_saturation,
            ghosting_filter,
            ghosting_size,
            ghosting_tolerance,
            ghosting_views,
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::Pipeline { command: PipelineCommand::Run { file, request_id } } => Command::PipelineRun {
            workflow: WorkflowSource::File { path: absolute(file) },
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::Mcp { read_roots, write_roots } => {
            return Ok(Request::Mcp { read: read_roots, write: write_roots });
        }
        Top::Doctor { project, bundle } => return Ok(Request::Doctor(Query::Doctor { project, bundle })),
        Top::DepthMaps {
            command:
                DepthMapsCommand::Build {
                    project,
                    size,
                    filter,
                    neighbours,
                    method,
                    passes,
                    variant,
                    masks,
                    expected_revision,
                    request_id,
                },
        } => Command::DepthMapsBuild {
            project: absolute(project),
            size,
            filter,
            neighbours,
            method,
            passes,
            variant,
            masks,
            expected_revision,
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::DenseCloud {
            command:
                DenseCloudCommand::Make {
                    project,
                    depth,
                    density,
                    partial_input,
                    colours,
                    max_check_images,
                    component,
                    request_id,
                },
        } => Command::DenseCloudMake {
            project: absolute(project),
            depth,
            density,
            partial_input,
            colours,
            max_check_images,
            component,
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::Points {
            command:
                PointsCommand::Export {
                    project,
                    output,
                    cloud,
                    replace,
                    format,
                    ply_encoding,
                    normals,
                    colours,
                    confidence,
                    shift,
                    source,
                    request_id,
                },
        } => Command::PointsExport {
            project: absolute(project),
            cloud,
            output: absolute(output),
            replace,
            format,
            ply_encoding,
            normals,
            colours,
            confidence,
            shift,
            source,
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::Surface {
            command:
                SurfaceCommand::Make {
                    project,
                    depth,
                    threshold,
                    partial_input,
                    colours,
                    method,
                    detail_tolerance,
                    specks,
                    component,
                    surface_type,
                    cloud,
                    cell_rule,
                    cell_size,
                    request_id,
                },
        } => Command::SurfaceMake {
            project: absolute(project),
            depth,
            cloud,
            surface_type,
            cell_rule,
            cell_size,
            threshold,
            partial_input,
            colours,
            method,
            detail_tolerance,
            specks,
            component,
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::Orientation {
            command:
                OrientationCommand::Points { project, orientation, component, from, limit, colour_by, min, max },
        } => {
            return Ok(Request::Query(Query::OrientationPoints {
                project: absolute(project),
                orientation,
                component,
                from,
                limit,
                colouring: colour_by.map(|value| parallaxcraft_commands::review::PointColouring {
                    value,
                    min,
                    max,
                }),
            }));
        }
        Top::Orientation { command: OrientationCommand::Review { project, orientation, component } } => {
            return Ok(Request::Query(Query::OrientationReview {
                project: absolute(project),
                orientation,
                component,
            }));
        }
        Top::Orientation {
            command:
                OrientationCommand::Cameras { project, orientation, component, sort, descending, from, limit },
        } => {
            return Ok(Request::Query(Query::OrientationCameras {
                project: absolute(project),
                orientation,
                component,
                sort,
                descending,
                from,
                limit,
            }));
        }
        Top::Orientation {
            command: OrientationCommand::Quality { project, orientation, component, value, min, max, bins },
        } => {
            return Ok(Request::Query(Query::OrientationQuality {
                project: absolute(project),
                orientation,
                component,
                value,
                min,
                max,
                bins,
            }));
        }
        Top::Surface { command: SurfaceCommand::Tiles { project, surface, node } } => {
            return Ok(Request::Query(Query::SurfaceTiles { project: absolute(project), surface, node }));
        }
        Top::Surface { command: SurfaceCommand::Mesh { project, surface, from, limit } } => {
            return Ok(Request::Query(Query::SurfaceMesh {
                project: absolute(project),
                surface,
                from,
                limit,
                spread: None,
            }));
        }
        Top::Orthomosaic {
            command:
                OrthomosaicCommand::Export {
                    project,
                    output,
                    orthomosaic,
                    replace,
                    format,
                    jpeg_quality,
                    background,
                    copy_long_side,
                    tiff_compression,
                    tiff_layout,
                    bigtiff,
                    world_file,
                    request_id,
                },
        } => Command::OrthomosaicExport {
            project: absolute(project),
            orthomosaic,
            output: absolute(output),
            replace,
            format,
            jpeg_quality,
            background,
            copy_long_side,
            tiff_compression,
            tiff_layout,
            bigtiff,
            world_file,
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::Surface {
            command:
                SurfaceCommand::Export {
                    project,
                    output,
                    surface,
                    replace,
                    format,
                    ply_encoding,
                    gltf_scale,
                    normals,
                    colours,
                    confidence,
                    precision,
                    shift,
                    request_id,
                },
        } => Command::SurfaceExport {
            project: absolute(project),
            surface,
            output: absolute(output),
            replace,
            format,
            ply_encoding,
            gltf_scale,
            normals,
            colours,
            confidence,
            precision,
            shift,
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::Surface {
            command: SurfaceCommand::Decimate { project, budget, surface, method, request_id },
        } => Command::SurfaceDecimate {
            project: absolute(project),
            surface,
            budget,
            method,
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::Job { command: JobCommand::Status { project, job } } => {
            Command::JobStatus { project: absolute(project), job }
        }
        Top::Job { command: JobCommand::Cancel { project, job } } => {
            Command::JobCancel { project: absolute(project), job }
        }
        Top::Job { command: JobCommand::Pause { project, job } } => {
            Command::JobPause { project: absolute(project), job }
        }
        Top::Job { command: JobCommand::Resume { project, job } } => {
            Command::JobResume { project: absolute(project), job }
        }
        Top::Job { command: JobCommand::Again { project, job } } => {
            return Ok(Request::Query(Query::JobAgain { project: absolute(project), job }));
        }
        Top::Estimate { file, command } => {
            let command = match (file, command.is_empty()) {
                (Some(file), true) => Command::PipelineRun {
                    workflow: WorkflowSource::File { path: absolute(file) },
                    request_id: new_request_id(),
                },
                (None, false) => {
                    let words = std::iter::once("parallaxcraft-cli".to_string()).chain(command);
                    let inner = Cli::try_parse_from(words).map_err(|e| {
                        let _ = e.print();
                        ExitCode::from(2)
                    })?;
                    match request_of(inner.command)? {
                        Request::Command(c) => c,
                        _ => {
                            eprintln!("estimate: the words after -- are not a job command");
                            return Err(ExitCode::from(2));
                        }
                    }
                }
                _ => {
                    eprintln!("estimate: give a pipeline file, or a job command after --");
                    return Err(ExitCode::from(2));
                }
            };
            return Ok(Request::Query(Query::Estimate { command: Box::new(command) }));
        }
        Top::Images { command: ImagesCommand::List { project, from, limit, sort } } => {
            return Ok(Request::Query(Query::ImagesList { project: absolute(project), from, limit, sort }));
        }
        Top::Images { command: ImagesCommand::Sensors { project } } => {
            return Ok(Request::Query(Query::ImagesSensors { project: absolute(project) }));
        }
        Top::Images { command: ImagesCommand::Files { project, from, limit } } => {
            return Ok(Request::Query(Query::ImagesFiles { project: absolute(project), from, limit }));
        }
        Top::Images { command: ImagesCommand::Thumbnail { project, image } } => {
            return Ok(Request::Query(Query::ImagesThumbnail { project: absolute(project), image }));
        }
        Top::Products { command: ProductsCommand::List { project } } => {
            return Ok(Request::Query(Query::ProductsList { project: absolute(project) }));
        }
        Top::ModelFrame {
            command:
                ModelFrameCommand::Set { project, component, box_points, up, expected_revision, request_id },
        } => Command::ModelFrameSet {
            project: absolute(project),
            component,
            box_points,
            up,
            expected_revision,
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::ModelFrame {
            command:
                ModelFrameCommand::Orient { project, component, rotation, reset, expected_revision, request_id },
        } => Command::ModelFrameOrient {
            project: absolute(project),
            component,
            rotation,
            reset,
            expected_revision,
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::WorkVolume { command: WorkVolumeCommand::Show { project, component } } => {
            return Ok(Request::Query(Query::WorkVolumeShow { project: absolute(project), component }));
        }
        Top::WorkVolume {
            command:
                WorkVolumeCommand::Set {
                    project,
                    component,
                    centre,
                    extents,
                    rotation,
                    expected_revision,
                    request_id,
                },
        } => Command::WorkVolumeSet {
            project: absolute(project),
            component,
            centre,
            extents,
            rotation,
            expected_revision,
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::Threshold {
            command: ThresholdCommand::Save { project, value, max, expected_revision, request_id },
        } => Command::ConfidenceThresholdSave {
            project: absolute(project),
            value,
            max,
            expected_revision,
            request_id: request_id.unwrap_or_else(new_request_id),
        },
        Top::Cloud { command: CloudCommand::Histogram { project, cloud, threshold } } => {
            return Ok(Request::Query(Query::CloudHistogram {
                project: absolute(project),
                cloud,
                threshold: threshold.choice(),
            }));
        }
        Top::Cloud { command: CloudCommand::Levels { project, cloud, node } } => {
            return Ok(Request::Query(Query::CloudLevels { project: absolute(project), cloud, node }));
        }
        Top::Cloud { command: CloudCommand::Points { project, cloud, threshold, from, limit } } => {
            return Ok(Request::Query(Query::CloudPoints {
                project: absolute(project),
                cloud,
                threshold: threshold.choice(),
                from,
                limit,
                spread: None,
            }));
        }
    };
    Ok(Request::Command(command))
}

fn exit_code(status: Status) -> ExitCode {
    match status {
        Status::Ok | Status::Partial => ExitCode::SUCCESS,
        Status::Refused | Status::Unsupported => ExitCode::from(2),
        _ => ExitCode::from(1),
    }
}

fn print_json<T: serde::Serialize>(result: &T) {
    match serde_json::to_string_pretty(result) {
        Ok(text) => println!("{text}"),
        Err(e) => eprintln!("cannot write the result: {e}"),
    }
}

/// The time table of the stages that ran (plans/speed.md §S7), on standard error so that the
/// result on standard output stays one JSON object.
fn print_speed(result: &parallaxcraft_commands::CommandResult) {
    let rows = parallaxcraft_commands::speed::SpeedRecord::of(result);
    if !rows.is_empty() {
        eprint!("{}", parallaxcraft_commands::speed::table(&rows, None, None));
    }
}

/// How often the time of a run is written to a terminal (one line, written over), and to
/// anything else (a log: a line each time).
const SHOWN_ON_TERMINAL: Duration = Duration::from_secs(1);
const SHOWN_IN_LOG: Duration = Duration::from_secs(30);

/// Executes a command and shows the time of its run on standard error: the whole run, used and
/// left, and the step that runs under its own name (plans/fv/jobs.md §4.7). Standard output
/// stays the one JSON object of the result.
fn execute_shown(client: &mut InProcessClient, command: Command) -> parallaxcraft_commands::CommandResult {
    let control = JobControl::new();
    let shown = Arc::clone(&control);
    let (ended, wait) = std::sync::mpsc::channel::<()>();
    let watcher = std::thread::spawn(move || {
        let terminal = std::io::stderr().is_terminal();
        let every = if terminal { SHOWN_ON_TERMINAL } else { SHOWN_IN_LOG };
        let mut wrote = false;
        // Ends when the command has its result: the sender is gone.
        while wait.recv_timeout(every) == Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
            let snapshot = shown.latest().map(|s| s.result);
            let Some(time) = snapshot.filter(|r| r.status == Status::Running).and_then(|r| r.time) else {
                continue;
            };
            if terminal {
                // Back to the start of the line, and clear what the last one left; a line longer
                // than the terminal is cut at its edge (no wrap), so it stays one line.
                eprint!("\r\x1b[2K\x1b[?7l{}\x1b[?7h", time.line());
                wrote = true;
            } else {
                eprintln!("{}", time.line());
            }
        }
        if wrote {
            eprintln!();
        }
    });
    let result = client.execute_with(command, &control);
    drop(ended);
    if watcher.join().is_err() {
        eprintln!("the display of the time left stopped early");
    }
    result
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    // The trace of a run: this process writes the file; its runner processes, started with the
    // same path, write parts beside it that this one merges when it ends (after its runners).
    let trace_path =
        cli.trace.clone().or_else(|| std::env::var_os(TRACE_VARIABLE).map(PathBuf::from)).map(absolute);
    let _trace = trace_path.as_ref().and_then(|path| {
        let install = if matches!(cli.command, Top::Runner) {
            craft_trace_event::Trace::part
        } else {
            craft_trace_event::Trace::root
        };
        install(path, TRACE_TARGETS).map_err(|e| eprintln!("trace: {e}")).ok()
    });
    // The machine and the run's processes, sampled into the trace while it is written (busy
    // cores, memory, disk; pxc-srrt). Declared after the trace: it stops before the trace is
    // written.
    let _sampler = (_trace.is_some() && !matches!(cli.command, Top::Runner))
        .then(parallaxcraft_worker::sampler::Sampler::start);
    if let Some(text) = &cli.memory_gib {
        match parallaxcraft_worker::admission::parse_memory_setting(text) {
            Ok(bytes) => parallaxcraft_worker::admission::set_memory_setting(bytes),
            Err(e) => {
                eprintln!("--memory-gib: {e}");
                return ExitCode::from(2);
            }
        }
    }
    let request = match request_of(cli.command) {
        Ok(r) => r,
        Err(code) => return code,
    };
    let program = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("cannot find this program: {e}");
            return ExitCode::from(2);
        }
    };
    let execution = Execution::Processes {
        command: RunnerCommand { program, args: runner_args(trace_path.as_deref()) },
        slots: cli.slots.unwrap_or_else(parallaxcraft_worker::default_slots),
        gpu: cli.gpu.clone(),
        runners: parallaxcraft_engine::RunnerPool::default(),
    };
    let node = "local";
    let mut client = InProcessClient { node: node.into(), execution };
    match request {
        Request::Doctor(query) => {
            let result = client.query(query);
            print_json(&result);
            let usable = result.doctor.as_ref().is_some_and(|d| d.gpu["usable_gpu"] == true);
            match result.status {
                Status::Ok if usable => ExitCode::SUCCESS,
                Status::Ok => ExitCode::from(1),
                status => exit_code(status),
            }
        }
        Request::Mcp { read, write } => mcp::serve(&read, &write, node, client.execution),
        Request::Command(command) => {
            let result = execute_shown(&mut client, command);
            print_json(&result);
            print_speed(&result);
            exit_code(result.status)
        }
        Request::View(command) => {
            let software = cli.gpu.as_ref().is_some_and(|g| !g.allows_gpu());
            view::finish(&view::run(command, &mut client, software))
        }
        Request::Query(query) => {
            let mut result = client.query(query.clone());
            // The colours are made in this process: it waits for them.
            while result.photo_colours == Some(parallaxcraft_commands::review::PhotoColours::Making) {
                std::thread::sleep(std::time::Duration::from_millis(50));
                result = client.query(query.clone());
            }
            print_json(&result);
            exit_code(result.status)
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    use super::Cli;

    /// `commands` lists every registered command, and the step parameters with the groups of
    /// the stage schema that the dialogs show (pxc-985s).
    #[test]
    fn the_command_list_gives_every_command_and_the_step_groups() {
        let list = super::command_list();
        assert_eq!(list["commands"].as_array().map(Vec::len), Some(parallaxcraft_commands::COMMANDS.len()));
        let step =
            |kind: &str| list["steps"].as_array().and_then(|s| s.iter().find(|s| s["kind"] == kind)).cloned();
        let matching = step("match").expect("the match step");
        let size = matching["params"].as_array().and_then(|p| p.iter().find(|p| p["key"] == "size")).cloned();
        assert_eq!(size.map(|p| p["group"].clone()), Some(serde_json::json!("detection")));
    }

    /// A registered command with no subcommand in the CLI would be a command that one of the
    /// three adapters does not reach (app subplan §3.5, "Parity test").
    #[test]
    fn every_registered_command_has_a_cli_path() {
        let root = Cli::command();
        let missing: Vec<&str> = parallaxcraft_commands::COMMANDS
            .iter()
            .filter(|info| {
                let mut at = Some(&root);
                for word in info.cli {
                    at = at.and_then(|c| c.find_subcommand(word));
                }
                at.is_none()
            })
            .map(|info| info.id)
            .collect();
        assert!(missing.is_empty(), "commands with no CLI path: {missing:?}");
    }

    /// The review queries of the CLI and of MCP (whose tool arguments are the query's JSON) are
    /// one query: the CLI's own words for the choices are the schema's names, so the two adapters
    /// ask the engine the same and show the same numbers (M1-10, pxc-ruj0).
    #[test]
    fn review_queries_of_the_cli_and_mcp_are_one_query() {
        use clap::Parser;
        use parallaxcraft_commands::Query;
        // The CLI makes the project path absolute (on Windows "/p" gains a drive); MCP gets it so.
        let p = super::absolute(std::path::PathBuf::from("/p")).to_string_lossy().into_owned();
        let cases = [
            (
                "orientation cameras /p ab --component 1 --sort rms_normalised --descending --limit 5",
                serde_json::json!({"query": "orientation_cameras", "project": p, "orientation": "ab",
                    "component": 1, "sort": "rms_normalised", "descending": true, "limit": 5}),
            ),
            (
                "orientation quality /p ab --value angle_deg --min 2 --bins 20",
                serde_json::json!({"query": "orientation_quality", "project": p, "orientation": "ab",
                    "value": "angle_deg", "min": "2", "bins": 20}),
            ),
            (
                "orientation points /p ab --from 0 --limit 9 --colour-by images --max 3",
                serde_json::json!({"query": "orientation_points", "project": p, "orientation": "ab",
                    "from": "0", "limit": 9, "colouring": {"value": "images", "max": "3"}}),
            ),
            (
                "orientation points /p ab --limit 9 --colour-by photo",
                serde_json::json!({"query": "orientation_points", "project": p, "orientation": "ab",
                    "limit": 9, "colouring": {"value": "photo"}}),
            ),
            (
                "orientation review /p ab",
                serde_json::json!({"query": "orientation_review", "project": p, "orientation": "ab"}),
            ),
        ];
        for (words, mcp) in cases {
            let cli =
                super::Cli::try_parse_from(std::iter::once("parallaxcraft-cli").chain(words.split(' ')))
                    .unwrap_or_else(|e| panic!("{words}: {e}"));
            let Ok(super::Request::Query(from_cli)) = super::request_of(cli.command) else {
                panic!("{words}: not a query");
            };
            let from_mcp: Query = serde_json::from_value(mcp).unwrap_or_else(|e| panic!("{words}: {e}"));
            assert_eq!(from_cli, from_mcp, "{words}");
        }
    }
}
