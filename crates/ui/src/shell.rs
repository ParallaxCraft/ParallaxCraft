//! The shell: its state, what it sends to the engine, and how it takes the answers.
//!
//! The shell holds no project state of its own (plans/fv/platform.md §3.9): what it shows comes
//! from the engine's answers, and every action is a registered command or query sent through
//! the [`Backend`]. Drawing is in [`crate::panes`].

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use craft_host::{PickId, PickRequest};
use parallaxcraft_client::{
    CloudSpread, Command, CommandResult, ImageRow, ImageSort, JobControl, JobRow, ProductRow, Query,
    RegionAsk, SensorRow, Status, ThresholdChoice,
};
use parallaxcraft_commands::enabled::{EnabledContext, enabled};
use parallaxcraft_commands::review::{PhotoColours, TiePointColour};
use parallaxcraft_commands::view::{ShownProduct, ViewAction, ViewCamera, ViewState};
use parallaxcraft_pipeline::info::IMAGE_EXTENSIONS;
use parallaxcraft_types::APP_NAME;
use parallaxcraft_types::project_path::{HEAD_FILE_EXTENSION, ProjectPaths};
use parallaxcraft_view3d::layer::{Geometry, Layer, Topology};
use parallaxcraft_view3d::lod::TreeAnswer;
use parallaxcraft_view3d::products::colours_query;

use crate::backend::{Answer, Backend, Request};
use crate::dialog::{Dialog, Preflight};
use crate::images::{FileList, ImageList, PAGE};
use crate::inventory::{InventoryTab, Thumbnails, files_of};
use crate::jobs::{CloseRule, JobView};
use crate::log::{Level, Log};
use crate::raster::RasterView;
use crate::stages::c04::{VolumeDialog, WorkVolumes};
use crate::stages::c07::ThresholdDialog;
use crate::stages::c10::OrthoDialog;
use crate::stages::c11::ExportDialog;
use crate::stages::{StageUi, pages_of};
use crate::tr::Tr;

/// What a ticket was for.
#[derive(Clone, Debug)]
enum Pending {
    Command {
        id: &'static str,
        runs_job: bool,
        then_open: Option<PathBuf>,
    },
    Products {
        generation: u64,
    },
    ImagesPage {
        generation: u64,
        page: u64,
    },
    /// The histogram of the threshold dialog; `saved` when it asked for the saved value.
    Histogram {
        generation: u64,
        saved: bool,
    },
    /// The saved threshold shown by the export dialog (C11).
    ExportThreshold {
        generation: u64,
    },
    FilesPage {
        generation: u64,
        page: u64,
    },
    Sensors {
        generation: u64,
    },
    Thumbnail {
        hash: String,
    },
    /// A page of the layer of `product` (its header), filled page by page, for the show of it
    /// numbered `show`: of the sample level `spread` when the layer is read by levels; `first`:
    /// the first page of its level.
    LayerPage {
        show: u64,
        product: String,
        spread: Option<CloudSpread>,
        first: bool,
    },
    /// The tree of levels of detail of a surface or dense cloud shown in the 3D view
    /// (`surface.tiles`, `cloud.levels`), for the show of it numbered `show`.
    TileTree {
        show: u64,
        product: String,
    },
    /// The colours in the photos of the tie points from `first` of an orientation shown in the
    /// 3D view, for the show of it numbered `show`.
    TieColours {
        show: u64,
        product: String,
        first: u64,
    },
    /// The items of node `node` of the tree of the generation `generation` of a shown surface or
    /// cloud (a tree's generation names its layer: an answer for another is dropped).
    Tile {
        product: String,
        generation: u64,
        node: u32,
    },
    /// The grid of the orthomosaic of the Raster view.
    RasterInfo {
        generation: u64,
    },
    /// The work volume of a frame of the 3D view.
    WorkVolume {
        generation: u64,
        frame: String,
    },
    /// The work volume that fills the dialog of the numbers.
    VolumeDialog {
        generation: u64,
    },
    /// A tile of the Raster view.
    RasterTile {
        generation: u64,
        ask: RegionAsk,
    },
    /// The dry run that fills the clean-up dialog.
    CleanupScan {
        generation: u64,
    },
    /// The preflight estimate of the open stage dialog.
    Estimate {
        generation: u64,
    },
    /// What the next run of the job shown would run again.
    JobAgain {
        job: String,
    },
    /// The revision of the image list, for "Use the changed photos".
    UseChangedRevision {
        generation: u64,
    },
    /// The estimate of "Use the changed photos".
    UseChangedEstimate {
        generation: u64,
    },
    /// The estimate of the "Run pipeline file" dialog.
    PipelineEstimate {
        generation: u64,
    },
    /// The report of `doctor`.
    Doctor,
    /// The review of the Review pane (`orientation.review`).
    Review {
        generation: u64,
    },
    /// A page of the camera table of the Review pane (`orientation.cameras`).
    ReviewCameras {
        generation: u64,
    },
    /// The histogram of a tie-point value of the Review pane (`orientation.quality`).
    ReviewQuality {
        generation: u64,
    },
}

/// The dialog "Clean up project" (plans/fv/jobs.md §4.5 "Lifetime and clean-up": it shows the
/// size that it will free before it removes anything): the counts of a dry run, then Remove.
#[derive(Clone, Debug, Default)]
pub struct CleanupDialog {
    /// The counts of the dry run (`clean.removable_bytes`, ...), once it has answered.
    pub counts: Option<BTreeMap<String, u64>>,
    /// Why nothing can be removed, or why the scan failed.
    pub refusal: Option<String>,
}

impl CleanupDialog {
    fn count(&self, key: &str) -> u64 {
        self.counts.as_ref().and_then(|c| c.get(key)).copied().unwrap_or(0)
    }

    /// Why Remove cannot run, if it cannot.
    pub fn blocked(&self) -> Option<String> {
        match (&self.counts, &self.refusal) {
            (_, Some(why)) => Some(why.clone()),
            (None, None) => Some("The project is being scanned.".into()),
            (Some(_), None) if self.count("clean.removable") == 0 => {
                Some("Nothing can be removed now.".into())
            }
            _ => None,
        }
    }

    /// The lines of the dialog, in English (the window translates the fixed words).
    pub fn lines(&self) -> Vec<String> {
        if self.counts.is_none() {
            return vec!["Scanning the project…".into()];
        }
        vec![
            format!(
                "Can be removed now: {} items, {}.",
                self.count("clean.removable"),
                size_text(self.count("clean.removable_bytes"))
            ),
            format!(
                "Waiting: {} items, {} (each goes 24 hours after this program first saw that nothing needs it).",
                self.count("clean.waiting"),
                size_text(self.count("clean.waiting_bytes"))
            ),
            format!(
                "Kept: {} items (products, unfinished jobs, open exports, pins).",
                self.count("clean.kept")
            ),
            "Matches and depth maps that a product holds stay.".into(),
        ]
    }
}

/// The dialog "Use the changed photos" (plans/plan.md §3.4; app subplan W10 "Photos were moved
/// or changed"): before OK it shows which photos it takes and how much computes again (the
/// engine's estimate of `images.use_changed`); OK sends the command at the revision of the image
/// list that estimate read, so a list changed in between is refused, not taken in silence.
#[derive(Clone, Debug, Default)]
pub struct UseChangedDialog {
    /// The photos to take, by label; empty: every photo marked "source changed".
    pub images: Vec<String>,
    /// The revision of the image list (`images.list`), sent as the expected revision.
    pub revision: Option<String>,
    /// The engine's notes on the choice: the photos it takes and the products that go out of
    /// date, or why it takes none.
    pub notes: Vec<String>,
    /// The estimate of what runs again; None while it is asked.
    pub preflight: Option<Preflight>,
}

impl UseChangedDialog {
    /// Why OK cannot run yet, if it cannot.
    pub fn blocked(&self) -> Option<String> {
        match (&self.revision, &self.preflight) {
            (None, _) | (_, None) => Some("The project is being read.".into()),
            (_, Some(Preflight::NotKnown(why))) => Some(why.clone()),
            (_, Some(p)) => p.refusal(),
        }
    }
}

/// A size in bytes for people: B, KB, MB, GB (powers of 1000).
pub fn size_text(bytes: u64) -> String {
    let units = ["B", "KB", "MB", "GB", "TB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1000.0 && unit + 1 < units.len() {
        value /= 1000.0;
        unit += 1;
    }
    if unit == 0 { format!("{bytes} B") } else { format!("{value:.1} {}", units[unit]) }
}

/// A path the user is asked for (the File menu actions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathAsk {
    NewProject,
    OpenProject,
    AddPhotos,
    AddPhotoFiles,
    /// "Locate photos": the folder where moved photos are now (`images.relink`).
    LocatePhotos,
    RunPipeline,
    /// "Save a diagnostic bundle": the folder in which `doctor` makes the bundle folder.
    DoctorBundle,
}

impl PathAsk {
    pub fn title(self) -> &'static str {
        match self {
            PathAsk::NewProject => "New project",
            PathAsk::OpenProject => "Open project",
            PathAsk::AddPhotos => "Add photos",
            PathAsk::AddPhotoFiles => "Add photo files",
            PathAsk::LocatePhotos => "Locate photos",
            PathAsk::RunPipeline => "Run pipeline file",
            PathAsk::DoctorBundle => "Save a diagnostic bundle",
        }
    }

    /// The registered command the action runs.
    pub fn command(self) -> &'static str {
        match self {
            PathAsk::NewProject => "project.create",
            PathAsk::OpenProject => "project.open",
            PathAsk::AddPhotos | PathAsk::AddPhotoFiles => "images.add",
            PathAsk::LocatePhotos => "images.relink",
            PathAsk::RunPipeline => "pipeline.run",
            PathAsk::DoctorBundle => "doctor",
        }
    }

    pub fn prompt(self) -> &'static str {
        match self {
            PathAsk::NewProject => "The new project's .pxc file (it must not exist):",
            PathAsk::OpenProject => "Project .pxc file, or its .files folder:",
            PathAsk::AddPhotos => "Folder of photos:",
            PathAsk::AddPhotoFiles => "Photo files, separated by ;",
            PathAsk::LocatePhotos => "Folder where the photos are now (its subfolders are searched too):",
            PathAsk::DoctorBundle => "Folder in which the bundle folder is made:",
            PathAsk::RunPipeline => "Pipeline file (.toml):",
        }
    }

    /// What the system's file picker of the action asks for: open, open several, folder or
    /// save, the file types, and the purpose whose last folder it starts in.
    pub fn request(self) -> PickRequest {
        let title = self.title();
        match self {
            PathAsk::NewProject => PickRequest::save("project")
                .title(title)
                .filter(format!("{APP_NAME} project"), &["pxc"])
                .file_name("project.pxc")
                .suggested_extension("pxc"),
            PathAsk::OpenProject => {
                PickRequest::open("project").title(title).filter(format!("{APP_NAME} project"), &["pxc"])
            }
            PathAsk::AddPhotos | PathAsk::LocatePhotos => PickRequest::folder("photos").title(title),
            PathAsk::DoctorBundle => PickRequest::folder("bundle").title(title),
            PathAsk::AddPhotoFiles => {
                PickRequest::open_many("photos").title(title).filter("Photos", IMAGE_EXTENSIONS)
            }
            PathAsk::RunPipeline => {
                PickRequest::open("pipeline").title(title).filter("Pipeline file", &["toml", "json"])
            }
        }
    }
}

/// The system's file picker of the path asked for ([`Shell::path_ask`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathPick {
    /// To be filed through the host's file service on the next pass.
    Wanted,
    /// Filed; its answer comes on a later pass.
    Waiting(PickId),
}

/// The tree of levels of detail of a shown surface or dense cloud, or the colours in the photos
/// of shown tie points, until the view has them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TreeAsk {
    /// The show of the product it belongs to.
    show: u64,
    /// An ask is on its way.
    waiting: bool,
    /// When to ask again (the engine was making it), in the view's time (s).
    again_at: f64,
}

/// How long the view waits before it asks again for a display tree, or for the colours of tie
/// points, that the engine is making.
const TREE_AGAIN_S: f64 = 0.5;

/// The page reads of a product shown in the 3D view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LayerRead {
    /// The show of the product the reads belong to.
    pub show: u64,
    /// A page is on its way.
    pub reading: bool,
    kind: String,
    /// The most vertices the view holds of it.
    budget: u64,
    /// The vertices it holds.
    shown: u64,
    /// The items of the product (points, faces), when its row counts them.
    total: Option<u64>,
    /// The sample levels not asked for yet (none: a layer read in plain order).
    levels: VecDeque<CloudSpread>,
    /// Whether the levels cover every rank, so the whole product comes.
    all_ranks: bool,
    /// The pages asked for and not answered.
    in_flight: u32,
}

/// The state of the shell.
pub struct Shell {
    pub(crate) tr: Tr,
    backend: Box<dyn Backend>,
    pub(crate) entries: Vec<&'static StageUi>,
    next_ticket: u64,
    pending: BTreeMap<u64, Pending>,
    request_counter: u64,
    /// The open project.
    pub project: Option<PathBuf>,
    /// Why the open project is read-only (the engine's reason).
    pub read_only: Option<String>,
    /// The finished products of the block (durable records only).
    pub products: Vec<ProductRow>,
    /// The revision the products were read on: "Make current" sends it as the expected
    /// revision.
    pub revision: Option<String>,
    /// The status of the head revision, as the engine gives it with the products: the status
    /// area shows it.
    pub status: Option<parallaxcraft_client::StatusView>,
    /// The jobs of the project.
    pub project_jobs: Vec<JobRow>,
    /// The pinned artifacts of the project (product headers): no clean-up removes them.
    pub pinned: std::collections::BTreeSet<String>,
    /// The dialog "Clean up project".
    pub cleanup: Option<CleanupDialog>,
    cleanup_generation: u64,
    /// The dialog "Use the changed photos".
    pub use_changed: Option<UseChangedDialog>,
    use_changed_generation: u64,
    /// The dialog "Run pipeline file".
    pub pipeline: Option<crate::pipeline::PipelineDialog>,
    pipeline_generation: u64,
    /// The user's own keys (Preferences, Keyboard): the app saves them and gives them to the
    /// runtime with the command catalog.
    pub key_overrides: Arc<craft_keymap::Overrides>,
    /// The keyboard shortcuts dialog (craft-menu) over a copy of the window's keymap, while it is
    /// open.
    pub shortcuts: Option<(craft_keymap::Keymap, craft_menu::shortcuts::DialogState)>,
    products_generation: u64,
    pub images: ImageList,
    /// The file report of the inventory.
    pub files: FileList,
    /// The sensors of the inventory, or none: not known yet.
    pub sensors: Option<Vec<SensorRow>>,
    /// Why the sensors could not be read.
    pub sensors_problem: Option<String>,
    sensors_generation: u64,
    pub thumbnails: Thumbnails,
    /// The part of the inventory the Images pane shows.
    pub inventory_tab: InventoryTab,
    /// The image list shows thumbnails (else a plain table).
    pub show_thumbnails: bool,
    /// The order of the image list.
    pub image_sort: ImageSort,
    /// The sharpness value typed for "Exclude below" (no default: the user picks it).
    pub sharpness_below: String,
    /// The job that a command of this process runs or ran last.
    pub job: Option<JobView>,
    pub log: Log,
    pub close: CloseRule,
    pub dialog: Option<Dialog>,
    /// The confidence threshold dialog (C7).
    pub threshold: Option<ThresholdDialog>,
    threshold_generation: u64,
    estimate_generation: u64,
    /// What the next run of a job runs again (`job.again`): the job and the estimate line.
    pub again: Option<(String, String)>,
    /// The point export dialog (C11).
    pub export: Option<ExportDialog>,
    export_generation: u64,
    /// The plan-view orthomosaic dialog (C10).
    pub ortho: Option<OrthoDialog>,
    /// The export dialog of C13 (the orthomosaic or the surface).
    pub file_export: Option<crate::stages::c13::ExportDialog>,
    /// The format the last C13 export asked for, for the note of a fallback in its result.
    pub export_format: Option<String>,
    /// The Raster view: the orthomosaic shown and its tiles.
    pub raster: RasterView,
    /// The folder of the point export that runs or ran last, for the files its result names.
    pub exported_to: Option<PathBuf>,
    /// The files of the last point export sent.
    pub exported_files: Vec<PathBuf>,
    /// A path asked for, with the text typed so far.
    pub path_ask: Option<(PathAsk, String)>,
    /// The system's file picker of `path_ask`: the menu item opens it at once, Browse again.
    pub path_pick: Option<PathPick>,
    /// Whether the typed-path dialog of `path_ask` shows: only when no picker is on its way
    /// (none could open, or the window has no file service), never behind the picker the menu
    /// item opened.
    pub path_typed: bool,
    /// The state of the 3D view and its layers.
    pub view: ViewState,
    pub(crate) layers: Vec<Box<dyn Layer>>,
    /// Counts the layer sets: an answer asked for an earlier set is dropped.
    layers_generation: u64,
    /// The page reads of the shown layers, by product header. A page asked for an earlier show
    /// of a product (before it was hidden) is dropped.
    pub(crate) layer_reads: BTreeMap<String, LayerRead>,
    /// Numbers the shows of products in the 3D view.
    layer_shows: u64,
    /// The display trees of the shown surfaces the view waits for, by product header.
    tile_trees: BTreeMap<String, TreeAsk>,
    /// The shown orientations whose tie points wait for their colours, by product header.
    tie_colours: BTreeMap<String, TreeAsk>,
    /// A double click waiting for stored tiles of a surface (`crate::view`).
    pub(crate) pending_pick: Option<crate::view::PendingPick>,
    /// The 3D view has framed its products once (a new set of layers frames again).
    pub view_fitted: bool,
    /// The camera the view set when it framed its products: while the user has not moved it,
    /// a new model frame frames them again.
    pub(crate) auto_camera: Option<ViewCamera>,
    /// The work volumes of the components whose products are shown (C4).
    pub volumes: WorkVolumes,
    /// The dialog "Set work volume by numbers" (C4).
    pub volume_dialog: Option<VolumeDialog>,
    /// The sensors dialog (Tools, "Sensors…").
    pub sensors_dialog: Option<crate::sensors::SensorsDialog>,
    /// The mask import dialog (File, "Import masks…").
    pub masks_dialog: Option<crate::sensors::MasksDialog>,
    /// The result window of "Locate photos": its three lists, until the user closes it.
    pub relink: Option<parallaxcraft_commands::RelinkReport>,
    volume_generation: u64,
    /// The navigation mode of the 3D view (a user setting; the app saves and restores it).
    pub navigation: crate::navigate::Mode,
    /// The preferences (the GPU setting) and their dialog; the app saves and restores them.
    pub preferences: crate::prefs::Preferences,
    /// The memory the 3D view may fill: the vertices it holds of its products follow it (the app
    /// gives the GPU part from the device it draws on).
    pub view_memory: parallaxcraft_view3d::memory::ViewMemory,
    /// The view's time (s) at its last frame, and the vertices its memory held when last read
    /// (at most once a second: it reads the system's memory).
    view_time: f64,
    view_vertices: (f64, u64),
    /// The drag of the 3D view: the camera at the press and the press point.
    pub view_drag: Option<(parallaxcraft_commands::view::ViewCamera, egui::Pos2)>,
    /// The work volume box shows its handles in the 3D view (View, "Edit work volume box").
    pub box_edit: bool,
    /// A drag of a handle of the box: view state until it ends in one `work_volume.set`.
    pub box_drag: Option<crate::stages::c04::BoxEdit>,
    /// The rotate tool of the model frame shows its rings (View, "Turn model frame").
    pub frame_turn: bool,
    /// A drag of a ring of the rotate tool: view state until it ends in one
    /// `model_frame.orient`.
    pub frame_drag: Option<crate::stages::c04::FrameDrag>,
    /// The dialog "Turn model frame by numbers" (C4).
    pub orient_dialog: Option<crate::stages::c04::OrientDialog>,
    /// The product selected in the project tree (its header); the Properties pane shows it.
    pub selected: Option<String>,
    /// The component the user works on (chosen in the project tree): the next step dialogs take
    /// it as their `component`, and the status area names it. View state, never a revision.
    pub component: Option<u32>,
    /// The open groups and the open context menu of the project tree.
    pub tree: crate::tree::TreeState,
    /// The dialog values last run, by project folder and command (UI-016): a dialog opens with
    /// them. The pipeline file, the CLI and MCP never read them.
    pub remembered: Remembered,
    /// The progress window of the running job is moved to the background (UI-027); the Jobs pane
    /// still shows the job.
    pub progress_hidden: bool,
    /// When the shown job started, in seconds of the UI clock, for the time used.
    pub job_started_at: Option<f64>,
    /// The Review pane: the review of the current orientation, its camera table, a tie-point
    /// value and the colouring of the 3D view (M1-10).
    pub review: crate::review::ReviewState,
}

/// The remembered dialog values: project folder, then command, then the values.
pub type Remembered = BTreeMap<String, BTreeMap<String, crate::stages::Values>>;

impl std::fmt::Debug for Shell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Shell").field("project", &self.project).finish_non_exhaustive()
    }
}

impl Shell {
    /// A shell over `backend`, with the stage entries of the build.
    pub fn new(backend: Box<dyn Backend>, entries: Vec<&'static StageUi>) -> Self {
        Self {
            tr: Tr::default(),
            backend,
            entries,
            next_ticket: 1,
            pending: BTreeMap::new(),
            request_counter: 0,
            project: None,
            read_only: None,
            products: Vec::new(),
            revision: None,
            status: None,
            project_jobs: Vec::new(),
            pinned: Default::default(),
            cleanup: None,
            cleanup_generation: 0,
            use_changed: None,
            use_changed_generation: 0,
            pipeline: None,
            pipeline_generation: 0,
            key_overrides: Arc::default(),
            shortcuts: None,
            products_generation: 0,
            images: ImageList::default(),
            files: FileList::default(),
            sensors: None,
            sensors_problem: None,
            sensors_generation: 0,
            thumbnails: Thumbnails::default(),
            inventory_tab: InventoryTab::default(),
            show_thumbnails: true,
            image_sort: ImageSort::Id,
            sharpness_below: String::new(),
            job: None,
            log: Log::default(),
            close: CloseRule::default(),
            dialog: None,
            threshold: None,
            threshold_generation: 0,
            estimate_generation: 0,
            again: None,
            export: None,
            export_generation: 0,
            ortho: None,
            file_export: None,
            export_format: None,
            raster: RasterView::default(),
            exported_to: None,
            exported_files: Vec::new(),
            path_ask: None,
            path_pick: None,
            path_typed: false,
            view: ViewState::default(),
            layers: Vec::new(),
            layers_generation: 0,
            layer_reads: BTreeMap::new(),
            layer_shows: 0,
            tile_trees: BTreeMap::new(),
            tie_colours: BTreeMap::new(),
            pending_pick: None,
            view_fitted: false,
            auto_camera: None,
            volumes: WorkVolumes::default(),
            volume_dialog: None,
            sensors_dialog: None,
            masks_dialog: None,
            relink: None,
            volume_generation: 0,
            navigation: crate::navigate::Mode::default(),
            preferences: crate::prefs::Preferences::default(),
            view_memory: parallaxcraft_view3d::memory::ViewMemory::default(),
            view_time: 0.0,
            view_vertices: (f64::NEG_INFINITY, 0),
            view_drag: None,
            box_edit: false,
            box_drag: None,
            frame_turn: false,
            frame_drag: None,
            orient_dialog: None,
            selected: None,
            component: None,
            tree: crate::tree::TreeState::default(),
            remembered: Remembered::new(),
            progress_hidden: false,
            job_started_at: None,
            review: crate::review::ReviewState::default(),
        }
    }

    pub fn control(&self) -> Option<Arc<JobControl>> {
        self.backend.control()
    }

    /// Answers are awaited or a job runs: the window draws again soon.
    pub fn busy(&self) -> bool {
        !self.pending.is_empty() || self.job_running()
    }

    /// A job runs in this process.
    pub fn job_running(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.running)
    }

    /// What the enabled rule reads now.
    pub fn enabled_context(&self) -> EnabledContext {
        EnabledContext {
            project: self.project.is_some(),
            read_only: self.read_only.clone(),
            job_running: self.job_running(),
            job: self.job.as_ref().and_then(JobView::control_state),
            block: crate::stages::c05::block_inputs(&self.products),
        }
    }

    /// Whether a command can run now, or why not.
    pub fn enabled(&self, id: &str) -> Result<(), String> {
        enabled(id, &self.enabled_context())
    }

    fn request_id(&mut self) -> String {
        self.request_counter += 1;
        #[cfg(not(target_arch = "wasm32"))]
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        #[cfg(target_arch = "wasm32")]
        let stamp = 0u128;
        format!("gui-{}-{stamp}-{}", std::process::id(), self.request_counter)
    }

    fn submit(&mut self, request: Request, pending: Pending) {
        let ticket = self.next_ticket;
        self.next_ticket += 1;
        self.pending.insert(ticket, pending);
        self.backend.submit(ticket, request);
    }

    /// Sends a registered command, after its enabled rule.
    pub fn send(&mut self, command: Command, then_open: Option<PathBuf>) {
        let id = command.id();
        if let Err(reason) = self.enabled(id) {
            self.log.push(Level::Error, format!("{id}: {reason}"));
            return;
        }
        let runs_job = runs_job(&command);
        if runs_job {
            self.job = Some(JobView::started(id));
            self.progress_hidden = false;
            self.job_started_at = None;
        }
        self.submit(Request::Command(command), Pending::Command { id, runs_job, then_open });
    }

    /// Opens "Clean up project": a dry run scans first, so the dialog shows the size that a
    /// clean-up frees before anything is removed.
    pub fn open_cleanup(&mut self) {
        let Some(project) = self.project.clone() else { return };
        self.cleanup = Some(CleanupDialog::default());
        self.cleanup_generation += 1;
        let generation = self.cleanup_generation;
        let scan = Command::ProjectClean { project, grace: None, dry_run: true };
        self.submit(Request::Command(scan), Pending::CleanupScan { generation });
    }

    /// Opens "Use the changed photos" for `images` (labels; empty: every photo marked "source
    /// changed"): it reads the revision of the image list, then asks the estimate at it.
    pub fn open_use_changed(&mut self, images: Vec<String>) {
        let Some(project) = self.project.clone() else { return };
        self.use_changed = Some(UseChangedDialog { images, ..UseChangedDialog::default() });
        self.use_changed_generation += 1;
        let generation = self.use_changed_generation;
        let query = Query::ImagesList { project, from: None, limit: 1, sort: ImageSort::Id };
        self.submit(Request::Query(query), Pending::UseChangedRevision { generation });
    }

    /// Accepts the photos of the "Use the changed photos" dialog at the revision it read.
    pub fn run_use_changed(&mut self) {
        let (Some(project), Some(dialog)) = (self.project.clone(), self.use_changed.take()) else { return };
        let request_id = self.request_id();
        let command = Command::ImagesUseChanged {
            project,
            images: dialog.images,
            expected_revision: dialog.revision,
            request_id,
        };
        self.send(command, None);
    }

    /// Removes what the clean-up dialog showed (the engine marks again before each batch).
    pub fn run_cleanup(&mut self) {
        let Some(project) = self.project.clone() else { return };
        self.cleanup = None;
        self.send(Command::ProjectClean { project, grace: None, dry_run: false }, None);
    }

    /// Pins the product selected in the project tree, or takes its pin away.
    pub fn toggle_pin(&mut self) {
        let (Some(project), Some(product)) = (self.project.clone(), self.selected.clone()) else { return };
        let unpin = self.pinned.contains(&product);
        self.send(Command::ProductsPin { project, product, unpin }, None);
    }

    /// Makes the product selected in the project tree current for its kind: the registered edit
    /// `products.make_current` at the revision the tree was read on (app subplan §3.5: never a
    /// view action; showing a product does not do this). The chosen component goes with it for
    /// a product that names one, so a product of another component is refused.
    pub fn make_current(&mut self) {
        let (Some(project), Some(product)) = (self.project.clone(), self.selected.clone()) else { return };
        let Some(expected_revision) = self.revision.clone() else { return };
        let names_component =
            self.products.iter().any(|p| p.header == product && p.settings.contains_key("component"));
        let component = self.component.filter(|_| names_component);
        let request_id = self.request_id();
        let command =
            Command::ProductsMakeCurrent { project, product, expected_revision, component, request_id };
        self.send(command, None);
    }

    /// Why the product selected in the project tree cannot be made current, or none.
    pub fn make_current_refusal(&self) -> Option<String> {
        let Some(row) = self.selected.as_ref().and_then(|h| self.products.iter().find(|p| &p.header == h))
        else {
            return Some("Select a product in the project tree.".into());
        };
        if let Some(why) = &row.out_of_date {
            return Some(format!("The product is out of date ({why}): run its step again."));
        }
        if row.current {
            return Some("The product is current already.".into());
        }
        if self.revision.is_none() {
            return Some("The products are not read yet.".into());
        }
        None
    }

    /// Opens a project: the shell forgets what it showed and asks the engine again.
    pub fn open_project(&mut self, path: PathBuf) {
        self.project = Some(path);
        self.read_only = None;
        self.products.clear();
        self.revision = None;
        self.component = None;
        self.status = None;
        self.project_jobs.clear();
        self.pinned.clear();
        self.cleanup = None;
        self.use_changed = None;
        self.images.reset();
        self.layers.clear();
        self.layers_generation += 1;
        self.layer_reads.clear();
        self.tile_trees.clear();
        self.tie_colours.clear();
        self.pending_pick = None;
        self.view = ViewState::default();
        self.view_fitted = false;
        self.volumes.clear();
        self.volume_dialog = None;
        self.box_edit = false;
        self.box_drag = None;
        self.frame_turn = false;
        self.frame_drag = None;
        self.orient_dialog = None;
        self.selected = None;
        self.raster.close();
        self.refresh();
    }

    /// Asks again for the products, the jobs and the sensors; the image list and the file
    /// report start again.
    pub fn refresh(&mut self) {
        let Some(project) = self.project.clone() else { return };
        self.products_generation += 1;
        let generation = self.products_generation;
        self.submit(
            Request::Query(Query::ProductsList { project: project.clone() }),
            Pending::Products { generation },
        );
        self.images.reset();
        self.files.reset();
        self.sensors = None;
        self.sensors_problem = None;
        self.sensors_generation += 1;
        let generation = self.sensors_generation;
        self.submit(Request::Query(Query::ImagesSensors { project }), Pending::Sensors { generation });
        // The command may have changed a work volume, the model frame or the orientation.
        for (frame, component) in self.volumes.frames() {
            self.ask_volume(frame, component);
        }
    }

    /// Asks for the review of the current orientation (all three parts), for the component the
    /// pane shows (none: the one with the most cameras). An answer for an earlier ask is dropped.
    pub fn ask_review(&mut self, component: Option<u32>) {
        let Some(project) = self.project.clone() else { return };
        let target = crate::review::target(&self.products);
        let old = self.review.orientation.clone();
        self.review.start(target.clone(), component);
        // A colouring of an orientation no longer reviewed goes.
        if let Some(old) = old.filter(|o| Some(o) != target.as_ref()) {
            self.reread_layer(&old);
        }
        let Some(orientation) = target else { return };
        let generation = self.review.generation;
        self.submit(
            Request::Query(Query::OrientationReview {
                project: project.clone(),
                orientation: orientation.clone(),
                component,
            }),
            Pending::Review { generation },
        );
        self.ask_review_cameras(None);
        self.ask_review_quality();
    }

    /// Asks for a page of the camera table in the pane's order (from the first when `from` is
    /// none, which starts the table again).
    pub(crate) fn ask_review_cameras(&mut self, from: Option<String>) {
        let (Some(project), Some(orientation)) = (self.project.clone(), self.review.orientation.clone())
        else {
            return;
        };
        if from.is_none() {
            self.review.restart_cameras();
        }
        let generation = self.review.camera_generation;
        let query = Query::OrientationCameras {
            project,
            orientation,
            component: self.review.component,
            sort: self.review.sort,
            descending: self.review.descending,
            from,
            limit: crate::review::CAMERA_PAGE,
        };
        self.submit(Request::Query(query), Pending::ReviewCameras { generation });
    }

    /// Orders the camera table by a column: a second click on the same column turns the order.
    pub fn sort_review_cameras(&mut self, sort: parallaxcraft_commands::review::CameraSort) {
        if self.review.sort == sort {
            self.review.descending = !self.review.descending;
        } else {
            self.review.sort = sort;
            // An error column shows the largest first, the image id the lowest.
            self.review.descending = sort != parallaxcraft_commands::review::CameraSort::Image;
        }
        self.ask_review_cameras(None);
    }

    /// Asks for the histogram of the pane's tie-point value with its typed range.
    pub(crate) fn ask_review_quality(&mut self) {
        let (Some(project), Some(orientation)) = (self.project.clone(), self.review.orientation.clone())
        else {
            return;
        };
        self.review.quality_generation += 1;
        let generation = self.review.quality_generation;
        let query = Query::OrientationQuality {
            project,
            orientation,
            component: self.review.component,
            value: self.review.value,
            min: crate::review::bound(&self.review.min),
            max: crate::review::bound(&self.review.max),
            bins: None,
        };
        self.submit(Request::Query(query), Pending::ReviewQuality { generation });
    }

    /// Chooses the tie-point value of the pane: its histogram, and the colours of the 3D view
    /// when it colours the tie points.
    pub fn set_review_value(&mut self, value: parallaxcraft_commands::review::PointValue) {
        if self.review.value == value {
            return;
        }
        self.review.value = value;
        self.review.min.clear();
        self.review.max.clear();
        self.ask_review_quality();
        if self.review.colouring.is_some() {
            self.colour_tie_points(true);
        }
    }

    /// Colours the tie points of the shown orientation by the pane's value and shows only its
    /// range (`on`), or draws them in their colours in the photos again. A view choice: it
    /// changes no product.
    pub fn colour_tie_points(&mut self, on: bool) {
        let Some(orientation) = self.review.orientation.clone() else { return };
        self.review.colouring = on.then(|| parallaxcraft_commands::review::PointColouring {
            value: TiePointColour::Value(self.review.value),
            min: crate::review::bound(&self.review.min),
            max: crate::review::bound(&self.review.max),
        });
        self.ask_review_quality();
        if on && !self.layers.iter().any(|l| l.product().header == orientation) {
            if let Some(row) = self.products.iter().find(|p| p.header == orientation).cloned() {
                self.show_product(&row);
            }
            return;
        }
        self.reread_layer(&orientation);
    }

    /// Selects a camera of the camera table in the 3D view (the view shows the orientation).
    pub fn select_review_camera(&mut self, image: u64) {
        if let Some(orientation) = self.review.orientation.clone()
            && !self.layers.iter().any(|l| l.product().header == orientation)
            && let Some(row) = self.products.iter().find(|p| p.header == orientation).cloned()
        {
            self.show_product(&row);
        }
        self.view.apply(ViewAction::Select { keys: vec![image.to_string()] });
    }

    /// Reads a shown product's layer again from its first page, in place: the camera and the
    /// other layers stay; a page of the earlier read still on its way is dropped.
    fn reread_layer(&mut self, header: &str) {
        let Some(row) = self.products.iter().find(|p| p.header == header).cloned() else { return };
        let Some(make) =
            self.entries.iter().filter_map(|e| e.product).find(|p| p.kind == row.kind).and_then(|p| p.layer)
        else {
            return;
        };
        let Some(at) = self.layers.iter().position(|l| l.product().header == header) else { return };
        self.layers[at] = make(&row);
        self.layer_reads.remove(header);
        self.tile_trees.remove(header);
        self.layer_shows += 1;
        self.start_layer(&row);
    }

    /// Asks for the work volume of the component of a frame of the 3D view.
    fn ask_volume(&mut self, frame: String, component: u32) {
        let Some(project) = self.project.clone() else { return };
        let query = Query::WorkVolumeShow { project, component: Some(component) };
        let generation = self.layers_generation;
        self.submit(Request::Query(query), Pending::WorkVolume { generation, frame });
    }

    /// The frame of the 3D view (that of its first product).
    fn view_frame(&self) -> Option<&str> {
        self.layers.first().map(|l| l.product().frame.as_str())
    }

    /// The axes of the model frame in the coordinates of the 3D view, when the frame of the view
    /// has a model frame.
    pub fn model_axes(&self) -> Option<[[f64; 3]; 3]> {
        self.volumes.view(self.view_frame()?)?.model_axes
    }

    /// Opens the dialog of the work volume numbers (C4) on the component of the 3D view, else
    /// on the one the engine names.
    pub fn open_work_volume(&mut self) {
        let frame = self.view_frame().map(str::to_owned);
        let component = self.volumes.frames().into_iter().find(|(f, _)| Some(f) == frame.as_ref());
        self.volume_dialog = Some(VolumeDialog::default());
        self.ask_volume_dialog(component.map(|(_, c)| c));
    }

    /// Asks for the numbers of the dialog; an earlier answer is then dropped.
    pub(crate) fn ask_volume_dialog(&mut self, component: Option<u32>) {
        let Some(project) = self.project.clone() else { return };
        self.volume_generation += 1;
        let generation = self.volume_generation;
        let query = Query::WorkVolumeShow { project, component };
        self.submit(Request::Query(query), Pending::VolumeDialog { generation });
    }

    /// Saves the box of the dialog through the registered command; a refusal is logged and the
    /// dialog stays open.
    /// Opens the sensors dialog on a sensor (none: the first).
    pub fn open_sensors(&mut self, label: Option<&str>) {
        let sensors = self.sensors.clone().unwrap_or_default();
        self.sensors_dialog = Some(crate::sensors::SensorsDialog::new(&sensors, label));
    }

    /// Sends the action of the sensors dialog's part; a value it refuses goes to the log and
    /// the dialog stays. The answer refreshes the sensors.
    pub fn run_sensors(&mut self) {
        let Some(project) = self.project.clone() else { return };
        let request_id = self.request_id();
        let sensors = self.sensors.clone().unwrap_or_default();
        let Some(dialog) = self.sensors_dialog.as_ref() else { return };
        match dialog.command(&project, &sensors, request_id) {
            Ok(command) => self.send(command, None),
            Err(reason) => self.log.push(Level::Error, reason),
        }
    }

    /// Opens the mask import dialog.
    pub fn open_masks(&mut self) {
        self.masks_dialog = Some(crate::sensors::MasksDialog::default());
    }

    /// Imports the masks of the dialog, or clears the import (`clear`).
    pub fn run_masks(&mut self, clear: bool) {
        let (Some(dialog), Some(project)) = (self.masks_dialog.take(), self.project.clone()) else { return };
        let request_id = self.request_id();
        let command = if clear {
            Ok(Command::ImagesMasks { project, folder: None, pattern: None, clear: true, request_id })
        } else {
            dialog.command(&project, request_id)
        };
        match command {
            Ok(command) => self.send(command, None),
            Err(reason) => {
                self.log.push(Level::Error, reason);
                self.masks_dialog = Some(dialog);
            }
        }
    }

    pub fn run_work_volume(&mut self) {
        let (Some(dialog), Some(project)) = (self.volume_dialog.take(), self.project.clone()) else { return };
        let request_id = self.request_id();
        match dialog.command(&project, request_id) {
            Ok(command) => self.send(command, None),
            Err(reason) => {
                self.log.push(Level::Error, reason);
                self.volume_dialog = Some(dialog);
            }
        }
    }

    /// Asks for the file report pages of the visible rows.
    pub fn want_files(&mut self, visible: std::ops::Range<u64>) {
        let Some(project) = self.project.clone() else { return };
        let generation = self.files.generation();
        for page in self.files.wanted(visible) {
            let query = Query::ImagesFiles {
                project: project.clone(),
                from: Some((page * PAGE).to_string()),
                limit: PAGE,
            };
            self.submit(Request::Query(query), Pending::FilesPage { generation, page });
        }
    }

    /// Asks for the thumbnail of a visible row, once.
    pub fn want_thumbnail(&mut self, row: &ImageRow) {
        let Some(project) = self.project.clone() else { return };
        if self.thumbnails.want(&row.thumbnail) {
            let query = Query::ImagesThumbnail { project, image: row.id.clone() };
            self.submit(Request::Query(query), Pending::Thumbnail { hash: row.thumbnail.clone() });
        }
    }

    /// The name of a sensor (make and model), else its id.
    pub fn sensor_name(&self, id: &str) -> String {
        self.sensors
            .iter()
            .flatten()
            .find(|s| s.id == id)
            .map_or_else(|| id.to_string(), |s| format!("{} ({id})", s.name))
    }

    /// Asks for the image pages of the visible rows.
    pub fn want_images(&mut self, visible: std::ops::Range<u64>) {
        let Some(project) = self.project.clone() else { return };
        let generation = self.images.generation();
        for page in self.images.wanted(visible) {
            let query = Query::ImagesList {
                project: project.clone(),
                from: Some((page * PAGE).to_string()),
                limit: PAGE,
                sort: self.image_sort,
            };
            self.submit(Request::Query(query), Pending::ImagesPage { generation, page });
        }
    }

    /// Orders the image list: the pages are asked for again in the new order.
    pub fn sort_images(&mut self, sort: ImageSort) {
        if self.image_sort != sort {
            self.image_sort = sort;
            self.images.reset();
        }
    }

    /// The check box of an image: off excludes it from the steps after ingest, on includes it
    /// again (a setup edit through the registered command).
    pub fn set_image_used(&mut self, label: &str, used: bool) {
        let Some(project) = self.project.clone() else { return };
        let request_id = self.request_id();
        let images = vec![label.to_string()];
        let command = if used {
            Command::ImagesInclude { project, images, all: false, request_id }
        } else {
            Command::ImagesExclude { project, images, below_sharpness: None, request_id }
        };
        self.send(command, None);
    }

    /// Excludes every image whose sharpness score is below the typed value.
    pub fn exclude_below_sharpness(&mut self) {
        let Some(project) = self.project.clone() else { return };
        let value = self.sharpness_below.trim().to_string();
        if value.is_empty() {
            return;
        }
        let request_id = self.request_id();
        let command =
            Command::ImagesExclude { project, images: Vec::new(), below_sharpness: Some(value), request_id };
        self.send(command, None);
    }

    /// Includes every excluded image again.
    pub fn include_all_images(&mut self) {
        let Some(project) = self.project.clone() else { return };
        let request_id = self.request_id();
        self.send(Command::ImagesInclude { project, images: Vec::new(), all: true, request_id }, None);
    }

    /// Asks for the path of a File or Process menu action: the system's file picker opens at
    /// once and is the only dialog of the action. The path dialog, whose field takes a typed or
    /// pasted path, shows only when the picker cannot open.
    pub fn ask_path(&mut self, ask: PathAsk) {
        self.path_ask = Some((ask, String::new()));
        self.path_pick = Some(PathPick::Wanted);
        self.path_typed = false;
    }

    /// Runs the File menu action of a path the user typed: several photo files are separated
    /// by `;`.
    pub fn path_given(&mut self, ask: PathAsk, text: &str) {
        let paths: Vec<PathBuf> = match ask {
            PathAsk::AddPhotoFiles => {
                text.split(';').map(str::trim).filter(|t| !t.is_empty()).map(PathBuf::from).collect()
            }
            _ => Some(text.trim()).filter(|t| !t.is_empty()).map(PathBuf::from).into_iter().collect(),
        };
        self.paths_given(ask, paths);
    }

    /// Runs the File menu action of the paths the user chose or typed. A new project is the
    /// head file `name.pxc` (with the folder `name.files` beside it); a path typed with no
    /// extension gets `.pxc`.
    pub fn paths_given(&mut self, ask: PathAsk, paths: Vec<PathBuf>) {
        let paths: Vec<PathBuf> = paths.into_iter().map(|p| std::path::absolute(&p).unwrap_or(p)).collect();
        let Some(path) = paths.first().cloned() else { return };
        match ask {
            PathAsk::NewProject => {
                let path = match ProjectPaths::of(&path) {
                    Ok(paths) => paths.head_file(),
                    Err(_) => {
                        let mut name = path.file_name().unwrap_or_default().to_os_string();
                        name.push(format!(".{HEAD_FILE_EXTENSION}"));
                        path.with_file_name(name)
                    }
                };
                let request_id = self.request_id();
                self.send(Command::ProjectCreate { path: path.clone(), request_id }, Some(path));
            }
            PathAsk::OpenProject => {
                let command = Command::ProjectOpen { path: path.clone() };
                self.send(command, Some(project_head(&path)));
            }
            PathAsk::AddPhotos => {
                let Some(project) = self.project.clone() else { return };
                let request_id = self.request_id();
                self.send(Command::ImagesAdd { project, folder: path, files: Vec::new(), request_id }, None);
            }
            PathAsk::AddPhotoFiles => {
                let Some(project) = self.project.clone() else { return };
                match files_of(&paths) {
                    Ok((folder, files)) => {
                        let request_id = self.request_id();
                        self.send(Command::ImagesAdd { project, folder, files, request_id }, None);
                    }
                    Err(reason) => self.log.push(Level::Error, format!("images.add: {reason}")),
                }
            }
            PathAsk::LocatePhotos => {
                let Some(project) = self.project.clone() else { return };
                let request_id = self.request_id();
                // Every image whose source is not found; the engine decides which those are.
                self.send(
                    Command::ImagesRelink { project, folder: path, images: Vec::new(), request_id },
                    None,
                );
            }
            PathAsk::RunPipeline => self.open_pipeline(&path),
            PathAsk::DoctorBundle => self.ask_doctor(Some(path)),
        }
    }

    /// "Check this workstation" (`doctor`): the checks of the GPUs, the storage of the project,
    /// data and scratch folders, the workstation record and the versions go to the log; with
    /// `bundle`, the diagnostic bundle is written into a new folder in it.
    pub fn ask_doctor(&mut self, bundle: Option<PathBuf>) {
        let query = Query::Doctor { project: self.project.clone(), bundle };
        self.submit(Request::Query(query), Pending::Doctor);
    }

    /// Cancels the command of this process that runs with no job (the search of "Locate
    /// photos"): a cancelled search changes nothing.
    pub fn cancel_search(&mut self) {
        if let Some(control) = self.control() {
            control.request_cancel();
        }
    }

    /// Opens a pipeline file in the "Run pipeline file" dialog: it reads and checks it and asks
    /// its estimate.
    pub fn open_pipeline(&mut self, file: &Path) {
        self.pipeline = Some(crate::pipeline::PipelineDialog::open(file));
        self.refresh_pipeline_estimate();
    }

    /// Asks the estimate of the pipeline dialog's run when its switches changed since the last
    /// ask; a file that is refused shows why instead.
    pub fn refresh_pipeline_estimate(&mut self) {
        let Some(dialog) = self.pipeline.as_mut() else { return };
        if !dialog.estimate_stale() {
            return;
        }
        dialog.estimated = Some(dialog.switches.clone());
        dialog.preflight = None;
        self.pipeline_generation += 1;
        let generation = self.pipeline_generation;
        let source = match dialog.invalid.clone().map_or_else(|| dialog.source(), Err) {
            Ok(source) => source,
            Err(why) => {
                dialog.preflight = Some(Preflight::NotKnown(why));
                return;
            }
        };
        let command = Command::PipelineRun { workflow: source, request_id: "estimate".into() };
        let query = Query::Estimate { command: Box::new(command) };
        self.submit(Request::Query(query), Pending::PipelineEstimate { generation });
    }

    /// Runs the pipeline dialog's file with its switches: `pipeline.run`, the request of the CLI
    /// (the file by its absolute path when its switches are the file's). The window opens the
    /// run's project.
    pub fn run_pipeline(&mut self) {
        let Some(dialog) = self.pipeline.take() else { return };
        match dialog.source() {
            Ok(workflow) => {
                let request_id = self.request_id();
                self.send(Command::PipelineRun { workflow, request_id }, dialog.project.clone());
            }
            Err(why) => {
                self.log.push(Level::Error, format!("pipeline.run: {why}"));
                self.pipeline = Some(dialog);
            }
        }
    }

    /// Opens the dialog of a stage entry with the values last run in this project (UI-016).
    pub fn open_dialog(&mut self, entry: &'static StageUi) {
        let last = self
            .project
            .as_ref()
            .and_then(|p| self.remembered.get(&p.display().to_string()))
            .and_then(|by_command| by_command.get(entry.command));
        let mut dialog = Dialog::with_values(entry, last);
        // The component chosen in the project tree is the component of the step (W10).
        if let Some(c) = self.component
            && entry.param("component").is_some()
        {
            dialog.set("component", &c.to_string());
        }
        self.dialog = Some(dialog);
    }

    /// The components of the current orientation with their oriented images, as the engine
    /// gives them (`component_images` of the orientation row: `id:images`, by commas).
    pub fn components(&self) -> Vec<(u32, u64)> {
        let row = self.products.iter().find(|p| p.kind == crate::stages::c03::KIND && p.current);
        let Some(list) = row.and_then(|r| r.settings.get("component_images")) else { return Vec::new() };
        list.split(',')
            .filter_map(|pair| {
                let (id, n) = pair.split_once(':')?;
                Some((id.trim().parse().ok()?, n.trim().parse().ok()?))
            })
            .collect()
    }

    /// Chooses the component to work on, or none (the steps choose): view state, no revision.
    pub fn choose_component(&mut self, component: Option<u32>) {
        self.component = component;
    }

    /// Runs the open stage dialog; the values it runs with are remembered for this project.
    pub fn run_dialog(&mut self) {
        let (Some(dialog), Some(project)) = (self.dialog.take(), self.project.clone()) else { return };
        let request_id = self.request_id();
        match dialog.command(&project, &self.products, request_id) {
            Ok(command) => {
                self.remembered
                    .entry(project.display().to_string())
                    .or_default()
                    .insert(dialog.entry.command.to_string(), dialog.values.clone());
                self.send(command, None);
            }
            Err(reasons) => {
                for r in reasons {
                    self.log.push(Level::Error, r);
                }
                self.dialog = Some(dialog);
            }
        }
    }

    /// Asks the job system for the estimate of the open stage dialog's command when its values
    /// changed since the last ask; values that give no command show no estimate.
    pub fn refresh_estimate(&mut self) {
        let Some(project) = self.project.clone() else { return };
        let Some(dialog) = self.dialog.as_mut() else { return };
        if !dialog.estimate_stale() {
            return;
        }
        dialog.estimated = Some((dialog.values.clone(), dialog.input.clone()));
        self.estimate_generation += 1;
        let generation = self.estimate_generation;
        match dialog.command(&project, &self.products, "estimate".into()) {
            Ok(command) => {
                dialog.estimate = None;
                let query = Query::Estimate { command: Box::new(command) };
                self.submit(Request::Query(query), Pending::Estimate { generation });
            }
            Err(reasons) => dialog.estimate = Some(Preflight::NotKnown(reasons.join("; "))),
        }
    }

    /// Asks what the next run of the job shown would run again (`job.again`).
    pub fn job_again(&mut self) {
        let (Some(project), Some(job)) =
            (self.project.clone(), self.job.as_ref().and_then(|j| j.job.clone()))
        else {
            return;
        };
        self.again = None;
        let query = Query::JobAgain { project, job: job.clone() };
        self.submit(Request::Query(query), Pending::JobAgain { job });
    }

    /// Opens the confidence threshold dialog (C7) on the current dense cloud, if there is one,
    /// and asks the engine for the saved value and the histogram. With no dense cloud the counts
    /// stay "not known" and the value can still be saved.
    pub fn open_threshold(&mut self) {
        let cloud =
            self.products.iter().find(|p| p.kind == "dense_cloud" && p.current).map(|p| p.header.clone());
        self.threshold = Some(ThresholdDialog::new(cloud));
        self.ask_histogram(ThresholdChoice::Saved { revision: None }, true);
    }

    /// Opens the point export dialog (C11) on the dense clouds of the project, and asks the
    /// engine for the saved threshold that the export applies (shown, not set).
    pub fn open_export(&mut self) {
        let dialog = ExportDialog::new(&self.products);
        let cloud = dialog.cloud().map(str::to_owned);
        self.export = Some(dialog);
        let (Some(project), Some(cloud)) = (self.project.clone(), cloud) else { return };
        self.export_generation += 1;
        let generation = self.export_generation;
        let threshold = ThresholdChoice::Saved { revision: None };
        let query = Query::CloudHistogram { project, cloud, threshold };
        self.submit(Request::Query(query), Pending::ExportThreshold { generation });
    }

    /// Runs the export of the dialog through the registered command; a refusal is logged and
    /// the dialog stays open.
    pub fn run_export(&mut self) {
        let (Some(dialog), Some(project)) = (self.export.take(), self.project.clone()) else { return };
        let request_id = self.request_id();
        match dialog.command(&project, request_id) {
            Ok(command) => {
                if let Command::PointsExport { output, format, .. } = &command {
                    self.exported_to = Some(output.clone());
                    self.exported_files = ExportDialog::files(output, format.as_deref());
                }
                self.send(command, None);
            }
            Err(reason) => {
                self.log.push(Level::Error, reason);
                self.export = Some(dialog);
            }
        }
    }

    /// Opens the plan-view orthomosaic dialog (C10) on the current surfaces of the project.
    pub fn open_ortho(&mut self) {
        let view =
            self.model_axes().and_then(|axes| crate::navigate::view_rotation(&self.view.camera, &axes));
        self.ortho = Some(OrthoDialog::new(&self.products, view));
    }

    /// Runs the orthomosaic of the dialog through the registered command; a refusal is logged
    /// and the dialog stays open.
    pub fn run_ortho(&mut self) {
        let (Some(dialog), Some(project)) = (self.ortho.take(), self.project.clone()) else { return };
        let request_id = self.request_id();
        match dialog.command(&project, request_id) {
            Ok(command) => self.send(command, None),
            Err(reason) => {
                self.log.push(Level::Error, reason);
                self.ortho = Some(dialog);
            }
        }
    }

    /// Opens an export dialog of C13 on the products of the project.
    pub fn open_file_export(&mut self, export: &'static crate::stages::c13::Export) {
        self.file_export = Some(crate::stages::c13::ExportDialog::new(export, &self.products));
    }

    /// Runs the export of the C13 dialog through its registered command; a refusal is logged
    /// and the dialog stays open.
    pub fn run_file_export(&mut self) {
        let (Some(dialog), Some(project)) = (self.file_export.take(), self.project.clone()) else { return };
        let request_id = self.request_id();
        match dialog.command(&project, &self.products, request_id) {
            Ok(command) => {
                self.export_format = dialog.format();
                self.send(command, None);
            }
            Err(reasons) => {
                self.log.push(Level::Error, reasons.join("; "));
                self.file_export = Some(dialog);
            }
        }
    }

    /// Shows an orthomosaic in the Raster view: a view action, which does not make it current.
    /// The grid is asked first; the tiles when the pane knows what it shows.
    pub fn show_raster(&mut self, header: &str) {
        let Some(project) = self.project.clone() else { return };
        let generation = self.raster.open(header.to_string());
        let query = Query::OrthomosaicRegion { project, orthomosaic: header.to_string(), region: None };
        self.submit(Request::Query(query), Pending::RasterInfo { generation });
    }

    /// Asks for the tiles the Raster view needs, within its read bound.
    pub fn want_raster(&mut self, needed: &[RegionAsk]) {
        let (Some(project), Some(header)) = (self.project.clone(), self.raster.header.clone()) else {
            return;
        };
        let generation = self.raster.generation();
        for ask in self.raster.wanted(needed) {
            let query = Query::OrthomosaicRegion {
                project: project.clone(),
                orthomosaic: header.clone(),
                region: Some(ask),
            };
            self.submit(Request::Query(query), Pending::RasterTile { generation, ask });
        }
    }

    fn ask_histogram(&mut self, threshold: ThresholdChoice, saved: bool) {
        let (Some(project), Some(dialog)) = (self.project.clone(), self.threshold.as_mut()) else { return };
        let Some(cloud) = dialog.cloud.clone() else { return };
        if !saved {
            dialog.asked = dialog.filter().ok();
        }
        self.threshold_generation += 1;
        let generation = self.threshold_generation;
        let query = Query::CloudHistogram { project, cloud, threshold };
        self.submit(Request::Query(query), Pending::Histogram { generation, saved });
    }

    /// The typed value or maximum changed: when they are valid and not asked yet, the engine
    /// counts the points below and above them (from the stored histogram, not the cloud).
    pub fn threshold_edited(&mut self) {
        let Some(dialog) = self.threshold.as_ref() else { return };
        let Ok(filter) = dialog.filter() else { return };
        if dialog.asked == Some(filter) {
            return;
        }
        let min = u64::from(filter.min.get());
        let choice = match filter.max {
            Some(max) => ThresholdChoice::Range { min, max: u64::from(max.get()) },
            None => ThresholdChoice::Value { value: min },
        };
        self.ask_histogram(choice, false);
    }

    /// Saves the typed value through the registered command, at the revision the dialog read.
    pub fn save_threshold(&mut self) {
        let (Some(dialog), Some(project)) = (self.threshold.take(), self.project.clone()) else { return };
        let Ok(filter) = dialog.filter() else {
            self.threshold = Some(dialog);
            return;
        };
        let request_id = self.request_id();
        let command = Command::ConfidenceThresholdSave {
            project,
            value: u64::from(filter.min.get()),
            max: filter.max.map(|m| u64::from(m.get())),
            expected_revision: dialog.revision.clone(),
            request_id,
        };
        self.send(command, None);
    }

    /// Pauses, continues, or cancels the job shown. A job that runs in this process is paused
    /// or cancelled through its control (the answer of its command says when it is durable);
    /// another job of the project through the registered command.
    pub fn job_action(&mut self, id: &'static str) {
        if let Err(reason) = self.enabled(id) {
            self.log.push(Level::Error, format!("{id}: {reason}"));
            return;
        }
        if self.job_running()
            && let Some(control) = self.control()
        {
            match id {
                "job.pause" => control.request_pause(),
                "job.cancel" => control.request_cancel(),
                _ => {}
            }
            return;
        }
        let (Some(project), Some(job)) =
            (self.project.clone(), self.job.as_ref().and_then(|j| j.job.clone()))
        else {
            return;
        };
        let command = match id {
            "job.pause" => Command::JobPause { project, job },
            "job.resume" => Command::JobResume { project, job },
            _ => Command::JobCancel { project, job },
        };
        self.send(command, None);
    }

    /// Frames the products shown in the 3D view (the key `0`).
    pub fn reset_view(&mut self) {
        let points = self.layers.iter().flat_map(|l| l.geometry()).flat_map(|g| &g.vertices);
        if let Some(camera) = crate::navigate::fit(&self.view.camera, points.map(|v| v.position)) {
            self.view.apply(ViewAction::Camera { camera });
        }
    }

    /// Frames the drawn products: the first look is the default one, in the model frame when
    /// there is one. The work volume alone does not frame the view: the products come first.
    /// While the user has not moved the camera, the view frames them again as pages and
    /// products come ([`Shell::show_product`], [`Shell::take_layer_page`]).
    pub fn frame_products(&mut self) {
        let from = match self.model_axes() {
            Some(axes) => crate::navigate::in_frame(&ViewCamera::default(), &axes),
            None => self.view.camera,
        };
        let composition = parallaxcraft_view3d::layer::compose(&self.layers, |a, b| a == b);
        let outline = composition.drawn.iter().flat_map(|l| l.outline());
        if let Some(fitted) = crate::navigate::fit(&from, outline) {
            self.view.apply(ViewAction::Camera { camera: fitted });
            self.view_fitted = true;
            self.auto_camera = Some(fitted);
        }
    }

    /// Turns the 3D view to an axis view (the keys `1`, `3`, `7`).
    /// Why the display mode `by` cannot colour the shown points: no product with such points is
    /// shown, or none of them has its data.
    pub fn point_mode_refusal(&self, by: parallaxcraft_commands::view::PointColour) -> Option<String> {
        parallaxcraft_view3d::layer::point_mode_refusal(&self.layers, by)
    }

    /// The up direction of the heights of the view: Z of the model frame, else of the frame.
    pub(crate) fn height_up(&self) -> [f64; 3] {
        self.model_axes().map_or([0.0, 0.0, 1.0], |a| a[2])
    }

    /// Colours the shown points by `by` (the view action of `view.mode`).
    pub fn set_point_colour(&mut self, by: parallaxcraft_commands::view::PointColour) {
        self.view.apply(ViewAction::PointColour { by });
        self.colour_layers();
    }

    /// Why the faces of the view cannot be drawn in a mode: none shown.
    pub fn surface_mode_refusal(&self) -> Option<String> {
        let shows = self.layers.iter().any(|l| parallaxcraft_view3d::products::is_surface(&l.product().kind));
        (!shows).then(|| "No surface is shown in the 3D view.".into())
    }

    /// Draws the faces of the shown surfaces as `by` (the view action of `view.mode`): no
    /// revision, no undo, no product read again.
    pub fn set_surface_display(&mut self, by: parallaxcraft_commands::view::SurfaceDisplay) {
        self.view.apply(ViewAction::SurfaceDisplay { by });
    }

    /// Colours every layer's points by the view's display mode (a layer already coloured so
    /// keeps its colours).
    pub(crate) fn colour_layers(&mut self) {
        let (by, up) = (self.view.point_colour, self.height_up());
        for layer in &mut self.layers {
            layer.colour_points(by, up);
        }
    }

    /// The section cut on (through the target, facing the view) or off.
    pub fn toggle_cut(&mut self) {
        let cut = match self.view.cut {
            Some(_) => None,
            None => parallaxcraft_commands::view::CutPlane::facing(&self.view.camera),
        };
        self.view.apply(ViewAction::Cut { cut });
    }

    /// Moves the section cut to the target, facing the view as it is now.
    pub fn cut_to_view(&mut self) {
        if let Some(cut) = parallaxcraft_commands::view::CutPlane::facing(&self.view.camera) {
            self.view.apply(ViewAction::Cut { cut: Some(cut) });
        }
    }

    /// The inside view on or off.
    pub fn toggle_inside(&mut self) {
        let on = !self.view.inside;
        self.view.apply(ViewAction::Inside { on });
        self.view_drag = None;
    }

    /// The frame of the 3D view and its stored work volume box, when it has one.
    pub fn view_box(&self) -> Option<(String, parallaxcraft_view3d::gizmo::BoxShape)> {
        let frame = self.view_frame()?;
        Some((frame.to_string(), self.volumes.shape(frame)?))
    }

    /// The handles of the work volume box on or off; a drag in progress is dropped. The rotate
    /// tool of the model frame goes off: one tool at a time takes the drags.
    pub fn toggle_box_edit(&mut self) {
        self.box_edit = !self.box_edit;
        if let Some(drag) = self.box_drag.take() {
            self.volumes.set_preview(&drag.frame, None);
        }
        if self.box_edit {
            self.volumes.show_box = true;
            self.frame_turn = false;
            self.frame_drag = None;
        }
    }

    /// Why the model frame cannot be turned by hand now (in English): the 3D view must show a
    /// model frame of a box.
    pub fn orient_refusal(&self) -> Option<String> {
        if let Err(reason) = self.enabled(crate::stages::c04::ORIENT_COMMAND) {
            return Some(reason);
        }
        let shown = self.view_frame().and_then(|f| self.volumes.view(f));
        match shown {
            Some(v) if v.model_axes.is_some() && v.box_axes.is_some() && v.volume.is_some() => None,
            _ => Some(
                "The 3D view shows no model frame: set it first (Process, Set model frame from work volume)."
                    .into(),
            ),
        }
    }

    /// The rotate tool of the model frame on or off; a drag in progress is dropped. The box
    /// handles go off.
    pub fn toggle_frame_turn(&mut self) {
        self.frame_turn = !self.frame_turn;
        self.frame_drag = None;
        if self.frame_turn {
            self.cancel_box_drag();
            self.box_edit = false;
        }
    }

    /// Ends a drag of a ring: one `model_frame.orient` of the axes it shows, from the frame of
    /// the box, with the revision they were read at; a drag that turned nothing sends nothing.
    pub fn finish_frame_drag(&mut self) {
        let Some(drag) = self.frame_drag.take() else { return };
        let (Some(rings), Some(project)) = (drag.shown, self.project.clone()) else { return };
        if rings == drag.drag.reference {
            return;
        }
        let request_id = self.request_id();
        if let Some(command) = self.volumes.orient_to_axes(&project, &drag.frame, &rings.axes, request_id) {
            self.send(command, None);
        }
    }

    /// Makes the current view the axis view `view` of the model frame (Tools, "Model frame from
    /// the view"): one `model_frame.orient` of the turn that does it.
    pub fn frame_from_view(&mut self, view: crate::navigate::AxisView) {
        let Some(project) = self.project.clone() else { return };
        let Some(frame) = self.view_frame().map(str::to_owned) else { return };
        let Some(shown) = self.volumes.view(&frame) else { return };
        let Some(axes) = shown.model_axes else { return };
        let Some(preset) = crate::navigate::preset_turn(&self.view.camera, view, &axes) else {
            self.log.push(Level::Error, "The camera of the view has no direction.".to_string());
            return;
        };
        // The model turns by the preset: its axes in the view are the preset's rows of them.
        let turned = crate::navigate::product(&preset, &axes);
        let request_id = self.request_id();
        if let Some(command) = self.volumes.orient_to_axes(&project, &frame, &turned, request_id) {
            self.send(command, None);
        }
    }

    /// Opens the dialog "Turn model frame by numbers" on the model frame of the 3D view.
    pub fn open_orient(&mut self) {
        let frame = self.view_frame().map(str::to_owned);
        self.orient_dialog = frame.and_then(|f| crate::stages::c04::OrientDialog::new(&self.volumes, &f));
        if self.orient_dialog.is_none() {
            self.log.push(Level::Error, self.orient_refusal().unwrap_or_default());
        }
    }

    /// Sends the turn of the dialog through the registered command; a refusal is logged and
    /// the dialog stays open.
    pub fn run_orient(&mut self) {
        let (Some(dialog), Some(project)) = (self.orient_dialog.take(), self.project.clone()) else { return };
        let request_id = self.request_id();
        match dialog.command(&self.volumes, &project, request_id) {
            Ok(command) => self.send(command, None),
            Err(reason) => {
                self.log.push(Level::Error, reason);
                self.orient_dialog = Some(dialog);
            }
        }
    }

    /// Ends a drag of the box: one `work_volume.set` of the box it shows, with the revision the
    /// box was read at; a drag that moved nothing sends nothing. The dragged box stays shown
    /// until the engine answers.
    pub fn finish_box_drag(&mut self) {
        let Some(drag) = self.box_drag.take() else { return };
        let (Some(shape), Some(project)) = (drag.shown, self.project.clone()) else {
            self.volumes.set_preview(&drag.frame, None);
            return;
        };
        if shape == drag.drag.reference {
            self.volumes.set_preview(&drag.frame, None);
            return;
        }
        let request_id = self.request_id();
        match self.volumes.edit_command(&project, &drag.frame, &shape, request_id) {
            Some(command) => self.send(command, None),
            None => self.volumes.set_preview(&drag.frame, None),
        }
    }

    /// Drops a drag of the box (Escape): the stored box shows again and nothing is sent.
    pub fn cancel_box_drag(&mut self) {
        if let Some(drag) = self.box_drag.take() {
            self.volumes.set_preview(&drag.frame, None);
        }
    }

    pub fn axis_view(&mut self, view: crate::navigate::AxisView) {
        let camera = crate::navigate::axis_view(&self.view.camera, view, self.model_axes().as_ref());
        self.view.apply(ViewAction::Camera { camera });
    }

    /// Whether a product has a view: a layer of the 3D view, or the Raster view.
    pub fn can_show(&self, row: &ProductRow) -> bool {
        row.kind == crate::stages::c10::KIND
            || self.entries.iter().filter_map(|e| e.product).any(|p| p.kind == row.kind && p.layer.is_some())
    }

    /// Shows a product: a surface or a cloud alone in the 3D view (`add`: beside the products
    /// shown), an orthomosaic in the Raster view. A view action, which does not make it
    /// current. False when the kind has no view.
    pub fn show_any(&mut self, row: &ProductRow, add: bool) -> bool {
        if row.kind == crate::stages::c10::KIND {
            self.show_raster(&row.header);
            return true;
        }
        let drawable = self.can_show(row);
        if drawable && add {
            self.add_product(row);
        } else if drawable {
            self.show_product(row);
        }
        drawable
    }

    /// Shows a product alone in the 3D view, as a double click on its node does: the other
    /// shown products are hidden (pxc-sfo5: added under a dense cloud, a surface or the tie
    /// points were covered by it and seemed not drawn). A camera the user moved stays where it
    /// is when the product is in the frame of the view; else the view frames the product.
    pub fn show_product(&mut self, row: &ProductRow) {
        let frame = self.layers.first().map(|l| l.product().frame.clone());
        let moved = !self.layers.is_empty() && self.auto_camera.is_some() && !self.camera_untouched();
        let others: Vec<String> =
            self.layers.iter().map(|l| l.product().header.clone()).filter(|h| *h != row.header).collect();
        for header in others {
            self.hide_product(&header);
        }
        self.add_product(row);
        if moved && self.layers.first().map(|l| &l.product().frame) == frame.as_ref() {
            self.view_fitted = true;
        }
    }

    /// Adds a product to the 3D view, beside the products shown: a view action, which does
    /// not make it current.
    pub fn add_product(&mut self, row: &ProductRow) {
        let Some(make) =
            self.entries.iter().filter_map(|e| e.product).find(|p| p.kind == row.kind).and_then(|p| p.layer)
        else {
            return;
        };
        let layer = make(row);
        let shown: ShownProduct = layer.product().clone();
        if !self.layers.iter().any(|l| l.product().header == shown.header) {
            // A new product is framed with the others while the user has not moved the camera.
            if self.layers.is_empty() || self.camera_untouched() {
                self.view_fitted = false;
            }
            self.layers.push(layer);
            self.layer_shows += 1;
            let component = row.settings.get("component").and_then(|c| c.parse().ok());
            if let Some(component) = component
                && self.volumes.want(&shown.frame, component)
            {
                self.ask_volume(shown.frame.clone(), component);
            }
            self.start_layer(row);
        }
        self.view.apply(ViewAction::Show { product: shown, alone: false });
    }

    /// Stops showing a product in the 3D view: its layer and what it read go; a page still on
    /// its way is dropped. Shown again, it is read again.
    pub fn hide_product(&mut self, header: &str) {
        self.layers.retain(|l| l.product().header != header);
        self.layer_reads.remove(header);
        self.tile_trees.remove(header);
        if self.layers.is_empty() {
            self.view_fitted = false;
        }
        self.view.apply(ViewAction::Hide { header: header.to_string() });
    }

    /// Whether the camera is still where the view put it when it framed its products: the user
    /// has not moved it since.
    fn camera_untouched(&self) -> bool {
        self.auto_camera == Some(self.view.camera)
    }

    /// Starts to fill the layer of a product row page by page, within what the memory holds
    /// less what the other shown products hold ([`Shell::view_memory`]): a kind read by sample
    /// levels (a dense cloud or a surface over one page) asks for its first level, an even sample of the whole
    /// object, and the next level as soon as that answer comes, then the ranks the budget
    /// holds; other kinds read in order. A dense cloud with an octree reads no pages: the view
    /// asks for its nodes ([`Shell::read_tiles`]), as for the tiles of a surface with its tree.
    fn start_layer(&mut self, row: &ProductRow) {
        let Some(pages) = pages_of(&row.kind) else { return };
        let tiled = self.layers.iter().find(|l| l.product().header == row.header).and_then(|l| l.tiles_ref());
        let (tiled, cloud) = (tiled.is_some(), tiled.is_some_and(|t| t.is_cloud()));
        if tiled {
            let ask = TreeAsk { show: self.layer_shows, waiting: false, again_at: f64::NEG_INFINITY };
            self.tile_trees.insert(row.header.clone(), ask);
        }
        if cloud {
            return;
        }
        let held: usize = self
            .layers
            .iter()
            .filter(|l| l.product().header != row.header)
            .flat_map(|l| l.geometry())
            .map(|g| g.vertices.len())
            .sum();
        let budget = self.view_memory.vertices().saturating_sub(held as u64);
        let total = pages.total(row);
        let levels = pages.levels(total, budget);
        let all_ranks = levels.as_ref().is_none_or(|l| l.last().is_some_and(|s| s.end_rank == s.stride));
        let mut read = LayerRead {
            show: self.layer_shows,
            reading: false,
            kind: row.kind.clone(),
            budget,
            shown: 0,
            total,
            levels: levels.unwrap_or_default().into(),
            all_ranks,
            in_flight: 0,
        };
        let first = read.levels.pop_front();
        self.layer_reads.insert(row.header.clone(), read);
        self.ask_layer_page(&row.header, None, first);
    }

    /// The reads of the surfaces and dense clouds the 3D view draws by levels of detail, at the
    /// view's time `now` (s), for its camera in a viewport of `viewport` pixels: the trees not there
    /// yet (asked again while the engine makes them), then for each product with its tree, the
    /// nodes the view needs that it does not hold ([`parallaxcraft_view3d::lod`]). They share
    /// what the memory holds less what the other layers hold. Gives whether the view waits for
    /// a tree, or for the colours of tie points (it draws again soon to ask).
    pub(crate) fn read_tiles(&mut self, now: f64, viewport: [f32; 2]) -> bool {
        let Some(project) = self.project.clone() else { return false };
        let mut waiting = self.ask_tie_colours(&project, now);
        let due: Vec<String> = self
            .tile_trees
            .iter()
            .filter(|(_, t)| !t.waiting && now >= t.again_at)
            .map(|(h, _)| h.clone())
            .collect();
        for header in due {
            let layer = self.layers.iter().find(|l| l.product().header == header);
            let query = layer.and_then(|l| l.tiles_ref()).map(|t| t.query(&project, None));
            if let (Some(t), Some(query)) = (self.tile_trees.get_mut(&header), query) {
                t.waiting = true;
                let pending = Pending::TileTree { show: t.show, product: header };
                self.submit(Request::Query(query), pending);
            }
        }
        if !self.tile_trees.is_empty() || self.pending_pick.is_some() {
            waiting = true;
        }
        // The stored tiles a waiting pick needs are read first (and held until it ends).
        for layer in &mut self.layers {
            let header = layer.product().header.clone();
            if let Some(t) = layer.tiles() {
                let needs =
                    self.pending_pick.as_ref().and_then(|p| p.needs.iter().find(|(h, _)| *h == header));
                let leaves = needs.map(|(_, l)| l.clone()).unwrap_or_default();
                if leaves != t.picks() {
                    t.want_for_pick(leaves);
                }
            }
        }
        self.view_time = now;
        let camera = self.view.camera;
        let d: f64 = (0..3).map(|i| (camera.target[i] - camera.eye[i]).powi(2)).sum::<f64>().sqrt();
        let near = d * crate::view::NEAR_PART;
        let far = d * crate::view::FAR_PART;
        let Some(sight) =
            parallaxcraft_view3d::lod::Sight::new(&camera, viewport, near, far, self.view.cut.as_ref())
        else {
            return waiting;
        };
        let others: u64 = self
            .layers
            .iter()
            .filter(|l| l.tiles_ref().is_none())
            .flat_map(|l| l.geometry())
            .map(|g| g.vertices.len() as u64)
            .sum();
        let tiled = self.layers.iter().filter(|l| l.tiles_ref().is_some_and(|t| t.has_tree())).count();
        if tiled == 0 {
            return waiting;
        }
        if now - self.view_vertices.0 >= 1.0 || now < self.view_vertices.0 {
            self.view_vertices = (now, self.view_memory.vertices());
        }
        let budget = self.view_vertices.1.saturating_sub(others) / tiled as u64;
        let mut asks = Vec::new();
        for layer in &mut self.layers {
            let header = layer.product().header.clone();
            if let Some(t) = layer.tiles().filter(|t| t.has_tree()) {
                let generation = t.generation();
                for node in t.plan(&sight, budget, parallaxcraft_view3d::lod::READS_IN_FLIGHT) {
                    let pending = Pending::Tile { product: header.clone(), generation, node };
                    asks.push((t.query(&project, Some(node)), pending));
                }
            }
        }
        for (query, pending) in asks {
            self.submit(Request::Query(query), pending);
        }
        waiting
    }

    /// Asks for the colours in the photos that the shown tie points wait for, once their pages are
    /// read: one page at a time, and again soon while the engine makes them. Gives whether some
    /// wait.
    fn ask_tie_colours(&mut self, project: &Path, now: f64) -> bool {
        let mut asks = Vec::new();
        let mut waiting = false;
        for layer in &self.layers {
            let product = &layer.product().header;
            let Some(read) = self.layer_reads.get(product).filter(|r| !r.reading) else { continue };
            let Some((first, query)) = colours_query(layer.as_ref(), project) else { continue };
            waiting = true;
            let fresh = TreeAsk { show: read.show, waiting: false, again_at: f64::NEG_INFINITY };
            let ask = self.tie_colours.entry(product.clone()).or_insert(fresh);
            if ask.show != read.show {
                *ask = fresh;
            }
            if !ask.waiting && now >= ask.again_at {
                ask.waiting = true;
                asks.push((query, Pending::TieColours { show: ask.show, product: product.clone(), first }));
            }
        }
        for (query, pending) in asks {
            self.submit(Request::Query(query), pending);
        }
        waiting
    }

    /// Takes the colours of the tie points from `first` of a shown orientation; those the engine
    /// is still making are asked for again soon.
    fn take_tie_colours(
        &mut self,
        product: &str,
        show: u64,
        first: u64,
        result: &parallaxcraft_client::QueryResult,
    ) {
        let Some(ask) = self.tie_colours.get_mut(product).filter(|t| t.show == show) else { return };
        ask.waiting = false;
        if result.photo_colours == Some(PhotoColours::Making) {
            ask.again_at = self.view_time + TREE_AGAIN_S;
        } else if let Some(layer) = self.layers.iter_mut().find(|l| l.product().header == product) {
            layer.take_colours(first, result);
        }
    }

    /// Takes the tree of a shown surface or dense cloud: the layer draws by its nodes from now on
    /// and the pages of a surface's even sample stop; one the engine is still making is asked for
    /// again soon; one that cannot be had leaves the sample, with the reason in the log.
    fn take_tile_tree(&mut self, product: String, show: u64, result: parallaxcraft_client::QueryResult) {
        let Some(ask) = self.tile_trees.get_mut(&product).filter(|t| t.show == show) else { return };
        ask.waiting = false;
        let (query, status) = (result.query.clone(), result.status);
        let layer = self.layers.iter_mut().find(|l| l.product().header == product);
        match layer.and_then(|l| l.tiles()).map(|t| t.take_tree(result)) {
            Some(TreeAnswer::Making) => ask.again_at = self.view_time + TREE_AGAIN_S,
            Some(TreeAnswer::Taken) => {
                self.tile_trees.remove(&product);
                self.layer_reads.remove(&product);
            }
            Some(TreeAnswer::Refused(why)) => {
                self.tile_trees.remove(&product);
                let mut r = CommandResult::new(&query, status);
                r.reasons.push(why);
                self.log.result(&r);
            }
            None => {
                self.tile_trees.remove(&product);
            }
        }
    }

    /// Takes the items of a node of a shown surface or dense cloud. The root of a cloud, its first
    /// picture, frames the view again while the user has not moved it.
    fn take_tile(
        &mut self,
        product: String,
        generation: u64,
        node: u32,
        result: parallaxcraft_client::QueryResult,
    ) {
        let untouched = self.camera_untouched();
        if let Some(t) =
            self.layers.iter_mut().find(|l| l.product().header == product).and_then(|l| l.tiles())
        {
            let first = t.is_cloud() && node == 0 && t.outline().next().is_none();
            if t.take(generation, node, &result) && first && untouched {
                self.view_fitted = false;
            }
        }
    }

    /// Asks for a page of a layer filled page by page, within its budget: of the sample level
    /// `spread`, or in plain order.
    fn ask_layer_page(&mut self, product: &str, from: Option<String>, spread: Option<CloudSpread>) {
        let Some(project) = self.project.clone() else { return };
        let Some(read) = self.layer_reads.get_mut(product) else { return };
        let Some(pages) = pages_of(&read.kind) else { return };
        let room = read.budget.saturating_sub(read.shown);
        let first = from.is_none();
        let query = match (spread, pages.spread) {
            (Some(level), Some(spread_query)) => {
                let limit = if level.first_rank == 0 {
                    crate::stages::SPREAD_PAGE
                } else {
                    crate::stages::CLOUD_PAGE
                };
                spread_query(&project, product, from, limit, level)
            }
            _ => (pages.query)(&project, product, from, room),
        };
        // The tie points of a shown orientation take the colouring of the Review pane.
        let mut query = query;
        if let Query::OrientationPoints { colouring, orientation, .. } = &mut query
            && self.review.colours(orientation)
        {
            *colouring = self.review.colouring.clone();
        }
        read.in_flight += 1;
        read.reading = true;
        let pending = Pending::LayerPage { show: read.show, product: product.into(), spread, first };
        self.submit(Request::Query(query), pending);
    }

    /// Takes a page of a layer: its geometry (never past the budget), then the next page of its
    /// level while the level holds more and the budget has room; the first page of a level
    /// starts the next level, so the engine always has the next read in hand. A refused page, a
    /// full budget, or a sample short of the whole cloud is said by the layer.
    fn take_layer_page(
        &mut self,
        product: String,
        show: u64,
        spread: Option<CloudSpread>,
        first: bool,
        result: parallaxcraft_client::QueryResult,
    ) {
        let untouched = self.camera_untouched();
        let Some(read) = self.layer_reads.get_mut(&product).filter(|r| r.show == show) else { return };
        read.in_flight = read.in_flight.saturating_sub(1);
        read.reading = read.in_flight > 0;
        // The view frames the products again with this page while the user has not moved it.
        if untouched {
            self.view_fitted = false;
        }
        let Some(layer) = self.layers.iter_mut().find(|l| l.product().header == product) else { return };
        let Some(pages) = pages_of(&read.kind) else { return };
        let empty = || Geometry::plain(Topology::Points, Vec::new());
        if result.status != Status::Ok {
            let reason = format!("a page cannot be read: {}", result.reasons.join("; "));
            layer.extend(empty(), Some(reason));
            read.levels.clear();
            return;
        }
        let mut geometry = (pages.geometry)(&result);
        let room = read.budget.saturating_sub(read.shown);
        let cut = geometry.vertices.len() as u64 > room;
        geometry.vertices.truncate(pages.whole(room));
        read.shown += geometry.vertices.len() as u64;
        let full = cut || read.budget.saturating_sub(read.shown) < pages.items.1;
        let more = result.next.is_some();
        let next = result.next.filter(|_| !full);
        if full {
            read.levels.clear();
        }
        let start_next = if first { read.levels.pop_front() } else { None };
        let done = next.is_none() && start_next.is_none() && read.in_flight == 0 && read.levels.is_empty();
        let less = if (full && more) || cut {
            Some(match read.total {
                Some(total) if spread.is_some() => pages.sample_less(read.shown, Some(total)),
                _ => format!("the view holds the first {} vertices (the memory of this machine)", read.shown),
            })
        } else if done && !read.all_ranks {
            Some(pages.sample_less(read.shown, read.total))
        } else {
            None
        };
        layer.extend(geometry, less);
        if let Some(next) = next {
            self.ask_layer_page(&product, Some(next), spread);
        }
        if let Some(level) = start_next {
            self.ask_layer_page(&product, None, Some(level));
        }
    }

    /// Takes the answers that have come and the newest job snapshot.
    pub fn poll(&mut self) {
        for (ticket, answer) in self.backend.poll() {
            let Some(pending) = self.pending.remove(&ticket) else { continue };
            self.take(pending, answer);
        }
        if let (Some(control), Some(job)) = (self.backend.control(), self.job.as_mut())
            && job.running
            && let Some(snapshot) = control.latest()
        {
            job.apply_snapshot(snapshot);
        }
    }

    fn take(&mut self, pending: Pending, answer: Answer) {
        match (pending, answer) {
            (Pending::Command { runs_job, then_open, id }, Answer::Command(result)) => {
                self.log.result(&result);
                if id == crate::stages::c04::VOLUME_COMMAND && result.status != Status::Ok {
                    // The box of a drag that was not saved does not stay shown.
                    self.volumes.clear_previews();
                }
                if let Some(report) = &result.relink {
                    self.relink = Some(report.clone());
                }
                if id == crate::stages::c11::COMMAND
                    && matches!(result.status, Status::Ok | Status::Partial)
                    && self.exported_to.is_some()
                {
                    let files: Vec<String> =
                        self.exported_files.iter().map(|f| f.display().to_string()).collect();
                    self.log.push(Level::Info, format!("{id}: wrote {}", files.join(", ")));
                }
                if runs_job && let Some(job) = self.job.as_mut() {
                    job.apply_final(result.clone());
                    self.close.job_ended(&result);
                } else if matches!(id, "job.pause" | "job.cancel")
                    && let Some(job) = self.job.as_mut()
                {
                    job.apply_final(result.clone());
                }
                let usable = matches!(
                    result.status,
                    Status::Ok | Status::Partial | Status::Paused | Status::Cancelled | Status::Failed
                );
                match then_open {
                    Some(path) if usable && result.status != Status::Refused => self.open_project(path),
                    _ if usable => self.refresh(),
                    _ => {}
                }
            }
            (Pending::Products { generation }, Answer::Query(result)) => {
                if generation != self.products_generation {
                    return;
                }
                if result.status != Status::Ok {
                    let mut r = CommandResult::new("products.list", result.status);
                    r.reasons = result.reasons;
                    self.log.result(&r);
                    return;
                }
                // The project's own jobs hold the lock while they run: that is not another process.
                if !self.job_running() {
                    self.read_only = result.read_only;
                }
                self.products = crate::tree::one_row_per_product(result.products);
                self.revision = result.revision;
                self.status = result.head_status.map(|s| *s);
                self.project_jobs = result.jobs;
                self.pinned = result.pinned.into_iter().collect();
            }
            (Pending::CleanupScan { generation }, Answer::Command(result)) => {
                if generation != self.cleanup_generation {
                    return;
                }
                let Some(dialog) = self.cleanup.as_mut() else { return };
                if result.status != Status::Ok {
                    dialog.refusal = Some(result.reasons.join("; "));
                    return;
                }
                dialog.refusal = result.reasons.first().cloned();
                dialog.counts = Some(result.counts);
            }
            (Pending::ImagesPage { generation, page }, Answer::Query(result)) => {
                self.images.take(generation, page, result);
            }
            (Pending::ExportThreshold { generation }, Answer::Query(result)) => {
                if generation != self.export_generation {
                    return;
                }
                let Some(dialog) = self.export.as_mut() else { return };
                if result.status != Status::Ok {
                    dialog.refusal = Some(result.reasons.join("; "));
                    return;
                }
                dialog.refusal = None;
                dialog.threshold = result.threshold;
                dialog.threshold_max = result.threshold_max;
            }
            (Pending::Estimate { generation }, Answer::Query(result)) => {
                if generation != self.estimate_generation {
                    return;
                }
                let Some(dialog) = self.dialog.as_mut() else { return };
                dialog.estimate = Some(Preflight::of(&result));
            }
            (Pending::Review { generation }, Answer::Query(result)) => {
                if generation == self.review.generation {
                    self.review.take_review(result);
                }
            }
            (Pending::ReviewCameras { generation }, Answer::Query(result)) => {
                if generation != self.review.camera_generation {
                    return;
                }
                // Every row of the table comes, page after page: no count is cut.
                if let Some(next) = self.review.take_cameras(result) {
                    self.ask_review_cameras(Some(next));
                }
            }
            (Pending::ReviewQuality { generation }, Answer::Query(result)) => {
                if generation == self.review.quality_generation {
                    self.review.take_quality(result);
                }
            }
            (Pending::Doctor, Answer::Query(result)) => {
                let Some(d) = result.doctor.filter(|_| result.status == Status::Ok) else {
                    self.log.push(Level::Error, format!("doctor: {}", result.reasons.join("; ")));
                    return;
                };
                self.log.push(Level::Info, format!("doctor: {}", d.versions.build));
                for s in d.storage.iter().chain(&d.record) {
                    let free =
                        s.free_bytes.map_or("not known".into(), |b| format!("{:.1} GB", b as f64 / 1e9));
                    let fs = s.file_system.as_deref().unwrap_or("not known");
                    let note = s.note.as_deref().map(|n| format!("; {n}")).unwrap_or_default();
                    self.log
                        .push(Level::Info, format!("doctor: {} {}: {fs}, free {free}{note}", s.role, s.path));
                }
                for p in &d.problems {
                    self.log.push(Level::Warning, format!("doctor: {p}"));
                }
                if let Some(b) = &d.bundle {
                    self.log.push(Level::Info, format!("doctor: the diagnostic bundle is in {b}"));
                }
            }
            (Pending::UseChangedRevision { generation }, Answer::Query(result)) => {
                if generation != self.use_changed_generation {
                    return;
                }
                let Some(project) = self.project.clone() else { return };
                let Some(dialog) = self.use_changed.as_mut() else { return };
                if result.status != Status::Ok || result.revision.is_none() {
                    let why = result.reasons.join("; ");
                    dialog.preflight =
                        Some(Preflight::NotKnown(format!("the image list could not be read: {why}")));
                    return;
                }
                dialog.revision = result.revision.clone();
                let command = Command::ImagesUseChanged {
                    project,
                    images: dialog.images.clone(),
                    expected_revision: dialog.revision.clone(),
                    request_id: "estimate".into(),
                };
                let query = Query::Estimate { command: Box::new(command) };
                self.submit(Request::Query(query), Pending::UseChangedEstimate { generation });
            }
            (Pending::UseChangedEstimate { generation }, Answer::Query(result)) => {
                if generation != self.use_changed_generation {
                    return;
                }
                let Some(dialog) = self.use_changed.as_mut() else { return };
                if result.status == Status::Ok {
                    dialog.notes = result.reasons.clone();
                }
                dialog.preflight = Some(Preflight::of(&result));
            }
            (Pending::PipelineEstimate { generation }, Answer::Query(result)) => {
                if generation != self.pipeline_generation {
                    return;
                }
                if let Some(dialog) = self.pipeline.as_mut() {
                    dialog.preflight = Some(Preflight::of(&result));
                }
            }
            (Pending::JobAgain { job }, Answer::Query(result)) => {
                let line = match (&result.estimate, result.status) {
                    (Some(e), Status::Ok) => e.line(),
                    _ => format!("not known: {}", result.reasons.join("; ")),
                };
                self.again = Some((job, line));
            }
            (Pending::Histogram { generation, saved }, Answer::Query(result)) => {
                if generation != self.threshold_generation {
                    return;
                }
                let Some(dialog) = self.threshold.as_mut() else { return };
                if result.status != Status::Ok {
                    dialog.refusal = Some(result.reasons.join("; "));
                    return;
                }
                dialog.refusal = None;
                if saved && let Some(value) = result.threshold {
                    dialog.saved = Some(value);
                    dialog.saved_max = result.threshold_max;
                    dialog.revision = result.revision.clone();
                    dialog.text = value.to_string();
                    dialog.max_text = result.threshold_max.map(|m| m.to_string()).unwrap_or_default();
                    dialog.asked = dialog.filter().ok();
                }
                dialog.histogram = result.histogram;
                dialog.counts = result.counts;
                dialog.counted_for = result.threshold;
                dialog.counted_max = result.threshold_max;
            }
            (Pending::FilesPage { generation, page }, Answer::Query(result)) => {
                self.files.take(generation, page, result);
            }
            (Pending::Sensors { generation }, Answer::Query(result)) => {
                if generation != self.sensors_generation {
                    return;
                }
                if result.status == Status::Ok {
                    self.sensors = Some(result.sensors);
                } else {
                    self.sensors_problem = result.reasons.first().cloned();
                }
            }
            (Pending::Thumbnail { hash }, Answer::Query(result)) => self.thumbnails.take(&hash, result),
            (Pending::LayerPage { show, product, spread, first }, Answer::Query(result)) => {
                self.take_layer_page(product, show, spread, first, result);
            }
            (Pending::TileTree { show, product }, Answer::Query(result)) => {
                self.take_tile_tree(product, show, result);
            }
            (Pending::TieColours { show, product, first }, Answer::Query(result)) => {
                self.take_tie_colours(&product, show, first, &result);
            }
            (Pending::Tile { product, generation, node }, Answer::Query(result)) => {
                self.take_tile(product, generation, node, result);
            }
            (Pending::RasterInfo { generation }, Answer::Query(result)) => {
                self.raster.take_info(generation, result)
            }
            (Pending::WorkVolume { generation, frame }, Answer::Query(result))
                if generation == self.layers_generation =>
            {
                let before = self.model_axes();
                self.volumes.take(&frame, result);
                if self.model_axes() != before && self.auto_camera == Some(self.view.camera) {
                    self.view_fitted = false;
                }
            }
            (Pending::VolumeDialog { generation }, Answer::Query(result))
                if generation == self.volume_generation =>
            {
                if let Some(dialog) = self.volume_dialog.as_mut() {
                    dialog.take(result);
                }
            }
            (Pending::RasterTile { generation, ask }, Answer::Query(result)) => {
                self.raster.take_tile(generation, ask, result);
            }
            _ => {}
        }
    }
}

/// The head file of a project path (its head file, or its data folder); another path as it is
/// (the open refuses it with the rule).
fn project_head(path: &Path) -> PathBuf {
    ProjectPaths::of(path).map_or_else(|_| path.to_path_buf(), |p| p.head_file())
}

/// The command starts a job that the shell follows (the progress window, the Jobs pane, and
/// `busy` until its end). Every command is named, so a new one cannot be left out: the camera
/// export was, and the GUI did not follow its job (pxc-adx).
fn runs_job(command: &Command) -> bool {
    match command {
        Command::PipelineRun { .. }
        | Command::JobResume { .. }
        | Command::ImagesRelink { .. }
        | Command::ImagesIngest { .. }
        | Command::ImagesQuality { .. }
        | Command::ImagesMatch { .. }
        | Command::ImagesOrient { .. }
        | Command::ModelFrameSet { .. }
        | Command::DepthMapsBuild { .. }
        | Command::OrthomosaicMake { .. }
        | Command::DenseCloudMake { .. }
        | Command::SurfaceMake { .. }
        | Command::SurfaceDecimate { .. }
        | Command::PointsExport { .. }
        | Command::OrthomosaicExport { .. }
        | Command::SurfaceExport { .. }
        | Command::CamerasExport { .. } => true,
        Command::ProjectCreate { .. }
        | Command::ProjectOpen { .. }
        | Command::ImagesAdd { .. }
        | Command::ImagesExclude { .. }
        | Command::ImagesInclude { .. }
        | Command::ImagesUseChanged { .. }
        | Command::ImagesMasks { .. }
        | Command::SensorsSplit { .. }
        | Command::SensorsMerge { .. }
        | Command::SensorsAssign { .. }
        | Command::SensorsSet { .. }
        | Command::WorkVolumeSet { .. }
        | Command::ModelFrameOrient { .. }
        | Command::JobStatus { .. }
        | Command::JobCancel { .. }
        | Command::JobPause { .. }
        | Command::ProductsPin { .. }
        | Command::ProductsMakeCurrent { .. }
        | Command::ProjectClean { .. }
        | Command::ConfidenceThresholdSave { .. } => false,
    }
}
