#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! `parallaxcraft`, the desktop app (plans/fv/platform.md §3.3, layer 7; app subplan §10 row
//! M0-07). It builds two in-process engine clients (one runs commands and their jobs under one
//! job control, one answers queries) and gives them to the shell of `parallaxcraft-ui`. Its
//! own eframe `App` calls the hooks of craft-ui's runtime, installs the renderer of the 3D view,
//! saves and restores the pane arrangement, and keeps the window open during a job until its
//! pause or cancel is durable (the close rule).
//!
//! `parallaxcraft runner` is the runner process of the worker, as in the CLI.
//! `parallaxcraft <project>` (its `.pxc` file, as an OS "open with" sends it, or its `.files` folder)
//! opens that project at start, through the File > Open path.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, Mutex, PoisonError};

use craft_dialogs::service::{FilePanels, FileService};
use craft_host::{AppInfo, Host, Wake};
use craft_menu::{Gate, LayoutOptions, NativeMenu};
use craft_settings::{Location, Settings, SettingsStore};
use craft_theme::{AppChoice, Mode};
use craft_theme_store::{Accepted, StoreOptions, SuiteClient, SuiteDir, SuiteWatch};
use craft_ui::runtime::commands::CommandInput;
use craft_ui::runtime::env::{SystemReader, system_appearance};
use craft_ui::runtime::frame::FrameInput;
use craft_ui::shell::embed::{self, CloseDecision};
use parallaxcraft_client::{Command, CommandResult, EngineClient, JobControl, Query, QueryResult};
use parallaxcraft_engine::{ControlledClient, Execution, InProcessClient, RunnerPool};
use parallaxcraft_gpu::GpuSetting;
use parallaxcraft_ui::appearance::{Appearance, follow_suite};
use parallaxcraft_ui::backend::ThreadBackend;
use parallaxcraft_ui::prefs::{GpuDevice, GpuReport};
use parallaxcraft_ui::{Shell, Window};
use parallaxcraft_worker::RunnerCommand;
use serde::{Deserialize, Serialize};

/// What the app keeps between runs: the arrangement of the panes, the dialog values last run and
/// the user's preferences (the navigation mode of the 3D view).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct Prefs {
    /// The dock workspace, as JSON.
    layout: String,
    /// The default arrangement `layout` was saved for; an older one is not restored.
    layout_version: u32,
    /// The dialog values last run, by project folder and command (UI-016).
    remembered: parallaxcraft_ui::shell::Remembered,
    /// The folder each file picker chose last, by its purpose (project, photos, export, ...).
    picker_folders: HashMap<String, PathBuf>,
    /// The navigation mode of the 3D view (`"classic"` or `"craft"`); a file without it is
    /// classic.
    navigation: parallaxcraft_ui::navigate::Mode,
    /// The `gpu` setting of the runs (Tools > Preferences, GPU); a file without it is `auto`.
    gpu: GpuSetting,
    /// Draw every point while the 3D view moves (Tools > Preferences, 3D view); a file without
    /// it draws an even sample while it moves.
    every_point: bool,
    /// The GPU-memory budget in bytes (Tools > Preferences, GPU); absent: measured.
    gpu_memory: Option<u64>,
    /// GPU steps on the GPU only: the CPU never takes a GPU step's task in place of a busy GPU
    /// (Tools > Preferences, GPU); a file without it lets the speed rule decide.
    gpu_only: bool,
    /// The system-memory budget of the tasks in bytes and their CPU slots (Tools > Preferences,
    /// GPU); absent: the machine's.
    memory: Option<u64>,
    slots: Option<usize>,
    /// The digits of coordinates and lengths (Tools > Preferences, General); absent: 3.
    precision: Option<u8>,
    /// Keep intermediate data (Tools > Preferences, Storage and cache); a file without it: off.
    keep_intermediate: bool,
    /// The folder of the scratch cache and its size limit in bytes (Storage and cache); absent:
    /// the platform cache folder, and a limit that follows its disk.
    cache_folder: Option<PathBuf>,
    cache_limit: Option<u64>,
    /// The user's own keys (Tools > Preferences, Keyboard).
    keys: craft_keymap::Overrides,
    /// The mode, theme and size for this app only (Tools > Preferences, Appearance); absent:
    /// the Craft suite's selection.
    appearance: Option<AppChoice>,
    /// The suite's selection as last read or written, shown when its file cannot be read.
    last_suite: Option<Accepted>,
}

impl Settings for Prefs {
    const APP_ID: &'static str = "parallaxcraft";
    const SCHEMA_VERSION: u32 = 1;
}

/// The scratch cache setting of the preferences, for the engine; `None` when they set neither
/// its folder nor its limit.
fn scratch_given(prefs: &Prefs) -> Option<parallaxcraft_worker::ScratchGiven> {
    (prefs.cache_folder.is_some() || prefs.cache_limit.is_some()).then(|| {
        parallaxcraft_worker::ScratchGiven { folder: prefs.cache_folder.clone(), limit: prefs.cache_limit }
    })
}

/// The window icon: the brand mark rasterized at 256 px. Made once from
/// `brand/parallaxcraft-mark.svg` with resvg (ImageMagick drops the hexagon):
/// `resvg -w 256 -h 256 brand/parallaxcraft-mark.svg brand/parallaxcraft-mark-256.png`.
const ICON_PNG: &[u8] = include_bytes!("../../../brand/parallaxcraft-mark-256.png");

/// The window's title, app id and icon (the mark, not the egui default).
fn window_viewport() -> egui::ViewportBuilder {
    let builder = egui::ViewportBuilder::default().with_title("ParallaxCraft").with_app_id("parallaxcraft");
    match eframe::icon_data::from_png_bytes(ICON_PNG) {
        Ok(icon) => builder.with_icon(icon),
        Err(_) => builder,
    }
}

/// The client that runs the commands, with the GPU setting of the preferences: it is read before
/// each command, so a change applies to the next job without a restart, and it holds over the
/// `gpu` of a pipeline file (`Engine::gpu_setting`).
struct WithGpu {
    client: ControlledClient,
    gpu: Arc<Mutex<GpuSetting>>,
}

impl EngineClient for WithGpu {
    fn execute(&mut self, command: Command) -> CommandResult {
        let setting = self.gpu.lock().unwrap_or_else(PoisonError::into_inner).clone();
        if let Execution::Processes { gpu, .. } = &mut self.client.client.execution {
            *gpu = Some(setting);
        }
        self.client.execute(command)
    }

    fn query(&mut self, query: Query) -> QueryResult {
        self.client.query(query)
    }
}

/// The report of the Preferences GPU page: `doctor` for `setting`, and the devices it may name
/// (the GPUs the kernels can use, one per physical device).
fn gpu_report(setting: &GpuSetting) -> GpuReport {
    let d = parallaxcraft_engine::gpu::doctor(setting);
    let mut devices: Vec<GpuDevice> = Vec::new();
    for a in parallaxcraft_gpu::device::adapters().iter().filter(|a| a.is_compute_gpu()) {
        if !devices.iter().any(|d| d.id == a.id) {
            devices.push(GpuDevice { id: a.id.clone(), line: a.line() });
        }
    }
    let limit = |l: &parallaxcraft_engine::gpu::LimitLine| {
        let mark = if l.meets { "ok" } else { "below the baseline" };
        format!("{}: {} (baseline {}): {mark}", l.name, l.adapter, l.baseline)
    };
    GpuReport {
        setting: setting.clone(),
        devices,
        lines: d.devices,
        chosen: d.chosen.as_ref().map(|c| c.line()),
        no_gpu: d.no_gpu,
        limits: std::iter::once(format!("baseline version {}", d.baseline_version))
            .chain(d.limits.iter().map(limit))
            .filter(|_| d.chosen.is_some())
            .collect(),
        self_test: d.self_test,
        cold_start_ms: d.cold_start_ms,
        warm_start_ms: d.warm_start_ms,
        notices: d.notices,
        gpu_memory: d.gpu_memory.map(|b| {
            let gib = |v: u64| v as f64 / f64::from(1u32 << 30);
            let source = match b.source {
                parallaxcraft_gpu::budget::Source::Setting => "from the setting".to_string(),
                parallaxcraft_gpu::budget::Source::Probe => {
                    format!("from the probe, which held {:.1} GiB", gib(b.probed.unwrap_or(0)))
                }
                parallaxcraft_gpu::budget::Source::Table => "from the table by device type".to_string(),
            };
            let shared = if d.unified_memory { ", shared with the system memory" } else { "" };
            format!("{:.1} GiB {source}{shared}", gib(b.bytes))
        }),
        memory: Some(d.memory),
        slots: Some(d.slots),
    }
}

struct App {
    window: Window,
    /// The GPU setting the command client reads; the preferences' copy.
    gpu: Arc<Mutex<GpuSetting>>,
    prefs: SettingsStore<Prefs>,
    /// The host the UI runtime reads every frame; its file service is `files`.
    host: Arc<Host>,
    /// The native file pickers (craft-dialogs): asked through the host, shown here.
    files: Arc<FileService>,
    panels: FilePanels,
    /// The menu actions and the keys of the 3D view (craft-keymap), given to the runtime each
    /// frame; it fires a bound key as the action's command.
    commands: CommandInput,
    /// The system's menu bar (macOS); elsewhere the window draws its own.
    system_menu: Option<NativeMenu>,
    /// The GPU memory of the device the 3D view draws on by the table of its type, the view's
    /// budget when the GPU-memory budget setting gives none.
    view_gpu: u64,
}

/// The GPU memory of a device of `kind` by the table of the GPU-memory budget
/// ([`parallaxcraft_gpu::device::memory_budget`]).
fn view_gpu_memory(kind: eframe::wgpu::DeviceType) -> u64 {
    let kind = match kind {
        eframe::wgpu::DeviceType::DiscreteGpu => "discrete",
        eframe::wgpu::DeviceType::IntegratedGpu => "integrated",
        eframe::wgpu::DeviceType::VirtualGpu => "virtual",
        eframe::wgpu::DeviceType::Cpu => "software",
        eframe::wgpu::DeviceType::Other => "other",
    };
    let info = parallaxcraft_gpu::device::AdapterInfo {
        id: String::new(),
        name: String::new(),
        backend: String::new(),
        kind: kind.into(),
        vendor: 0,
        device: 0,
        driver: String::new(),
    };
    parallaxcraft_gpu::device::memory_budget(&info, parallaxcraft_worker::admission::machine_memory())
}

/// The Craft suite's theme folder on this computer (`CRAFT_SUITE_DIR` moves it) with the app's
/// own choice from its preferences. The suite file is written only when the user picks.
fn open_appearance(ctx: &egui::Context, prefs: &Prefs) -> Appearance {
    let own = prefs.appearance.clone().unwrap_or_else(follow_suite);
    let mut options =
        StoreOptions::new(concat!("parallaxcraft ", env!("CARGO_PKG_VERSION"))).app_theme(own.theme.clone());
    if let Some(last) = prefs.last_suite.clone() {
        options = options.last_accepted(last);
    }
    let ctx = ctx.clone();
    let watch = SuiteWatch::open(&SuiteDir::resolve(false), options, move || ctx.request_repaint());
    Appearance::new(SuiteClient::new(watch), own)
}

/// The menu layout's options: the app's name in the items the layout adds (About, Quit).
fn menu_options() -> LayoutOptions<'static> {
    LayoutOptions::new("ParallaxCraft")
}

impl eframe::App for App {
    fn raw_input_hook(&mut self, ctx: &egui::Context, input: &mut egui::RawInput) {
        let (host, commands, window) = (self.host.clone(), self.commands.clone(), &mut self.window);
        // The OS's light or dark: the window's own answer (macOS, Windows) is current in this
        // frame's input; else the reader's (Linux and the BSDs: the settings portal).
        let mut system = system_appearance(ctx).appearance;
        if let Some(theme) = input.system_theme {
            system.mode = Some(if theme == egui::Theme::Dark { Mode::Dark } else { Mode::Light });
        }
        embed::before_input(ctx, |output| {
            // What the menus and the keys fired in the last pass runs before this one.
            window.run_commands(output.fired.iter().map(|f| &f.command));
            let root = window.shell.preferences.appearance.root_env(system);
            // The toolbar's buttons show the state of their commands as it is after that run.
            let keys = window.shell.key_overrides.clone();
            FrameInput::new(root)
                .host(host)
                .commands(commands.states(window.command_states()).overrides(keys))
        });
    }

    fn logic(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        if let Some(native) = self.system_menu.as_mut() {
            // craft-menu's order: events in, the gate, the clicks run, then the menus synced.
            native.poll(ctx);
            native.set_gate(Gate::default().modal(self.window.modal_open()));
            let clicks = native.take_clicks(ctx);
            self.window.run_commands(&clicks);
            let menu = self.window.menu();
            for clash in native.sync_with(menu, || craft_menu::mac_layout(menu, &menu_options())) {
                eprintln!(
                    "the menu shortcut {} is the system's {}: {}",
                    clash.shortcut, clash.system, clash.resolution
                );
            }
        }
        let shell = &mut self.window.shell;
        if shell.close.may_close() {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        embed::logic(ctx, || {
            shell.close.request(shell.job_running());
            if shell.close.may_close() { CloseDecision::Close } else { CloseDecision::Hold }
        });
        if let Some(json) = self.window.workspace_json()
            && json != self.prefs.get().layout
        {
            self.prefs.update(|p| {
                p.layout = json;
                p.layout_version = parallaxcraft_ui::panes::LAYOUT_VERSION;
            });
        }
        if self.window.shell.remembered != self.prefs.get().remembered {
            let remembered = self.window.shell.remembered.clone();
            self.prefs.update(|p| p.remembered = remembered);
        }
        if self.window.shell.navigation != self.prefs.get().navigation {
            let navigation = self.window.shell.navigation;
            self.prefs.update(|p| p.navigation = navigation);
        }
        if self.window.shell.preferences.gpu_memory != self.prefs.get().gpu_memory {
            let memory = self.window.shell.preferences.gpu_memory;
            parallaxcraft_gpu::budget::set_setting(memory);
            self.window.shell.view_memory.gpu = memory.unwrap_or(self.view_gpu);
            self.prefs.update(|p| p.gpu_memory = memory);
        }
        let (memory, slots) = (self.window.shell.preferences.memory, self.window.shell.preferences.slots);
        if (memory, slots) != (self.prefs.get().memory, self.prefs.get().slots) {
            parallaxcraft_worker::admission::set_memory_setting(memory);
            parallaxcraft_worker::admission::set_slots_setting(slots);
            self.prefs.update(|p| {
                p.memory = memory;
                p.slots = slots;
            });
        }
        if self.window.shell.preferences.gpu != self.prefs.get().gpu {
            let gpu = self.window.shell.preferences.gpu.clone();
            *self.gpu.lock().unwrap_or_else(PoisonError::into_inner) = gpu.clone();
            self.prefs.update(|p| p.gpu = gpu);
        }
        if self.window.shell.preferences.gpu_only != self.prefs.get().gpu_only {
            let gpu_only = self.window.shell.preferences.gpu_only;
            parallaxcraft_gpu::setting::set_cpu_in_gpu_steps(gpu_only.then_some(false));
            self.prefs.update(|p| p.gpu_only = gpu_only);
        }
        let p = &self.window.shell.preferences;
        if p.precision != self.prefs.get().precision {
            let precision = p.precision;
            self.prefs.update(|q| q.precision = precision);
        }
        let p = &self.window.shell.preferences;
        if p.keep_intermediate != self.prefs.get().keep_intermediate {
            let keep = p.keep_intermediate;
            parallaxcraft_engine::set_keep_intermediate(keep);
            self.prefs.update(|q| q.keep_intermediate = keep);
        }
        let p = &self.window.shell.preferences;
        if (&p.cache_folder, p.cache_limit) != (&self.prefs.get().cache_folder, self.prefs.get().cache_limit)
        {
            let (folder, limit) = (p.cache_folder.clone(), p.cache_limit);
            self.prefs.update(|q| {
                q.cache_folder = folder;
                q.cache_limit = limit;
            });
            parallaxcraft_worker::set_scratch_setting(scratch_given(self.prefs.get()));
        }
        if *self.window.shell.key_overrides != self.prefs.get().keys {
            let keys = (*self.window.shell.key_overrides).clone();
            self.prefs.update(|q| q.keys = keys);
        }
        if self.window.shell.preferences.every_point != self.prefs.get().every_point {
            let every_point = self.window.shell.preferences.every_point;
            self.prefs.update(|p| p.every_point = every_point);
        }
        let look = &self.window.shell.preferences.appearance;
        let own = look.is_own().then(|| look.own.clone());
        if own != self.prefs.get().appearance {
            self.prefs.update(|p| p.appearance = own);
        }
        let accepted = look.suite.accepted();
        if *accepted != self.prefs.get().last_suite.clone().unwrap_or_default() {
            let accepted = accepted.clone();
            self.prefs.update(|p| p.last_suite = Some(accepted));
        }
        let folders = self.files.last_folders();
        if folders != self.prefs.get().picker_folders {
            self.prefs.update(|p| p.picker_folders = folders);
        }
        self.prefs.tick(web_time::Instant::now());
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        embed::before_ui(ui.ctx(), frame);
        self.window.ui(ui);
        // The pickers asked in this pass show at its end, on the window; never blocking it.
        self.panels.pump(Some(&*frame));
    }

    fn on_exit(&mut self) {
        if let Err(e) = self.prefs.flush() {
            eprintln!("the pane arrangement could not be saved: {e:?}");
        }
    }
}

fn main() -> ExitCode {
    if std::env::args().nth(1).as_deref() == Some("runner") {
        return ExitCode::from(u8::try_from(parallaxcraft_worker::runner_main()).unwrap_or(2));
    }
    // A leading `-` is a flag of the system (macOS `-psn_...`), not a project.
    let open_at_start =
        std::env::args_os().nth(1).filter(|a| !a.to_string_lossy().starts_with('-')).map(PathBuf::from);
    let program = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("cannot find this program: {e}");
            return ExitCode::from(2);
        }
    };
    let slots = parallaxcraft_worker::default_slots();
    let execution = Execution::Processes {
        command: RunnerCommand { program, args: vec!["runner".into()] },
        slots,
        gpu: None,
        runners: RunnerPool::default(),
    };
    let control = JobControl::new();
    // The preferences are read here for the GPU setting, before the clients are made; the window
    // opens them again for the rest.
    let (start_prefs, _) = SettingsStore::<Prefs>::open(Location::Auto);
    let gpu = Arc::new(Mutex::new(start_prefs.get().gpu.clone()));
    parallaxcraft_gpu::budget::set_setting(start_prefs.get().gpu_memory);
    parallaxcraft_gpu::setting::set_cpu_in_gpu_steps(start_prefs.get().gpu_only.then_some(false));
    // The runners are the machine's cores; each job's budget keeps within the slots setting.
    parallaxcraft_worker::admission::set_memory_setting(start_prefs.get().memory);
    parallaxcraft_worker::admission::set_slots_setting(start_prefs.get().slots);
    parallaxcraft_engine::set_keep_intermediate(start_prefs.get().keep_intermediate);
    parallaxcraft_worker::set_scratch_setting(scratch_given(start_prefs.get()));
    drop(start_prefs);
    let commands = WithGpu {
        client: ControlledClient {
            client: InProcessClient { node: "local".into(), execution: execution.clone() },
            control: control.clone(),
        },
        gpu: gpu.clone(),
    };
    let queries = InProcessClient { node: "local".into(), execution };
    let backend = ThreadBackend::new(Box::new(commands), Box::new(queries), Some(control));
    let wake = backend.wake();
    let options = eframe::NativeOptions {
        viewport: window_viewport(),
        depth_buffer: parallaxcraft_ui::view::DEPTH_BITS,
        ..eframe::NativeOptions::default()
    };
    let result = eframe::run_native(
        "parallaxcraft",
        options,
        Box::new(move |cc| {
            let ctx = cc.egui_ctx.clone();
            let install = craft_ui::InstallSpec::new(Default::default(), embed::listed_monitors(cc))
                .app_id("parallaxcraft")
                .system(SystemReader::start(move || ctx.request_repaint()));
            let fonts = craft_ui::fonts::UiFonts::new(&craft_ui::fonts::I18nScripts);
            embed::install(&cc.egui_ctx, install, &fonts)
                .map_err(|e| format!("the UI runtime could not be installed: {e}"))?;
            let ctx = cc.egui_ctx.clone();
            let _ = wake.set(Box::new(move || ctx.request_repaint()));
            // The 3D view's GPU memory: the table by the type of the device it draws on (wgpu
            // reports no device memory), unless the GPU-memory budget setting gives it.
            let mut view_gpu = parallaxcraft_view3d::memory::UNKNOWN_GPU_BYTES;
            if let Some(state) = cc.wgpu_render_state.as_ref() {
                parallaxcraft_ui::view::install_renderer(&cc.egui_ctx, state);
                view_gpu = view_gpu_memory(state.adapter.get_info().device_type);
            }
            let (prefs, _report) = SettingsStore::<Prefs>::open(Location::Auto);
            let mut window = Window::new(Shell::new(Box::new(backend), parallaxcraft_ui::stages::entries()));
            if !prefs.get().layout.is_empty()
                && prefs.get().layout_version == parallaxcraft_ui::panes::LAYOUT_VERSION
            {
                window.restore_workspace(&prefs.get().layout);
            }
            window.shell.remembered = prefs.get().remembered.clone();
            window.shell.navigation = prefs.get().navigation;
            window.shell.preferences.gpu = prefs.get().gpu.clone();
            window.shell.preferences.every_point = prefs.get().every_point;
            window.shell.preferences.gpu_memory = prefs.get().gpu_memory;
            window.shell.preferences.gpu_only = prefs.get().gpu_only;
            window.shell.preferences.memory = prefs.get().memory;
            window.shell.preferences.slots = prefs.get().slots;
            window.shell.preferences.precision = prefs.get().precision;
            window.shell.preferences.keep_intermediate = prefs.get().keep_intermediate;
            window.shell.preferences.cache_folder = prefs.get().cache_folder.clone();
            window.shell.preferences.cache_limit = prefs.get().cache_limit;
            window.shell.preferences.local_storage = true;
            window.shell.key_overrides = Arc::new(prefs.get().keys.clone());
            window.shell.view_memory.gpu = prefs.get().gpu_memory.unwrap_or(view_gpu);
            window.shell.preferences.probe = Some(Arc::new(gpu_report));
            window.shell.preferences.appearance = open_appearance(&cc.egui_ctx, prefs.get());
            if let Some(path) = open_at_start {
                window.shell.paths_given(parallaxcraft_ui::shell::PathAsk::OpenProject, vec![path]);
            }
            let commands = match window.catalog() {
                Some(catalog) => CommandInput::new().catalog(catalog),
                None => CommandInput::new(),
            };
            // The system's menu bar where there is one (macOS); `None` keeps the window's own.
            let system_menu = craft_menu::mac::install(
                &cc.egui_ctx,
                &craft_menu::mac_layout(window.menu(), &menu_options()).bar,
            );
            window.system_menu = system_menu.is_some();
            let ctx = cc.egui_ctx.clone();
            let (files, panels) = FileService::new(Wake::new(move || ctx.request_repaint()));
            let files = Arc::new(files.with_last_folders(prefs.get().picker_folders.clone()));
            let app =
                AppInfo { id: "parallaxcraft", name: "ParallaxCraft", version: env!("CARGO_PKG_VERSION") };
            let host = Arc::new(Host::builder(app).files(files.clone()).build());
            Ok(Box::new(App { window, gpu, prefs, host, files, panels, commands, system_menu, view_gpu }))
        }),
    );
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("the window could not open: {e}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;
    use parallaxcraft_ui::navigate::Mode;

    /// The window icon shows the whole mark: a renderer once dropped the orange hexagon from
    /// the PNG (pxc-d78v). Pixels are the SVG's coordinates times 8.
    #[test]
    fn the_icon_holds_the_whole_mark() {
        let icon = eframe::icon_data::from_png_bytes(ICON_PNG).expect("a PNG");
        assert_eq!((icon.width, icon.height), (256, 256));
        let at = |x: usize, y: usize| &icon.rgba[(y * 256 + x) * 4..][..4];
        for (x, y) in [(24, 128), (232, 128)] {
            assert_eq!(at(x, y), [0xf5, 0x9e, 0x6b, 255], "orange hexagon at {x},{y}");
        }
        assert_eq!(at(128, 144), [0x7d, 0xd3, 0xfc, 255], "blue dot");
        let line = at(128, 192);
        assert!(line[..3] == [255; 3] && (80..=100).contains(&line[3]), "faint white line: {line:?}");
    }

    /// The navigation mode is saved in the settings file and comes back at the next start; a
    /// new settings folder starts in the classic mode (pxc-l94). The other preferences come back
    /// too.
    #[test]
    fn the_navigation_mode_is_saved_and_restored() {
        let dir = std::env::temp_dir().join(format!("pxc-prefs-nav-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (mut store, _) = SettingsStore::<Prefs>::open(Location::Dir(dir.clone()));
        assert_eq!(store.get().navigation, Mode::Classic, "the default");
        store.update(|p| {
            p.navigation = Mode::Craft;
            // The pages of pxc-7q75: general, storage and cache, the user's keys.
            p.precision = Some(5);
            p.keep_intermediate = true;
            p.cache_folder = Some(PathBuf::from("/data/cache"));
            p.cache_limit = Some(20 << 30);
            p.keys.insert("view.front", vec!["Shift+1".into()]);
        });
        let saved = store.get().clone();
        store.flush().expect("saved");
        drop(store);
        let (again, _) = SettingsStore::<Prefs>::open(Location::Dir(dir.clone()));
        assert_eq!(again.get().navigation, Mode::Craft);
        assert_eq!(*again.get(), saved, "every preference comes back");
        drop(again);
        std::fs::remove_dir_all(&dir).expect("cleaned up");
    }

    /// The GPU setting of the preferences reaches the execution of the command client before
    /// each command, so a change applies to the next job without a restart (pxc-6xn).
    #[test]
    fn the_gpu_preference_reaches_the_next_command() {
        let gpu = Arc::new(Mutex::new(GpuSetting::Auto));
        let execution = Execution::Processes {
            command: RunnerCommand { program: PathBuf::from("/nonexistent"), args: Vec::new() },
            slots: 1,
            gpu: None,
            runners: RunnerPool::default(),
        };
        let mut client = WithGpu {
            client: ControlledClient {
                client: InProcessClient { node: "local".into(), execution },
                control: JobControl::new(),
            },
            gpu: gpu.clone(),
        };
        *gpu.lock().unwrap() = GpuSetting::Off;
        let missing = std::env::temp_dir().join(format!("pxc-no-project-{}", std::process::id()));
        client.execute(Command::ProjectOpen { path: missing });
        let Execution::Processes { gpu: used, .. } = &client.client.client.execution else {
            panic!("the app runs its tasks in processes")
        };
        assert_eq!(used, &Some(GpuSetting::Off));
    }

    /// The 3D view on this GPU with clouds of 1 M, 5 M (the old fixed most) and 12.2 M points
    /// (phone-42-checker), as the view takes them (pxc-6mnp; not a gate test): the pages of
    /// 262,144 points streamed in one by one (each page made into bytes and uploaded alone, a
    /// frame drawn after each), then the view turning with every point and with the even
    /// samples it draws while it moves. Before (pxc-9i48) each page made and uploaded the bytes
    /// of the whole view again; that cost is printed beside. Offscreen frames of 1280 × 800
    /// with a depth buffer, each waited for. Run in release on the GPU; it prints.
    #[test]
    #[ignore = "a measurement on the GPU"]
    fn cloud_view_frame_bench() {
        use eframe::wgpu;
        use parallaxcraft_view3d::camera::RenderCamera;
        use parallaxcraft_view3d::layer::{Geometry, Layer, Topology, Vertex};
        use parallaxcraft_view3d::render::{Renderer, batch_bytes, draw_list, vertex_bytes};
        use std::time::Instant;
        struct Cloud(parallaxcraft_commands::view::ShownProduct, Vec<Geometry>);
        impl Layer for Cloud {
            fn product(&self) -> &parallaxcraft_commands::view::ShownProduct {
                &self.0
            }
            fn geometry(&self) -> &[Geometry] {
                &self.1
            }
        }
        let opened = parallaxcraft_gpu::device::open(&GpuSetting::Auto).expect("a GPU");
        let (device, queue) = (&opened.device, &opened.queue);
        println!("device: {}", opened.info.line());
        let (format, depth_format) = (wgpu::TextureFormat::Rgba8UnormSrgb, wgpu::TextureFormat::Depth32Float);
        let size = wgpu::Extent3d { width: 1280, height: 800, depth_or_array_layers: 1 };
        let texture = |format, label| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
        };
        let (target, depth) = (texture(format, "target"), texture(depth_format, "depth"));
        let (target, depth) =
            (target.create_view(&Default::default()), depth.create_view(&Default::default()));
        // A ball of points 1 m across, 2,000 km from the frame origin.
        let base = [2.0e6, 1.0e6, 300.0];
        let frame = |renderer: &mut Renderer,
                     list: &parallaxcraft_view3d::render::DrawList,
                     angle: f64,
                     fraction| {
            let camera = parallaxcraft_commands::view::ViewCamera {
                eye: [base[0] + 2.0 * angle.cos(), base[1] + 2.0 * angle.sin(), base[2] + 0.5],
                target: base,
                up: [0.0, 0.0, 1.0],
                fov_deg: 50.0,
            };
            let camera = RenderCamera::new(&camera, 1.6, 0.002, 2000.0).expect("a camera");
            renderer.prepare(device, queue, &camera, list);
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bench"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                renderer.paint(&mut pass, fraction);
            }
            queue.submit([encoder.finish()]);
            device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).expect("the frame");
        };
        for n in [1_000_000usize, 5_000_000, 12_200_000] {
            let vertices: Vec<Vertex> = (0..n)
                .map(|i| {
                    let (a, b) = (i as f64 * 2.399_963, (i as f64 / n as f64) * 2.0 - 1.0);
                    let r = (1.0 - b * b).sqrt() * 0.5;
                    let position = [base[0] + r * a.cos(), base[1] + r * a.sin(), base[2] + b * 0.5];
                    Vertex { position, colour: [200, (i % 255) as u8, 90, 255] }
                })
                .collect();
            let pages: Vec<Geometry> =
                vertices.chunks(1 << 18).map(|c| Geometry::plain(Topology::Points, c.to_vec())).collect();
            drop(vertices);
            let shown = parallaxcraft_commands::view::ShownProduct {
                header: "cloud".into(),
                kind: String::new(),
                frame: String::new(),
            };
            let mut renderer = Renderer::new(device, format, Some(depth_format));
            let held = renderer.held();
            let mut cloud = Cloud(shown, Vec::new());
            // The pages streamed in as the view takes them: each page's bytes made once.
            let (mut before_ms, start) = (0.0, Instant::now());
            for page in pages {
                cloud.1.push(page);
                let layers = [&cloud as &dyn Layer];
                let anchor = parallaxcraft_view3d::render::view_anchor(&layers, &[]);
                let t = Instant::now();
                let whole = vertex_bytes(0, anchor, &layers);
                before_ms += t.elapsed().as_secs_f64() * 1e3;
                drop(whole);
                let have = held.lock().unwrap().clone();
                let list = draw_list(anchor, &layers, Default::default(), &mut |key, g| {
                    (!have.contains(&key)).then(|| Arc::new(batch_bytes(g, anchor)))
                });
                frame(&mut renderer, &list, 0.0, 1.0);
            }
            let stream_ms = start.elapsed().as_secs_f64() * 1e3 - before_ms;
            let layers = [&cloud as &dyn Layer];
            let anchor = parallaxcraft_view3d::render::view_anchor(&layers, &[]);
            let list = draw_list(anchor, &layers, Default::default(), &mut |_, _| None);
            println!(
                "{n} points, {} pages: streamed in {stream_ms:.0} ms (bytes and upload per page, a frame after each); \
                 before, the bytes of the whole view made again per page alone took {before_ms:.0} ms",
                cloud.1.len()
            );
            for fraction in [1.0f32, 0.25, 1.0 / 16.0] {
                let mut times = Vec::new();
                for i in 0..45 {
                    let start = Instant::now();
                    frame(&mut renderer, &list, f64::from(i) * 0.05, fraction);
                    if i >= 5 {
                        times.push(start.elapsed().as_secs_f64() * 1e3);
                    }
                }
                times.sort_by(f64::total_cmp);
                println!(
                    "  turning, {:.0} points drawn ({fraction}): frame median {:.2} ms, worst {:.2} ms",
                    n as f64 * f64::from(fraction),
                    times[times.len() / 2],
                    times[times.len() - 1]
                );
            }
        }
    }

    /// The reads of the dense cloud view on a kept project (pxc-9i48; not a gate test): the
    /// pages the view asked before (10,000 points in cloud order up to 1,000,000) against the
    /// spread levels it asks now, through the same in-process query client as the app, and the
    /// per-frame vertex bytes that the view made before for every frame. Run in release with
    /// `PXC_CLOUD_BENCH=<project .pxc file>`; it prints its numbers.
    #[test]
    #[ignore = "a measurement on a kept project: PXC_CLOUD_BENCH"]
    fn cloud_view_read_bench() {
        use parallaxcraft_client::{CloudSpread, ThresholdChoice};
        use std::collections::BTreeSet;
        use std::time::Instant;
        let project = PathBuf::from(std::env::var("PXC_CLOUD_BENCH").expect("PXC_CLOUD_BENCH"));
        let execution = Execution::Processes {
            command: RunnerCommand { program: PathBuf::from("/nonexistent"), args: Vec::new() },
            slots: 1,
            gpu: None,
            runners: RunnerPool::default(),
        };
        let mut client = InProcessClient { node: "local".into(), execution };
        let products = client.query(Query::ProductsList { project: project.clone() }).products;
        let row = products.iter().find(|p| p.kind == "dense_cloud" && p.current).expect("a dense cloud");
        let total = row.counts["points"];
        let page =
            |client: &mut InProcessClient, from: Option<String>, limit: u64, spread: Option<CloudSpread>| {
                let r = client.query(Query::CloudPoints {
                    project: project.clone(),
                    cloud: row.header.clone(),
                    threshold: ThresholdChoice::Value { value: 1 },
                    from,
                    limit,
                    spread,
                });
                assert_eq!(r.status, parallaxcraft_client::Status::Ok, "{:?}", r.reasons);
                r
            };
        let block = |key: &str| key.split(':').next().unwrap_or("").to_string();
        let blocks_of =
            |keys: &mut dyn Iterator<Item = String>| keys.map(|k| block(&k)).collect::<BTreeSet<_>>();
        let all_blocks = total.div_ceil(1 << 16);
        println!("cloud {} points, {all_blocks} blocks", total);

        // Before: 10,000 points a page in cloud order, until 1,000,000.
        let start = Instant::now();
        let (mut shown, mut from, mut pages, mut first_ms, mut keys) = (0u64, None, 0, 0.0, Vec::new());
        loop {
            let r = page(&mut client, from, 10_000.min(1_000_000 - shown), None);
            pages += 1;
            if pages == 1 {
                first_ms = start.elapsed().as_secs_f64() * 1e3;
            }
            shown += r.points.len() as u64;
            keys.extend(r.points.iter().map(|p| p.key.clone()));
            from = r.next;
            if from.is_none() || shown >= 1_000_000 {
                break;
            }
        }
        let blocks = blocks_of(&mut keys.into_iter()).len();
        println!(
            "before: {pages} pages, {shown} points of blocks {blocks}/{all_blocks}, first page {first_ms:.0} ms, \
             all {:.0} ms (engine only; the app waited up to 200 ms more per page)",
            start.elapsed().as_secs_f64() * 1e3
        );

        // Now: the spread levels of the view, for budgets of 1 M and the whole cloud.
        for budget in [1_000_000, total] {
            let levels = parallaxcraft_ui::stages::spread_levels(Some(total), budget).unwrap_or_default();
            let start = Instant::now();
            let (mut shown, mut pages, mut first) = (0u64, 0, None);
            for level in &levels {
                let mut from = None;
                loop {
                    let limit = if level.first_rank == 0 {
                        parallaxcraft_ui::stages::SPREAD_PAGE
                    } else {
                        parallaxcraft_ui::stages::CLOUD_PAGE
                    };
                    let r = page(&mut client, from, limit, Some(*level));
                    pages += 1;
                    if first.is_none() {
                        let blocks = blocks_of(&mut r.points.iter().map(|p| p.key.clone())).len();
                        first = Some((start.elapsed().as_secs_f64() * 1e3, r.points.len(), blocks));
                    }
                    shown += r.points.len() as u64;
                    from = r.next;
                    if from.is_none() {
                        break;
                    }
                }
            }
            let (ms, n, blocks) = first.unwrap_or_default();
            println!(
                "now, budget {budget}: {} levels (stride {}), {pages} pages, {shown} points, first page {ms:.0} ms \
                 ({n} points of blocks {blocks}/{all_blocks}), all {:.0} ms",
                levels.len(),
                levels.first().map_or(1, |l| l.stride),
                start.elapsed().as_secs_f64() * 1e3
            );
        }

        // The per-frame CPU work of the view before: the vertex bytes of 1 M and of all points.
        use parallaxcraft_view3d::layer::{Composition, Geometry, Layer, Topology, Vertex};
        struct Cloud(parallaxcraft_commands::view::ShownProduct, Vec<Geometry>);
        impl Layer for Cloud {
            fn product(&self) -> &parallaxcraft_commands::view::ShownProduct {
                &self.0
            }
            fn geometry(&self) -> &[Geometry] {
                &self.1
            }
        }
        for n in [1_000_000usize, total as usize] {
            let vertices =
                (0..n).map(|i| Vertex { position: [i as f64 * 1e-3, 1.0, 2.0], colour: [1, 2, 3, 255] });
            let pieces: Vec<Geometry> = vertices
                .collect::<Vec<_>>()
                .chunks(1 << 16)
                .map(|c| Geometry::plain(Topology::Points, c.to_vec()))
                .collect();
            let shown = parallaxcraft_commands::view::ShownProduct {
                header: String::new(),
                kind: String::new(),
                frame: String::new(),
            };
            let layer = Cloud(shown, pieces);
            let composition = Composition { drawn: vec![&layer as &dyn Layer], held_back: Vec::new() };
            let start = Instant::now();
            let anchor = parallaxcraft_view3d::render::anchor_of(&composition.drawn);
            let bytes = parallaxcraft_view3d::render::vertex_bytes(1, anchor, &composition.drawn);
            println!(
                "vertex bytes of {n} points ({} MB), made every frame before, once now: {:.1} ms",
                bytes.points.len() >> 20,
                start.elapsed().as_secs_f64() * 1e3
            );
        }
    }
}
