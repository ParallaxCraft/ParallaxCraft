//! What the time of each task kind follows (plans/fv/jobs.md §4.7, the time left): the sizes of a
//! job (photos, pixels, key points, pairs, tie points, depth samples, points, faces, raster
//! pixels), how each size follows from the ones before it while it is not produced yet, and the
//! work of each task kind as a function of the sizes. A kind's time is its measured time per
//! unit of that work, never per item: a photo of 12 MP and one of 27 MP are different work.
//!
//! The shipped numbers (`ratio`, `gpu_ms`, `cpu_ms`) are measurements of full runs of `phone-28`
//! (28 photos) and `phone-42-checker` (42 photos) on one workstation (32 threads, one large GPU;
//! bead pxc-qjf6). They only start the estimate of a workstation with no history, with a range
//! that says how little that is; the first finished tasks and the first run replace them.

use parallaxcraft_jobs::TaskSpec;
use parallaxcraft_pipeline::workflow::{self, JobStep};

/// A size of the job that work follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Fact {
    Photos,
    /// The pixels of all photos.
    Pixels,
    /// The key points of all photos.
    Features,
    /// The photo pairs that are matched.
    Pairs,
    /// The tie points of the adjustment.
    TiePoints,
    /// The depth maps.
    Views,
    /// The pixels of all depth maps.
    MapPixels,
    /// The depth samples kept.
    Samples,
    /// The points of the dense cloud.
    Points,
    /// The faces of the surface before and after its detail reduction.
    RawFaces,
    Faces,
    RasterPixels,
}

/// The number of [`Fact`]s.
pub const FACTS: usize = 12;

/// The value of every fact, in the order of [`FACT_TABLE`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sizes(pub [f64; FACTS]);

impl Sizes {
    pub fn get(&self, f: Fact) -> f64 {
        self.0[f as usize]
    }
}

/// The step settings that change the work.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// The share of the photo's pixels that detection, and the depth maps, work on.
    pub detection: f64,
    pub depth: f64,
    /// The most pairs of one image of a selective pair choice (`None`: all pairs).
    pub pair_budget: Option<f64>,
    /// The face budget of the decimation.
    pub face_budget: f64,
    /// Method A of the surface (blocks of a grid) in place of D (one octree).
    pub surface_blocks: bool,
    /// The surface as a height field (one height per cell of a grid) in place of any shape.
    pub height_field: bool,
    /// The cameras export writes undistorted images.
    pub undistorted: bool,
}

/// The share of the pixels at a size setting (`1/2` of the side: a quarter).
fn share(size: &str) -> f64 {
    let side = match size {
        "full" => 1.0,
        "2x" => 2.0,
        t => t
            .strip_prefix("1/")
            .and_then(|d| d.parse::<f64>().ok())
            .filter(|d| *d > 0.0)
            .map_or(0.5, |d| 1.0 / d),
    };
    side * side
}

impl Settings {
    pub fn of(steps: &[JobStep]) -> Self {
        let param = |stage: &str, key: &str| {
            steps
                .iter()
                .find(|s| s.stage == stage && s.enabled)
                .and_then(|s| s.params.get(key))
                .map(String::as_str)
        };
        let selective = !matches!(param("c02", workflow::PAIR_SELECTION), Some("all" | "list"));
        Self {
            detection: share(param("c02", workflow::DETECTION_SIZE).unwrap_or("1/2")),
            depth: share(param("c05", "size").unwrap_or("1/2")),
            pair_budget: selective.then(|| {
                param("c02", workflow::PAIR_BUDGET)
                    .and_then(|t| t.parse().ok())
                    .unwrap_or_else(|| f64::from(workflow::DEFAULT_PAIR_BUDGET))
            }),
            face_budget: param("c09", "budget").and_then(|t| t.parse().ok()).unwrap_or(f64::MAX),
            surface_blocks: param("c08", "method") == Some("a"),
            height_field: param("c08", parallaxcraft_pipeline::info::SURFACE_TYPE)
                == Some(parallaxcraft_pipeline::info::HEIGHT_FIELD),
            undistorted: param("c12", "mode").is_some_and(|m| m != "original_photos"),
        }
    }
}

/// How a fact is forecast: `ratio` times a value of the facts before it.
#[derive(Debug)]
pub struct FactInfo {
    pub fact: Fact,
    /// Its name in the history.
    pub name: &'static str,
    /// Its name in the reason of a changed estimate (`more tie points than expected`).
    pub text: &'static str,
    /// What it is in proportion to: a value of the facts before it in the table.
    pub base: fn(&Sizes, &Settings) -> f64,
    /// The shipped ratio, and the spread of its logarithm from one photo set to another.
    pub ratio: f64,
    pub spread: f64,
}

/// All pairs of `n` images, or the proposals of a selective choice where they are fewer.
fn pairs(n: f64, budget: Option<f64>) -> f64 {
    let all = (n * (n - 1.0) / 2.0).max(1.0);
    match budget {
        // Two images often propose each other: a pair then counts once.
        Some(b) if n > b + 1.0 => all.min(n * b * 0.75),
        _ => all,
    }
}

/// The facts, each after the ones that its base reads.
pub static FACT_TABLE: [FactInfo; FACTS] = [
    // The number of photos is never forecast: it is known when the folder is listed.
    FactInfo {
        fact: Fact::Photos,
        name: "photos",
        text: "photos",
        base: |_, _| 1.0,
        ratio: 1.0,
        spread: 0.0,
    },
    FactInfo {
        fact: Fact::Pixels,
        name: "pixels",
        text: "pixels",
        base: |s, _| s.get(Fact::Photos),
        ratio: 24.0e6,
        spread: 0.5,
    },
    FactInfo {
        fact: Fact::Features,
        name: "features",
        text: "key points",
        base: |s, _| s.get(Fact::Pixels),
        ratio: 0.8e-3,
        spread: 0.3,
    },
    FactInfo {
        fact: Fact::Pairs,
        name: "pairs",
        text: "photo pairs",
        base: |s, set| pairs(s.get(Fact::Photos), set.pair_budget),
        ratio: 1.0,
        spread: 0.05,
    },
    FactInfo {
        fact: Fact::TiePoints,
        name: "tie_points",
        text: "tie points",
        base: |s, _| s.get(Fact::Photos),
        ratio: 850.0,
        spread: 0.6,
    },
    FactInfo {
        fact: Fact::Views,
        name: "views",
        text: "depth maps",
        base: |s, _| s.get(Fact::Photos),
        ratio: 1.0,
        spread: 0.05,
    },
    FactInfo {
        fact: Fact::MapPixels,
        name: "map_pixels",
        text: "depth map pixels",
        base: |s, set| s.get(Fact::Pixels) * set.depth * s.get(Fact::Views) / s.get(Fact::Photos).max(1.0),
        ratio: 1.0,
        spread: 0.02,
    },
    FactInfo {
        fact: Fact::Samples,
        name: "samples",
        text: "depth samples",
        base: |s, _| s.get(Fact::MapPixels),
        ratio: 0.22,
        spread: 0.5,
    },
    FactInfo {
        fact: Fact::Points,
        name: "points",
        text: "points",
        base: |s, _| s.get(Fact::Samples),
        ratio: 0.6,
        spread: 0.5,
    },
    FactInfo {
        fact: Fact::RawFaces,
        name: "raw_faces",
        text: "faces",
        base: |s, _| s.get(Fact::Samples),
        ratio: 0.32,
        spread: 0.5,
    },
    FactInfo {
        fact: Fact::Faces,
        name: "faces",
        text: "faces",
        base: |s, _| s.get(Fact::RawFaces),
        ratio: 0.25,
        spread: 0.4,
    },
    FactInfo {
        fact: Fact::RasterPixels,
        name: "raster_pixels",
        text: "orthomosaic pixels",
        // A photo's pixel size sets the raster's: its pixels go with those of one photo and
        // with the ground that the photos cover.
        base: |s, _| s.get(Fact::Pixels) / s.get(Fact::Photos).max(1.0).sqrt(),
        ratio: 0.37,
        spread: 0.7,
    },
];

/// The processor need of one task of a kind, for the steps that are not planned yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Need {
    /// Threads of the CPU, and places of the GPU when the task runs there.
    Cores(u32, u32),
    /// Every thread of the node.
    All,
}

/// The work of a task kind.
#[derive(Debug)]
pub struct KindInfo {
    pub kind: &'static str,
    /// Whether a run with these settings plans it: a kind that is not usual counts only once
    /// it is planned.
    pub usual: fn(&Settings) -> bool,
    /// The work of all its tasks together, and how many tasks it is.
    pub work: fn(&Sizes, &Settings) -> f64,
    pub tasks: fn(&Sizes) -> f64,
    pub need: Need,
    /// It starts while the kind before it in the stage still runs.
    pub overlaps: bool,
    /// The shipped time of one unit of work on the GPU and on the CPU, in ms (`None`: no
    /// number to start from).
    pub gpu_ms: Option<f64>,
    pub cpu_ms: Option<f64>,
}

const fn always(_: &Settings) -> bool {
    true
}
const fn never(_: &Settings) -> bool {
    false
}
const fn one(_: &Sizes) -> f64 {
    1.0
}

/// The kinds of one stage, in the order they run.
#[derive(Debug)]
pub struct StageKinds {
    pub stage: &'static str,
    /// Its name for a person.
    pub title: &'static str,
    pub kinds: &'static [KindInfo],
}

const fn cpu(kind: &'static str, work: fn(&Sizes, &Settings) -> f64, ms: f64) -> KindInfo {
    KindInfo {
        kind,
        usual: always,
        work,
        tasks: one,
        need: Need::Cores(1, 0),
        overlaps: false,
        gpu_ms: None,
        cpu_ms: Some(ms),
    }
}

/// Key points of one photo.
fn per_photo(s: &Sizes) -> f64 {
    s.get(Fact::Features) / s.get(Fact::Photos).max(1.0)
}

/// The work of the bundle adjustment: its observations, and the reduced camera system, whose
/// factorisation goes with the cube of the photos (a hundredth of the work at 28 photos, as
/// much as the observations at 1,000; inferred: only 28 and 42 photos are measured).
fn adjustment(s: &Sizes, _: &Settings) -> f64 {
    s.get(Fact::TiePoints) * (1.0 + (s.get(Fact::Photos) / 1000.0).powi(2))
}

/// Shipped times of the kinds that the runs of `phone-28` and `phone-42-checker` did not
/// measure, in ms for one unit of work: one whole run of `gopro-415` (415 photos, an idle
/// workstation, round 2 of the platform audit, pxc-gr0w).
const LINKS_MS: f64 = 1_700.0;
const CUBES_MS: f64 = 6.3e-5;
const SOLVE_GPU_MS: f64 = 6.9e-4;
const MESH_MS: f64 = 4.8e-3;
const DUAL_MS: f64 = 3.6e-4;
const POINTS_EXPORT_MS: f64 = 3.4e-5;
const CAMERAS_EXPORT_MS: f64 = 3.2;
const RASTER_EXPORT_MS: f64 = 2.3e-5;
const SURFACE_EXPORT_MS: f64 = 1.5e-4;

/// The stages and their kinds.
pub static STAGES: &[StageKinds] = &[
    StageKinds {
        stage: "c01",
        title: "Photos",
        kinds: &[
            cpu("c01.list", |s, _| s.get(Fact::Photos), 2.0),
            KindInfo { need: Need::All, ..cpu("c01.read", |s, _| s.get(Fact::Pixels), 5.0e-6) },
            KindInfo { usual: never, ..cpu("c01.mask", |s, _| s.get(Fact::Photos), 30.0) },
            cpu("c01.index", |s, _| s.get(Fact::Photos), 2.0),
        ],
    },
    // An optional step (the sharpness of each photo): no run measured it yet.
    StageKinds {
        stage: "c01q",
        title: "Image quality",
        kinds: &[KindInfo { cpu_ms: None, ..cpu("c01q.score", |s, _| s.get(Fact::Pixels), 0.0) }],
    },
    StageKinds {
        stage: "c02",
        title: "Matching",
        kinds: &[
            KindInfo {
                tasks: |s| (s.get(Fact::Photos) / 4.0).ceil(),
                need: Need::Cores(4, 2),
                gpu_ms: Some(1.3e-4),
                ..cpu("c02.features", |s, set| s.get(Fact::Pixels) * set.detection, 1.0e-3)
            },
            KindInfo {
                tasks: |s| s.get(Fact::Photos),
                ..cpu("c02.global", |s, _| s.get(Fact::Features), 4.0e-2)
            },
            KindInfo { usual: never, ..cpu("c02.focal", |s, _| s.get(Fact::Pairs), 5.0) },
            // Only when the pairs leave separate or weakly linked parts: the proposals (as the pairs), their check,
            // which takes 270 s of CPU on 415 photos (pxc-kzxj), or 2 s with the search on the
            // GPU (pxc-ttlw), and the choice.
            KindInfo {
                need: Need::All,
                usual: never,
                ..cpu("c02.rescue.propose", |s, _| s.get(Fact::Photos).powi(2), 0.06)
            },
            KindInfo {
                need: Need::All,
                usual: never,
                gpu_ms: Some(4.8),
                ..cpu("c02.rescue.check", |s, _| s.get(Fact::Photos), 650.0)
            },
            KindInfo { usual: never, ..cpu("c02.rescue", |s, _| s.get(Fact::Photos), 0.1) },
            cpu("c02.pairs", |s, _| s.get(Fact::Photos).powi(2), 0.06),
            KindInfo {
                tasks: |s| (s.get(Fact::Pairs) / 30.0).ceil(),
                need: Need::Cores(2, 2),
                gpu_ms: Some(6.0e-7),
                // Every key point of one photo is compared with every one of the other.
                ..cpu("c02.match.group", |s, _| s.get(Fact::Pairs) * per_photo(s).powi(2), 5.0e-6)
            },
            KindInfo {
                tasks: |s| (s.get(Fact::Pairs) / 8.0).ceil(),
                overlaps: true,
                ..cpu("c02.verify", |s, _| s.get(Fact::Pairs) * per_photo(s), 0.07)
            },
            // The sort shards decode the verified pairs side by side (pxc-80g9).
            cpu("c02.sort", |s, _| s.get(Fact::Features), 1.0e-4),
            cpu("c02.tracks", |s, _| s.get(Fact::Features), 6.0e-4),
            cpu("c02.select", |s, _| s.get(Fact::Features), 1.0e-4),
        ],
    },
    StageKinds {
        stage: "c03",
        title: "Alignment",
        kinds: &[
            cpu("c03.plan", |s, _| s.get(Fact::Features), 9.0e-4),
            // Photos are added one after the other, each with an adjustment of those so far.
            KindInfo {
                need: Need::All,
                ..cpu("c03.reconstruct", |s, _| s.get(Fact::Photos) * s.get(Fact::TiePoints), 0.015)
            },
            // The links between the reconstructed groups: one short task.
            cpu("c03.links", |_, _| 1.0, LINKS_MS),
            KindInfo { need: Need::All, ..cpu("c03.adjust", adjustment, 0.25) },
        ],
    },
    StageKinds {
        stage: "c04",
        title: "Model frame",
        kinds: &[
            cpu("c04.box", |s, _| s.get(Fact::TiePoints), 5.0e-3),
            cpu("c04.frame", |s, _| s.get(Fact::TiePoints), 3.0e-3),
        ],
    },
    StageKinds {
        stage: "c05",
        title: "Depth maps",
        kinds: &[
            cpu("c05.plan", |s, _| s.get(Fact::Views), 6.0),
            KindInfo {
                usual: never,
                tasks: |s| s.get(Fact::Views),
                need: Need::Cores(3, 1),
                gpu_ms: Some(1.0e-3),
                cpu_ms: None,
                ..cpu("c05.pass_a", |s, _| s.get(Fact::MapPixels), 0.0)
            },
            KindInfo {
                // On the GPU in groups of views (jobs §4.4).
                tasks: |s| {
                    (s.get(Fact::Views) / parallaxcraft_pipeline::stages::c05_depth::GROUP_MOST_VIEWS as f64)
                        .ceil()
                },
                need: Need::Cores(3, 1),
                gpu_ms: Some(1.3e-3),
                cpu_ms: None,
                ..cpu("c05.propagate", |s, _| s.get(Fact::MapPixels), 0.0)
            },
            KindInfo {
                usual: never,
                tasks: |s| s.get(Fact::Views),
                need: Need::Cores(3, 1),
                gpu_ms: Some(5.0e-4),
                cpu_ms: None,
                ..cpu("c05.pass_b", |s, _| s.get(Fact::MapPixels), 0.0)
            },
            KindInfo {
                tasks: |s| s.get(Fact::Views),
                need: Need::Cores(4, 0),
                overlaps: true,
                ..cpu("c05.filter", |s, _| s.get(Fact::MapPixels), 8.0e-4)
            },
        ],
    },
    StageKinds {
        stage: "c06",
        title: "Dense cloud",
        kinds: &[
            // Each reads every pixel of every map: one speed holds from 13 to 41 % of them kept.
            // The second depth filter (the batches) and the fusion (the tiles) share the time
            // that the one fusion task took (inferred split).
            cpu("c06.plan", |s, _| s.get(Fact::MapPixels), 2.0e-5),
            KindInfo { need: Need::All, ..cpu("c06.prepare", |s, _| s.get(Fact::MapPixels), 5.0e-4) },
            KindInfo {
                need: Need::All,
                gpu_ms: Some(3.0e-4),
                ..cpu("c06.fuse", |s, _| s.get(Fact::MapPixels), 1.0e-3)
            },
            // The octree with levels of detail: every point read, sorted into its leaf and stored
            // again (LEVELS_MS_PER_POINT).
            KindInfo { need: Need::All, ..cpu("c06.levels", |s, _| s.get(Fact::Points), 3.0e-4) },
        ],
    },
    StageKinds {
        stage: "c08",
        title: "Surface",
        kinds: &[
            KindInfo { usual: |s| !s.height_field, ..cpu("c08.plan", |s, _| s.get(Fact::Views), 5.0) },
            // The height field (M5-03): a plan, a task a tile, the heights; no run measured them.
            KindInfo {
                usual: |s| s.height_field,
                cpu_ms: None,
                ..cpu("c08.height_plan", |s, _| s.get(Fact::Points), 0.0)
            },
            KindInfo {
                usual: |s| s.height_field,
                cpu_ms: None,
                ..cpu("c08.height_cells", |s, _| s.get(Fact::Points), 0.0)
            },
            KindInfo {
                usual: |s| s.height_field,
                cpu_ms: None,
                ..cpu("c08.heights", |s, _| s.get(Fact::Faces), 0.0)
            },
            KindInfo {
                usual: |s| s.surface_blocks,
                need: Need::All,
                gpu_ms: None,
                cpu_ms: None,
                ..cpu("c08.integrate", |s, _| s.get(Fact::Samples), 0.0)
            },
            KindInfo {
                usual: |s| s.surface_blocks,
                need: Need::All,
                cpu_ms: None,
                ..cpu("c08.extract", |s, _| s.get(Fact::Samples), 0.0)
            },
            KindInfo {
                usual: |s| s.surface_blocks,
                cpu_ms: None,
                ..cpu("c08.join", |s, _| s.get(Fact::RawFaces), 0.0)
            },
            KindInfo {
                usual: |s| !s.surface_blocks && !s.height_field,
                need: Need::All,
                gpu_ms: Some(6.0e-4),
                ..cpu("c08.octree", |s, _| s.get(Fact::Samples), 1.5e-3)
            },
            // Method D past the node's budget, in blocks (pxc-jltt): what one octree task does, in
            // four rounds. Before the plan no one knows which comes, so the octree stands for them.
            KindInfo {
                usual: never,
                need: Need::All,
                ..cpu("c08.cubes", |s, _| s.get(Fact::Samples), CUBES_MS)
            },
            KindInfo {
                usual: never,
                need: Need::Cores(26, 2),
                gpu_ms: Some(SOLVE_GPU_MS),
                cpu_ms: None,
                ..cpu("c08.solve", |s, _| s.get(Fact::Samples), 0.0)
            },
            KindInfo {
                usual: never,
                need: Need::Cores(3, 0),
                ..cpu("c08.mesh", |s, _| s.get(Fact::RawFaces), MESH_MS)
            },
            KindInfo {
                usual: never,
                need: Need::All,
                ..cpu("c08.dual", |s, _| s.get(Fact::RawFaces), DUAL_MS)
            },
            // The dual and the selection in parts and pieces, past the budget of one task
            // (pxc-hxps, pxc-esm7): no run measured them yet.
            KindInfo { usual: never, cpu_ms: None, ..cpu("c08.trim", |s, _| s.get(Fact::RawFaces), 0.0) },
            KindInfo { usual: never, cpu_ms: None, ..cpu("c08.cut", |s, _| s.get(Fact::RawFaces), 0.0) },
            KindInfo { usual: never, cpu_ms: None, ..cpu("c08.index", |s, _| s.get(Fact::RawFaces), 0.0) },
            KindInfo { usual: never, cpu_ms: None, ..cpu("c08.check", |s, _| s.get(Fact::RawFaces), 0.0) },
            KindInfo { usual: never, cpu_ms: None, ..cpu("c08.piece", |s, _| s.get(Fact::RawFaces), 0.0) },
            KindInfo { usual: never, cpu_ms: None, ..cpu("c08.gather", |s, _| s.get(Fact::Faces), 0.0) },
            KindInfo {
                usual: |s| !s.height_field,
                need: Need::All,
                ..cpu("c08.select", |s, _| s.get(Fact::RawFaces), 1.4e-3)
            },
            // Each face takes its colour from the few photos that see it best, not from every
            // photo: 2.0e-3 ms a face at 28 photos and 2.3e-3 at 415 (pxc-gr0w; by faces times
            // photos the two were 13 times apart).
            KindInfo {
                tasks: |s| (s.get(Fact::Faces) / 1.0e6).ceil().max(1.0),
                need: Need::Cores(16, 2),
                gpu_ms: Some(2.0e-3),
                ..cpu("c08.colour", |s, _| s.get(Fact::Faces), 1.1e-2)
            },
            cpu("c08.finish", |s, _| s.get(Fact::Faces), 6.0e-4),
        ],
    },
    StageKinds {
        stage: "c09",
        title: "Decimation",
        kinds: &[
            KindInfo {
                need: Need::All,
                ..cpu(
                    "c09.decimate",
                    // A surface inside the budget goes through as it is.
                    |s, set| if s.get(Fact::Faces) > set.face_budget { s.get(Fact::Faces) } else { 0.0 },
                    1.5e-3,
                )
            },
            // The colours of the decimated surface, by the surface's own kinds: their tasks are
            // the surface's classes, and [`kind`] finds the surface's rows for them.
            KindInfo {
                need: Need::Cores(16, 2),
                gpu_ms: Some(2.0e-3),
                ..cpu("c08.colour", |s, set| s.get(Fact::Faces).min(set.face_budget), 1.1e-2)
            },
            cpu("c08.finish", |s, set| s.get(Fact::Faces).min(set.face_budget), 6.0e-4),
        ],
    },
    StageKinds {
        stage: "c10",
        title: "Orthomosaic",
        kinds: &[
            // With the cut of the surface into the parts of the tiles (pxc-i8ie): gopro-415, 22.4 M
            // faces, 9.0 s before it and 16.1 s with it on a busy host.
            cpu("c10.plan", |s, _| s.get(Fact::Faces), 7.0e-4),
            // The blur of the photos' cells beside the plan, and the focus task after it (pxc-mzeu,
            // phone-42-checker on a busy host: the blur tasks 55 task-s against the windows' 64, each
            // photo decoded whole once; the focus task 1.9 s against the plan's 1.5).
            KindInfo {
                tasks: |s| (s.get(Fact::Photos) / 4.0).ceil(),
                ..cpu("c10.blur", |s, _| s.get(Fact::Pixels), 1.3e-5)
            },
            cpu("c10.focus", |s, _| s.get(Fact::Faces), 5.0e-4),
            // The colour fringes of the sensors, beside the plan too: an even sample of at most 24
            // photos of a sensor (here: of one) decoded whole and measured (pxc-nwxq, gopro-415's
            // photos of 27 MP on a busy host: 0.3 s and 0.6 s a photo).
            KindInfo {
                tasks: |s| (s.get(Fact::Photos).min(24.0) / 4.0).ceil(),
                ..cpu(
                    "c10.fringe",
                    |s, _| s.get(Fact::Pixels) * (24.0 / s.get(Fact::Photos).max(24.0)),
                    3.3e-5,
                )
            },
            cpu("c10.fringe_fit", |_, _| 1.0, 50.0),
            // The measured sharpness of the photos (pxc-6pcj, phone-42-checker on a busy host, 57.1 M
            // pixels: the nodes tasks 98 task-s of which 45 loading the scene, now a quarter as many
            // tasks; the windows 61 task-s against the colour windows' 42; the field 0.2 s).
            KindInfo {
                tasks: |s| (s.get(Fact::RasterPixels) / 1.6e6).ceil(),
                ..cpu("c10.sharp_nodes", |s, _| s.get(Fact::RasterPixels), 1.1e-3)
            },
            KindInfo {
                tasks: |s| (s.get(Fact::Photos) / 4.0).ceil(),
                ..cpu("c10.sharp_window", |s, _| s.get(Fact::Pixels), 2.2e-5)
            },
            // The plan errors of the patches, one task per nodes task (pxc-1wfi, gopro-415's scale
            // card region on a busy host, 2.6 M pixels and about 100 photos a node: 5.5 task-s
            // against the colour tasks' 128).
            KindInfo {
                tasks: |s| (s.get(Fact::RasterPixels) / 1.6e6).ceil(),
                ..cpu("c10.sharp_shift", |s, _| s.get(Fact::RasterPixels), 2.5e-6)
            },
            cpu("c10.sharp", |s, _| s.get(Fact::RasterPixels), 4.0e-6),
            // The ghosting filter, only with `ghosting_filter` on (off by default), at the default
            // cells of 1/4: on the checker set (pxc-cses, 55.2 M pixels, CPU) its task time was
            // 0.36 (cells) and 0.16 (judges) of the colour tasks' and 1.6 of the windows'.
            KindInfo {
                usual: never,
                tasks: |s| (s.get(Fact::RasterPixels) / 0.4e6).ceil(),
                ..cpu("c10.ghost_cells", |s, _| s.get(Fact::RasterPixels), 2.4e-3)
            },
            KindInfo {
                usual: never,
                tasks: |s| (s.get(Fact::Photos) / 4.0).ceil(),
                ..cpu("c10.ghost_window", |s, _| s.get(Fact::Pixels), 2.2e-5)
            },
            KindInfo {
                usual: never,
                tasks: |s| (s.get(Fact::RasterPixels) / 0.4e6).ceil(),
                ..cpu("c10.ghost", |s, _| s.get(Fact::RasterPixels), 1.0e-3)
            },
            // The colour tasks without the photos (pxc-rlzv: 1,737 of 4,770 task-s on gopro-415
            // were the photo step), each photo decoded once by a window (0.3 s a 27 MP photo, and
            // its sampling), the merges reading and writing the tiles.
            KindInfo {
                tasks: |s| (s.get(Fact::RasterPixels) / 0.4e6).ceil(),
                need: Need::Cores(4, 1),
                gpu_ms: Some(4.9e-3),
                ..cpu("c10.colour", |s, _| s.get(Fact::RasterPixels), 6.4e-3)
            },
            KindInfo {
                tasks: |s| (s.get(Fact::Photos) / 4.0).ceil(),
                ..cpu("c10.window", |s, _| s.get(Fact::Pixels), 1.5e-5)
            },
            KindInfo {
                tasks: |s| (s.get(Fact::RasterPixels) / 0.4e6).ceil(),
                ..cpu("c10.merge", |s, _| s.get(Fact::RasterPixels), 1.5e-4)
            },
            // The seams moved by image content, only with `seams` = `content` (`score` by default),
            // at the default scale of 1/4: on the checker set (pxc-r197, 55.2 M pixels, CPU) the
            // stack tasks took 106 s, the 160 pass tasks 187 s and the apply tasks 30 s.
            KindInfo {
                usual: never,
                tasks: |s| (s.get(Fact::RasterPixels) / 0.4e6).ceil(),
                ..cpu("c10.stack", |s, _| s.get(Fact::RasterPixels), 1.9e-3)
            },
            KindInfo {
                usual: never,
                tasks: |s| (s.get(Fact::RasterPixels) / 0.35e6).ceil(),
                ..cpu("c10.seam_pass", |s, _| s.get(Fact::RasterPixels), 3.4e-3)
            },
            KindInfo {
                usual: never,
                tasks: |s| (s.get(Fact::RasterPixels) / 0.4e6).ceil(),
                ..cpu("c10.seam_apply", |s, _| s.get(Fact::RasterPixels), 5.4e-4)
            },
            // The blend (`blend` = `pyramid`, the default): a merge task's tiles in blocks with
            // two rings of tiles (the pairs of images read past the pyramid's reach, pxc-3a6d),
            // each image's pyramid over its box. 2.8 times the merge's task time in the same
            // phone-28 run (pxc-erho: 72.9 s against 26.1 s over 32 tasks each), and 15 % more
            // with the colours past validity (pxc-3a6d: 601 CPU-s against 521 on 64 blocks of
            // gopro-415's replayed layers, the runners' allocator settings, three rounds).
            KindInfo {
                tasks: |s| (s.get(Fact::RasterPixels) / 0.4e6).ceil(),
                ..cpu("c10.blend", |s, _| s.get(Fact::RasterPixels), 4.8e-4)
            },
            // The colour enhancement, only with `colour_enhancement` on (off by default): about
            // 73 CPU-s for the 53.7 M pixels of the checker set (pxc-wfbq), split by the work of
            // each kind (one histogram pass; the pyramid of the reduce; the coarse task on its
            // level-3 samples; the remapped pyramids of the apply). The apply's rate is 0.55 of that
            // since its filter runs on the cells that need it (pxc-h4h3: 0.60 to 0.33 s a task on
            // 21 tasks of gopro-415).
            KindInfo {
                usual: never,
                tasks: |s| (s.get(Fact::RasterPixels) / 0.4e6).ceil(),
                ..cpu("c10.enhance_stats", |s, _| s.get(Fact::RasterPixels), 1.0e-4)
            },
            KindInfo { usual: never, ..cpu("c10.enhance_levels", |_, _| 1.0, 5.0) },
            KindInfo {
                usual: never,
                tasks: |s| (s.get(Fact::RasterPixels) / 4.0e6).ceil(),
                ..cpu("c10.enhance_reduce", |s, _| s.get(Fact::RasterPixels), 2.5e-4)
            },
            KindInfo {
                usual: never,
                need: Need::All,
                ..cpu("c10.enhance_coarse", |s, _| s.get(Fact::RasterPixels), 1.0e-4)
            },
            KindInfo {
                usual: never,
                tasks: |s| (s.get(Fact::RasterPixels) / 4.0e6).ceil(),
                ..cpu("c10.enhance_apply", |s, _| s.get(Fact::RasterPixels), 5.0e-4)
            },
            KindInfo { need: Need::All, ..cpu("c10.fill", |s, _| s.get(Fact::RasterPixels), 2.0e-5) },
            KindInfo { need: Need::All, ..cpu("c10.index", |s, _| s.get(Fact::RasterPixels), 3.5e-5) },
        ],
    },
    StageKinds {
        stage: "c11",
        title: "Points export",
        kinds: &[cpu("c11.export", |s, _| s.get(Fact::Points), POINTS_EXPORT_MS)],
    },
    StageKinds {
        stage: "c12",
        title: "Cameras export",
        kinds: &[
            // The undistorted images: a plan, a task a photo, the model and a check; else one export.
            KindInfo { usual: |s| s.undistorted, ..cpu("c12.plan", |s, _| s.get(Fact::Photos), 13.0) },
            KindInfo {
                usual: |s| s.undistorted,
                tasks: |s| s.get(Fact::Photos),
                cpu_ms: None,
                ..cpu("c12.image", |s, _| s.get(Fact::Pixels), 0.0)
            },
            KindInfo {
                usual: |s| s.undistorted,
                cpu_ms: None,
                ..cpu("c12.model", |s, _| s.get(Fact::Photos), 0.0)
            },
            KindInfo {
                usual: |s| !s.undistorted,
                ..cpu("c12.export", |s, _| s.get(Fact::Photos), CAMERAS_EXPORT_MS)
            },
            KindInfo { usual: |s| s.undistorted, ..cpu("c12.check", |s, _| s.get(Fact::Photos), 10.0) },
        ],
    },
    StageKinds {
        stage: "c13",
        title: "Orthomosaic export",
        kinds: &[cpu("c13.export", |s, _| s.get(Fact::RasterPixels), RASTER_EXPORT_MS)],
    },
    StageKinds {
        stage: "c13s",
        title: "Surface export",
        kinds: &[cpu("c13s.export", |s, set| s.get(Fact::Faces).min(set.face_budget), SURFACE_EXPORT_MS)],
    },
];

/// The row of a stage.
pub fn stage(id: &str) -> Option<&'static StageKinds> {
    STAGES.iter().find(|s| s.stage == id)
}

/// The row of a task kind.
pub fn kind(id: &str) -> Option<&'static KindInfo> {
    stage(id.split('.').next()?)?.kinds.iter().find(|k| k.kind == id)
}

/// The share of a planned task in the work of its kind in its stage: the size that its plan
/// names (the map pixels of each of its views, a C5 pass A group's several), else its items.
pub fn weight(spec: &TaskSpec) -> f64 {
    let items = spec.items.len().max(1) as f64;
    let named = |key: &str| spec.params.get(key)?.parse::<f64>().ok().filter(|w| *w > 0.0);
    named("map_pixels").map(|p| p * items).or_else(|| named("samples")).unwrap_or(items)
}

/// The stage that produces a fact.
pub fn producer(fact: Fact) -> &'static str {
    match fact {
        Fact::Photos | Fact::Pixels => "c01",
        Fact::Features | Fact::Pairs | Fact::TiePoints => "c02",
        Fact::Views | Fact::MapPixels | Fact::Samples => "c05",
        Fact::Points => "c06",
        Fact::RawFaces | Fact::Faces => "c08",
        Fact::RasterPixels => "c10",
    }
}

/// The statistics that a fact is read from.
pub const STATS: &[(Fact, &str)] = &[
    (Fact::Photos, parallaxcraft_pipeline::task::STAT_WORK_PHOTOS),
    (Fact::Pixels, parallaxcraft_pipeline::task::STAT_WORK_PIXELS),
    (Fact::Features, parallaxcraft_pipeline::task::STAT_WORK_FEATURES),
    (Fact::TiePoints, parallaxcraft_pipeline::task::STAT_WORK_TIE_POINTS),
    (Fact::Samples, parallaxcraft_pipeline::stages::c05_depth::STAT_FILTER_KEPT),
    (Fact::Points, parallaxcraft_pipeline::task::STAT_WORK_POINTS),
    (Fact::RawFaces, parallaxcraft_pipeline::stages::c08_mesh::STAT_DETAIL_SOURCE_FACES),
    (Fact::Faces, parallaxcraft_pipeline::task::STAT_WORK_FACES),
    (Fact::RasterPixels, parallaxcraft_pipeline::task::STAT_WORK_RASTER_PIXELS),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// The table names the task kinds that each stage plans today: a kind it does not know runs
    /// on with no forecast, and a kind that no stage plans any more forecasts work that never
    /// comes (the surface's old octree kind stood for four new kinds with no measure of its own).
    #[test]
    fn the_table_names_the_kinds_the_stages_plan() {
        let mut wrong = Vec::new();
        for package in parallaxcraft_pipeline::stages::STAGES {
            let id = package.info().id;
            // The stub kinds stand in for a stage in tests of the job system only.
            let planned: Vec<&str> =
                package.kinds().iter().map(|k| k.info().id).filter(|k| !k.starts_with("stub.")).collect();
            let table: Vec<&str> = stage(id).map_or(Vec::new(), |s| s.kinds.iter().map(|k| k.kind).collect());
            for k in &planned {
                if !table.contains(k) {
                    wrong.push(format!("{k}: planned, not in the table"));
                }
            }
            for k in &table {
                if !planned.contains(k) {
                    wrong.push(format!("{k}: in the table, no stage plans it"));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }
}
