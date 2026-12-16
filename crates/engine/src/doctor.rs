//! `doctor`: the checks of one workstation (plans/fv/jobs.md §4.12 "`doctor`"): the GPU part of
//! [`crate::gpu::doctor`], the local storage (the project, data and scratch folders: local or
//! network file system, free space, writable; the workstation record readable), and versions.
//! A diagnostic bundle puts the report, the speed history and the workstation record into a new
//! folder that the user chose, for a bug report.

use std::path::{Path, PathBuf};

use parallaxcraft_commands::{DoctorReport, StorageCheck, Versions};
use parallaxcraft_gpu::setting::GpuSetting;
use parallaxcraft_worker::admission::{self, Workstation};

use crate::Execution;

/// The checks of this workstation for the GPU setting of `execution`, with the storage of
/// `project` when given; with `bundle`, the diagnostic bundle is written into a new folder in
/// it.
pub fn report(
    execution: &Execution,
    project: Option<&Path>,
    bundle: Option<&Path>,
) -> Result<DoctorReport, String> {
    let setting = match execution {
        Execution::Processes { gpu, .. } => gpu.clone().unwrap_or_default(),
        Execution::Threads { .. } => GpuSetting::Off,
    };
    let gpu = crate::gpu::doctor(&setting);
    let mut problems = Vec::new();
    if !gpu.usable_gpu {
        problems.push(format!("no usable GPU: {}", gpu.no_gpu.as_deref().unwrap_or("not known")));
    }
    let gpu = serde_json::to_value(&gpu).map_err(|e| e.to_string())?;

    let slots = match execution {
        Execution::Processes { slots, .. } => *slots,
        Execution::Threads { slots } => *slots,
    };
    let record_path = admission::Admission::workstation(slots).record;
    let data = record_path.as_deref().and_then(Path::parent).map(Path::to_path_buf);
    let scratch = crate::default_scratch(execution).map(|s| PathBuf::from(s.path));
    let mut storage = Vec::new();
    // A project path names its data folder `<name>.files` (D20), which holds the project's data.
    let project = project.map(|p| {
        parallaxcraft_project::layout::ProjectPaths::of(p)
            .map_or_else(|_| p.to_path_buf(), |paths| paths.folder())
    });
    for (role, path) in [("project", project), ("data", data.clone()), ("scratch", scratch)] {
        let Some(path) = path else { continue };
        let check = folder(role, &path);
        if !check.usable {
            problems.push(format!(
                "the {role} folder {}: {}",
                check.path,
                check.note.clone().unwrap_or_default()
            ));
        }
        if role == "scratch" && check.file_system.as_deref().is_some_and(|k| k.starts_with("network")) {
            problems.push(format!(
                "the scratch folder {} is on a network file system: it is local by design",
                check.path
            ));
        }
        storage.push(check);
    }
    let record = record_path.as_deref().map(record_check);
    if let Some(r) = record.as_ref().filter(|r| r.exists && !r.usable) {
        problems.push(format!("the workstation record {}: {}", r.path, r.note.clone().unwrap_or_default()));
    }
    let mut report = DoctorReport { gpu, storage, record, versions: versions(), bundle: None, problems };
    if let Some(into) = bundle {
        report.bundle = Some(write_bundle(&report, into, data.as_deref())?.display().to_string());
    }
    Ok(report)
}

/// A folder: it exists, its file system, its free space, and whether a file can be made and
/// removed in it (a folder that does not exist yet is checked at its nearest existing parent).
fn folder(role: &str, path: &Path) -> StorageCheck {
    let exists = path.is_dir();
    let probe_in = path.ancestors().find(|p| p.is_dir()).unwrap_or(path);
    let probe = probe_in.join(format!(".parallaxcraft-doctor-{}", std::process::id()));
    let written = std::fs::write(&probe, b"doctor").and_then(|()| std::fs::remove_file(&probe));
    StorageCheck {
        role: role.into(),
        path: path.display().to_string(),
        exists,
        file_system: admission::file_system_kind(path),
        free_bytes: admission::free_space(path),
        usable: written.is_ok(),
        note: match written {
            Err(e) => Some(format!("a file cannot be written in {}: {e}", probe_in.display())),
            Ok(()) if !exists => Some(format!("made on first use, in {}", probe_in.display())),
            Ok(()) => None,
        },
    }
}

/// The workstation record: readable, with the reservations it holds now.
fn record_check(path: &Path) -> StorageCheck {
    let exists = path.is_file();
    let read = Workstation::new(path).reservations();
    StorageCheck {
        role: "workstation record".into(),
        path: path.display().to_string(),
        exists,
        file_system: admission::file_system_kind(path),
        free_bytes: admission::free_space(path),
        usable: read.is_ok(),
        note: Some(match read {
            Ok(list) if exists => format!("{} reservations now", list.len()),
            Ok(_) => "made on first use".into(),
            Err(e) => format!("cannot be read: {e}"),
        }),
    }
}

/// The program, kernel and format versions of this build.
fn versions() -> Versions {
    let mut kernels: Vec<String> = parallaxcraft_pipeline::stages::STAGES
        .iter()
        .flat_map(|s| s.kinds().iter())
        .map(|k| {
            let info = k.info();
            let gpu = if k.gpu_kernel().is_some() { " gpu" } else { "" };
            format!("{} {}{gpu}", info.id, info.version)
        })
        .collect();
    kernels.sort();
    kernels.dedup();
    Versions {
        build: format!("{} {}", parallaxcraft_types::APP_NAME, env!("CARGO_PKG_VERSION")),
        kernels,
        formats: vec![
            format!("project records {}", parallaxcraft_project::record::RECORD_VERSION),
            format!("artifact container {}", parallaxcraft_artifact::container::CONTAINER_VERSION),
            format!("orientation product {}", parallaxcraft_artifact::orientation::PRODUCT_VERSION),
        ],
    }
}

/// Writes the report, the speed history and the workstation record into a new folder in
/// `into`; the folder's path.
fn write_bundle(report: &DoctorReport, into: &Path, data: Option<&Path>) -> Result<PathBuf, String> {
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let folder = into.join(format!("parallaxcraft-doctor-{stamp}-{}", std::process::id()));
    let fail = |e: std::io::Error| format!("the bundle cannot be written in {}: {e}", into.display());
    std::fs::create_dir_all(&folder).map_err(fail)?;
    let json = serde_json::to_vec_pretty(report).map_err(|e| e.to_string())?;
    std::fs::write(folder.join("doctor.json"), json).map_err(fail)?;
    for name in ["speeds.toml", "reservations.toml"] {
        if let Some(from) = data.map(|d| d.join(name)).filter(|p| p.is_file()) {
            std::fs::copy(&from, folder.join(name)).map_err(fail)?;
        }
    }
    Ok(folder)
}
