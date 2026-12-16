//! The project path rule of every front end (D20): a project is the head file `<name>.pxc` beside
//! its data folder `<name>.files`, and a project path is one of the two, nothing else. A name is
//! given without `.pxc`. The project crate (`parallaxcraft_project::layout`) has the rest of the
//! layout.

use std::path::{Path, PathBuf};

/// The extension of the head file.
pub const HEAD_FILE_EXTENSION: &str = "pxc";
/// The extension of the data folder.
pub const DATA_FOLDER_EXTENSION: &str = "files";

/// What a project path is not, with the rule.
pub fn path_rule(path: &Path) -> String {
    format!(
        "{} is not a project path: a project is the head file <name>.{HEAD_FILE_EXTENSION} or its \
         folder <name>.{DATA_FOLDER_EXTENSION}",
        path.display()
    )
}

/// The two entries of a project, from a project path: the head file `<name>.pxc` or the data
/// folder `<name>.files` (one rule for every front end; nothing else is a project path).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectPaths {
    /// The folder that holds both entries.
    pub parent: PathBuf,
    /// The project name: the file name with no extension.
    pub name: String,
}

impl ProjectPaths {
    /// The entries of a project path; `Err` with the rule for any other path.
    pub fn of(path: &Path) -> Result<Self, String> {
        let file = path.file_name().and_then(|n| n.to_str()).ok_or_else(|| path_rule(path))?;
        let name = [HEAD_FILE_EXTENSION, DATA_FOLDER_EXTENSION]
            .iter()
            .find_map(|ext| file.strip_suffix(ext)?.strip_suffix('.'))
            .filter(|n| !n.is_empty())
            .ok_or_else(|| path_rule(path))?;
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        Ok(Self { parent: parent.to_path_buf(), name: name.to_string() })
    }

    /// The entries of the project `name` in `parent`.
    pub fn named(parent: &Path, name: &str) -> Self {
        Self { parent: parent.to_path_buf(), name: name.to_string() }
    }

    /// The head file `<parent>/<name>.pxc`.
    pub fn head_file(&self) -> PathBuf {
        self.parent.join(self.head_file_name())
    }

    /// The data folder `<parent>/<name>.files`.
    pub fn folder(&self) -> PathBuf {
        self.parent.join(self.folder_name())
    }

    pub fn head_file_name(&self) -> String {
        format!("{}.{HEAD_FILE_EXTENSION}", self.name)
    }

    pub fn folder_name(&self) -> String {
        format!("{}.{DATA_FOLDER_EXTENSION}", self.name)
    }
}

/// Whether `name` can name a new project: given without `.pxc` (and not `.files`), no
/// separator, not hidden. `Err` says why not.
pub fn check_project_name(name: &str) -> Result<(), String> {
    for ext in [HEAD_FILE_EXTENSION, DATA_FOLDER_EXTENSION] {
        if name.strip_suffix(ext).is_some_and(|n| n.ends_with('.')) {
            return Err(format!(
                "the project name {name:?} ends with .{ext}: give the name without it (the project \
                 is made as <name>.{HEAD_FILE_EXTENSION} beside <name>.{DATA_FOLDER_EXTENSION})"
            ));
        }
    }
    let valid = !name.is_empty()
        && name.len() <= 200
        && !name.starts_with('.')
        && !name.contains(['/', '\\', '\0'])
        && name.chars().all(|c| !c.is_control());
    if valid { Ok(()) } else { Err(format!("not a valid project name: {name:?}")) }
}
