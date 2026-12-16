//! Opening a fixture: checksums first (plan §8.7; AV-001, AV-002), then two views. The
//! [`PipelineInput`] holds only the reconstruction inputs; truth and comparison artifacts are
//! reached through the [`Fixture`] itself, which only the evaluator holds.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::manifest::{HashAlgorithm, MANIFEST_DIR, Manifest};
use crate::record::State;
use crate::truth::{self, Truth, TruthError};

/// The first bytes of a Git LFS pointer file.
const LFS_POINTER: &[u8] = b"version https://git-lfs.github.com/spec/v1";

/// The file extensions of eligible images (the MVP ingest reads JPEG only).
const IMAGE_EXTENSIONS: [&str; 2] = ["jpg", "jpeg"];

/// A fixture that cannot be used.
#[derive(Debug, thiserror::Error)]
pub enum FixtureError {
    /// A pinned file is missing or is a Git LFS pointer: the fixture is not fetched.
    #[error("fixture not fetched: {path} ({why})")]
    NotFetched { path: String, why: &'static str },
    /// A pinned file has other bytes than its checksum: the fixture changed.
    #[error("fixture changed: {path} has the hash {found}, the list says {expected}")]
    Changed { path: String, expected: String, found: String },
    /// A file the manifest names is not in the checksum list.
    #[error("{path} is not in the checksum list")]
    Unpinned { path: String },
    #[error("checksum list {file}, line {line}: {message}")]
    BadList { file: String, line: usize, message: String },
    #[error("{path}: {source}")]
    Io { path: String, source: std::io::Error },
}

impl FixtureError {
    /// The state of a check that needed this fixture: a fixture that is not there is "not
    /// run", one with other bytes than pinned has failed.
    pub fn state(&self) -> State {
        match self {
            FixtureError::NotFetched { .. } => State::NotRun { reason: self.to_string() },
            _ => State::Failed { reason: self.to_string() },
        }
    }
}

/// An opened fixture whose pinned files match their checksums.
#[derive(Debug)]
pub struct Fixture {
    manifest: Manifest,
    root: PathBuf,
    /// The checksum list: path relative to `root`, lower-case hex.
    pinned: BTreeMap<String, String>,
    /// The hash of the checksum list itself: it pins every file, so it names the fixture.
    list_hash: String,
}

/// What the pipeline gets: the input folder and the eligible images in it. No truth, no
/// comparison artifact.
#[derive(Clone, Debug, PartialEq)]
pub struct PipelineInput {
    /// The input folder (absolute).
    pub photos: PathBuf,
    /// The eligible images, relative to `photos`, in name order.
    pub eligible: Vec<String>,
    /// The mask folder of the usable source region (absolute), when the fixture has one.
    pub masks: Option<PathBuf>,
    /// The name of a photo's mask in `masks` (the `import_masks` pattern).
    pub mask_pattern: String,
    /// The camera model the user sets for the set's one sensor, when the fixture states one.
    pub camera_model: Option<String>,
}

impl PipelineInput {
    /// The mask folder and the pattern of the `import_masks` step of a run, when the fixture
    /// has masks.
    pub fn mask_import(&self) -> Option<(&Path, &str)> {
        self.masks.as_deref().map(|m| (m, self.mask_pattern.as_str()))
    }
}

impl Fixture {
    /// Opens the fixture of `manifest` below the repository root `repo` (a downloaded set:
    /// below [`datasets_dir`]) and checks every pinned file. Files the manifest names must be
    /// pinned.
    pub fn open(manifest: &Manifest, repo: &Path) -> Result<Self, FixtureError> {
        Self::open_in(manifest, repo, &datasets_dir())
    }

    /// [`Fixture::open`] with the folder of the downloaded sets given.
    pub fn open_in(manifest: &Manifest, repo: &Path, datasets: &Path) -> Result<Self, FixtureError> {
        let (root, list_dir) = match manifest.download {
            Some(_) => (datasets.join(&manifest.root), repo.join(MANIFEST_DIR)),
            None => (repo.join(&manifest.root), repo.join(&manifest.root)),
        };
        let list_path = list_dir.join(&manifest.checksums.file);
        let list = read(&list_path, &manifest.checksums.file)?;
        let algorithm = manifest.checksums.algorithm;
        let list_hash = digest(algorithm, &list);
        let pinned = parse_list(&list, &manifest.checksums.file)?;
        for path in manifest.truth_paths().into_iter().chain(manifest.comparison.iter().map(String::as_str)) {
            let covered = pinned.keys().any(|p| Path::new(p).starts_with(path));
            if !covered {
                return Err(FixtureError::Unpinned { path: path.into() });
            }
        }
        for (path, expected) in &pinned {
            let found = file_digest(algorithm, &root.join(path), path)?;
            if &found != expected {
                return Err(FixtureError::Changed { path: path.clone(), expected: expected.clone(), found });
            }
        }
        Ok(Self { manifest: manifest.clone(), root, pinned, list_hash })
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// The hash of the checksum list (by the list's own algorithm), which pins every file of
    /// the fixture.
    pub fn hash(&self) -> &str {
        &self.list_hash
    }

    /// The pipeline view: the input folder and its eligible images (every pinned image file
    /// under the input folder that the manifest does not list as not eligible).
    pub fn pipeline_input(&self) -> PipelineInput {
        let photos = Path::new(&self.manifest.input.photos);
        let eligible = self
            .pinned
            .keys()
            .filter_map(|p| Path::new(p).strip_prefix(photos).ok())
            .filter(|p| {
                p.extension()
                    .and_then(|x| x.to_str())
                    .is_some_and(|x| IMAGE_EXTENSIONS.iter().any(|e| e.eq_ignore_ascii_case(x)))
            })
            .filter_map(|p| p.to_str().map(str::to_string))
            .filter(|p| !self.manifest.input.not_eligible.iter().any(|n| &n.path == p))
            .collect();
        let masks = self.manifest.input.masks.as_ref().map(|m| self.root.join(m));
        let mask_pattern = (self.manifest.input.mask_pattern.as_deref())
            .unwrap_or(crate::nightly::FIXTURE_MASK_PATTERN)
            .to_string();
        let camera_model = self.manifest.input.camera_model.clone();
        PipelineInput { photos: self.root.join(photos), eligible, masks, mask_pattern, camera_model }
    }

    /// The truth, converted to the conventions of plan §3.8. For the evaluator only.
    pub fn truth(&self) -> Result<Truth, TruthError> {
        truth::read(&self.manifest, &self.root, &self.pipeline_input().eligible)
    }

    /// The rendered scene of the truth file, with its texture ([`crate::frozen`]). For the
    /// evaluator only.
    pub fn scene(&self) -> Result<crate::frozen::FrozenScene, String> {
        let file = self.manifest.truth.file.as_deref().ok_or("the fixture has no truth file")?;
        crate::frozen::FrozenScene::read(&self.root.join(file))
    }

    /// The bytes of a pinned file of the fixture (relative to its root), already checked against
    /// its checksum when the fixture opened. For the evaluator only: truth depth maps, masks.
    pub fn read_pinned(&self, path: &str) -> Result<Vec<u8>, String> {
        if !self.pinned.contains_key(path) {
            return Err(format!("{path} is not a pinned file of {}", self.manifest.name));
        }
        std::fs::read(self.root.join(path)).map_err(|e| format!("{path}: {e}"))
    }

    /// The reference comparison artifacts (absolute paths). For the evaluator only.
    pub fn comparison(&self) -> Vec<PathBuf> {
        self.manifest.comparison.iter().map(|p| self.root.join(p)).collect()
    }
}

/// The folder of the downloaded public sets: `$PARALLAXCRAFT_DATASETS`, else
/// `~/.cache/parallaxcraft/datasets` (as `xtask/datasets.py`).
pub fn datasets_dir() -> PathBuf {
    if let Some(named) = std::env::var_os("PARALLAXCRAFT_DATASETS") {
        return named.into();
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"));
    PathBuf::from(home.unwrap_or_default()).join(".cache/parallaxcraft/datasets")
}

fn read(path: &Path, shown: &str) -> Result<Vec<u8>, FixtureError> {
    std::fs::read(path).map_err(|e| io_error(e, shown))
}

fn io_error(e: std::io::Error, shown: &str) -> FixtureError {
    match e.kind() {
        std::io::ErrorKind::NotFound => FixtureError::NotFetched { path: shown.into(), why: "missing" },
        _ => FixtureError::Io { path: shown.into(), source: e },
    }
}

/// The digest of a pinned file, read in pieces (a downloaded set holds files of gigabytes). A
/// Git LFS pointer is refused as not fetched.
fn file_digest(algorithm: HashAlgorithm, path: &Path, shown: &str) -> Result<String, FixtureError> {
    let mut file = std::fs::File::open(path).map_err(|e| io_error(e, shown))?;
    let (mut sha256, mut blake3) = (Sha256::new(), blake3::Hasher::new());
    let mut buffer = vec![0u8; 1 << 20];
    let mut first = true;
    loop {
        let mut filled = 0;
        while filled < buffer.len() {
            match file.read(&mut buffer[filled..]).map_err(|e| io_error(e, shown))? {
                0 => break,
                n => filled += n,
            }
        }
        let piece = &buffer[..filled];
        if first && piece.starts_with(LFS_POINTER) {
            return Err(FixtureError::NotFetched { path: shown.into(), why: "a Git LFS pointer" });
        }
        first = false;
        match algorithm {
            HashAlgorithm::Sha256 => sha256.update(piece),
            HashAlgorithm::Blake3 => {
                blake3.update(piece);
            }
        }
        if filled < buffer.len() {
            break;
        }
    }
    Ok(match algorithm {
        HashAlgorithm::Sha256 => hex(&sha256.finalize()),
        HashAlgorithm::Blake3 => blake3.finalize().to_hex().to_string(),
    })
}

/// Parses a `sha256sum` list: `<64 hex>  <path>` or `<64 hex> *<path>` per line. A path may not
/// leave the fixture folder.
fn parse_list(bytes: &[u8], file: &str) -> Result<BTreeMap<String, String>, FixtureError> {
    let bad = |line: usize, message: &str| FixtureError::BadList {
        file: file.into(),
        line,
        message: message.into(),
    };
    let text = std::str::from_utf8(bytes).map_err(|_| bad(0, "not UTF-8"))?;
    let mut out = BTreeMap::new();
    for (i, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let (hash, rest) = line.split_at_checked(64).ok_or_else(|| bad(i + 1, "short line"))?;
        let path = rest
            .strip_prefix("  ")
            .or_else(|| rest.strip_prefix(" *"))
            .ok_or_else(|| bad(i + 1, "no separator"))?;
        if !hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
            return Err(bad(i + 1, "the hash is not 64 lower-case hex digits"));
        }
        let plain = Path::new(path).components().all(|c| matches!(c, std::path::Component::Normal(_)));
        if path.is_empty() || !plain {
            return Err(bad(i + 1, "the path is not a plain relative path"));
        }
        if out.insert(path.to_string(), hash.to_string()).is_some() {
            return Err(bad(i + 1, "a path is listed twice"));
        }
    }
    Ok(out)
}

fn digest(algorithm: HashAlgorithm, bytes: &[u8]) -> String {
    match algorithm {
        HashAlgorithm::Sha256 => hex(&Sha256::digest(bytes)),
        HashAlgorithm::Blake3 => blake3::hash(bytes).to_hex().to_string(),
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
