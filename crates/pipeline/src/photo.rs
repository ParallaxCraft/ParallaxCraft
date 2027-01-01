//! Decode once (plans/speed.md §S5 "Decode once"; plans/fv/platform.md §3.10 rule 6): the
//! readers of the pinned photos and of what the stages make from them, through the worker's
//! scratch cache ([`crate::task::TaskEnv::scratch`]).
//!
//! - [`decoded`]: the pixels of a pinned photo. C2, C5, C6, C8 and the image quality step read
//!   their photos here, so a run decodes each photo once while its entry stays in the cache.
//!   C10 decodes the part of each photo that a colour task samples, never kept ([`decoded_part`]).
//!   C1 needs no full decode and keeps nothing here (pxc-0pxo).
//!   [`decoded_once`] is C2's reader: it reads the cache and keeps nothing.
//! - [`derived`]: a view a stage makes from the pixels (the grey view of C5 at its level), kept
//!   under its own key. The linear colour of C6 and C8 is made the same way but never kept: their
//!   tiles read every photo in a cycle larger than the cache, and a read of a kept level was
//!   slower than a decode of the window ([`linear_colour_window`]; pxc-xycw, pxc-xj72).
//! - [`index_tree`]: the surface index of the colour tasks of C8, built once per surface.
//!
//! **Keys.** An entry's key is derived from every input of what made it, never from a path: the
//! decoded pixels from the pinned content hash and [`parallaxcraft_image::DECODER_VERSION`]; a
//! view also from the caller's own parts (the camera with all its values, the level, the kernel
//! version); an index tree from the positions and faces themselves and the index version.
//!
//! **Same bytes.** An entry holds exactly what the computation gives, so a hit and a miss give
//! equal results. Only bytes that passed the pinned-hash check are decoded into an entry. A hit
//! gives no access a read would not give: the source root is opened and the file is checked as
//! for a read before the lookup. The decode limits of the caller hold on a hit as on a decode:
//! the pixel limit is checked on the entry, and an entry made under a larger memory limit than
//! the caller's is not used (the photo is decoded again, which gives the caller's own error).
//! With no cache every reader computes as before.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};

use cap_std::fs::Dir;
use nalgebra::Vector3;
use parallaxcraft_artifact::depth::DepthView;
use parallaxcraft_artifact::depth::PhysicalCamera;
use parallaxcraft_artifact::{PlainHasher, derive_hash};
use parallaxcraft_fusion::colour::Window;
use parallaxcraft_image::{DECODER_VERSION, DecodeError, DecodeLimits, DecodedImage, Part, Samples};
use parallaxcraft_mvs::gpu::propagate::PackedView;
use parallaxcraft_mvs::view::{ViewError, is_photo_view, resample};
use parallaxcraft_store::source::{SourceError, SourceRead, check_source, read_source};
use parallaxcraft_types::ContentHash;
use parallaxcraft_visibility::{IndexError, SurfaceIndex};

use crate::task::{TaskEnv, TaskFailure, TaskInput};

/// The decodes of pinned photos that this process made (not the cache hits).
static DECODES: AtomicU64 = AtomicU64::new(0);

/// The number of photo decodes this process made, for the speed record and the stage tests.
pub fn decodes() -> u64 {
    DECODES.load(Ordering::Relaxed)
}

/// A photo pinned by the job: its source root, its path in the root, its content hash.
#[derive(Clone, Copy, Debug)]
pub struct Pinned<'a> {
    pub root: &'a str,
    pub path: &'a str,
    pub hash: ContentHash,
    /// The largest file the reader accepts.
    pub file_limit: u64,
    /// The stored identity of the root ([`Located::identity`]): a root that is not that folder
    /// gives no access.
    pub identity: Option<&'a str>,
}

/// The task parameter that names the job's image list (its product header), where a task finds
/// the bytes of a photo by its content hash ([`locate`]). The engine gives it to the tasks of
/// every stage after ingest. A location parameter: no key covers it (D14.11), so a relink to the
/// same bytes keeps every task key.
pub const SOURCES_PARAM: &str = "loc.sources";

/// Where the bytes of a photo are: its root, its path in the root, the stored identity of the
/// root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Located {
    pub root: String,
    pub path: String,
    pub identity: Option<String>,
}

impl Located {
    /// The pinned photo of these bytes at this location.
    pub fn pinned(&self, hash: ContentHash, file_limit: u64) -> Pinned<'_> {
        Pinned { root: &self.root, path: &self.path, hash, file_limit, identity: self.identity.as_deref() }
    }
}

type Locations = Arc<BTreeMap<ContentHash, Located>>;

/// The locations of the photos of an image list, by content hash.
fn locations(env: &dyn TaskEnv, list: &ContentHash) -> Result<Locations, TaskFailure> {
    static KNOWN: Mutex<Vec<(ContentHash, Locations)>> = Mutex::new(Vec::new());
    if let Some((_, l)) = KNOWN.lock().unwrap_or_else(PoisonError::into_inner).iter().find(|(h, _)| h == list)
    {
        return Ok(Arc::clone(l));
    }
    let inventory = crate::stages::c01_ingest::read_inventory(env.store(), list)?;
    let map = crate::stages::c01_ingest::read_source_map(env.store(), list)?;
    let identity: BTreeMap<&str, &String> =
        map.roots.iter().map(|r| (r.path.as_str(), &r.identity)).collect();
    let located: BTreeMap<ContentHash, Located> = inventory
        .images
        .iter()
        .filter(|i| !i.source.is_empty())
        .map(|i| {
            let id = identity.get(i.source.root.as_str()).copied().cloned();
            (
                i.content.hash,
                Located { root: i.source.root.clone(), path: i.source.path.clone(), identity: id },
            )
        })
        .collect();
    let located = Arc::new(located);
    let mut known = KNOWN.lock().unwrap_or_else(PoisonError::into_inner);
    if known.len() >= 4 {
        known.remove(0);
    }
    known.push((*list, Arc::clone(&located)));
    Ok(located)
}

/// Where the photo with the content hash `hash` is, from the job's image list
/// ([`SOURCES_PARAM`]).
pub fn locate(env: &dyn TaskEnv, input: &TaskInput, hash: ContentHash) -> Result<Located, TaskFailure> {
    let list = input.params.get(SOURCES_PARAM).ok_or_else(|| TaskFailure::Error {
        code: "bad_task".into(),
        detail: format!("the task names no image list ({SOURCES_PARAM})"),
    })?;
    let list: ContentHash = list.parse().map_err(|_| TaskFailure::Error {
        code: "bad_task".into(),
        detail: format!("{SOURCES_PARAM} is not a hash"),
    })?;
    locations(env, &list)?.get(&hash).cloned().ok_or_else(|| {
        TaskFailure::SourceUnreadable(format!(
            "the image list {list} has no source location of the photo {hash}"
        ))
    })
}

/// Why a photo gave no pixels.
#[derive(Debug)]
pub enum PhotoError {
    /// The task fails: cancelled, the source cannot be read, or it changed.
    Failure(TaskFailure),
    /// The pinned bytes do not decode (each stage maps this to its own code).
    Decode(DecodeError),
}

impl From<TaskFailure> for PhotoError {
    fn from(f: TaskFailure) -> Self {
        PhotoError::Failure(f)
    }
}

impl Pinned<'_> {
    fn name(&self) -> String {
        format!("{}/{}", self.root, self.path)
    }

    fn source_error(&self, e: SourceError) -> TaskFailure {
        match e {
            SourceError::Cancelled => TaskFailure::Cancelled,
            e => TaskFailure::SourceUnreadable(format!("{}: {e}", self.name())),
        }
    }

    /// The key of the decoded pixels.
    fn key(&self) -> ContentHash {
        derive_hash(
            "parallaxcraft scratch decoded photo 1",
            &[self.hash.as_bytes(), DECODER_VERSION.as_bytes()],
        )
    }
}

/// Opens the photo's root and, with a cache, checks the file as a read would (the access check
/// before a lookup).
fn open(env: &dyn TaskEnv, photo: &Pinned<'_>) -> Result<Dir, TaskFailure> {
    let dir = env.source_root(photo.root)?;
    if let Some(stored) = photo.identity
        && !parallaxcraft_store::source::confirms(&dir, stored)
    {
        return Err(TaskFailure::SourceUnreadable(format!(
            "the source folder {} is not the folder that the project recorded",
            photo.root
        )));
    }
    if env.scratch().is_some() {
        check_source(&dir, Path::new(photo.path), photo.file_limit).map_err(|e| photo.source_error(e))?;
    }
    Ok(dir)
}

/// The decoded pixels of a pinned photo (module text).
pub fn decoded(
    env: &dyn TaskEnv,
    photo: &Pinned<'_>,
    limits: &DecodeLimits,
) -> Result<DecodedImage, PhotoError> {
    let dir = open(env, photo)?;
    decoded_in(env, &dir, photo, limits, true)
}

/// [`decoded`] for a stage that reads each photo of the job once (C2): it finds a photo that a
/// step before kept, and keeps none. The first stage after it that decodes a photo keeps it (C5,
/// whose views read each photo more than once). C2 kept them for the stages after it, inside its
/// GPU features attempts, which held their GPU places while they wrote: on gopro-415 (415 photos of
/// 27 megapixels) that wrote 35.7 GB, took 556 s of the features tasks, and made every flush of the
/// coordinator wait on the disk (pxc-4m5p; before that, a cache smaller than the set: pxc-ttlw).
pub fn decoded_once(
    env: &dyn TaskEnv,
    photo: &Pinned<'_>,
    limits: &DecodeLimits,
) -> Result<DecodedImage, PhotoError> {
    let dir = open(env, photo)?;
    decoded_in(env, &dir, photo, limits, false)
}

/// The decoded pixels of a photo in its opened root, from the cache; a decode is kept there when
/// `keep`.
fn decoded_in(
    env: &dyn TaskEnv,
    dir: &Dir,
    photo: &Pinned<'_>,
    limits: &DecodeLimits,
    keep: bool,
) -> Result<DecodedImage, PhotoError> {
    let cache = env.scratch();
    let key = photo.key();
    // Only a maker holds the entry ("One maker"): a reader that keeps nothing makes nothing that
    // another reader could wait for.
    let lock = cache.filter(|_| keep).map(|_| key_lock(&key));
    let _made_here = lock.as_ref().map(|l| l.lock().unwrap_or_else(PoisonError::into_inner));
    let _held = cache.filter(|_| keep).and_then(|c| c.hold(&key, env.cancel()));
    if let Some(image) = cache.and_then(|c| c.get(&key)).and_then(|b| image_of_entry(&b, limits)) {
        return Ok(image);
    }
    let read = read_pinned(env, dir, photo)?;
    DECODES.fetch_add(1, Ordering::Relaxed);
    let image = {
        let _decode = tracing::info_span!("decode", bytes = read.bytes.len()).entered();
        parallaxcraft_image::decode(&read.bytes, limits).map_err(PhotoError::Decode)?
    };
    drop(read);
    if let Some(cache) = cache.filter(|_| keep) {
        let _put = tracing::info_span!("image.put").entered();
        cache.put(&key, &entry_of_image(&image, limits));
    }
    Ok(image)
}

/// The bytes of a pinned photo, checked against its pinned hash.
fn read_pinned(env: &dyn TaskEnv, dir: &Dir, photo: &Pinned<'_>) -> Result<SourceRead, PhotoError> {
    let read = tracing::info_span!("source.read")
        .in_scope(|| read_source(dir, Path::new(photo.path), photo.file_limit, env.cancel()))
        .map_err(|e| photo.source_error(e))?;
    env.source_read(read.bytes.len() as u64);
    if read.hash != photo.hash {
        return Err(PhotoError::Failure(TaskFailure::SourceChanged(format!(
            "{}: the bytes have hash {}, the job pinned {}",
            photo.name(),
            read.hash,
            photo.hash
        ))));
    }
    Ok(read)
}

/// The lock of one entry in this process: the threads of a runner that miss the same entry at
/// once (the parallel tasks of C5, the parallel photo reads of C8) wait for the one that makes
/// it and then read it, instead of each making it. The hold of the entry in the cache
/// ([`parallaxcraft_store::scratch::ScratchCache::hold`]) does the same across the runner processes, after this lock.
fn key_lock(key: &ContentHash) -> Arc<Mutex<()>> {
    static LOCKS: Mutex<BTreeMap<ContentHash, Weak<Mutex<()>>>> = Mutex::new(BTreeMap::new());
    let mut locks = LOCKS.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(lock) = locks.get(key).and_then(Weak::upgrade) {
        return lock;
    }
    locks.retain(|_, l| l.strong_count() > 0);
    let lock = Arc::new(Mutex::new(()));
    locks.insert(*key, Arc::downgrade(&lock));
    lock
}

/// A view that a stage makes from the decoded pixels of a photo with `make`, kept in the cache
/// under `parts` (the name of the view, then every other input of `make`, with its kernel
/// version) together with the photo's own key. `encode` and `decode` give and read the entry;
/// `decode` gives `None` for bytes that are not an entry of this view. A miss keeps the view, and
/// the decoded photo when `keep_photo` (the caller makes other views of the photo from it): only
/// for a reader that reads each view more than once before the cache's room is used (C5). A photo
/// of one view at one level is not kept: no reader reads it whole again, and on gopro-415 its
/// puts wrote 34 GB inside the view loads of C5 and slowed every flush of the coordinator
/// (pxc-fyhg). A caller that reads more photos
/// in a cycle than the cache holds would push out each entry before its next read (pxc-d09j,
/// pxc-xj72: the colour of a fusion tile wrote two entries of 80 MB for each of 400 photos, and
/// found none), so the colour levels are never kept ([`linear_colour`]).
#[allow(clippy::too_many_arguments)]
pub fn derived<T, E>(
    env: &dyn TaskEnv,
    photo: &Pinned<'_>,
    limits: &DecodeLimits,
    parts: &[&[u8]],
    encode: impl FnOnce(&T) -> Vec<u8>,
    decode: impl FnOnce(Vec<u8>) -> Option<T>,
    make: impl FnOnce(&DecodedImage) -> Result<T, E>,
    keep_photo: bool,
) -> Result<Result<T, E>, PhotoError> {
    let dir = tracing::info_span!("view.open").in_scope(|| open(env, photo))?;
    let key = view_key(photo, parts);
    let cache = env.scratch();
    // A view's lock first, then its photo's: never the other way, so two tasks never wait on
    // each other. In each, the threads of this process first, then the other processes.
    let lock = cache.map(|_| key_lock(&key));
    let hold = tracing::info_span!("view.hold").entered();
    let _made_here = lock.as_ref().map(|l| l.lock().unwrap_or_else(PoisonError::into_inner));
    let _held = cache.and_then(|c| c.hold(&key, env.cancel()));
    drop(hold);
    let hit = {
        let _get = tracing::info_span!("view.get").entered();
        cache.and_then(|c| c.get(&key)).and_then(decode)
    };
    if let Some(view) = hit {
        return Ok(Ok(view));
    }
    let image = decoded_in(env, &dir, photo, limits, keep_photo)?;
    let made = {
        let _make = tracing::info_span!("view.make").entered();
        make(&image)
    };
    if let (Some(cache), Ok(view)) = (cache, &made) {
        let _put = tracing::info_span!("view.put").entered();
        cache.put(&key, &encode(view));
    }
    Ok(made)
}

/// The cache key of the view of `photo` that `parts` name ([`derived`]).
fn view_key(photo: &Pinned<'_>, parts: &[&[u8]]) -> ContentHash {
    let photo_key = photo.key();
    let mut all: Vec<&[u8]> = vec![photo_key.as_bytes()];
    all.extend_from_slice(parts);
    derive_hash("parallaxcraft scratch photo view 1", &all)
}

/// The grey view of a photo resampled into one of its depth views at `level` (C5,
/// `parallaxcraft_mvs::view::resample`: the undistorted view of a photo, a virtual view, or a
/// view directed at a footprint), its grey in 16-bit steps ([`GreyView::stepped`]), packed with
/// its mips as the GPU reads it ([`PackedView`]): an entry is the layer's texels, 3 bytes a pixel,
/// so each of the eleven tasks that read a view stages what it read and computes nothing from it
/// (pxc-qvx0). Under `mask` (the name of its valid-pixel artifact and one value per photo pixel)
/// when there is one. The pixels do not depend on the pose, so the key has the
/// camera, the level, the mask's name and, for any view but the one view of a photo, the view's
/// intrinsics, projection and rotation from the physical camera; a hit gets `view` itself. The decoded
/// photo is kept only when `keep_photo` ([`derived`]).
#[allow(clippy::too_many_arguments)]
pub fn packed_view(
    env: &dyn TaskEnv,
    photo: &Pinned<'_>,
    limits: &DecodeLimits,
    camera: &PhysicalCamera,
    view: &DepthView,
    level: u32,
    mask: Option<(&ContentHash, &[bool])>,
    keep_photo: bool,
) -> Result<Result<PackedView, ViewError>, PhotoError> {
    let camera_key = serde_json::to_vec(camera).unwrap_or_default();
    let mut view_key = Vec::new();
    if !is_photo_view(view) {
        view_key.extend_from_slice(&view.width.to_le_bytes());
        view_key.extend_from_slice(&view.height.to_le_bytes());
        for v in [view.fx, view.fy, view.skew, view.cx, view.cy].iter().chain(&view.from_physical) {
            view_key.extend_from_slice(&v.to_le_bytes());
        }
        // The projection these values are of.
        view_key.push(u8::from(parallaxcraft_mvs::view::is_wide(view)));
    }
    let level_key = level.to_le_bytes();
    let mut parts: Vec<&[u8]> =
        vec![b"mvs packed view 1", parallaxcraft_mvs::params::KERNEL.as_bytes(), &camera_key, &level_key];
    if !view_key.is_empty() {
        parts.push(&view_key);
    }
    let mask_name = mask.map(|(name, _)| name.to_string());
    if let Some(name) = &mask_name {
        parts.extend([b"mask".as_slice(), name.as_bytes()]);
    }
    derived(
        env,
        photo,
        limits,
        &parts,
        // The texels, then the view's size and range: the bytes read are the texels once cut.
        |v: &PackedView| {
            let mut out = Vec::with_capacity(v.texels().len() + 12);
            out.extend_from_slice(v.texels());
            out.extend_from_slice(&view.width.to_le_bytes());
            out.extend_from_slice(&view.height.to_le_bytes());
            out.extend_from_slice(&v.range().to_le_bytes());
            out
        },
        |mut bytes| {
            let (rest, tail) = bytes.split_last_chunk::<12>()?;
            let ([w, h, range], _) = tail.as_chunks::<4>() else { return None };
            if (u32::from_le_bytes(*w), u32::from_le_bytes(*h)) != (view.width, view.height) {
                return None;
            }
            let (range, texels) = (f32::from_le_bytes(*range), rest.len());
            bytes.truncate(texels);
            PackedView::from_parts(*view, range, bytes)
        },
        |image| {
            let grey = resample(image, mask.map(|(_, valid)| valid), camera, view, level)?;
            Ok(PackedView::of(&grey.stepped()))
        },
        keep_photo,
    )
}

/// The linear colour of a photo at `level` (C6, `parallaxcraft_fusion::colour::linear_level`):
/// its width, height and pixels. The decoded photo must be `size` (its camera's), else the
/// error says so. Never kept in the cache (module text); the decoded photo is read from it where
/// a stage before kept it.
pub fn linear_colour(
    env: &dyn TaskEnv,
    photo: &Pinned<'_>,
    limits: &DecodeLimits,
    size: (u32, u32),
    level: u32,
) -> Result<Result<LinearColour, String>, PhotoError> {
    let dir = tracing::info_span!("view.open").in_scope(|| open(env, photo))?;
    let image = decoded_in(env, &dir, photo, limits, false)?;
    let _make = tracing::info_span!("view.make").entered();
    if (image.width, image.height) != size {
        return Ok(Err(format!(
            "{} is {} × {}, its camera {} × {}",
            photo.name(),
            image.width,
            image.height,
            size.0,
            size.1
        )));
    }
    Ok(parallaxcraft_fusion::colour::linear_level(&image, level))
}

/// The pixels of `window` of [`linear_colour`] (`parallaxcraft_fusion::colour::linear_window`),
/// made from the decoded photo under the window and never kept: a fusion tile reads only the
/// part of a photo its points fall in, a part no other tile reads. The decoded photo comes from
/// the cache where a stage before kept it.
pub fn linear_colour_window(
    env: &dyn TaskEnv,
    photo: &Pinned<'_>,
    limits: &DecodeLimits,
    size: (u32, u32),
    level: u32,
    window: &Window,
) -> Result<Result<Vec<[f32; 3]>, String>, PhotoError> {
    let dir = tracing::info_span!("view.open").in_scope(|| open(env, photo))?;
    let wrong_size =
        |(w, h): (u32, u32)| format!("{} is {w} × {h}, its camera {} × {}", photo.name(), size.0, size.1);
    // A side shorter than a block at the level: the whole photo (a few pixels).
    if level >= 32 || (size.0 >> level) == 0 || (size.1 >> level) == 0 {
        let image = decoded_in(env, &dir, photo, limits, false)?;
        if (image.width, image.height) != size {
            return Ok(Err(wrong_size((image.width, image.height))));
        }
        return Ok(parallaxcraft_fusion::colour::linear_window(&image, level, window));
    }
    // Only the photo pixels under the window: the blocks of its level pixels.
    let part = Part {
        x0: window.x0 << level,
        y0: window.y0 << level,
        x1: window.x1 << level,
        y1: window.y1 << level,
    };
    if part.x1 > size.0 || part.y1 > size.1 {
        return Ok(Err(format!("the window {window:?} is not within {} at level {level}", photo.name())));
    }
    let read = read_pinned(env, &dir, photo)?;
    DECODES.fetch_add(1, Ordering::Relaxed);
    let header = parallaxcraft_image::read_header(&read.bytes).map_err(PhotoError::Decode)?;
    if (header.width, header.height) != size {
        return Ok(Err(wrong_size((header.width, header.height))));
    }
    let (image, _) = {
        let _decode = tracing::info_span!("decode", bytes = read.bytes.len()).entered();
        parallaxcraft_image::decode_part(&read.bytes, limits, part).map_err(PhotoError::Decode)?
    };
    drop(read);
    let _make = tracing::info_span!("view.make", pixels = window.pixels()).entered();
    Ok(parallaxcraft_fusion::colour::linear_window(
        &image,
        level,
        &Window::full(window.width(), window.height()),
    ))
}

/// The pixels of each window of [`linear_colour_windows`], or why the photo cannot give them.
pub type LevelPixels = Result<Vec<Vec<[f32; 3]>>, String>;

/// The pixels of each `(level, window)` of [`linear_colour_window`], the same values, from one
/// decode of the photo part under all of them (M5-07: the vertices of a colour range take an
/// image at the level that fits each, several levels of one photo). The part starts on a block
/// of the coarsest level, so every level's blocks fall on whole blocks of it. A level whose side
/// is shorter than a block is read on its own (a few pixels).
pub fn linear_colour_windows(
    env: &dyn TaskEnv,
    photo: &Pinned<'_>,
    limits: &DecodeLimits,
    size: (u32, u32),
    windows: &[(u32, Window)],
) -> Result<LevelPixels, PhotoError> {
    let short = |level: u32| level >= 32 || (size.0 >> level) == 0 || (size.1 >> level) == 0;
    if windows.len() < 2 || windows.iter().any(|(l, _)| short(*l)) {
        let mut out = Vec::with_capacity(windows.len());
        for (level, window) in windows {
            match linear_colour_window(env, photo, limits, size, *level, window)? {
                Ok(rgb) => out.push(rgb),
                Err(e) => return Ok(Err(e)),
            }
        }
        return Ok(Ok(out));
    }
    let top = windows.iter().map(|(l, _)| *l).max().unwrap_or(0);
    let mut part = Part { x0: u32::MAX, y0: u32::MAX, x1: 0, y1: 0 };
    for (l, w) in windows {
        part.x0 = part.x0.min(w.x0 << l);
        part.y0 = part.y0.min(w.y0 << l);
        part.x1 = part.x1.max(w.x1 << l);
        part.y1 = part.y1.max(w.y1 << l);
    }
    if part.x1 > size.0 || part.y1 > size.1 || part.x0 >= part.x1 || part.y0 >= part.y1 {
        return Ok(Err(format!("the windows {windows:?} are not within {}", photo.name())));
    }
    part.x0 = (part.x0 >> top) << top;
    part.y0 = (part.y0 >> top) << top;
    let dir = tracing::info_span!("view.open").in_scope(|| open(env, photo))?;
    let read = read_pinned(env, &dir, photo)?;
    DECODES.fetch_add(1, Ordering::Relaxed);
    let header = parallaxcraft_image::read_header(&read.bytes).map_err(PhotoError::Decode)?;
    if (header.width, header.height) != size {
        return Ok(Err(format!(
            "{} is {} × {}, its camera {} × {}",
            photo.name(),
            header.width,
            header.height,
            size.0,
            size.1
        )));
    }
    let (image, _) = {
        let _decode = tracing::info_span!("decode", bytes = read.bytes.len()).entered();
        parallaxcraft_image::decode_part(&read.bytes, limits, part).map_err(PhotoError::Decode)?
    };
    drop(read);
    let at: Vec<(u32, Window)> = windows
        .iter()
        .map(|(l, w)| {
            let (dx, dy) = (part.x0 >> l, part.y0 >> l);
            (*l, Window { x0: w.x0 - dx, y0: w.y0 - dy, x1: w.x1 - dx, y1: w.y1 - dy })
        })
        .collect();
    let _make = tracing::info_span!("view.make", windows = at.len()).entered();
    Ok(parallaxcraft_fusion::colour::linear_windows(&image, &at))
}

/// The pixels of `part` of a pinned photo of `size` (its camera's; else the error says so), decoded
/// from the file up to the part's last row (`parallaxcraft_image::decode_part`) and never kept,
/// as [`linear_colour_window`] reads its windows: a colour task of C10 samples a part of each
/// photo it reads, and the decode and the put of the whole photo in the cache cost more than the
/// decode of the part (pxc-9y7v).
pub fn decoded_part(
    env: &dyn TaskEnv,
    photo: &Pinned<'_>,
    limits: &DecodeLimits,
    size: (u32, u32),
    part: Part,
) -> Result<Result<DecodedImage, String>, PhotoError> {
    let dir = open(env, photo)?;
    let read = read_pinned(env, &dir, photo)?;
    DECODES.fetch_add(1, Ordering::Relaxed);
    let header = parallaxcraft_image::read_header(&read.bytes).map_err(PhotoError::Decode)?;
    if (header.width, header.height) != size {
        return Ok(Err(format!(
            "{} is {} × {}, its camera {} × {}",
            photo.name(),
            header.width,
            header.height,
            size.0,
            size.1
        )));
    }
    let _decode = tracing::info_span!("decode", bytes = read.bytes.len()).entered();
    Ok(Ok(parallaxcraft_image::decode_part(&read.bytes, limits, part).map_err(PhotoError::Decode)?.0))
}

/// The linear colour of a photo at a level: width, height, pixels.
pub type LinearColour = (u32, u32, Vec<[f32; 3]>);

/// The surface index over these positions and faces, which it takes over: its tree from the face
/// order in the cache when a task of the same surface built it, else built (and the order kept).
pub fn index_tree(
    env: &dyn TaskEnv,
    positions: Vec<Vector3<f64>>,
    triangles: Vec<[u32; 3]>,
) -> Result<SurfaceIndex, IndexError> {
    let Some(cache) = env.scratch() else {
        return SurfaceIndex::of(positions, triangles);
    };
    let mut h = PlainHasher::new();
    for p in &positions {
        for v in p.iter() {
            h.update(&v.to_le_bytes());
        }
    }
    let geometry = h.finish();
    let mut h = PlainHasher::new();
    for t in &triangles {
        for v in t {
            h.update(&v.to_le_bytes());
        }
    }
    let faces = h.finish();
    let version = parallaxcraft_visibility::KERNEL_VERSION.to_le_bytes();
    let key = derive_hash(
        "parallaxcraft scratch surface index 2",
        &[&version, geometry.as_bytes(), faces.as_bytes(), &(positions.len() as u64).to_le_bytes()],
    );
    let (index, kept) = match cache.get(&key) {
        Some(order) => SurfaceIndex::with_order(positions, triangles, &order)?,
        None => (SurfaceIndex::of(positions, triangles)?, false),
    };
    if !kept {
        cache.put(&key, &index.order_bytes());
    }
    Ok(index)
}

/// The entry of decoded pixels: width, height, bands, sample size, the memory limit it was
/// decoded under, then the samples (little-endian).
fn entry_of_image(image: &DecodedImage, limits: &DecodeLimits) -> Vec<u8> {
    let (size, len) = match &image.samples {
        Samples::U8(v) => (1u8, v.len()),
        Samples::U16(v) => (2u8, 2 * v.len()),
    };
    let mut out = Vec::with_capacity(18 + len);
    out.extend_from_slice(&image.width.to_le_bytes());
    out.extend_from_slice(&image.height.to_le_bytes());
    out.push(image.bands);
    out.push(size);
    out.extend_from_slice(&limits.max_bytes.to_le_bytes());
    match &image.samples {
        Samples::U8(v) => out.extend_from_slice(v),
        Samples::U16(v) => v.iter().for_each(|s| out.extend_from_slice(&s.to_le_bytes())),
    }
    out
}

/// The decoded pixels of an entry, when they fit the caller's limits (module text).
fn image_of_entry(bytes: &[u8], limits: &DecodeLimits) -> Option<DecodedImage> {
    let (head, samples) = bytes.split_at_checked(18)?;
    let width = u32::from_le_bytes(head[0..4].try_into().ok()?);
    let height = u32::from_le_bytes(head[4..8].try_into().ok()?);
    let (bands, size) = (head[8], head[9]);
    let made_under = u64::from_le_bytes(head[10..18].try_into().ok()?);
    let pixels = u64::from(width) * u64::from(height);
    if pixels > limits.max_pixels || made_under > limits.max_bytes {
        return None;
    }
    let count = usize::try_from(pixels).ok()?.checked_mul(usize::from(bands))?;
    let samples = match size {
        1 if samples.len() == count => Samples::U8(samples.to_vec()),
        2 if samples.len() == 2 * count => {
            Samples::U16(samples.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect())
        }
        _ => return None,
    };
    Some(DecodedImage { width, height, bands, samples })
}
