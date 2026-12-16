//! Windows: `std` for the flush and the lock, `winx` for the handle's path, identity, and a new
//! handle with write access, `winsafe` for `MoveFileW` and the volume queries.

use std::fs::File;
use std::io;
use std::os::windows::io::AsHandle;
use std::path::PathBuf;
use std::time::Duration;

use io_lifetimes::AsFilelike;
use winx::file::{AccessMode, Flags, ShareMode};

use crate::{FileSystem, Identity, PublishError};

const ERROR_INVALID_FUNCTION: u32 = 1;
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_SHARING_VIOLATION: u32 = 32;
const ERROR_LOCK_VIOLATION: u32 = 33;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_FILE_EXISTS: u32 = 80;
const ERROR_ALREADY_EXISTS: u32 = 183;
/// Tries of a move that a scanner or indexer holds open for a moment (as `craft-atomic`).
const MOVE_TRIES: u32 = 7;

fn os_error(code: u32) -> io::Error {
    io::Error::from_raw_os_error(i32::try_from(code).unwrap_or(i32::MAX))
}

fn path_of(object: &impl AsFilelike) -> io::Result<PathBuf> {
    winx::file::get_file_path(&object.as_filelike_view::<File>())
}

fn utf16_path(path: &std::path::Path) -> io::Result<&str> {
    path.to_str().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, format!("{} is not valid Unicode", path.display()))
    })
}

/// `MoveFileW` with no flags: one call that fails with `ERROR_ALREADY_EXISTS` or
/// `ERROR_FILE_EXISTS` when the new name exists, for files and folders on one volume. The
/// paths are the final paths of the two folder handles (`GetFinalPathNameByHandleW`, with the
/// `\\?\` prefix, so long paths work) and the one-component names.
pub(crate) fn publish_no_replace(
    from_dir: &impl AsFilelike,
    from: &str,
    to_dir: &impl AsFilelike,
    to: &str,
) -> Result<(), PublishError> {
    let from_path = path_of(from_dir).map_err(PublishError::Io)?.join(from);
    let to_path = path_of(to_dir).map_err(PublishError::Io)?.join(to);
    let from_text = utf16_path(&from_path).map_err(PublishError::Io)?;
    let to_text = utf16_path(&to_path).map_err(PublishError::Io)?;
    let mut delay = Duration::from_millis(10);
    for attempt in 1..=MOVE_TRIES {
        let code = match winsafe::MoveFile(from_text, to_text) {
            Ok(()) => return Ok(()),
            Err(e) => e.raw(),
        };
        match code {
            ERROR_ALREADY_EXISTS | ERROR_FILE_EXISTS => return Err(PublishError::Exists),
            ERROR_INVALID_FUNCTION | ERROR_NOT_SUPPORTED => return Err(PublishError::Unsupported),
            // A scanner, an indexer, or a pending delete holds a name for a moment.
            ERROR_SHARING_VIOLATION | ERROR_LOCK_VIOLATION | ERROR_ACCESS_DENIED if attempt < MOVE_TRIES => {
                std::thread::sleep(delay);
                delay *= 2;
            }
            other => return Err(PublishError::Io(os_error(other))),
        }
    }
    Err(PublishError::Io(os_error(ERROR_SHARING_VIOLATION)))
}

/// A handle of the same object with write access (`ReOpenFile`), which `FlushFileBuffers`
/// needs; else, where the handle cannot be opened again, the object by its final path.
fn writable(object: &impl AsFilelike, folder: bool) -> io::Result<File> {
    let view = object.as_filelike_view::<File>();
    let flags = if folder { Flags::FILE_FLAG_BACKUP_SEMANTICS } else { Flags::empty() };
    let share = ShareMode::FILE_SHARE_READ | ShareMode::FILE_SHARE_WRITE | ShareMode::FILE_SHARE_DELETE;
    match winx::file::reopen_file(view.as_handle(), AccessMode::GENERIC_WRITE, share, flags) {
        Ok(file) => Ok(file),
        Err(_) => {
            use std::os::windows::fs::OpenOptionsExt;
            let path = winx::file::get_file_path(&view)?;
            std::fs::OpenOptions::new().write(true).custom_flags(flags.bits()).open(path)
        }
    }
}

/// `FlushFileBuffers` (through `File::sync_all`); a handle with no write access is opened again
/// with it.
pub(crate) fn sync(file: &impl AsFilelike) -> io::Result<()> {
    let view = file.as_filelike_view::<File>();
    match view.sync_all() {
        Err(e) if e.raw_os_error() == i32::try_from(ERROR_ACCESS_DENIED).ok() => {
            writable(file, false)?.sync_all()
        }
        other => other,
    }
}

/// `FlushFileBuffers` on a handle of the folder with write access, which flushes the folder's
/// entries (NTFS, ReFS).
pub(crate) fn sync_dir(dir: &impl AsFilelike) -> io::Result<()> {
    writable(dir, true)?.sync_all()
}

/// `GetFileInformationByHandle`: the volume serial number and the 64-bit file index.
pub(crate) fn identity(object: &impl AsFilelike) -> io::Result<Identity> {
    let info = winx::winapi_util::file::information(object.as_filelike_view::<File>().as_handle())?;
    Ok(Identity { volume: info.volume_serial_number(), file: info.file_index() })
}

/// The volume of the handle's final path (`GetVolumePathNameW`), its drive type
/// (`GetDriveTypeW`: a mapped network drive or a UNC path is remote), and its file-system name
/// (`GetVolumeInformationW`). Junctions and mapped drives are resolved by the final path.
pub(crate) fn file_system(object: &impl AsFilelike) -> io::Result<FileSystem> {
    let path = path_of(object)?;
    let text = utf16_path(&path)?;
    let plain = if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else {
        text.strip_prefix(r"\\?\").unwrap_or(text).to_string()
    };
    let root = winsafe::GetVolumePathName(text)
        .or_else(|_| winsafe::GetVolumePathName(&plain))
        .map_err(|e| os_error(e.raw()))?;
    let drive = winsafe::GetDriveType(Some(&root)).raw();
    let mut name = String::new();
    winsafe::GetVolumeInformation(Some(&root), None, None, None, None, Some(&mut name))
        .map_err(|e| os_error(e.raw()))?;
    Ok(crate::classify_windows(drive, &name))
}

/// Written bytes that no compression stores in less space (an NTFS file in a compressed folder
/// would keep a length extension unallocated).
pub(crate) fn allocate(file: &impl AsFilelike, len: u64) -> io::Result<()> {
    crate::fill(&file.as_filelike_view::<File>(), len)
}
