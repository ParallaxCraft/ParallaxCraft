//! The export check of a staged raster set (plans/fv/formats.md §7.2, "Staged export"). It reads
//! the headers of the staged files and the references between them, never a whole raster (a
//! [`FileView`]: the first and last bytes of each file, the TIFF directory among the last): the
//! set is exactly the planned file set (no file missing, none extra, none twice), every image
//! has the format and size of the plan, every mask has the size of its image, and every side
//! file refers to files of the set.
//!
//! A failed check ends the export `failed` with the reason `no_valid_solution`
//! ([`ExportError::CheckFailed`]); nothing is published.

use std::collections::BTreeSet;

use serde_json::Value as Json;

use crate::ExportError;
use crate::encode::StagedFile;
use crate::plan::{FileFormat, FileRole, PlannedFile, RasterPlan, TiffOptions};

fn fail<T>(msg: String) -> Result<T, ExportError> {
    Err(ExportError::CheckFailed(msg))
}

const PNG_MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

fn be32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

/// `(width, height, bit depth, colour type)` from the IHDR chunk of a PNG.
pub fn png_header(bytes: &[u8]) -> Option<(u32, u32, u8, u8)> {
    if bytes.get(..8)? != PNG_MAGIC || bytes.get(12..16)? != b"IHDR" {
        return None;
    }
    Some((be32(bytes, 16)?, be32(bytes, 20)?, *bytes.get(24)?, *bytes.get(25)?))
}

/// `(width, height)` from the first frame header (SOFn) of a JPEG.
pub fn jpeg_size(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.get(..2)? != [0xFF, 0xD8] {
        return None;
    }
    let mut at = 2;
    loop {
        if *bytes.get(at)? != 0xFF {
            return None;
        }
        let marker = *bytes.get(at + 1)?;
        if marker == 0xFF {
            at += 1;
            continue;
        }
        let len = usize::from(u16::from_be_bytes(bytes.get(at + 2..at + 4)?.try_into().ok()?));
        if (0xC0..=0xCF).contains(&marker) && !matches!(marker, 0xC4 | 0xC8 | 0xCC) {
            let h = u32::from(u16::from_be_bytes(bytes.get(at + 5..at + 7)?.try_into().ok()?));
            let w = u32::from(u16::from_be_bytes(bytes.get(at + 7..at + 9)?.try_into().ok()?));
            return Some((w, h));
        }
        if marker == 0xDA || marker == 0xD9 || len < 2 {
            return None;
        }
        at += 2 + len;
    }
}

/// `(width, height, big)` from the first directory of a TIFF.
pub fn tiff_header(bytes: &[u8]) -> Option<(u32, u32, bool)> {
    let tiff = craft_tiff::Tiff::parse(bytes).ok()?;
    let ifd = tiff.ifds.first()?;
    Some((ifd.u32(craft_tiff::tags::IMAGE_WIDTH)?, ifd.u32(craft_tiff::tags::IMAGE_LENGTH)?, tiff.bigtiff))
}

/// `(compression tag, tiled)` from the first directory of a TIFF.
pub fn tiff_layout(bytes: &[u8]) -> Option<(u16, bool)> {
    let tiff = craft_tiff::Tiff::parse(bytes).ok()?;
    let ifd = tiff.ifds.first()?;
    Some((ifd.u16(craft_tiff::tags::COMPRESSION)?, ifd.contains(craft_tiff::tags::TILE_WIDTH)))
}

/// What the check reads of a staged file: its length, its first bytes and its last bytes (all of
/// a small file).
#[derive(Clone, Copy, Debug)]
pub struct FileView<'a> {
    pub name: &'a str,
    pub len: u64,
    pub head: &'a [u8],
    pub tail: &'a [u8],
}

impl<'a> FileView<'a> {
    /// The view of a whole file.
    pub fn whole(name: &'a str, bytes: &'a [u8]) -> Self {
        Self { name, len: bytes.len() as u64, head: bytes, tail: bytes }
    }

    /// The whole bytes, when the view holds them.
    fn bytes(&self) -> Option<&'a [u8]> {
        (self.head.len() as u64 == self.len).then_some(self.head)
    }
}

/// What the check needs of a TIFF: `(width, height, big, compression tag, tiled)`, from the
/// header in the first bytes and the first directory, which must be among the last bytes (the
/// export writes it last).
pub fn tiff_view(v: &FileView<'_>) -> Option<(u32, u32, bool, u16, bool)> {
    let h = v.head;
    let le16 = |b: &[u8], at: usize| Some(u16::from_le_bytes(b.get(at..at + 2)?.try_into().ok()?));
    let le32 = |b: &[u8], at: usize| Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?));
    let le64 = |b: &[u8], at: usize| Some(u64::from_le_bytes(b.get(at..at + 8)?.try_into().ok()?));
    if h.get(..2)? != b"II" {
        return None;
    }
    let (big, directory) = match le16(h, 2)? {
        42 => (false, u64::from(le32(h, 4)?)),
        43 if le16(h, 4)? == 8 && le16(h, 6)? == 0 => (true, le64(h, 8)?),
        _ => return None,
    };
    let tail_at = v.len.checked_sub(v.tail.len() as u64)?;
    let t = v.tail;
    let at = usize::try_from(directory.checked_sub(tail_at)?).ok()?;
    let (n, first, size) =
        if big { (le64(t, at)?, at + 8, 20) } else { (u64::from(le16(t, at)?), at + 2, 12) };
    let (mut width, mut height, mut compression, mut tiled) = (None, None, None, false);
    for i in 0..usize::try_from(n).ok()? {
        let e = first + i * size;
        let (tag, kind) = (le16(t, e)?, le16(t, e + 2)?);
        let field = e + if big { 12 } else { 8 };
        let value = match kind {
            3 => u64::from(le16(t, field)?),
            4 => u64::from(le32(t, field)?),
            16 => le64(t, field)?,
            _ => continue,
        };
        match tag {
            craft_tiff::tags::IMAGE_WIDTH => width = u32::try_from(value).ok(),
            craft_tiff::tags::IMAGE_LENGTH => height = u32::try_from(value).ok(),
            craft_tiff::tags::COMPRESSION => compression = u16::try_from(value).ok(),
            craft_tiff::tags::TILE_WIDTH => tiled = true,
            _ => {}
        }
    }
    Some((width?, height?, big, compression?, tiled))
}

fn check_image(file: &PlannedFile, view: &FileView<'_>, tiff: TiffOptions) -> Result<(), ExportError> {
    let bad = |what: &str| fail(format!("{}: {what}", file.name));
    let size = match file.format {
        FileFormat::Png => match png_header(view.head) {
            Some((w, h, 8, 6)) => Some((w, h)),
            _ => return bad("not an 8-bit RGBA PNG"),
        },
        FileFormat::Jpeg => jpeg_size(view.head),
        FileFormat::Tiff | FileFormat::BigTiff => match tiff_view(view) {
            Some((_, _, _, compression, tiled))
                if (compression, tiled) != (tiff.compression.tag(), tiff.tiled()) =>
            {
                return bad("not a TIFF with the planned compression and layout");
            }
            Some((w, h, big, ..)) if big == (file.format == FileFormat::BigTiff) => Some((w, h)),
            _ => return bad("not a TIFF of the planned kind"),
        },
        FileFormat::Json | FileFormat::World => return bad("a text file is not an image"),
    };
    if size != Some((file.width, file.height)) {
        return bad(&format!("the size is {size:?}, the plan says {} × {}", file.width, file.height));
    }
    Ok(())
}

/// Checks the staged set against its plan.
pub fn check_raster_set(files: &[StagedFile], plan: &RasterPlan) -> Result<(), ExportError> {
    let views: Vec<FileView<'_>> = files.iter().map(|f| FileView::whole(&f.name, &f.bytes)).collect();
    check_raster_views(&views, plan)
}

/// Checks the staged set, by the views of its files, against its plan.
pub fn check_raster_views(files: &[FileView<'_>], plan: &RasterPlan) -> Result<(), ExportError> {
    let staged: BTreeSet<&str> = files.iter().map(|f| f.name).collect();
    if staged.len() != files.len() {
        return fail("a file name is twice in the staged set".into());
    }
    let planned: BTreeSet<&str> = plan.files.iter().map(|f| f.name.as_str()).collect();
    if staged != planned {
        return fail(format!("the staged files {staged:?} are not the planned files {planned:?}"));
    }
    let get = |name: &str| files.iter().find(|f| f.name == name);
    for pf in &plan.files {
        let Some(view) = get(&pf.name) else { return fail(format!("{} is missing", pf.name)) };
        let small =
            || view.bytes().map_or_else(|| fail(format!("{}: too large for a text file", pf.name)), Ok);
        match pf.role {
            FileRole::Image | FileRole::CopyImage => check_image(pf, view, plan.tiff)?,
            FileRole::World | FileRole::CopyWorld => {
                let lines: Vec<Option<f64>> = std::str::from_utf8(small()?)
                    .unwrap_or_default()
                    .lines()
                    .map(|l| l.parse::<f64>().ok().filter(|v| v.is_finite()))
                    .collect();
                if lines.len() != 6 || lines.iter().any(Option::is_none) {
                    return fail(format!("{}: not a world file of six finite numbers", pf.name));
                }
            }
            FileRole::Mask | FileRole::CopyMask => match png_header(view.head) {
                Some((w, h, 8, 0)) if (w, h) == (pf.width, pf.height) => {}
                _ => {
                    return fail(format!(
                        "{}: not an 8-bit grayscale PNG of {} × {}",
                        pf.name, pf.width, pf.height
                    ));
                }
            },
            FileRole::Side | FileRole::CopySide => {
                let Ok(side) = serde_json::from_slice::<Json>(small()?) else {
                    return fail(format!("{}: not JSON", pf.name));
                };
                let (image_role, mask_role, world_role) = if pf.role == FileRole::Side {
                    (FileRole::Image, FileRole::Mask, FileRole::World)
                } else {
                    (FileRole::CopyImage, FileRole::CopyMask, FileRole::CopyWorld)
                };
                let want_image = plan.file(image_role).map(|f| f.name.as_str());
                let want_mask = plan.file(mask_role).map(|f| f.name.as_str());
                let want_world = plan.file(world_role).map(|f| f.name.as_str());
                let image = side.get("image").and_then(Json::as_str);
                let mask = side.pointer("/mask/file").and_then(Json::as_str);
                let world = side.pointer("/world_file/file").and_then(Json::as_str);
                if image != want_image || mask != want_mask || world != want_world {
                    return fail(format!(
                        "{}: it names files that are not its image, mask and world file",
                        pf.name
                    ));
                }
                let (w, h) =
                    (side.get("width").and_then(Json::as_u64), side.get("height").and_then(Json::as_u64));
                if w != Some(u64::from(pf.width)) || h != Some(u64::from(pf.height)) {
                    return fail(format!("{}: its size is not the size of its image", pf.name));
                }
            }
        }
    }
    Ok(())
}
