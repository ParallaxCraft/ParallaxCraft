//! The inventory view of C1 (app subplan §2.1 W1 step 2, §6.5 row "Image list"): the image
//! list with thumbnails and sharpness, the sensors with the source of their start, and the
//! file report, read from the current `image_list` product through the engine's queries
//! (`images.list`, `images.sensors`, `images.files`, `images.thumbnail`). C1 computes every
//! value; the view only shows them.
//!
//! Thumbnails are asked for only for the rows on the screen, are kept by their content hash
//! (a hash names the same bytes in every project and generation, so a late answer is still
//! right), and at most [`KEPT_THUMBNAILS`] are kept.

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};

use parallaxcraft_client::{QueryResult, Status};

/// Thumbnails kept at most (decoded, with their texture).
pub const KEPT_THUMBNAILS: usize = 256;
/// The largest thumbnail decoded: C1 makes them at most 256 pixels a side.
const THUMBNAIL_PIXELS: u64 = 1024 * 1024;

/// The part of the inventory the Images pane shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InventoryTab {
    #[default]
    Images,
    Sensors,
    Files,
}

impl InventoryTab {
    pub const ALL: [InventoryTab; 3] = [InventoryTab::Images, InventoryTab::Sensors, InventoryTab::Files];

    pub fn title(self) -> &'static str {
        match self {
            InventoryTab::Images => "Images",
            InventoryTab::Sensors => "Sensors",
            InventoryTab::Files => "File report",
        }
    }
}

/// One thumbnail: asked for, shown, or why it cannot be.
enum Thumbnail {
    Asked,
    /// The decoded pixels until the pane makes the texture, then the texture.
    Ready {
        image: Option<egui::ColorImage>,
        texture: Option<egui::TextureHandle>,
    },
    Problem(String),
}

/// The thumbnails, by content hash.
#[derive(Default)]
pub struct Thumbnails {
    held: BTreeMap<String, Thumbnail>,
    order: VecDeque<String>,
}

impl std::fmt::Debug for Thumbnails {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Thumbnails").field("held", &self.held.len()).finish()
    }
}

impl Thumbnails {
    /// Whether the thumbnail of `hash` is to be asked for now: once, and never for an empty hash.
    pub fn want(&mut self, hash: &str) -> bool {
        if hash.is_empty() || self.held.contains_key(hash) {
            return false;
        }
        self.insert(hash.to_string(), Thumbnail::Asked);
        true
    }

    fn insert(&mut self, hash: String, thumbnail: Thumbnail) {
        if self.held.insert(hash.clone(), thumbnail).is_none() {
            self.order.push_back(hash);
        }
        while self.held.len() > KEPT_THUMBNAILS {
            match self.order.pop_front() {
                Some(old) => {
                    self.held.remove(&old);
                }
                None => break,
            }
        }
    }

    /// Takes the answer for `hash`.
    pub fn take(&mut self, hash: &str, answer: QueryResult) {
        if !self.held.contains_key(hash) {
            return; // Let go meanwhile: it is asked again when it is on the screen.
        }
        let thumbnail = match (answer.status, answer.thumbnail) {
            (Status::Ok, Some(bytes)) => match decode(&bytes) {
                Ok(image) => Thumbnail::Ready { image: Some(image), texture: None },
                Err(e) => Thumbnail::Problem(e),
            },
            _ => Thumbnail::Problem(answer.reasons.first().cloned().unwrap_or_else(|| "no thumbnail".into())),
        };
        self.held.insert(hash.to_string(), thumbnail);
    }

    /// The texture of `hash`, made on first use; or the reason it is not there.
    pub fn texture(
        &mut self,
        ctx: &egui::Context,
        hash: &str,
    ) -> Result<Option<egui::TextureHandle>, String> {
        match self.held.get_mut(hash) {
            None | Some(Thumbnail::Asked) => Ok(None),
            Some(Thumbnail::Problem(why)) => Err(why.clone()),
            Some(Thumbnail::Ready { image, texture }) => {
                if texture.is_none()
                    && let Some(image) = image.take()
                {
                    *texture = Some(ctx.load_texture(format!("pxc-thumb-{hash}"), image, Default::default()));
                }
                Ok(texture.clone())
            }
        }
    }

    pub fn len(&self) -> usize {
        self.held.len()
    }

    pub fn is_empty(&self) -> bool {
        self.held.is_empty()
    }
}

/// Decodes a thumbnail JPEG to display pixels.
pub fn decode(bytes: &[u8]) -> Result<egui::ColorImage, String> {
    let mut limits = craft_jpeg::Limits::default();
    limits.max_pixels = THUMBNAIL_PIXELS;
    let d = craft_jpeg::decode(bytes, &limits, None)
        .map_err(|e| format!("the thumbnail does not decode: {e}"))?;
    let craft_jpeg::Samples::U8(samples) = d.samples else {
        return Err("the thumbnail is not 8 bit".into());
    };
    let size = [d.width as usize, d.height as usize];
    match d.components {
        3 => Ok(egui::ColorImage::from_rgb(size, &samples)),
        1 => {
            let rgb: Vec<u8> = samples.iter().flat_map(|&v| [v, v, v]).collect();
            Ok(egui::ColorImage::from_rgb(size, &rgb))
        }
        n => Err(format!("the thumbnail has {n} components")),
    }
}

/// The folder and the file list of `images.add` for photo files the user named: the deepest
/// folder that holds them all, and each file relative to it with `/`.
pub fn files_of(paths: &[PathBuf]) -> Result<(PathBuf, Vec<String>), String> {
    let first = paths.first().ok_or("no file is named")?;
    let mut folder: PathBuf = first.parent().map(Path::to_path_buf).unwrap_or_default();
    for p in paths {
        while !p.starts_with(&folder) {
            folder = folder.parent().map(Path::to_path_buf).ok_or("the files have no folder in common")?;
        }
    }
    let files = paths
        .iter()
        .map(|p| {
            let rel = p
                .strip_prefix(&folder)
                .map_err(|_| format!("{} is not in {}", p.display(), folder.display()))?;
            let parts: Option<Vec<&str>> = rel.components().map(|c| c.as_os_str().to_str()).collect();
            match parts {
                Some(parts) if !parts.is_empty() => Ok(parts.join("/")),
                _ => Err(format!("{} is not a file name in words", p.display())),
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((folder, files))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Files in several subfolders are named relative to their deepest common folder, with
    /// `/`, as `images.add` takes them; a file of the folder itself keeps its plain name.
    #[test]
    fn named_files_become_one_folder_and_relative_paths() {
        let paths: Vec<PathBuf> = ["/d/shoot/a/IMG_1.JPG", "/d/shoot/b/c/IMG_2.JPG", "/d/shoot/IMG_3.JPG"]
            .iter()
            .map(PathBuf::from)
            .collect();
        let (folder, files) = files_of(&paths).unwrap_or_default();
        assert_eq!(folder, PathBuf::from("/d/shoot"));
        assert_eq!(files, ["a/IMG_1.JPG", "b/c/IMG_2.JPG", "IMG_3.JPG"]);
        assert!(files_of(&[]).is_err());
    }

    /// A thumbnail C1 writes (a baseline JPEG, colour or gray) decodes to its size; at most
    /// [`KEPT_THUMBNAILS`] are kept, and each is asked for once.
    #[test]
    fn thumbnails_decode_and_stay_bounded() {
        let rgb = vec![128u8; 8 * 4 * 3];
        let jpeg = craft_jpeg::encode_baseline(&rgb, 8, 4, 3, 90, craft_jpeg::ChromaSubsampling::S420, &[]);
        let image = jpeg.map_err(|e| e.to_string()).and_then(|j| decode(&j));
        assert_eq!(image.map(|i| i.size), Ok([8, 4]));
        assert!(decode(b"not a jpeg").is_err());

        let mut t = Thumbnails::default();
        assert!(t.want("a"));
        assert!(!t.want("a"), "asked once");
        assert!(!t.want(""), "no hash, no question");
        for i in 0..KEPT_THUMBNAILS + 10 {
            t.want(&i.to_string());
        }
        assert_eq!(t.len(), KEPT_THUMBNAILS);
        let mut late = QueryResult::new("images.thumbnail", Status::Ok);
        late.thumbnail = Some(vec![1]);
        t.take("a", late);
        assert!(!t.held.contains_key("a"), "a thumbnail let go is not taken back by a late answer");
    }
}
