//! The warp of an 8-bit photo through a pinhole view of its camera (M1-08: the undistorted
//! images and virtual views of the camera export; plans/fv/formats.md §7.2 "Undistorted
//! export"): the mapping of [`crate::warp`] from the cameras, and its GPU form
//! (`gpu`, kernel `image.warp`, with the feature `gpu`).
//!
//! The photo is RGBA8: three sRGB bands and the usable flag in alpha (255 usable, 0 not), so
//! the GPU reads one word per pixel. The output is linear light, three bands, with the validity
//! and counts of [`crate::warp::warp_rows`]; the caller converts it to bytes.

use nalgebra::Vector2;
use parallaxcraft_camera::{Camera, PinholeView};
use rayon::prelude::*;

use crate::mask::ValidMask;
use crate::warp::{self, MapSample, WarpSource};

/// Output rows per band of the CPU path (the unit of its threads).
const BAND_ROWS: u32 = 32;

/// A photo for the warp: `width × height` RGBA8 pixels, rows from the top.
#[derive(Clone, Copy, Debug)]
pub struct Photo<'a> {
    pub width: u32,
    pub height: u32,
    pub rgba: &'a [u8],
}

/// A warped view: linear values (three per pixel, 0 where invalid), validity, counts.
#[derive(Clone, Debug, PartialEq)]
pub struct Warped {
    pub width: u32,
    pub height: u32,
    pub values: Vec<f32>,
    pub valid: Vec<bool>,
    /// Pixels that pass the centre rule but have too little support.
    pub low_support: u64,
    /// Pixels read with more than one sub-pixel.
    pub subdivided: u64,
}

impl Photo<'_> {
    /// The photo's bands in linear light and its usable mask.
    fn linear(&self, table: &[f32; 256]) -> (Vec<f32>, ValidMask) {
        let mut usable = ValidMask::none_valid(self.width, self.height);
        let mut values = Vec::with_capacity(self.rgba.len() / 4 * 3);
        for (k, px) in self.rgba.as_chunks::<4>().0.iter().enumerate() {
            values.extend(px[..3].iter().map(|b| table[usize::from(*b)]));
            if px[3] != 0 {
                usable.set(k as u32 % self.width, k as u32 / self.width, true);
            }
        }
        (values, usable)
    }
}

/// The CPU path, the reference: [`crate::warp::warp_rows`] with the mapping of
/// [`PinholeView::source_sample`], in bands of rows on the rayon pool.
pub fn cpu(photo: &Photo<'_>, physical: &Camera, view: &PinholeView) -> Warped {
    let table = warp::srgb_to_linear();
    let (values, usable) = photo.linear(&table);
    let source =
        WarpSource { width: photo.width, height: photo.height, bands: 3, values: &values, usable: &usable };
    let (w, h) = parallaxcraft_camera::CameraModel::size(&view.camera);
    let map = |x: f64, y: f64| {
        view.source_sample(physical, &Vector2::new(x, y)).map(|(pos, jacobian)| MapSample { pos, jacobian })
    };
    let bands: Vec<u32> = (0..h).step_by(BAND_ROWS as usize).collect();
    let parts: Vec<warp::WarpedRows> =
        bands.par_iter().map(|&y0| warp::warp_rows(&source, &map, w, y0, BAND_ROWS.min(h - y0))).collect();
    let mut out = Warped {
        width: w,
        height: h,
        values: Vec::with_capacity(w as usize * h as usize * 3),
        valid: Vec::with_capacity(w as usize * h as usize),
        low_support: 0,
        subdivided: 0,
    };
    for p in parts {
        out.low_support += p.low_support;
        out.subdivided += p.subdivided;
        out.values.extend(p.values);
        out.valid.extend(p.valid);
    }
    out
}

/// The kernel on the GPU.
#[cfg(feature = "gpu")]
pub mod gpu;
