//! Tests of the first decode: one real phone photo and hostile bytes.

use parallaxcraft_image::{DecodeError, DecodeLimits, Samples, decode, read_header};

/// The bytes of one real photo. The folder is read at run time, as cargo sets it.
fn photo() -> Vec<u8> {
    let here = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    std::fs::read(here + "/../../fixtures/phone-28/photos/IMG_5346.jpeg").unwrap()
}

#[test]
fn header_and_decode_agree_on_the_stored_grid() {
    let bytes = photo();
    let h = read_header(&bytes).unwrap();
    // The stored grid is landscape; Exif orientation 6 is never applied to pixels.
    assert_eq!((h.width, h.height, h.bands, h.bit_depth), (4032, 3024, 3, 8));
    let image = decode(&bytes, &DecodeLimits::default()).unwrap();
    assert_eq!((image.width, image.height, image.bands), (h.width, h.height, h.bands));
    assert!(matches!(&image.samples, Samples::U8(s) if s.len() == 4032 * 3024 * 3));

    // A size above the limits is refused before the decoder allocates.
    let tight = DecodeLimits { max_pixels: 4032 * 3023, max_bytes: 1 << 40 };
    assert!(matches!(decode(&bytes, &tight), Err(DecodeError::TooLarge(_))));
}

#[test]
fn hostile_bytes_give_typed_errors() {
    assert_eq!(read_header(b"GIF89a"), Err(DecodeError::UnknownFormat));
    // A WebP is a format of the plan that is not read (R1): no supported format, as against a
    // supported format that fails (below; a PNG with no header is one of those).
    let webp = read_header(b"RIFF\0\0\0\0WEBPrest").unwrap_err();
    assert!(webp.is_unsupported_format() && webp.code() == "image_format_not_read", "{webp:?}");
    let png = read_header(b"\x89PNG\r\n\x1a\nrest").unwrap_err();
    assert!(!png.is_unsupported_format() && png.code() == "image_malformed", "{png:?}");
    assert!(!DecodeError::Malformed(String::new()).is_unsupported_format());
    assert_eq!(
        read_header(&[0xFF, 0xD8, 0xFF]),
        Err(DecodeError::Malformed("the file ends before the frame header".into()))
    );
    // A frame header with height 0 (DNL) and one with no components.
    let sof = |h: u16, w: u16, n: u8| {
        let mut b = vec![0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 8];
        b.extend_from_slice(&h.to_be_bytes());
        b.extend_from_slice(&w.to_be_bytes());
        b.push(n);
        b
    };
    assert!(matches!(read_header(&sof(0, 10, 3)), Err(DecodeError::Unsupported(_))));
    assert!(matches!(read_header(&sof(10, 10, 0)), Err(DecodeError::Malformed(_))));

    // A photo cut short in its header or scan data is never a complete image. (The cuts stay
    // in the primary image: this phone appends a second, MPF image after its end marker.)
    let bytes = photo();
    for cut in [100, 40_000, bytes.len() / 3, bytes.len() / 2] {
        let r = decode(bytes.get(..cut).unwrap(), &DecodeLimits::default());
        assert!(r.is_err(), "a photo cut at {cut} bytes decoded as complete");
    }
}

/// A stored 64 × 48 RGB image: black, a white block at the stored top-left corner, a grey block
/// at the stored top-right corner.
fn marked() -> parallaxcraft_image::DecodedImage {
    let (w, h) = (64usize, 48usize);
    let mut v = vec![0u8; w * h * 3];
    for y in 0..12 {
        for x in 0..12 {
            v[(y * w + x) * 3..(y * w + x) * 3 + 3].fill(255);
            v[(y * w + w - 1 - x) * 3..(y * w + w - 1 - x) * 3 + 3].fill(128);
        }
    }
    parallaxcraft_image::DecodedImage { width: 64, height: 48, bands: 3, samples: Samples::U8(v) }
}

#[test]
fn thumbnail_shows_the_marked_corners_for_each_orientation() {
    use parallaxcraft_image::review::thumbnail;
    // Where a viewer shows the stored top-left and top-right corners (CIPA DC-008, tag 0x0112).
    let (tl, tr, bl, br) = ("top-left", "top-right", "bottom-left", "bottom-right");
    let expected = [
        (1, tl, tr),
        (2, tr, tl),
        (3, br, bl),
        (4, bl, br),
        (5, tl, bl),
        (6, tr, br),
        (7, br, tr),
        (8, bl, tl),
    ];
    for (code, white, grey) in expected {
        let t = thumbnail(&marked(), code).unwrap();
        let swapped = code >= 5;
        assert_eq!((t.width, t.height), if swapped { (48, 64) } else { (64, 48) }, "code {code}");
        let d = decode(&t.jpeg, &DecodeLimits::default()).unwrap();
        let (w, h) = (d.width as usize, d.height as usize);
        let s = match d.samples {
            Samples::U8(s) => s,
            _ => Vec::new(),
        };
        assert_eq!(s.len(), w * h * 3, "code {code}: 8-bit RGB samples");
        let corner = |name: &str| {
            let (x, y) = match name {
                "top-left" => (3, 3),
                "top-right" => (w - 4, 3),
                "bottom-left" => (3, h - 4),
                _ => (w - 4, h - 4),
            };
            s[(y * w + x) * 3]
        };
        assert!(corner(white) > 220, "code {code}: white at {white}");
        assert!((100..160).contains(&corner(grey)), "code {code}: grey at {grey}");
    }
}

/// A 256 × 192 luma image of vertical step edges every 32 pixels (0.25 to 0.75), each edge
/// blurred by a Gaussian of `sigma` pixels (0: sharp), only in the columns of `blurred`.
fn edges(sigma: f64, blurred: std::ops::Range<usize>) -> Vec<f32> {
    let (w, h) = (256usize, 192usize);
    let step = |x: usize| if (x / 32) % 2 == 0 { 0.25f64 } else { 0.75 };
    let radius = (4.0 * sigma).ceil() as isize;
    let weights: Vec<f64> =
        (-radius..=radius).map(|i| (-((i * i) as f64) / (2.0 * sigma * sigma)).exp()).collect();
    let total: f64 = weights.iter().sum();
    let row: Vec<f32> = (0..w)
        .map(|x| {
            if sigma == 0.0 || !blurred.contains(&x) {
                return step(x) as f32;
            }
            let v: f64 = weights
                .iter()
                .enumerate()
                .map(|(k, wt)| {
                    wt * step((x as isize + k as isize - radius).clamp(0, w as isize - 1) as usize)
                })
                .sum();
            (v / total) as f32
        })
        .collect();
    (0..h).flat_map(|_| row.iter().copied()).collect()
}

#[test]
fn sharpness_finds_local_blur_and_the_blur_width() {
    use parallaxcraft_image::review::sharpness;
    // A known edge blur is measured within a quarter of a pixel; a sharp image has a width
    // below one pixel.
    for sigma in [1.5, 3.0] {
        let s = sharpness(&edges(sigma, 0..256), 256, 192);
        let width = s.blur_px.unwrap();
        assert!((width - sigma).abs() < 0.25, "sigma {sigma}: width {width}");
    }
    let sharp = sharpness(&edges(0.0, 0..0), 256, 192);
    assert!(sharp.blur_px.unwrap() < 1.0, "{:?}", sharp.blur_px);
    // The grid is 8 × 6 cells. Blur on the left lowers the cells there, not the others (the
    // fifth column holds the border of the blur).
    let half = sharpness(&edges(3.0, 0..160), 256, 192);
    assert_eq!((half.columns, half.rows, half.cells.len()), (8, 6, 48));
    for row in half.cells.chunks(8) {
        let (left, right) =
            (row[..4].iter().copied().fold(0.0, f64::max), row[5..].iter().copied().fold(f64::MAX, f64::min));
        assert!(left * 10.0 < right, "{row:?}");
    }
    // A flat image has no edges, so no width.
    assert_eq!(sharpness(&vec![0.5; 256 * 192], 256, 192).blur_px, None);
}

/// The bench behind `warp::SUBDIVIDE_ABOVE` (pxc-n4ob): one bilinear sample against the
/// subdivided footprint at stretches around the limit, for the limits 1.0, 1.25 and 1.5.
/// `cargo test --release -p parallaxcraft-image --features gpu --test it subdivide_limit --
/// --ignored --nocapture` prints the table; times need the feature `gpu` and a GPU.
mod subdivide_limit {
    use parallaxcraft_image::mask::ValidMask;
    use parallaxcraft_image::warp::{self, MapSample, WarpSource, WarpedRows};
    use parallaxcraft_image::{DecodeLimits, Samples, decode};

    const SIDE: u32 = 1024;
    const STRETCHES: [f64; 5] = [1.0, 1.1, 1.25, 1.5, 2.0];
    const LIMITS: [f64; 3] = [1.0, 1.25, 1.5];

    /// A scale by `s` with a rotation of 3°, so that every sampling phase occurs.
    fn at(s: f64, x: f64, y: f64) -> [f64; 2] {
        let (sin, cos) = 3f64.to_radians().sin_cos();
        let half = f64::from(out_side(s) - 1) / 2.0;
        let (u, v) = (s * (x - half), s * (y - half));
        let c = f64::from(SIDE - 1) / 2.0;
        [c + cos * u - sin * v + 0.13, c + sin * u + cos * v + 0.29]
    }

    fn out_side(s: f64) -> u32 {
        (940.0 / s) as u32
    }

    /// The warp as it would run with `limit`. The Jacobian only decides the subdivision, so the
    /// one reported is chosen to give that decision under the built constant.
    fn run(values: &[f32], s: f64, limit: f64) -> WarpedRows {
        let usable = ValidMask::all_valid(SIDE, SIDE);
        let src = WarpSource { width: SIDE, height: SIDE, bands: 1, values, usable: &usable };
        let told = if s <= limit { 1.0 } else { s.max(1.3) };
        let map = |x: f64, y: f64| Some(MapSample { pos: at(s, x, y), jacobian: [told, 0.0, 0.0, told] });
        warp::warp_rows(&src, &map, out_side(s), 0, out_side(s))
    }

    /// The area average of `scene` over every output pixel.
    fn ideal(scene: &dyn Fn(f64, f64) -> f64, s: f64) -> Vec<f32> {
        const N: u32 = 12;
        let n = out_side(s);
        let sub = |k: u32| (f64::from(k) + 0.5) / f64::from(N) - 0.5;
        let mut out = Vec::new();
        for y in 0..n {
            for x in 0..n {
                let mut sum = 0.0;
                for j in 0..N {
                    for i in 0..N {
                        let p = at(s, f64::from(x) + sub(i), f64::from(y) + sub(j));
                        sum += scene(p[0], p[1]);
                    }
                }
                out.push((sum / f64::from(N * N)) as f32);
            }
        }
        out
    }

    /// A camera's source: every pixel the area average of the scene.
    fn sensor(scene: &dyn Fn(f64, f64) -> f64) -> Vec<f32> {
        const N: u32 = 8;
        let sub = |k: u32| (f64::from(k) + 0.5) / f64::from(N) - 0.5;
        let mut out = Vec::new();
        for y in 0..SIDE {
            for x in 0..SIDE {
                let mut sum = 0.0;
                for j in 0..N {
                    for i in 0..N {
                        sum += scene(f64::from(x) + sub(i), f64::from(y) + sub(j));
                    }
                }
                out.push((sum / f64::from(N * N)) as f32);
            }
        }
        out
    }

    fn rms(a: &[f32], b: &[f32], keep: impl Fn(usize) -> bool) -> f64 {
        let (mut sum, mut n) = (0.0, 0u64);
        for (k, (x, y)) in a.iter().zip(b).enumerate() {
            if keep(k) {
                sum += f64::from(x - y).powi(2);
                n += 1;
            }
        }
        (sum / n.max(1) as f64).sqrt()
    }

    /// The mean squared difference of neighbours.
    fn gradient(v: &[f32], n: u32) -> f64 {
        let n = n as usize;
        let mut sum = 0.0;
        for y in 0..n - 1 {
            for x in 0..n - 1 {
                let k = y * n + x;
                sum += f64::from(v[k + 1] - v[k]).powi(2) + f64::from(v[k + n] - v[k]).powi(2);
            }
        }
        sum / ((n - 1) * (n - 1)) as f64
    }

    fn photo_green(name: &str) -> (Vec<u8>, u32, u32) {
        let here = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let bytes = std::fs::read(format!("{here}/../../fixtures/phone-28/photos/{name}")).unwrap();
        let image = decode(&bytes, &DecodeLimits::default()).unwrap();
        let Samples::U8(rgb) = image.samples else { return (Vec::new(), 0, 0) };
        (rgb, image.width, image.height)
    }

    #[test]
    #[ignore = "a measurement, not a check"]
    fn quality() {
        // Zone plate: the local frequency reaches 0.5 cycles per source pixel at radius 512.
        let c = f64::from(SIDE - 1) / 2.0;
        let k = std::f64::consts::PI * 0.5 / 512.0;
        let zone = move |x: f64, y: f64| 0.5 + 0.4 * (k * ((x - c).powi(2) + (y - c).powi(2))).cos();
        let zone_src = sensor(&zone);
        println!("zone plate: stretch limit n rms_in_band rms_above_nyquist");
        for s in STRETCHES {
            let want = ideal(&zone, s);
            let n = out_side(s) as usize;
            let above = |i: usize| {
                let p = at(s, (i % n) as f64, (i / n) as f64);
                (p[0] - c).hypot(p[1] - c) / 512.0 * 0.5 * s > 0.5
            };
            for limit in LIMITS {
                let got = run(&zone_src, s, limit);
                println!(
                    "{s:.2} {limit:.2} {} {:.5} {:.5}",
                    if s <= limit { 1 } else { 2 },
                    rms(&got.values, &want, |i| !above(i)),
                    rms(&got.values, &want, above)
                );
            }
        }
        // Sinusoids between the output's and the source's Nyquist: whatever varies in the
        // output is aliased. Relative to the input's variation, over 8 frequencies × 6 angles.
        println!("aliasing: stretch limit output_rms/input_rms");
        for s in &STRETCHES[1..] {
            let mut sum = [0.0; 3];
            for f in 0..8 {
                let freq = 0.5 / s + (0.5 - 0.5 / s) * (f64::from(f) + 0.5) / 8.0;
                for a in 0..6 {
                    let (sin, cos) = (f64::from(a) * 30.0 + 7.0).to_radians().sin_cos();
                    let w = std::f64::consts::TAU * freq;
                    let src: Vec<f32> = (0..SIDE * SIDE)
                        .map(|i| {
                            let (x, y) = (f64::from(i % SIDE), f64::from(i / SIDE));
                            (w * (cos * x + sin * y)).sin() as f32
                        })
                        .collect();
                    for (total, limit) in sum.iter_mut().zip(LIMITS) {
                        let got = run(&src, *s, limit);
                        let zero = vec![0.0; got.values.len()];
                        *total += rms(&got.values, &zero, |_| true).powi(2);
                    }
                }
            }
            for (total, limit) in sum.iter().zip(LIMITS) {
                println!("{s:.2} {limit:.2} {:.4}", (total / 48.0).sqrt() * std::f64::consts::SQRT_2);
            }
        }
        println!("photos (linear green, central crop): photo stretch limit gradient/ideal rms_to_ideal");
        let table = warp::srgb_to_linear();
        for name in ["IMG_5346.jpeg", "IMG_5360.jpeg"] {
            let (rgb, w, h) = photo_green(name);
            let (x0, y0) = ((w - SIDE) / 2, (h - SIDE) / 2);
            let src: Vec<f32> = (0..SIDE * SIDE)
                .map(|i| table[usize::from(rgb[(((y0 + i / SIDE) * w + x0 + i % SIDE) * 3 + 1) as usize])])
                .collect();
            // The photo as a scene: every source pixel a square of its value.
            let scene = |x: f64, y: f64| {
                let (x, y) = ((x + 0.5) as u32, (y + 0.5) as u32);
                f64::from(src[(y.min(SIDE - 1) * SIDE + x.min(SIDE - 1)) as usize])
            };
            for s in STRETCHES {
                let want = ideal(&scene, s);
                for limit in LIMITS {
                    let got = run(&src, s, limit);
                    println!(
                        "{name} {s:.2} {limit:.2} {:.3} {:.5}",
                        gradient(&got.values, out_side(s)) / gradient(&want, out_side(s)),
                        rms(&got.values, &want, |_| true)
                    );
                }
            }
        }
    }

    /// Time per output megapixel with the built constant: stretches up to it read one sample,
    /// those above it 2 × 2.
    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "a measurement, not a check; needs a GPU"]
    fn times() {
        use parallaxcraft_camera::{Camera, FrameCamera, PinholeView};
        use parallaxcraft_gpu::runner::Runner;
        use parallaxcraft_image::view_warp::{self, Photo, gpu};
        use parallaxcraft_types::sensor::{CameraModelKind, FrameTerms};
        use std::sync::atomic::AtomicBool;
        use std::time::Instant;
        let (rgb, w, h) = photo_green("IMG_5346.jpeg");
        let rgba: Vec<u8> = rgb.chunks(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect();
        let photo = Photo { width: w, height: h, rgba: &rgba };
        let camera = Camera::new(CameraModelKind::Frame, w, h, FrameTerms::pinhole(3000.0)).unwrap();
        let runner = Runner::open(&Default::default()).unwrap();
        println!("times: stretch cpu_ms/Mpx gpu_ms/Mpx");
        for s in STRETCHES {
            let (ow, oh) = ((f64::from(w) / s) as u32, (f64::from(h) / s) as u32);
            let terms = FrameTerms::pinhole(3000.0 / s);
            let view = PinholeView {
                camera: FrameCamera::new(ow, oh, terms).unwrap(),
                rotation: nalgebra::Rotation3::identity(),
            };
            let mpx = f64::from(ow) * f64::from(oh) / 1e6;
            // The best of three; the first GPU round also compiles the pipeline.
            let (mut cpu_ms, mut gpu_ms) = (f64::MAX, f64::MAX);
            for _ in 0..3 {
                let t = Instant::now();
                std::hint::black_box(view_warp::cpu(&photo, &camera, &view));
                cpu_ms = cpu_ms.min(t.elapsed().as_secs_f64() * 1e3);
                let t = Instant::now();
                let cancel = AtomicBool::new(false);
                gpu::gpu(&runner, &photo, &camera, &view, gpu::PASS_ROWS, &cancel).unwrap();
                gpu_ms = gpu_ms.min(t.elapsed().as_secs_f64() * 1e3);
            }
            println!("{s:.2} {:.2} {:.2}", cpu_ms / mpx, gpu_ms / mpx);
        }
    }
}

/// A part of the stored grid has the samples of that part of the whole decode (a fusion tile
/// decodes only the rows and columns its points read): 4:2:0 chroma, whose rows interpolate
/// across band borders, parts at the corners, in the middle and on a band border; a part
/// outside the grid is refused.
#[test]
fn a_decoded_part_is_that_part_of_the_whole_decode() {
    use parallaxcraft_image::{Part, decode_part};
    let (w, h) = (61u32, 45u32);
    let rgb: Vec<u8> =
        (0..w * h * 3).map(|k| (k.wrapping_mul(2_654_435_761) >> 24) as u8 ^ (k / 7) as u8).collect();
    let bytes = craft_jpeg::encode_baseline(
        &rgb,
        w as usize,
        h as usize,
        3,
        90,
        craft_jpeg::ChromaSubsampling::S420,
        &[],
    )
    .unwrap();
    let whole = decode(&bytes, &DecodeLimits::default()).unwrap();
    let Samples::U8(all) = &whole.samples else { panic!("8-bit samples") };
    for part in [
        Part { x0: 0, y0: 0, x1: w, y1: h },
        Part { x0: 0, y0: 0, x1: 9, y1: 5 },
        Part { x0: 17, y0: 15, x1: 40, y1: 33 },
        Part { x0: 50, y0: 40, x1: w, y1: h },
    ] {
        let (got, size) = decode_part(&bytes, &DecodeLimits::default(), part).unwrap();
        assert_eq!(size, (w, h));
        assert_eq!((got.width, got.height, got.bands), (part.x1 - part.x0, part.y1 - part.y0, 3));
        let want: Vec<u8> = (part.y0..part.y1)
            .flat_map(|y| {
                all[((y * w + part.x0) * 3) as usize..((y * w + part.x1) * 3) as usize].iter().copied()
            })
            .collect();
        assert_eq!(got.samples, Samples::U8(want), "{part:?}");
    }
    let outside = Part { x0: 0, y0: 0, x1: w + 1, y1: 2 };
    assert!(matches!(decode_part(&bytes, &DecodeLimits::default(), outside), Err(DecodeError::Malformed(_))));
}

// PNG and TIFF input (M1-01, decode part).
mod raster {
    use craft_image_codecs::{ChannelLayout, EncodeOptions, Format, Image};
    use parallaxcraft_image::{
        DecodeError, DecodeLimits, DecodeSettings, ImageFormat, Part, Samples, decode, decode_level,
        decode_level_with, decode_part, decode_profile, decode_with, read_header,
    };

    const W: u32 = 37;
    const H: u32 = 21;

    fn values(bands: usize, max: u32) -> Vec<u32> {
        (0..W as usize * H as usize * bands)
            .map(|i| (i as u32).wrapping_mul(2654435761).rotate_left(7) % (max + 1))
            .collect()
    }

    fn encode(format: Format, layout: ChannelLayout, v: &[u32], sixteen: bool) -> Vec<u8> {
        let image = if sixteen {
            let wide: Vec<u16> = v.iter().map(|&x| x as u16).collect();
            Image::from_u16(W, H, layout, &wide).unwrap()
        } else {
            Image::from_u8(W, H, layout, v.iter().map(|&x| x as u8).collect()).unwrap()
        };
        craft_image_codecs::encode(&image, format, &EncodeOptions::default()).unwrap()
    }

    fn same(image: &parallaxcraft_image::DecodedImage, v: &[u32]) -> bool {
        match &image.samples {
            Samples::U8(s) => s.iter().map(|&x| u32::from(x)).eq(v.iter().copied()),
            Samples::U16(s) => s.iter().map(|&x| u32::from(x)).eq(v.iter().copied()),
        }
    }

    #[test]
    fn png_and_tiff_decode_to_the_samples_they_hold() {
        for format in [Format::Png, Format::Tiff] {
            for (layout, bands) in [(ChannelLayout::Gray, 1usize), (ChannelLayout::Rgb, 3)] {
                for sixteen in [false, true] {
                    let v = values(bands, if sixteen { 65535 } else { 255 });
                    let bytes = encode(format, layout, &v, sixteen);
                    let h = read_header(&bytes).unwrap();
                    let want = if format == Format::Png { ImageFormat::Png } else { ImageFormat::Tiff };
                    assert_eq!(
                        (h.format, h.width, h.height, usize::from(h.bands), h.bit_depth),
                        (want, W, H, bands, if sixteen { 16 } else { 8 }),
                        "{format:?} {layout:?} {sixteen}"
                    );
                    let image = decode(&bytes, &DecodeLimits::default()).unwrap();
                    assert!(same(&image, &v), "{format:?} {layout:?} {sixteen}");
                    let profile = decode_profile(&bytes).unwrap().unwrap();
                    assert!(profile.raster && !profile.banded);
                    assert!(profile.peak(0) >= profile.output(0) * 2);
                    // A part is the same samples as that part of the whole.
                    let part = Part { x0: 3, y0: 2, x1: 20, y1: 9 };
                    let (cut, size) = decode_part(&bytes, &DecodeLimits::default(), part).unwrap();
                    assert_eq!((cut.width, cut.height, size), (17, 7, (W, H)));
                    // Level 1 is the mean of the 2 × 2 pixels that a level pixel covers.
                    let half = decode_level(&bytes, &DecodeLimits::default(), 1).unwrap();
                    assert_eq!((half.width, half.height), (W.div_ceil(2), H.div_ceil(2)));
                    if let (Samples::U8(s), Samples::U8(full)) = (&half.samples, &image.samples) {
                        let b = bands;
                        let at = |x: usize, y: usize, c: usize| u32::from(full[(y * W as usize + x) * b + c]);
                        let want = (at(0, 0, 0) + at(1, 0, 0) + at(0, 1, 0) + at(1, 1, 0) + 2) / 4;
                        assert_eq!(u32::from(s[0]), want);
                    }
                }
            }
        }
    }

    #[test]
    fn alpha_is_dropped_and_the_colour_kept() {
        for format in [Format::Png, Format::Tiff] {
            let v = values(4, 255);
            let bytes = encode(format, ChannelLayout::Rgba, &v, false);
            let image = decode(&bytes, &DecodeLimits::default()).unwrap();
            let rgb: Vec<u32> = v.chunks(4).flat_map(|p| p[..3].to_vec()).collect();
            assert_eq!(image.bands, 3);
            assert!(same(&image, &rgb), "{format:?}");
            assert_eq!(read_header(&bytes).unwrap().bands, 3);
        }
    }

    #[test]
    fn a_stated_depth_widens_the_samples_and_enters_the_key() {
        let v = values(1, 4095);
        let bytes = encode(Format::Tiff, ChannelLayout::Gray, &v, true);
        let limits = DecodeLimits::default();
        let twelve = DecodeSettings { bit_depth: Some(12) };
        let plain = decode(&bytes, &limits).unwrap();
        let wide = decode_with(&bytes, &limits, &twelve).unwrap();
        assert!(same(&plain, &v));
        let Samples::U16(w) = &wide.samples else { panic!("16-bit samples") };
        assert_eq!(w[0..3].iter().map(|&x| u32::from(x)).collect::<Vec<_>>(), {
            v[0..3].iter().map(|&x| (x * 65535 + 2047) / 4095).collect::<Vec<_>>()
        });
        assert_eq!(
            w.iter().copied().max(),
            v.iter().map(|&x| (x * 65535 + 2047) / 4095).max().map(|m| m as u16)
        );
        // The reduced decode widens the same way.
        assert!(decode_level_with(&bytes, &limits, 1, &twelve).is_ok());
        // The key: nothing for the default (so no key of a JPEG or of a file's own values
        // changes), the value otherwise.
        assert_eq!(DecodeSettings::default().key(), "");
        assert_eq!(twelve.key(), "bit_depth=12");

        // Disagreeing values are refused: a depth over the sample width, zero, a sample above
        // the stated depth, and a JPEG or an 8-bit file with another depth.
        for bits in [0u8, 17] {
            let r = decode_with(&bytes, &limits, &DecodeSettings { bit_depth: Some(bits) });
            assert!(matches!(r, Err(DecodeError::Disagree(_))), "{bits}: {r:?}");
        }
        let big = encode(Format::Tiff, ChannelLayout::Gray, &values(1, 65535), true);
        assert!(matches!(decode_with(&big, &limits, &twelve), Err(DecodeError::Disagree(_))));
        let eight = encode(Format::Png, ChannelLayout::Gray, &values(1, 255), false);
        assert!(matches!(decode_with(&eight, &limits, &twelve), Err(DecodeError::Disagree(_))));
        assert!(decode_with(&eight, &limits, &DecodeSettings { bit_depth: Some(8) }).is_ok());
        let jpeg = super::photo();
        assert!(matches!(decode_with(&jpeg, &limits, &twelve), Err(DecodeError::Disagree(_))));
        assert_eq!(DecodeError::Disagree(String::new()).code(), "image_decode_values_disagree");
    }

    #[test]
    fn a_png_that_states_its_significant_bits_is_not_widened_again() {
        // sBIT 12 in a 16-bit grey PNG: the samples are scaled to 16 bits already (PNG 1.2,
        // §11.3.5.2), so the file's own statement and a user value of 12 leave them as they are, and a
        // user value of 10 contradicts the file.
        let v = values(1, 65535);
        let mut bytes = encode(Format::Png, ChannelLayout::Gray, &v, true);
        let mut chunk = vec![0, 0, 0, 1];
        chunk.extend_from_slice(b"sBIT");
        chunk.push(12);
        let mut crc_input = b"sBIT".to_vec();
        crc_input.push(12);
        chunk.extend_from_slice(&crc32(&crc_input).to_be_bytes());
        bytes.splice(33..33, chunk);
        let limits = DecodeLimits::default();
        assert!(same(&decode(&bytes, &limits).unwrap(), &v));
        let same_as_file = decode_with(&bytes, &limits, &DecodeSettings { bit_depth: Some(12) }).unwrap();
        assert!(same(&same_as_file, &v));
        let r = decode_with(&bytes, &limits, &DecodeSettings { bit_depth: Some(10) });
        assert!(matches!(r, Err(DecodeError::Disagree(_))), "{r:?}");
    }

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = !0u32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 == 1 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
            }
        }
        !crc
    }

    #[test]
    fn hostile_png_and_tiff_give_typed_errors() {
        let limits = DecodeLimits::default();
        for format in [Format::Png, Format::Tiff] {
            let bytes = encode(format, ChannelLayout::Rgb, &values(3, 255), false);
            // Cuts: never a complete image, never a panic.
            for cut in [0, 5, 8, 12, 20, 30, bytes.len() / 2, bytes.len() * 3 / 4] {
                let r = decode(&bytes[..cut], &limits);
                assert!(
                    r.is_err(),
                    "{format:?} cut at {cut} of {} decoded as complete: {:?}",
                    bytes.len(),
                    r.map(|i| (i.width, i.height))
                );
            }
            // Flipped bytes: an error or an image, never a panic (each is typed by its code).
            for at in (0..bytes.len()).step_by(7) {
                let mut b = bytes.clone();
                b[at] ^= 0xA5;
                if let Err(e) = decode(&b, &limits) {
                    assert!(e.code().starts_with("image_"));
                }
            }
            // A limit is refused before the pixels are allocated.
            let tight = DecodeLimits { max_pixels: u64::from(W * H - 1), max_bytes: 1 << 40 };
            assert!(matches!(decode(&bytes, &tight), Err(DecodeError::TooLarge(_))), "{format:?}");
            let small = DecodeLimits { max_pixels: 1 << 30, max_bytes: 100 };
            assert!(matches!(decode(&bytes, &small), Err(DecodeError::TooLarge(_))), "{format:?}");
        }
        // Huge dimensions in a PNG header (with its CRC made right) and in a TIFF directory.
        let mut png = encode(Format::Png, ChannelLayout::Rgb, &values(3, 255), false);
        png[16..20].copy_from_slice(&0x7FFF_0000u32.to_be_bytes());
        png[20..24].copy_from_slice(&0x7FFF_0000u32.to_be_bytes());
        let crc = crc32(&png[12..29]);
        png[29..33].copy_from_slice(&crc.to_be_bytes());
        let r = decode(&png, &limits);
        assert!(matches!(r, Err(DecodeError::TooLarge(_) | DecodeError::Malformed(_))), "{r:?}");
        assert!(read_header(&png).is_err() || decode(&png, &limits).is_err());
        let mut tiff = encode(Format::Tiff, ChannelLayout::Rgb, &values(3, 255), false);
        let little = tiff.starts_with(b"II");
        // ImageWidth (256) and ImageLength (257) entries of the first directory: value field.
        let dir = u32::from_le_bytes(tiff[4..8].try_into().unwrap()) as usize;
        let (mut patched, mut at) = (0, dir + 2);
        let n = u16::from_le_bytes(tiff[dir..dir + 2].try_into().unwrap()) as usize;
        for _ in 0..n {
            let tag = u16::from_le_bytes(tiff[at..at + 2].try_into().unwrap());
            if tag == 256 || tag == 257 {
                tiff[at + 2..at + 4].copy_from_slice(&4u16.to_le_bytes());
                tiff[at + 8..at + 12].copy_from_slice(&0x7FFF_0000u32.to_le_bytes());
                patched += 1;
            }
            at += 12;
        }
        assert!(little && patched == 2);
        let r = decode(&tiff, &limits);
        assert!(matches!(r, Err(DecodeError::TooLarge(_) | DecodeError::Malformed(_))), "{r:?}");
    }
}
