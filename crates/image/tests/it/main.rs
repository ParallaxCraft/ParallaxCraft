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
    // A PNG is a format of the plan with no decoder yet: no supported format, as against a
    // supported format that fails (below).
    let png = read_header(b"\x89PNG\r\n\x1a\nrest").unwrap_err();
    assert!(png.is_unsupported_format() && png.code() == "image_format_not_read", "{png:?}");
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
