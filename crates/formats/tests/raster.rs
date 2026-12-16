//! Tier 0: the raster export against readers that we did not write (`png`, `tiff`,
//! `jpeg-decoder`) and against coordinates computed here from the grid and the export transform
//! (plans/fv/formats.md §7.2, "Each advertised writer"; test `format_roundtrips_against_independent_reader`).

use std::io::Cursor;

use parallaxcraft_formats::ExportError;
use parallaxcraft_formats::ExportTransform;
use parallaxcraft_formats::check::check_raster_set;
use parallaxcraft_formats::encode::{
    Group, RasterIds, StagedFile, Staging, StagingWriter, encode_group, encode_jpeg_rgba, encode_mask_png,
    encode_png_rgba, encode_raster_set, encode_tiff_rgba,
};
use parallaxcraft_formats::plan::{
    Background, BigTiff, DEFAULT_JPEG_QUALITY, FileFormat, FileRole, RasterFormat, RasterRequest,
    TiffCompression, TiffLayout, TiffOptions, classic_tiff_fits, plan_raster, possible_names, rows_per_strip,
};
use parallaxcraft_formats::raster::{Grid, MemoryRaster, PixelState};
use parallaxcraft_formats::resample::{copy_size, downscale};
use parallaxcraft_formats::stream::{PngAssembly, PngColour, PngRows, png_head};
use serde_json::Value;

const W: u32 = 13;
const H: u32 = 9;

/// An asymmetric pattern: every pixel has its own colour (so a half-pixel or a mirror shows), a
/// hole of no data, an observed area, and a filled area. Dark values are included.
fn pattern() -> MemoryRaster {
    let mut rgb = Vec::new();
    let mut state = Vec::new();
    for j in 0..H {
        for i in 0..W {
            rgb.extend_from_slice(&[(i * 19 + 1) as u8, (j * 27 + 3) as u8, ((i * 7 + j * 11) % 5) as u8]);
            let s = if (4..7).contains(&i) && (3..6).contains(&j) {
                PixelState::Empty
            } else if i + j > 14 {
                PixelState::Filled
            } else {
                PixelState::Observed
            };
            state.push(s as u8);
        }
    }
    // A rotated grid: the columns run along (cos, sin, 0) of 30 degrees, the rows along (sin, -cos, 0).
    let (c, s) = (0.866_025_403_784_438_6_f64, 0.5_f64);
    let grid = Grid {
        width: W,
        height: H,
        origin: [10.0, -4.0, 0.25],
        column_step: [0.1 * c, 0.1 * s, 0.0],
        row_step: [0.1 * s, -0.1 * c, 0.0],
    };
    MemoryRaster::new(grid, rgb, state).expect("a valid raster")
}

fn transform() -> ExportTransform {
    // A rotation of 90 degrees about z, a shift, and s = 1.
    ExportTransform {
        scale: 1.0,
        rotation: [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        shift: [100.0, 200.0, -3.0],
    }
}

fn ids() -> RasterIds {
    RasterIds { orthomosaic: "ortho-c0ffee".into(), surface: "surface-beef".into(), component: "c0".into() }
}

fn file<'a>(files: &'a [StagedFile], name: &str) -> &'a [u8] {
    &files.iter().find(|f| f.name == name).expect("file in the set").bytes
}

fn decode_png(bytes: &[u8]) -> (png::OutputInfo, Vec<u8>) {
    let mut reader = png::Decoder::new(Cursor::new(bytes)).read_info().expect("a PNG");
    let mut buf = vec![0; reader.output_buffer_size().expect("size")];
    let info = reader.next_frame(&mut buf).expect("frame");
    buf.truncate(info.buffer_size());
    (info, buf)
}

fn stage(request: &RasterRequest, source: &MemoryRaster) -> parallaxcraft_formats::encode::RasterExport {
    let plan = plan_raster(source.grid.width, source.grid.height, request).expect("plan");
    let set = encode_raster_set(source, &plan, request, &transform(), &ids()).expect("export");
    check_raster_set(&set.files, &plan).expect("the staged set passes its check");
    set
}

/// Where a model point lands in a raster, by the side file alone: solve
/// `x - origin = u · column_step + v · row_step` in the plane of the steps.
fn pixel_of(side: &Value, point: [f64; 3]) -> (i64, i64) {
    let vec3 = |k: &str| -> [f64; 3] {
        let a = side[k].as_array().expect("array");
        [a[0].as_f64().unwrap(), a[1].as_f64().unwrap(), a[2].as_f64().unwrap()]
    };
    let (o, a, b) = (vec3("origin"), vec3("column_step"), vec3("row_step"));
    let d = [point[0] - o[0], point[1] - o[1], point[2] - o[2]];
    let (aa, ab, bb) = (dot(a, a), dot(a, b), dot(b, b));
    let (da, db) = (dot(d, a), dot(d, b));
    let det = aa * bb - ab * ab;
    let u = (da * bb - db * ab) / det;
    let v = (db * aa - da * ab) / det;
    (u.floor() as i64, v.floor() as i64)
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The file-frame position of the centre of source pixel (i, j), by plain arithmetic here.
fn expected_centre(src: &MemoryRaster, i: u32, j: u32) -> [f64; 3] {
    let g = src.grid;
    let x: Vec<f64> = (0..3)
        .map(|k| g.origin[k] + (f64::from(i) + 0.5) * g.column_step[k] + (f64::from(j) + 0.5) * g.row_step[k])
        .collect();
    let t = transform();
    let mut out = [0.0; 3];
    for r in 0..3 {
        out[r] = t.rotation[r][0] * x[0] + t.rotation[r][1] * x[1] + t.rotation[r][2] * x[2] + t.shift[r];
    }
    out
}

#[test]
fn png_tiff_and_jpeg_open_in_independent_readers_and_the_side_file_places_points() {
    let src = pattern();
    for format in [RasterFormat::Png, RasterFormat::Tiff, RasterFormat::Jpeg] {
        let mut request = RasterRequest::new(format, "ortho");
        request.jpeg_quality = 100;
        let set = stage(&request, &src);
        let plan = plan_raster(W, H, &request).unwrap();
        let image = plan.file(FileRole::Image).unwrap();
        let bytes = file(&set.files, &image.name);

        // The mask file: observed, filled and no data apart, row by row.
        let (info, mask) = decode_png(file(&set.files, "ortho.mask.png"));
        assert_eq!((info.width, info.height, info.color_type), (W, H, png::ColorType::Grayscale));
        for (k, &s) in src.state.iter().enumerate() {
            let want = match PixelState::from_byte(s).unwrap() {
                PixelState::Empty => 0,
                PixelState::Filled => 128,
                PixelState::Observed => 255,
            };
            assert_eq!(mask[k], want, "mask pixel {k}");
        }

        // The image, by an independent reader.
        let rgba: Vec<u8> = match format {
            RasterFormat::Png => {
                let (info, buf) = decode_png(bytes);
                assert_eq!((info.width, info.height, info.color_type), (W, H, png::ColorType::Rgba));
                buf
            }
            RasterFormat::Tiff => {
                let mut d = tiff::decoder::Decoder::new(Cursor::new(bytes)).expect("a TIFF");
                assert_eq!(d.dimensions().unwrap(), (W, H));
                assert_eq!(d.colortype().unwrap(), tiff::ColorType::RGBA(8));
                match d.read_image().unwrap() {
                    tiff::decoder::DecodingResult::U8(v) => v,
                    other => panic!("not 8-bit: {:?}", std::mem::discriminant(&other)),
                }
            }
            RasterFormat::Jpeg => {
                let mut d = jpeg_decoder::Decoder::new(Cursor::new(bytes));
                let px = d.decode().expect("a JPEG");
                let info = d.info().unwrap();
                assert_eq!((u32::from(info.width), u32::from(info.height)), (W, H));
                // JPEG has no alpha: add it from the mask file, the only place of validity.
                px.chunks(3)
                    .enumerate()
                    .flat_map(|(k, c)| [c[0], c[1], c[2], if mask[k] == 0 { 0 } else { 255 }])
                    .collect()
            }
        };
        let tol = if format == RasterFormat::Jpeg { 12 } else { 0 };
        for k in 0..(W * H) as usize {
            let valid = src.state[k] != 0;
            assert_eq!(rgba[k * 4 + 3] != 0, valid, "{format:?} validity of pixel {k}");
            if valid {
                for c in 0..3 {
                    let d = (i32::from(rgba[k * 4 + c]) - i32::from(src.rgb[k * 3 + c])).abs();
                    assert!(d <= tol, "{format:?} pixel {k} channel {c}: {d} > {tol}");
                }
            } else if format != RasterFormat::Jpeg {
                assert_eq!(&rgba[k * 4..k * 4 + 3], &[0, 0, 0], "the colour under no data is the background");
            }
        }

        // The side file places a known model point on its pixel, with the expected coordinates
        // computed here from the grid and the transform, never read from the side file.
        let side: Value = serde_json::from_slice(file(&set.files, "ortho.grid.json")).unwrap();
        assert_eq!(side["frame"]["status"], "scale_not_known");
        assert_eq!(side["frame"]["crs"], Value::Null);
        for (i, j) in [(0, 0), (12, 0), (0, 8), (12, 8), (5, 4), (9, 2)] {
            assert_eq!(
                pixel_of(&side, expected_centre(&src, i, j)),
                (i64::from(i), i64::from(j)),
                "{format:?} ({i}, {j})"
            );
        }
    }
}

/// A raster of `w × h` pixels with the colours and states of [`pattern`]'s rule, on an
/// axis-aligned grid.
fn sized(w: u32, h: u32) -> MemoryRaster {
    let mut rgb = Vec::new();
    let mut state = Vec::new();
    for j in 0..h {
        for i in 0..w {
            rgb.extend_from_slice(&[(i * 19 + 1) as u8, (j * 27 + 3) as u8, ((i * 7 + j * 11) % 5) as u8]);
            state.push(if (i + 2 * j) % 7 == 0 {
                0
            } else if i > j {
                1
            } else {
                2
            });
        }
    }
    let grid = Grid {
        width: w,
        height: h,
        origin: [1.0, 2.0, 0.5],
        column_step: [0.5, 0.0, 0.0],
        row_step: [0.0, -0.5, 0.0],
    };
    MemoryRaster::new(grid, rgb, state).expect("a valid raster")
}

/// The whole RGBA and mask of a source as an export writes them (alpha 0 and the background
/// colour where there is no data).
fn whole(src: &MemoryRaster, background: u8) -> (Vec<u8>, Vec<u8>) {
    let (mut rgba, mut mask) = (Vec::new(), Vec::new());
    for (rgb, &s) in src.rgb.as_chunks::<3>().0.iter().zip(&src.state) {
        let (px, m) = match s {
            2 => ([rgb[0], rgb[1], rgb[2], 255], parallaxcraft_formats::MASK_OBSERVED),
            1 => ([rgb[0], rgb[1], rgb[2], 255], parallaxcraft_formats::MASK_FILLED),
            _ => ([background, background, background, 0], parallaxcraft_formats::MASK_NO_DATA),
        };
        rgba.extend_from_slice(&px);
        mask.push(m);
    }
    (rgba, mask)
}

/// The bounded encoders (pxc-xbq1: rows in blocks, the files assembled from parts) give the bytes
/// of the whole-image encoders, for every image format and TIFF setting and for the mask: a raster
/// that fits in memory keeps its file. The raster spans several blocks of rows and tiles, and
/// strips that cut the blocks.
#[test]
fn bounded_files_are_the_bytes_of_the_whole_image_encoders() {
    let (w, h) = (300, 1000);
    let src = sized(w, h);
    let (rgba, mask) = whole(&src, 0);
    let q = DEFAULT_JPEG_QUALITY;
    let mut cases = vec![
        (RasterRequest::new(RasterFormat::Png, "o"), "o.png", encode_png_rgba(w, h, &rgba).unwrap()),
        (RasterRequest::new(RasterFormat::Jpeg, "o"), "o.jpg", encode_jpeg_rgba(w, h, &rgba, q).unwrap()),
    ];
    for compression in
        [TiffCompression::None, TiffCompression::Lzw, TiffCompression::Deflate, TiffCompression::Jpeg]
    {
        for layout in [TiffLayout::Tiled, TiffLayout::Strips] {
            for bigtiff in [BigTiff::Auto, BigTiff::On] {
                let options = TiffOptions { compression, layout, bigtiff };
                let mut request = RasterRequest::new(RasterFormat::Tiff, "o");
                request.tiff = options;
                let expected = encode_tiff_rgba(w, h, &rgba, bigtiff == BigTiff::On, options, q).unwrap();
                cases.push((request, "o.tif", expected));
            }
        }
    }
    let expected_mask = encode_mask_png(w, h, &mask).unwrap();
    for (request, name, expected) in cases {
        let set = stage(&request, &src);
        assert!(file(&set.files, name) == expected.as_slice(), "{:?} {:?}", request.format, request.tiff);
        assert!(file(&set.files, "o.mask.png") == expected_mask.as_slice(), "the mask");
    }
    // The JPEG row coder (pxc-mj0z): restart bands of 3 MCU rows cut the blocks of 256 rows, and
    // the last MCU row is short.
    let (w, h) = (37, 1541);
    let src = sized(w, h);
    let (rgba, _) = whole(&src, 0);
    let set = stage(&RasterRequest::new(RasterFormat::Jpeg, "o"), &src);
    assert!(file(&set.files, "o.jpg") == encode_jpeg_rgba(w, h, &rgba, q).unwrap().as_slice(), "JPEG bands");
}

/// The smaller copy made in strips while the export reads its blocks (pxc-mj0z) is the copy made
/// whole, pixel for pixel and state for state: a seam between two strips would show in the image or
/// in the mask that keeps observed and filled apart. The copy spans several strips of 256 rows.
#[test]
fn the_copy_in_strips_is_the_whole_copy() {
    let src = sized(90, 1400);
    let (cw, ch) = copy_size(90, 1400, 513).unwrap();
    let whole_copy = downscale(&src, cw, ch, 0).unwrap();
    let (rgba, mask) = whole(&whole_copy, 0);
    for (format, name, expected) in [
        (RasterFormat::Png, "o.small.png", encode_png_rgba(cw, ch, &rgba).unwrap()),
        (RasterFormat::Jpeg, "o.small.jpg", encode_jpeg_rgba(cw, ch, &rgba, DEFAULT_JPEG_QUALITY).unwrap()),
    ] {
        let mut request = RasterRequest::new(format, "o");
        request.copy_long_side = Some(513);
        let set = stage(&request, &src);
        assert_eq!((set.result.copy_width, set.result.copy_height), (Some(cw), Some(ch)));
        assert!(file(&set.files, name) == expected.as_slice(), "{format:?}: the copy image");
        assert!(
            file(&set.files, "o.small.mask.png") == encode_mask_png(cw, ch, &mask).unwrap().as_slice(),
            "{format:?}: the copy mask"
        );
    }
}

/// The declared memory of an export (pxc-mj0z, platform §3.10 rule 6) stays below a tenth of the
/// raster's RGBA for every format with a large copy: catches a whole image, a whole copy or a
/// whole encoded file in the plan.
#[test]
fn the_declared_memory_of_a_large_export_is_a_tenth_of_its_raster() {
    let side = 64_000u32;
    let raster = u64::from(side) * u64::from(side) * 4;
    for format in [RasterFormat::Png, RasterFormat::Jpeg, RasterFormat::Tiff] {
        let mut request = RasterRequest::new(format, "o");
        request.copy_long_side = Some(side / 2);
        let plan = plan_raster(side, side, &request).unwrap();
        assert!(plan.memory_bytes * 10 < raster, "{format:?}: {} declared", plan.memory_bytes);
    }
}

/// A PNG whose fast coding is larger than the stored form is stored, as the PNG encoder does
/// (pxc-xbq1): the row coder says so and its stored form, framed, gives the encoder's bytes, in
/// stored blocks of 65,535 bytes.
#[test]
fn a_png_that_does_not_compress_is_stored_as_the_encoder_stores_it() {
    let (w, h) = (300u32, 300u32);
    let mut x = 0x2545_f491_4f6c_dd1du64;
    let noise: Vec<u8> = (0..w * h)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 32) as u8
        })
        .collect();
    let expected = encode_mask_png(w, h, &noise).unwrap();
    let code = |mut png: PngRows<Vec<u8>>| {
        noise.chunks(w as usize).for_each(|r| png.push(r).unwrap());
        png.finish().unwrap()
    };
    let (_, run) = code(PngRows::new(Vec::new(), w, h, PngColour::Grey).unwrap());
    assert!(run.stored, "noise does not compress");
    let (part, run) = code(PngRows::stored(Vec::new(), w, h, PngColour::Grey).unwrap());
    let mut out = png_head(w, h, PngColour::Grey);
    let mut idat = PngAssembly::new(&mut out, run.zlib);
    part.chunks(1000).for_each(|p| idat.push(p).unwrap());
    idat.finish().unwrap();
    assert!(out == expected, "{} bytes, the encoder's {}", out.len(), expected.len());
}

/// Every TIFF compression and layout, and BigTIFF on request, opens in an independent reader with
/// the exact pixels and the planned tags; the raster spans several tiles and several strips.
#[test]
fn every_tiff_setting_opens_in_an_independent_reader_with_the_exact_pixels() {
    let (w, h) = (300, 1000);
    assert!(h > rows_per_strip(w, h, TiffCompression::None), "more than one strip");
    let src = sized(w, h);
    for compression in [TiffCompression::None, TiffCompression::Lzw, TiffCompression::Deflate] {
        for layout in [TiffLayout::Auto, TiffLayout::Tiled, TiffLayout::Strips] {
            for bigtiff in [BigTiff::Auto, BigTiff::On] {
                let mut request = RasterRequest::new(RasterFormat::Tiff, "o");
                request.tiff = TiffOptions { compression, layout, bigtiff };
                let set = stage(&request, &src);
                let bytes = file(&set.files, "o.tif");
                let mut d = tiff::decoder::Decoder::new(Cursor::new(bytes)).expect("a TIFF");
                assert_eq!(d.dimensions().unwrap(), (w, h));
                let tag = |d: &mut tiff::decoder::Decoder<_>, t| d.get_tag_u32(t).unwrap();
                assert_eq!(tag(&mut d, tiff::tags::Tag::Compression), u32::from(compression.tag()));
                let tiled = d.find_tag(tiff::tags::Tag::TileWidth).unwrap().is_some();
                assert_eq!(tiled, layout != TiffLayout::Strips, "{layout:?}");
                let rgba = match d.read_image().unwrap() {
                    tiff::decoder::DecodingResult::U8(v) => v,
                    _ => Vec::new(),
                };
                assert_eq!(rgba.len(), (w * h * 4) as usize, "8-bit RGBA");
                for k in 0..(w * h) as usize {
                    let valid = src.state[k] != 0;
                    assert_eq!(rgba[k * 4 + 3] != 0, valid, "{:?} validity of pixel {k}", request.tiff);
                    if valid {
                        assert_eq!(
                            &rgba[k * 4..k * 4 + 3],
                            &src.rgb[k * 3..k * 3 + 3],
                            "{:?} pixel {k}",
                            request.tiff
                        );
                    }
                }
                // The header says BigTIFF (version 43) exactly when asked; auto is classic here.
                assert_eq!(bytes[2] == 43, bigtiff == BigTiff::On, "{:?}", request.tiff);
                let compressed = compression != TiffCompression::None;
                if compressed && layout == TiffLayout::Strips && bigtiff == BigTiff::Auto {
                    let plain_len = 300 * 1000 * 4;
                    assert!(bytes.len() < plain_len, "{compression:?} makes the pattern smaller");
                }
            }
        }
    }
}

/// A JPEG-coded TIFF (TIFF Technote 2), tiled and in strips, opens in an independent reader: YCbCr
/// without alpha, the valid pixels within the JPEG error of the source (the states are in the mask
/// file, checked with the other formats), and the JPEG quality reaches the coder.
#[test]
fn a_jpeg_coded_tiff_opens_in_an_independent_reader_in_tiles_and_strips() {
    let (w, h) = (300, 1000);
    assert!(h > rows_per_strip(w, h, TiffCompression::Jpeg), "more than one strip");
    let src = sized(w, h);
    for layout in [TiffLayout::Tiled, TiffLayout::Strips] {
        let mut sizes = Vec::new();
        for quality in [100, 20] {
            let mut request = RasterRequest::new(RasterFormat::Tiff, "o");
            request.tiff =
                TiffOptions { compression: TiffCompression::Jpeg, layout, ..TiffOptions::default() };
            request.jpeg_quality = quality;
            let set = stage(&request, &src);
            let bytes = file(&set.files, "o.tif");
            sizes.push(bytes.len());
            let mut d = tiff::decoder::Decoder::new(Cursor::new(bytes)).expect("a TIFF");
            assert_eq!(d.dimensions().unwrap(), (w, h));
            assert_eq!(d.colortype().unwrap(), tiff::ColorType::YCbCr(8), "{layout:?}: no alpha sample");
            assert_eq!(d.get_tag_u32(tiff::tags::Tag::Compression).unwrap(), 7);
            assert_eq!(
                d.find_tag(tiff::tags::Tag::TileWidth).unwrap().is_some(),
                layout == TiffLayout::Tiled
            );
            if quality != 100 {
                continue;
            }
            let ycc = match d.read_image().unwrap() {
                tiff::decoder::DecodingResult::U8(v) => v,
                other => panic!("not 8-bit: {:?}", std::mem::discriminant(&other)),
            };
            assert_eq!(ycc.len(), (w * h * 3) as usize);
            // JFIF YCbCr to RGB (T.871), full range, the colour space of ReferenceBlackWhite.
            let (mut worst, mut sum, mut n) = (0i32, 0i64, 0i64);
            for k in 0..(w * h) as usize {
                if src.state[k] == 0 {
                    continue;
                }
                let (y, cb, cr) = (
                    f64::from(ycc[k * 3]),
                    f64::from(ycc[k * 3 + 1]) - 128.0,
                    f64::from(ycc[k * 3 + 2]) - 128.0,
                );
                let rgb = [y + 1.402 * cr, y - 0.344_136 * cb - 0.714_136 * cr, y + 1.772 * cb];
                for c in 0..3 {
                    let d = (rgb[c].round().clamp(0.0, 255.0) as i32 - i32::from(src.rgb[k * 3 + c])).abs();
                    worst = worst.max(d);
                    sum += i64::from(d);
                    n += 1;
                }
            }
            let mean = sum as f64 / n as f64;
            assert!(worst <= 8 && mean < 1.0, "{layout:?}: worst {worst}, mean {mean}");
        }
        assert!(sizes[1] < sizes[0], "{layout:?}: the JPEG quality reaches the coder: {sizes:?}");
    }
    // The quality is checked for the JPEG-coded TIFF, and a strip wider than a JPEG stream can be
    // is refused before any encoding.
    let mut request = RasterRequest::new(RasterFormat::Tiff, "o");
    request.tiff.compression = TiffCompression::Jpeg;
    request.jpeg_quality = 0;
    assert!(matches!(plan_raster(10, 7, &request), Err(ExportError::Refused(_))));
    request.jpeg_quality = 90;
    request.tiff.layout = TiffLayout::Strips;
    assert!(matches!(plan_raster(65_501, 1, &request), Err(ExportError::Refused(_))));
    request.tiff.layout = TiffLayout::Auto;
    assert!(plan_raster(65_501, 1, &request).is_ok(), "tiles hold any width");
}

/// The world file holds the column and row steps and the centre of the first pixel in the file
/// frame, so a standard reader places each pixel centre where the side file does; a raster plane
/// that is not parallel to the XY plane gets no world file but a refusal.
#[test]
fn the_world_file_places_pixel_centres_and_a_tilted_plane_is_refused() {
    let src = pattern();
    for format in [RasterFormat::Png, RasterFormat::Jpeg, RasterFormat::Tiff] {
        let mut request = RasterRequest::new(format, "ortho");
        request.world_file = true;
        request.copy_long_side = Some(5);
        let set = stage(&request, &src);
        let ext = match format {
            RasterFormat::Png => "pgw",
            RasterFormat::Jpeg => "jgw",
            RasterFormat::Tiff => "tfw",
        };
        assert!(possible_names(&request).unwrap().contains(&format!("ortho.{ext}")));
        for (prefix, side_name, scale) in
            [("ortho", "ortho.grid.json", 1.0), ("ortho.small", "ortho.small.grid.json", 13.0 / 5.0)]
        {
            let text = std::str::from_utf8(file(&set.files, &format!("{prefix}.{ext}"))).unwrap().to_string();
            let v: Vec<f64> = text.lines().map(|l| l.parse().unwrap()).collect();
            assert_eq!(v.len(), 6, "{text}");
            let side: Value = serde_json::from_slice(file(&set.files, side_name)).unwrap();
            assert_eq!(side["world_file"]["file"], format!("{prefix}.{ext}"));
            // x = A·i + B·j + C, y = D·i + E·j + F with the lines A, D, B, E, C, F at the centre of
            // pixel (i, j); for the main image, the expected centre is computed here.
            if scale == 1.0 {
                for (i, j) in [(0u32, 0u32), (12, 0), (0, 8), (5, 4)] {
                    let want = expected_centre(&src, i, j);
                    let (fi, fj) = (f64::from(i), f64::from(j));
                    let x = v[0] * fi + v[2] * fj + v[4];
                    let y = v[1] * fi + v[3] * fj + v[5];
                    assert!(
                        (x - want[0]).abs() < 1e-9 && (y - want[1]).abs() < 1e-9,
                        "{format:?} ({i}, {j})"
                    );
                }
            }
        }
    }
    // A tilted plane: the row step leaves the XY plane, so the world file is refused, with the
    // full grid still in the side file of an export without one.
    let mut tilted = pattern();
    tilted.grid.row_step[2] = 0.01;
    let mut request = RasterRequest::new(RasterFormat::Png, "o");
    request.world_file = true;
    let plan = plan_raster(W, H, &request).unwrap();
    let err = encode_raster_set(&tilted, &plan, &request, &transform(), &ids()).unwrap_err();
    assert!(matches!(&err, ExportError::Refused(m) if m.contains("parallel")), "{err:?}");
    request.world_file = false;
    stage(&request, &tilted);
}

#[test]
fn the_smaller_copy_keeps_extent_states_and_the_side_file_places_points() {
    let src = pattern();
    let mut request = RasterRequest::new(RasterFormat::Png, "ortho");
    request.copy_long_side = Some(5);
    let set = stage(&request, &src);
    // The size rule: long side 5, the other side truncated (9 · 5 / 13 = 3.46 → 3).
    assert_eq!(copy_size(W, H, 5).unwrap(), (5, 3));
    assert_eq!((set.result.copy_width, set.result.copy_height), (Some(5), Some(3)));
    let (info, rgba) = decode_png(file(&set.files, "ortho.small.png"));
    assert_eq!((info.width, info.height), (5, 3));
    let (minfo, mask) = decode_png(file(&set.files, "ortho.small.mask.png"));
    assert_eq!((minfo.width, minfo.height), (5, 3));

    let main: Value = serde_json::from_slice(file(&set.files, "ortho.grid.json")).unwrap();
    let small: Value = serde_json::from_slice(file(&set.files, "ortho.small.grid.json")).unwrap();
    // Same outer extent: the far corner of the copy is the far corner of the source.
    let corner = |side: &Value, w: f64, h: f64| -> Vec<f64> {
        (0..3)
            .map(|k| {
                let g = |n: &str| side[n][k].as_f64().unwrap();
                g("origin") + w * g("column_step") + h * g("row_step")
            })
            .collect()
    };
    let (a, b) = (corner(&main, 13.0, 9.0), corner(&small, 5.0, 3.0));
    for k in 0..3 {
        assert!((a[k] - b[k]).abs() < 1e-9, "extent differs on axis {k}: {} vs {}", a[k], b[k]);
    }
    // The steps come from the real integer size, so a point still lands on its pixel in the copy.
    for (i, j) in [(0u32, 0u32), (12, 8), (6, 4), (10, 1)] {
        let (ci, cj) = pixel_of(&small, expected_centre(&src, i, j));
        assert_eq!(
            (ci, cj),
            (
                ((f64::from(i) + 0.5) * 5.0 / 13.0).floor() as i64,
                ((f64::from(j) + 0.5) * 3.0 / 9.0).floor() as i64
            ),
            "copy pixel of ({i}, {j})"
        );
    }
    // No background in valid pixels: every copy pixel that has a mask value has a colour that is
    // not the background of black unless a contributor is that dark; the copy pixel (4, 2) is
    // a corner pixel of the source, filled, with a colour from the pattern.
    for k in 0..15 {
        if mask[k] != 0 {
            assert_eq!(rgba[k * 4 + 3], 255);
        } else {
            assert_eq!(rgba[k * 4 + 3], 0);
        }
    }
    // A filled contributor makes the copy pixel filled, and a filled pixel never becomes observed:
    // the copy has at least one filled pixel (the source has filled pixels in its corner), and a
    // pixel is observed (255) only when its whole footprint is.
    let copy = downscale(&src, 5, 3, 0).unwrap();
    for (k, &m) in mask.iter().enumerate() {
        assert_eq!(
            m,
            match copy.state[k] {
                0 => 0,
                1 => 128,
                _ => 255,
            }
        );
    }
    let (ratio_x, ratio_y) = (13.0 / 5.0, 9.0 / 3.0);
    for cj in 0..3u32 {
        for ci in 0..5u32 {
            let (x0, x1) = (f64::from(ci) * ratio_x, f64::from(ci + 1) * ratio_x);
            let (y0, y1) = (f64::from(cj) * ratio_y, f64::from(cj + 1) * ratio_y);
            let mut any_filled = false;
            let mut any_valid = false;
            for j in 0..H {
                for i in 0..W {
                    let overlaps = f64::from(i + 1) > x0 + 1e-9
                        && f64::from(i) < x1 - 1e-9
                        && f64::from(j + 1) > y0 + 1e-9
                        && f64::from(j) < y1 - 1e-9;
                    if overlaps {
                        let s = src.state[(j * W + i) as usize];
                        any_valid |= s != 0;
                        any_filled |= s == 1;
                    }
                }
            }
            let want = if !any_valid {
                0
            } else if any_filled {
                1
            } else {
                2
            };
            assert_eq!(copy.state[(cj * 5 + ci) as usize], want, "state of copy pixel ({ci}, {cj})");
        }
    }
}

#[test]
fn the_copy_filter_works_in_linear_light_over_valid_pixels_only() {
    // Black and white side by side: the mean in linear light is 0.5, which is sRGB 188 (187.5).
    let grid = Grid {
        width: 2,
        height: 1,
        origin: [0.0; 3],
        column_step: [1.0, 0.0, 0.0],
        row_step: [0.0, -1.0, 0.0],
    };
    let bw = MemoryRaster::new(grid, vec![0, 0, 0, 255, 255, 255], vec![2, 2]).unwrap();
    let one = downscale(&bw, 1, 1, 0).unwrap();
    assert!((187..=188).contains(&one.rgb[0]), "linear-light mean of black and white: {}", one.rgb[0]);
    // A white background next to valid black: the empty pixel contributes nothing, so the valid
    // pixel keeps its colour in the copy (the background never bleeds in).
    let half = MemoryRaster::new(grid, vec![0, 0, 0, 255, 255, 255], vec![2, 0]).unwrap();
    let one = downscale(&half, 1, 1, 255).unwrap();
    assert_eq!((&one.rgb[..], &one.state[..]), (&[0u8, 0, 0][..], &[2u8][..]));
    // No valid contributor: the pixel is empty and has the background colour.
    let none = MemoryRaster::new(grid, vec![9; 6], vec![0, 0]).unwrap();
    let one = downscale(&none, 1, 1, 255).unwrap();
    assert_eq!((&one.rgb[..], &one.state[..]), (&[255u8, 255, 255][..], &[0u8][..]));
}

#[test]
fn copy_size_rule_and_the_refusals() {
    assert_eq!(copy_size(100, 40, 50).unwrap(), (50, 20));
    assert_eq!(copy_size(40, 100, 50).unwrap(), (20, 50));
    assert_eq!(copy_size(100, 1, 10).unwrap(), (10, 1), "at least 1");
    assert_eq!(copy_size(10, 7, 99).unwrap(), (10, 7), "never larger than the source");
    assert!(matches!(copy_size(10, 7, 0), Err(ExportError::Refused(_))), "L = 0 is refused");
    let mut request = RasterRequest::new(RasterFormat::Png, "o");
    request.copy_long_side = Some(0);
    assert!(matches!(plan_raster(10, 7, &request), Err(ExportError::Refused(_))));
    let mut jpeg = RasterRequest::new(RasterFormat::Jpeg, "o");
    jpeg.jpeg_quality = 0;
    assert!(matches!(plan_raster(10, 7, &jpeg), Err(ExportError::Refused(_))));
    assert!(matches!(
        plan_raster(10, 7, &RasterRequest::new(RasterFormat::Png, "../x")),
        Err(ExportError::Refused(_))
    ));
}

#[test]
fn the_tiff_fallback_and_the_classic_or_bigtiff_choice_follow_from_the_size_alone() {
    let jpeg = RasterRequest::new(RasterFormat::Jpeg, "o");
    // At the limit: still JPEG, with its own mask file in the same set.
    let at = plan_raster(65_500, 8, &jpeg).unwrap();
    assert_eq!(at.file(FileRole::Image).unwrap().format, FileFormat::Jpeg);
    assert!(at.file(FileRole::Mask).is_some(), "a JPEG export always has its own mask file");
    // One pixel above: a tiled TIFF with a .tif name and a warning; classic when the bound fits.
    let above = plan_raster(65_501, 8, &jpeg).unwrap();
    assert_eq!(above.file(FileRole::Image).unwrap().name, "o.tif");
    assert_eq!(above.file(FileRole::Image).unwrap().format, FileFormat::Tiff);
    assert!(above.warnings.iter().any(|w| w.contains("JPEG limit")));
    // A raster whose conservative bound passes 32 bits: BigTIFF, from the size alone.
    let huge = plan_raster(70_000, 70_000, &jpeg).unwrap();
    assert_eq!(huge.file(FileRole::Image).unwrap().format, FileFormat::BigTiff);
    assert_eq!(
        plan_raster(60_000, 60_000, &RasterRequest::new(RasterFormat::Tiff, "o")).unwrap().files[0].format,
        FileFormat::BigTiff
    );
    // 32 768 × 32 768 pixels × 4 bytes is exactly 4 GiB of data: with the tables it does not fit
    // 32 bits. 32 000 × 32 000 does, and the bound counts the padding of the last tiles.
    let plain = TiffOptions::default();
    assert!(!classic_tiff_fits(32_768, 32_768, plain).unwrap());
    assert!(classic_tiff_fits(32_000, 32_000, plain).unwrap());
    assert!(
        !classic_tiff_fits(32_700, 32_700, plain).unwrap(),
        "the padding of the edge tiles is in the bound"
    );
    assert!(classic_tiff_fits(10, 10, plain).unwrap());
    // The largest expansion of the compression is in the bound: a size that fits uncompressed
    // is BigTIFF with LZW or Deflate; strips have no padding, so they fit where tiles do not.
    for compression in [TiffCompression::Lzw, TiffCompression::Deflate] {
        assert!(!classic_tiff_fits(32_000, 32_000, TiffOptions { compression, ..plain }).unwrap());
    }
    let strips = TiffOptions { layout: TiffLayout::Strips, ..plain };
    assert!(classic_tiff_fits(32_700, 32_700, strips).unwrap());
    // BigTIFF on request, at any size.
    let mut big = RasterRequest::new(RasterFormat::Tiff, "o");
    big.tiff.bigtiff = BigTiff::On;
    assert_eq!(plan_raster(10, 10, &big).unwrap().files[0].format, FileFormat::BigTiff);
    // The destination check knows the fallback name before the run.
    let names = possible_names(&RasterRequest { copy_long_side: Some(100), ..jpeg }).unwrap();
    for n in [
        "o.jpg",
        "o.tif",
        "o.mask.png",
        "o.grid.json",
        "o.small.jpg",
        "o.small.tif",
        "o.small.mask.png",
        "o.small.grid.json",
    ] {
        assert!(names.iter().any(|x| x == n), "{n} is a possible name");
    }
}

#[test]
fn a_raster_with_no_valid_pixel_publishes_nothing_and_two_runs_give_equal_bytes() {
    let src = pattern();
    let none = MemoryRaster::new(src.grid, src.rgb.clone(), vec![0; src.state.len()]).unwrap();
    let request = RasterRequest::new(RasterFormat::Png, "o");
    let plan = plan_raster(W, H, &request).unwrap();
    let err = encode_raster_set(&none, &plan, &request, &transform(), &ids()).unwrap_err();
    assert!(matches!(err, ExportError::CheckFailed(m) if m.contains("no_valid_solution")));

    let mut request = RasterRequest::new(RasterFormat::Jpeg, "o");
    request.copy_long_side = Some(6);
    request.background = Background::White;
    let (a, b) = (stage(&request, &src), stage(&request, &src));
    assert_eq!(a.files, b.files, "the whole output set is byte-reproducible (D24)");
}

/// Staged files on disk, for a raster larger than the memory of the test.
struct DiskStaging {
    dir: tempfile::TempDir,
    next: std::sync::atomic::AtomicU64,
}

struct DiskFile(std::io::BufWriter<std::fs::File>, u64);

impl std::io::Write for DiskFile {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.0.flush()
    }
}

impl StagingWriter for DiskFile {
    fn finish(mut self: Box<Self>) -> std::io::Result<parallaxcraft_types::ContentHash> {
        std::io::Write::flush(&mut self.0)?;
        let mut name = [0u8; 32];
        name[..8].copy_from_slice(&self.1.to_le_bytes());
        Ok(parallaxcraft_types::ContentHash::from_bytes(name))
    }
}

impl DiskStaging {
    fn path(&self, name: &parallaxcraft_types::ContentHash) -> std::path::PathBuf {
        let n = u64::from_le_bytes(name.as_bytes()[..8].try_into().unwrap());
        self.dir.path().join(n.to_string())
    }
}

impl Staging for DiskStaging {
    fn create(&self) -> std::io::Result<Box<dyn StagingWriter + '_>> {
        let n = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let file = std::fs::File::create(self.dir.path().join(n.to_string()))?;
        Ok(Box::new(DiskFile(std::io::BufWriter::with_capacity(1 << 20, file), n)))
    }

    fn read(
        &self,
        name: &parallaxcraft_types::ContentHash,
        part: &mut dyn FnMut(&[u8]) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        let mut file = std::fs::File::open(self.path(name))?;
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = std::io::Read::read(&mut file, &mut buf)?;
            if n == 0 {
                return Ok(());
            }
            part(&buf[..n])?;
        }
    }
}

/// A raster made row by row from a rule: a smooth pattern with holes and filled bands.
struct PatternRaster(Grid);

impl parallaxcraft_formats::raster::RasterSource for PatternRaster {
    fn grid(&self) -> Grid {
        self.0
    }

    fn read_rows(&self, y0: u32, rows: u32) -> Result<parallaxcraft_formats::raster::RowBlock, ExportError> {
        let w = self.0.width;
        let mut block = parallaxcraft_formats::raster::RowBlock {
            width: w,
            rows,
            rgb: Vec::with_capacity(w as usize * rows as usize * 3),
            state: Vec::with_capacity(w as usize * rows as usize),
        };
        for y in y0..y0 + rows {
            for x in 0..w {
                let state = if (x / 97 + y / 89) % 11 == 0 {
                    0
                } else if (x / 300) % 7 == 3 {
                    1
                } else {
                    2
                };
                let rgb =
                    if state == 0 { [0; 3] } else { [(x / 16) as u8, (y / 16) as u8, ((x ^ y) & 15) as u8] };
                block.rgb.extend_from_slice(&rgb);
                block.state.push(state);
            }
        }
        Ok(block)
    }
}

/// The high-water mark of this process's resident memory, reset by `reset` (Linux).
fn process_peak(reset: bool) -> u64 {
    if reset {
        std::fs::write("/proc/self/clear_refs", "5").expect("the peak can be reset");
    }
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with("VmHWM:")).expect("VmHWM");
    line.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() << 10
}

/// Tier 1 (pxc-xbq1, pxc-mj0z, plans/fv/formats.md §7.2 "Bounded memory"): a raster of 40,000 ×
/// 40,000 pixels encodes as PNG with its smaller copy, as a tiled Deflate BigTIFF, and as JPEG
/// with a copy of half its side, each under 2 GiB and under the memory its plan declares; the
/// staged set passes its check on the views of its files. About 30 GB of disk; run in release
/// (`PXC_SCALE_SIDE` for a smaller trial). The peak is the encoder's working set: the test runs
/// itself again with a fixed mmap threshold, because glibc otherwise keeps the large blocks that
/// the reading threads freed in their arenas (pxc-rrh5 owns that retention; with the default
/// threshold the PNG with its copy peaked at 679 MB here, its working set at 230 MB).
#[test]
#[ignore = "tier 1: 40,000 × 40,000 pixels, ~30 GB of disk, release build"]
fn a_raster_of_40000_by_40000_pixels_encodes_under_2_gib_and_its_plan() {
    const TUNABLE: &str = "glibc.malloc.mmap_threshold=1048576";
    if std::env::var("GLIBC_TUNABLES").ok().as_deref() != Some(TUNABLE) {
        let name = "a_raster_of_40000_by_40000_pixels_encodes_under_2_gib_and_its_plan";
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--ignored", "--nocapture"])
            .env("GLIBC_TUNABLES", TUNABLE)
            .status()
            .unwrap();
        assert!(status.success(), "the run with a fixed mmap threshold failed");
        return;
    }
    let side: u32 = std::env::var("PXC_SCALE_SIDE").ok().and_then(|v| v.parse().ok()).unwrap_or(40_000);
    let grid = Grid {
        width: side,
        height: side,
        origin: [1.0, 2.0, 0.5],
        column_step: [0.5, 0.0, 0.0],
        row_step: [0.0, -0.5, 0.0],
    };
    let source = PatternRaster(grid);
    let mut png = RasterRequest::new(RasterFormat::Png, "o");
    png.copy_long_side = Some(4000.min(side / 2));
    let mut tiff = RasterRequest::new(RasterFormat::Tiff, "o");
    tiff.tiff = TiffOptions {
        compression: TiffCompression::Deflate,
        layout: TiffLayout::Tiled,
        bigtiff: BigTiff::Auto,
    };
    let mut jpeg = RasterRequest::new(RasterFormat::Jpeg, "o");
    jpeg.copy_long_side = Some(side / 2);
    for request in [png, tiff, jpeg] {
        let plan = plan_raster(side, side, &request).expect("plan");
        let staging = DiskStaging { dir: tempfile::tempdir().unwrap(), next: 0.into() };
        let (started, before) = (std::time::Instant::now(), process_peak(true));
        let mut files = Vec::new();
        for group in if plan.copy.is_some() { vec![Group::Main, Group::Copy] } else { vec![Group::Main] } {
            let group_start = std::time::Instant::now();
            files.extend(
                encode_group(&source, &plan, &request, &transform(), &ids(), group, &staging).unwrap().files,
            );
            eprintln!("  {group:?}: peak {} so far, {:?}", process_peak(false), group_start.elapsed());
        }
        let peak = process_peak(false);
        let views: Vec<_> = files.iter().map(|f| f.view()).collect();
        parallaxcraft_formats::check::check_raster_views(&views, &plan)
            .expect("the staged set passes its check");
        let image = files.iter().find(|f| f.name.starts_with("o.") && !f.name.contains("mask")).unwrap();
        eprintln!(
            "{:?}: {side} × {side}, image {} bytes, peak {peak} (from {before}), declared {}, {:?}",
            request.format,
            image.len,
            plan.memory_bytes,
            started.elapsed()
        );
        assert!(peak < 2 << 30, "{:?}: the peak is {peak} bytes", request.format);
        assert!(
            peak < plan.memory_bytes + before,
            "{:?}: {peak} over the declared {}",
            request.format,
            plan.memory_bytes
        );
    }
}
