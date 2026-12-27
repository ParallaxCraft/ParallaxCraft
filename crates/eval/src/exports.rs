//! The exports of a run opened in independent readers (plans/plan.md §10 "Exit": every export
//! kind of C11 to C13 opens in an independent reader; plans/fv/formats.md §7.2). The readers are
//! other people's crates, never the writers' code: `ply-rs` (PLY), `tobj` (OBJ), `gltf` (glTF and
//! GLB), `png`, `jpeg-decoder`, `tiff`, `serde_json` (the camera JSON and the side files), and the
//! COLMAP text model read here by its published line layout. Each file of an export step is read
//! whole and its counts are reported. The product checks of the nightly frame
//! ([`crate::products`]) read the same files with our own readers and compare them with the
//! products; the MVP exit test compares the two readings.

use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::Path;

/// What the readers found in the files of one export step, by name (`ply.vertices`,
/// `png.width`, `colmap.images`, ...); for the side files, `json.files`.
pub type Counts = BTreeMap<String, f64>;

/// Reads every file of an export step by its extension. A file that no reader opens, or whose
/// numbers are not finite, is an error.
pub fn read_files(files: &[String]) -> Result<Counts, String> {
    let mut counts = Counts::new();
    if files.is_empty() {
        return Err("the export step published no file".into());
    }
    for f in files {
        let path = Path::new(f);
        let bytes = std::fs::read(path).map_err(|e| format!("{f}: {e}"))?;
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let mut put = |k: &str, v: f64| {
            *counts.entry(k.to_string()).or_insert(0.0) += v;
        };
        let read = match ext.as_str() {
            "ply" => ply(&bytes, &mut put),
            "obj" => obj(&bytes, &mut put),
            "gltf" => gltf_file(path, &bytes, &mut put),
            "glb" => glb(&bytes, &mut put),
            "png" => png_file(&bytes, &mut put),
            "jpg" | "jpeg" => jpeg(&bytes, &mut put),
            "tif" | "tiff" => tiff_file(&bytes, &mut put),
            "json" => serde_json::from_slice::<serde_json::Value>(&bytes)
                .map(|_| put("json.files", 1.0))
                .map_err(|e| e.to_string()),
            "txt" if ["cameras.txt", "images.txt", "points3D.txt"].contains(&name) => {
                colmap(name, &bytes, &mut put)
            }
            "txt" => text_points(&bytes, &mut put),
            "pgw" | "jgw" | "tfw" => world_file(&bytes, &mut put),
            // The binary buffer of a glTF is read with its .gltf file; an OBJ's material file
            // is plain text that tobj reads beside it.
            "bin" | "mtl" => Ok(()),
            other => Err(format!("no independent reader for .{other}")),
        };
        read.map_err(|e| format!("{f}: {e}"))?;
    }
    Ok(counts)
}

fn finite3(p: [f64; 3]) -> Result<(), String> {
    if p.iter().all(|v| v.is_finite()) { Ok(()) } else { Err(format!("a position {p:?} is not finite")) }
}

fn ply(bytes: &[u8], put: &mut impl FnMut(&str, f64)) -> Result<(), String> {
    use ply_rs::ply::Property;

    let ply = ply_rs::parser::Parser::<ply_rs::ply::DefaultElement>::new()
        .read_ply(&mut Cursor::new(bytes))
        .map_err(|e| e.to_string())?;
    let num = |p: Option<&Property>| match p {
        Some(Property::Float(v)) => Some(f64::from(*v)),
        Some(Property::Double(v)) => Some(*v),
        _ => None,
    };
    let vertices = ply.payload.get("vertex").map_or(&[][..], Vec::as_slice);
    for v in vertices {
        let p = [num(v.get("x")), num(v.get("y")), num(v.get("z"))];
        let [Some(x), Some(y), Some(z)] = p else { return Err("a vertex has no float x, y, z".into()) };
        finite3([x, y, z])?;
    }
    let has = |n: &str| vertices.first().is_some_and(|v| v.contains_key(n));
    put("ply.vertices", vertices.len() as f64);
    put("ply.faces", ply.payload.get("face").map_or(0, Vec::len) as f64);
    put("ply.colours", f64::from(u8::from(has("red") && has("green") && has("blue"))));
    put("ply.confidence", f64::from(u8::from(has("confidence"))));
    Ok(())
}

fn obj(bytes: &[u8], put: &mut impl FnMut(&str, f64)) -> Result<(), String> {
    let opts = tobj::LoadOptions { triangulate: true, ..Default::default() };
    let (models, _) =
        tobj::load_obj_buf(&mut Cursor::new(bytes), &opts, |_| Err(tobj::LoadError::OpenFileFailed))
            .map_err(|e| e.to_string())?;
    for m in &models {
        if m.mesh.positions.iter().any(|v| !v.is_finite()) {
            return Err("a position is not finite".into());
        }
        put("obj.vertices", (m.mesh.positions.len() / 3) as f64);
        put("obj.faces", (m.mesh.indices.len() / 3) as f64);
        put("obj.colours", f64::from(u8::from(!m.mesh.vertex_color.is_empty())));
    }
    Ok(())
}

fn gltf_mesh(doc: &gltf::Gltf, buffer: Option<&[u8]>, put: &mut impl FnMut(&str, f64)) -> Result<(), String> {
    let mut any = false;
    for mesh in doc.meshes() {
        for prim in mesh.primitives() {
            let reader = prim.reader(|_| buffer);
            let positions: Vec<[f32; 3]> =
                reader.read_positions().ok_or("a primitive has no positions")?.collect();
            for p in &positions {
                finite3(p.map(f64::from))?;
            }
            let faces = reader.read_indices().map_or(0, |i| i.into_u32().count() / 3);
            put("gltf.vertices", positions.len() as f64);
            put("gltf.faces", faces as f64);
            put("gltf.colours", f64::from(u8::from(reader.read_colors(0).is_some())));
            any = true;
        }
    }
    if any { Ok(()) } else { Err("no mesh primitive".into()) }
}

fn gltf_file(path: &Path, bytes: &[u8], put: &mut impl FnMut(&str, f64)) -> Result<(), String> {
    let doc = gltf::Gltf::from_slice(bytes).map_err(|e| e.to_string())?;
    let uri = doc.buffers().next().and_then(|b| match b.source() {
        gltf::buffer::Source::Uri(u) => Some(u.to_string()),
        gltf::buffer::Source::Bin => None,
    });
    let bin = match uri {
        Some(u) => Some(std::fs::read(path.with_file_name(&u)).map_err(|e| format!("the buffer {u}: {e}"))?),
        None => None,
    };
    gltf_mesh(&doc, bin.as_deref(), put)
}

fn glb(bytes: &[u8], put: &mut impl FnMut(&str, f64)) -> Result<(), String> {
    let doc = gltf::Gltf::from_slice(bytes).map_err(|e| e.to_string())?;
    let blob = doc.blob.clone();
    gltf_mesh(&doc, blob.as_deref(), put).map(|()| put("glb.files", 1.0))
}

fn png_file(bytes: &[u8], put: &mut impl FnMut(&str, f64)) -> Result<(), String> {
    let mut reader = png::Decoder::new(Cursor::new(bytes)).read_info().map_err(|e| e.to_string())?;
    let mut buf = vec![0; reader.output_buffer_size().ok_or("no buffer size")?];
    let info = reader.next_frame(&mut buf).map_err(|e| e.to_string())?;
    put("png.files", 1.0);
    put("png.width", f64::from(info.width));
    put("png.height", f64::from(info.height));
    Ok(())
}

fn jpeg(bytes: &[u8], put: &mut impl FnMut(&str, f64)) -> Result<(), String> {
    let mut d = jpeg_decoder::Decoder::new(Cursor::new(bytes));
    d.decode().map_err(|e| e.to_string())?;
    let info = d.info().ok_or("no JPEG header")?;
    put("jpeg.files", 1.0);
    put("jpeg.width", f64::from(info.width));
    put("jpeg.height", f64::from(info.height));
    Ok(())
}

fn tiff_file(bytes: &[u8], put: &mut impl FnMut(&str, f64)) -> Result<(), String> {
    let mut d = tiff::decoder::Decoder::new(Cursor::new(bytes)).map_err(|e| e.to_string())?;
    let (w, h) = d.dimensions().map_err(|e| e.to_string())?;
    d.read_image().map_err(|e| e.to_string())?;
    put("tiff.files", 1.0);
    put("tiff.width", f64::from(w));
    put("tiff.height", f64::from(h));
    Ok(())
}

/// The COLMAP text model by its published layout: `#` comment lines; cameras.txt one camera a
/// line; images.txt two lines an image (the pose line, then the observation line, which may be
/// empty); points3D.txt one point a line with its track.
fn colmap(name: &str, bytes: &[u8], put: &mut impl FnMut(&str, f64)) -> Result<(), String> {
    let text = std::str::from_utf8(bytes).map_err(|e| e.to_string())?;
    let lines: Vec<&str> = text.lines().filter(|l| !l.starts_with('#')).collect();
    let numbers = |l: &str, from: usize| -> Result<Vec<f64>, String> {
        l.split_whitespace()
            .skip(from)
            .map(|w| {
                let v = w.parse::<f64>().map_err(|_| format!("{w:?} is not a number"))?;
                if v.is_finite() { Ok(v) } else { Err(format!("{w:?} is not finite")) }
            })
            .collect()
    };
    match name {
        "cameras.txt" => {
            for l in lines.iter().filter(|l| !l.trim().is_empty()) {
                // CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]
                let w: Vec<&str> = l.split_whitespace().collect();
                if w.len() < 5 {
                    return Err(format!("a camera line has {} fields", w.len()));
                }
                numbers(l, 2)?;
                put("colmap.cameras", 1.0);
            }
        }
        "images.txt" => {
            // A trailing empty observation line may be cut by `lines()`.
            for pair in lines.chunks(2) {
                // IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
                let w: Vec<&str> = pair[0].split_whitespace().collect();
                if w.len() < 10 {
                    return Err(format!("an image line has {} fields", w.len()));
                }
                let q = numbers(&w[1..8].join(" "), 0)?;
                let norm = q[..4].iter().map(|v| v * v).sum::<f64>().sqrt();
                if (norm - 1.0).abs() > 1e-6 {
                    return Err(format!("image {}: the rotation is not a unit quaternion", w[0]));
                }
                let obs = pair.get(1).map_or(Ok(Vec::new()), |l| numbers(l, 0))?;
                if obs.len() % 3 != 0 {
                    return Err(format!("image {}: the observation line is not (x, y, id) triples", w[0]));
                }
                put("colmap.images", 1.0);
                put("colmap.observations", obs.chunks(3).filter(|o| o[2] >= 0.0).count() as f64);
            }
        }
        _ => {
            for l in lines.iter().filter(|l| !l.trim().is_empty()) {
                // POINT3D_ID X Y Z R G B ERROR TRACK[] as (IMAGE_ID, POINT2D_IDX)
                let v = numbers(l, 1)?;
                if v.len() < 7 || (v.len() - 7) % 2 != 0 {
                    return Err("a point line is not X Y Z R G B ERROR and pairs".into());
                }
                put("colmap.points", 1.0);
                put("colmap.track_entries", ((v.len() - 7) / 2) as f64);
            }
        }
    }
    Ok(())
}

fn text_points(bytes: &[u8], put: &mut impl FnMut(&str, f64)) -> Result<(), String> {
    let text = std::str::from_utf8(bytes).map_err(|e| e.to_string())?;
    for l in text.lines().filter(|l| !l.trim().is_empty()) {
        let v: Vec<f64> = l.split_whitespace().map(|w| w.parse::<f64>().unwrap_or(f64::NAN)).collect();
        if v.len() < 3 {
            return Err("a point line has fewer than three values".into());
        }
        finite3([v[0], v[1], v[2]])?;
        put("text.points", 1.0);
    }
    Ok(())
}

fn world_file(bytes: &[u8], put: &mut impl FnMut(&str, f64)) -> Result<(), String> {
    let text = std::str::from_utf8(bytes).map_err(|e| e.to_string())?;
    let v: Vec<f64> = text.split_whitespace().filter_map(|w| w.parse().ok()).collect();
    if v.len() != 6 || v.iter().any(|x| !x.is_finite()) {
        return Err("a world file is six numbers".into());
    }
    put("world.files", 1.0);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Counts, colmap};

    #[test]
    fn colmap_rejects_non_finite_numbers() {
        for (name, row) in [
            ("cameras.txt", "1 PINHOLE 640 480 NaN 500 320 240"),
            ("images.txt", "1 NaN 0 0 0 0 0 0 1 a.jpg\n\n"),
            ("images.txt", "1 1 0 0 0 -inf 0 0 1 a.jpg\n\n"),
            ("images.txt", "1 1 0 0 0 0 0 0 1 a.jpg\n320 inf -1"),
            ("points3D.txt", "1 NaN 2 3 10 20 30 0.1 1 0 2 0"),
            ("points3D.txt", "1 1 2 3 10 20 30 1e999 1 0 2 0"),
        ] {
            assert!(colmap(name, row.as_bytes(), &mut |_, _| {}).is_err(), "{name} accepted {row:?}");
        }
    }

    #[test]
    fn colmap_counts_only_observations_linked_to_a_point() {
        let mut counts = Counts::new();
        let rows = b"1 1 0 0 0 -2.5 0 0 1 a.jpg\n320 240 -1 10 20 7\n";
        let result = colmap("images.txt", rows, &mut |key, n| {
            counts.insert(key.to_owned(), n);
        });
        assert!(result.is_ok(), "{result:?}");
        assert_eq!(counts["colmap.images"], 1.0);
        assert_eq!(counts["colmap.observations"], 1.0);
    }
}
