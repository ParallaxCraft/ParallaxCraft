//! The surface (`model`): `doc.xml` (`<model><mesh path><faceCount><vertexCount>…`) and the
//! mesh as a binary PLY in the same container: vertex `x y z` (float), optional `red green
//! blue` (uchar) and `confidence` (float), and faces as lists of vertex indices. Coordinates
//! are in the chunk's internal frame. The counts the document declares are checked against
//! the payload.

use std::collections::BTreeMap;

use crate::chunk::Frame;
use crate::ply;
use crate::{Error, Limits, Result, Source, Zip, meta, parse_xml, read_file};

/// A triangle mesh.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    pub colours: Option<Vec<[u8; 3]>>,
    pub confidence: Option<Vec<f32>>,
    pub faces: Vec<[u32; 3]>,
}

/// The surface product.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    /// The counts the document declares (checked equal to the mesh).
    pub declared_faces: u64,
    pub declared_vertices: u64,
    pub meta: BTreeMap<String, String>,
    pub mesh: Mesh,
}

/// Reads the frame's surface; `None` when the frame has none.
pub fn read(source: &dyn Source, frame: &Frame, limits: &Limits) -> Result<Option<Model>> {
    let Some(path) = frame.product("model") else { return Ok(None) };
    let bytes = read_file(source, path, limits)?;
    let mut zip = Zip::open(path, &bytes, limits)?;
    let doc = parse_xml(path, &zip.need("doc.xml")?)?;
    let mesh_el = doc.child("mesh").ok_or_else(|| Error::format(path, "no <mesh>"))?;
    let name = mesh_el.attr("path").ok_or_else(|| Error::format(path, "<mesh> without a path"))?;
    let count = |n: &str| -> Result<u64> {
        mesh_el
            .child_text(n)
            .and_then(|t| t.trim().parse().ok())
            .ok_or_else(|| Error::format(path, format!("no <{n}>")))
    };
    let (declared_faces, declared_vertices) = (count("faceCount")?, count("vertexCount")?);
    let ply_bytes = zip.need(name)?;
    let mesh = parse_mesh(&format!("{path}:{name}"), &ply_bytes, limits)?;
    if (mesh.faces.len() as u64, mesh.positions.len() as u64) != (declared_faces, declared_vertices) {
        return Err(Error::format(
            path,
            format!(
                "the mesh has {} faces and {} vertices; the document declares {declared_faces} and \
                 {declared_vertices}",
                mesh.faces.len(),
                mesh.positions.len()
            ),
        ));
    }
    Ok(Some(Model { declared_faces, declared_vertices, meta: meta(&doc), mesh }))
}

/// Parses a mesh PLY: triangles only (a face of another size is refused), indices in range.
pub fn parse_mesh(path: &str, bytes: &[u8], limits: &Limits) -> Result<Mesh> {
    let p = ply::parse(path, bytes, limits)?;
    let col = |e: &str, n: &str| p.column(e, n);
    let (Some(x), Some(y), Some(z)) = (col("vertex", "x"), col("vertex", "y"), col("vertex", "z")) else {
        return Err(Error::format(path, "no vertex x y z"));
    };
    let positions: Vec<[f32; 3]> =
        (0..x.values.len()).map(|i| [x.values[i] as f32, y.values[i] as f32, z.values[i] as f32]).collect();
    let colours = match (col("vertex", "red"), col("vertex", "green"), col("vertex", "blue")) {
        (Some(r), Some(g), Some(b)) => Some(
            (0..r.values.len()).map(|i| [r.values[i] as u8, g.values[i] as u8, b.values[i] as u8]).collect(),
        ),
        _ => None,
    };
    let confidence = col("vertex", "confidence").map(|c| c.values.iter().map(|v| *v as f32).collect());
    let idx = col("face", "vertex_indices")
        .or_else(|| col("face", "vertex_index"))
        .ok_or_else(|| Error::format(path, "no face vertex_indices"))?;
    if idx.lengths.iter().any(|n| *n != 3) {
        return Err(Error::format(path, "a face that is not a triangle"));
    }
    let n = positions.len() as f64;
    if idx.values.iter().any(|v| *v < 0.0 || *v >= n) {
        return Err(Error::format(path, "a face index outside the vertices"));
    }
    let faces = idx.values.as_chunks::<3>().0.iter().map(|t| t.map(|v| v as u32)).collect();
    Ok(Mesh { positions, colours, confidence, faces })
}
