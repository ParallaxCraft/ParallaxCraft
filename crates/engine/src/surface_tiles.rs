//! The display tree of a published surface for the 3D view (`surface.tiles`; app subplan §6.6,
//! the level-of-detail item; row M5-08): the tiles of the surface at their levels of detail
//! (`parallaxcraft_meshproc::display`), read node by node within the view's memory budget.
//!
//! **A cache, never a product** (dense §5 "Interfaces": counts, checks, exports and picks read the
//! stored surface). The tree is made the first time a view asks for it, on a thread of its own:
//! the query answers `making` at once (the view shows its even sample of the stored faces
//! meanwhile and asks again), so no query waits for it. It is kept in the data folder, in
//! `view/surface-<header>-r<rule>.tiles` (docs/project-format.md "What can be deleted": `view/`, at
//! the cost of making it again), named by the surface's content hash and the level rule
//! ([`parallaxcraft_meshproc::display::RULE`]), so it is never stale: a new surface or a new rule
//! is a new name. Where the folder cannot be written (a read-only project), the made tree is kept
//! in memory for the process.
//!
//! **The file** (ours, little-endian): the magic [`MAGIC`], the rule (`u32`), the node count
//! (`u32`), the stored faces (`u64`) and the surface header (32 bytes); a record of [`RECORD`]
//! bytes per node (box `lo` and `hi`, error: 7 × `f64`; children: 2 × `u32`, `u32::MAX` for none;
//! faces and vertices: 2 × `u32`; the offset of its data: `u64`); then each node's data: positions
//! (3 × `f64` a vertex), faces (3 × `u32`), colours (3 × `u8` a vertex) and the observed mark (one
//! `u8` a vertex). A file that does not read is made again.

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use parallaxcraft_commands::{Query, QueryResult, Status, SurfaceFace, SurfaceTileNode, SurfaceTiles};
use parallaxcraft_meshproc::Mesh;
use parallaxcraft_meshproc::display::{DisplayTree, LEAF_FACES, RULE, display_tree};
use parallaxcraft_pipeline::info::{C08, C09};
use parallaxcraft_pipeline::stages::c08_mesh::read_surface_geometry;
use parallaxcraft_pipeline::stages::c09_decimate;
use parallaxcraft_project::{OpenMode, Project, ProjectError, Revision};
use parallaxcraft_types::ContentHash;
use parallaxcraft_types::project_path::ProjectPaths;

use crate::EngineError;
use crate::decoded::LastDecoded;

/// The first bytes of a display tree file.
pub const MAGIC: &[u8; 8] = b"PXCTILE1";
/// The bytes before the node records.
const HEAD: usize = 8 + 4 + 4 + 8 + 32;
/// The bytes of one node record.
pub const RECORD: usize = 7 * 8 + 2 * 4 + 2 * 4 + 8;
/// The folder of the view's caches in the data folder.
pub const VIEW_FOLDER: &str = "view";

/// Where a display tree is read from.
#[derive(Clone, Debug)]
enum Bytes {
    File(PathBuf),
    /// Made in a process that cannot write the folder.
    Memory(Arc<Vec<u8>>),
}

/// The nodes of a display tree and where their data are.
#[derive(Debug)]
struct Index {
    tiles: SurfaceTiles,
    /// Per node: the offset of its data.
    offsets: Vec<u64>,
    bytes: Bytes,
}

/// The display tree being read (one slot, as the decoded surface of `surface.mesh`).
static INDEX: LastDecoded<Index> = LastDecoded::new();

/// The trees being made, by file, or made in memory, or why the making failed.
#[derive(Clone, Debug)]
enum Making {
    Running,
    Memory(Arc<Vec<u8>>),
    Failed(String),
}

static MAKING: Mutex<BTreeMap<PathBuf, Making>> = Mutex::new(BTreeMap::new());

/// Answers `surface.tiles` for the in-process client.
pub(crate) fn answer(node: &str, query: Query) -> QueryResult {
    run(node, query).unwrap_or_else(|e| {
        let status = match &e {
            EngineError::Refused(_) | EngineError::Conflict(_) => Status::Refused,
            EngineError::Project(ProjectError::NotAProject(_)) => Status::Refused,
            _ => Status::Failed,
        };
        QueryResult::refused("surface.tiles", status, e.to_string())
    })
}

/// The file of the display tree of `header` in the project at `path`.
fn tree_file(path: &Path, header: &ContentHash) -> Result<PathBuf, EngineError> {
    let paths = ProjectPaths::of(path).map_err(EngineError::Refused)?;
    Ok(paths.folder().join(VIEW_FOLDER).join(format!("surface-{}-r{RULE}.tiles", header.to_hex())))
}

fn run(node_name: &str, query: Query) -> Result<QueryResult, EngineError> {
    let Query::SurfaceTiles { project: path, surface, node } = query else {
        return Err(EngineError::Refused("not a surface.tiles query".into()));
    };
    let header: ContentHash = surface
        .parse()
        .map_err(|_| EngineError::Refused(format!("surface: {surface:?} is not an artifact name")))?;
    let project = Project::open(&path, OpenMode::ReadOnly, node_name)?;
    let (_, head) = project.current_head()?;
    let decimated = head.block(Revision::SETTINGS_BLOCK).and_then(|b| {
        b.products
            .iter()
            .find(|p| p.header == header && (p.kind == C08.output || p.kind == C09.output))
            .map(|p| p.kind == C09.output)
    });
    let Some(decimated) = decimated else {
        return Err(EngineError::Refused(format!("{header} is not a published surface of this project")));
    };
    drop(project);
    let file = tree_file(&path, &header)?;
    let Some(index) = index_of(&header, &file)? else {
        start_making(&path, node_name, header, decimated, file)?;
        let mut r = QueryResult::new("surface.tiles", Status::Ok);
        r.surface_tiles =
            Some(Box::new(SurfaceTiles { making: true, rule: RULE, ..SurfaceTiles::default() }));
        return Ok(r);
    };
    let mut r = QueryResult::new("surface.tiles", Status::Ok);
    match node {
        None => r.surface_tiles = Some(Box::new(index.tiles.clone())),
        Some(i) => r.faces = node_faces(&index, i)?,
    }
    Ok(r)
}

/// The index of the display tree of `header`: the one read, or the file's, or the one made in
/// memory; none while it is made or when there is none (a file that does not read is removed).
fn index_of(header: &ContentHash, file: &Path) -> Result<Option<Arc<Index>>, EngineError> {
    let making = MAKING.lock().unwrap_or_else(PoisonError::into_inner).get(file).cloned();
    let bytes = match making {
        Some(Making::Running) => return Ok(None),
        Some(Making::Failed(why)) => {
            MAKING.lock().unwrap_or_else(PoisonError::into_inner).remove(file);
            return Err(EngineError::Project(ProjectError::Damaged(format!(
                "the display tree of {header} cannot be made: {why}"
            ))));
        }
        Some(Making::Memory(bytes)) => Bytes::Memory(bytes),
        None if file.is_file() => Bytes::File(file.to_path_buf()),
        None => return Ok(None),
    };
    match INDEX.get(header, || read_index(header, bytes)) {
        Ok(index) => Ok(Some(index)),
        Err(why) => {
            tracing::warn!(file = %file.display(), %why, "a display tree that does not read is made again");
            let _ = std::fs::remove_file(file);
            Ok(None)
        }
    }
}

/// Starts making the display tree of `header` on a thread of its own, unless it is being made.
fn start_making(
    path: &Path,
    node: &str,
    header: ContentHash,
    decimated: bool,
    file: PathBuf,
) -> Result<(), EngineError> {
    {
        let mut making = MAKING.lock().unwrap_or_else(PoisonError::into_inner);
        if making.contains_key(&file) {
            return Ok(());
        }
        making.insert(file.clone(), Making::Running);
    }
    let (path, node) = (path.to_path_buf(), node.to_string());
    let spawned = std::thread::Builder::new().name("surface.tiles".into()).spawn(move || {
        // A failure of the making, a panic too, is said to the next ask; it never stays making.
        let made =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| make(&path, &node, &header, decimated)))
                .unwrap_or_else(|_| Err("the making stopped on an internal error".into()));
        let outcome = match made {
            Ok(bytes) => match write_file(&file, &bytes) {
                Ok(()) => None,
                Err(why) => {
                    tracing::info!(file = %file.display(), %why, "the display tree is kept in memory");
                    Some(Making::Memory(Arc::new(bytes)))
                }
            },
            Err(why) => Some(Making::Failed(why)),
        };
        let mut making = MAKING.lock().unwrap_or_else(PoisonError::into_inner);
        match outcome {
            None => making.remove(&file),
            Some(m) => making.insert(file, m),
        };
    });
    spawned.map(|_| ()).map_err(|e| EngineError::Refused(format!("the display tree cannot be started: {e}")))
}

/// Writes `bytes` to `file` whole or not at all (a temporary file beside it, then a rename).
fn write_file(file: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let dir = file.parent().ok_or_else(|| std::io::Error::other("no folder"))?;
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(
        ".{}.{}-{:?}.tmp",
        file.file_name().and_then(|n| n.to_str()).unwrap_or("tiles"),
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, file).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

/// Makes the display tree of the published surface `header` and its file's bytes.
fn make(path: &Path, node: &str, header: &ContentHash, decimated: bool) -> Result<Vec<u8>, String> {
    let project = Project::open(path, OpenMode::ReadOnly, node).map_err(|e| e.to_string())?;
    let store = project.store();
    let surface = if decimated {
        c09_decimate::read_product(store, header).map(|p| p.surface)
    } else {
        read_surface_geometry(store, header)
    }
    .map_err(|e| format!("the surface {header}: {e}"))?;
    drop(project);
    let mesh = Mesh {
        positions: surface.positions.clone(),
        triangles: surface.faces.clone(),
        ids: surface.ids.clone(),
        support: surface.vertex_support.iter().map(|v| u32::from(*v)).collect(),
    };
    let started = std::time::Instant::now();
    let tree = display_tree(&mesh, LEAF_FACES, &|| false).map_err(|e| e.to_string())?;
    tracing::info!(
        surface = %header,
        faces = tree.source_faces,
        nodes = tree.nodes.len(),
        unreduced = tree.unreduced,
        seconds = started.elapsed().as_secs_f64(),
        "surface.tiles: display tree made"
    );
    Ok(encode(header, &tree, surface.colours.as_deref(), surface.observed.as_deref()))
}

/// The bytes of the display tree file of `tree`, with the colours of the stored vertices and
/// their observed marks (a vertex not observed, or a surface with no colours, has none).
pub(crate) fn encode(
    header: &ContentHash,
    tree: &DisplayTree,
    colours: Option<&[[u8; 3]]>,
    observed: Option<&[bool]>,
) -> Vec<u8> {
    let n = tree.nodes.len();
    let mut out = Vec::with_capacity(HEAD + n * RECORD);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&RULE.to_le_bytes());
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&tree.source_faces.to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    let mut offset = (HEAD + n * RECORD) as u64;
    for node in &tree.nodes {
        for v in node.lo.iter().chain(&node.hi).chain([&node.error]) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        let [a, b] = node.children.unwrap_or([u32::MAX; 2]);
        out.extend_from_slice(&a.to_le_bytes());
        out.extend_from_slice(&b.to_le_bytes());
        let (faces, vertices) = (node.triangles.len() as u32, node.positions.len() as u32);
        out.extend_from_slice(&faces.to_le_bytes());
        out.extend_from_slice(&vertices.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        offset += node_bytes(faces, vertices);
    }
    let colour = |v: u32| -> Option<[u8; 3]> {
        let v = v as usize;
        let seen = observed?.get(v).copied()?;
        seen.then(|| colours?.get(v).copied()).flatten()
    };
    for node in &tree.nodes {
        for p in &node.positions {
            for c in p {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        for t in &node.triangles {
            for v in t {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        let colours: Vec<Option<[u8; 3]>> = node.source.iter().map(|v| colour(*v)).collect();
        for c in &colours {
            out.extend_from_slice(&c.unwrap_or([0; 3]));
        }
        out.extend(colours.iter().map(|c| u8::from(c.is_some())));
    }
    out
}

/// The bytes of a node's data.
fn node_bytes(faces: u32, vertices: u32) -> u64 {
    u64::from(vertices) * (24 + 3 + 1) + u64::from(faces) * 12
}

fn f64_at(b: &[u8], at: usize) -> f64 {
    let mut w = [0u8; 8];
    w.copy_from_slice(&b[at..at + 8]);
    f64::from_le_bytes(w)
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    let mut w = [0u8; 4];
    w.copy_from_slice(&b[at..at + 4]);
    u32::from_le_bytes(w)
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    let mut w = [0u8; 8];
    w.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(w)
}

/// The first `len` bytes of `bytes` (all of them in memory).
fn read_prefix(bytes: &Bytes, at: u64, len: usize) -> Result<Vec<u8>, String> {
    match bytes {
        Bytes::Memory(m) => {
            let at = usize::try_from(at).map_err(|e| e.to_string())?;
            m.get(at..at.saturating_add(len)).map(<[u8]>::to_vec).ok_or_else(|| "short".to_string())
        }
        Bytes::File(path) => {
            let mut f = std::fs::File::open(path).map_err(|e| e.to_string())?;
            f.seek(SeekFrom::Start(at)).map_err(|e| e.to_string())?;
            let mut out = vec![0u8; len];
            f.read_exact(&mut out).map_err(|e| e.to_string())?;
            Ok(out)
        }
    }
}

/// The index of a display tree file: its head and node records, checked against `header`, the
/// rule, and the size of the data.
fn read_index(header: &ContentHash, bytes: Bytes) -> Result<Index, String> {
    let head = read_prefix(&bytes, 0, HEAD)?;
    if &head[..8] != MAGIC || u32_at(&head, 8) != RULE || &head[24..56] != header.as_bytes() {
        return Err("not the display tree of this surface and rule".into());
    }
    let n = u32_at(&head, 12) as usize;
    let stored_faces = u64_at(&head, 16);
    let records = read_prefix(&bytes, HEAD as u64, n.checked_mul(RECORD).ok_or("too many nodes")?)?;
    let total = match &bytes {
        Bytes::Memory(m) => m.len() as u64,
        Bytes::File(p) => std::fs::metadata(p).map_err(|e| e.to_string())?.len(),
    };
    let mut nodes = Vec::with_capacity(n);
    let mut offsets = Vec::with_capacity(n);
    for i in 0..n {
        let r = &records[i * RECORD..(i + 1) * RECORD];
        let lo = [f64_at(r, 0), f64_at(r, 8), f64_at(r, 16)];
        let hi = [f64_at(r, 24), f64_at(r, 32), f64_at(r, 40)];
        let error = f64_at(r, 48);
        let (a, b) = (u32_at(r, 56), u32_at(r, 60));
        let (faces, vertices) = (u32_at(r, 64), u32_at(r, 68));
        let offset = u64_at(r, 72);
        let children = (a != u32::MAX).then_some([a, b]);
        if children.is_some_and(|c| c.iter().any(|c| *c as usize >= n || *c as usize <= i))
            || offset.saturating_add(node_bytes(faces, vertices)) > total
        {
            return Err(format!("node {i} does not read"));
        }
        nodes.push(SurfaceTileNode {
            lo,
            hi,
            children,
            error,
            faces: u64::from(faces),
            vertices: u64::from(vertices),
        });
        offsets.push(offset);
    }
    Ok(Index { tiles: SurfaceTiles { making: false, stored_faces, rule: RULE, nodes }, offsets, bytes })
}

/// The faces of node `i`, each with its vertices' positions and colours.
fn node_faces(index: &Index, i: u32) -> Result<Vec<SurfaceFace>, EngineError> {
    let node = index.tiles.nodes.get(i as usize).ok_or_else(|| {
        EngineError::Refused(format!("node: the display tree has {} nodes", index.tiles.nodes.len()))
    })?;
    let (faces, vertices) = (node.faces as usize, node.vertices as usize);
    let len = usize::try_from(node_bytes(faces as u32, vertices as u32)).unwrap_or(usize::MAX);
    let data = read_prefix(&index.bytes, index.offsets[i as usize], len)
        .map_err(|e| EngineError::Project(ProjectError::Damaged(format!("the display tree: {e}"))))?;
    let positions: Vec<[f64; 3]> =
        (0..vertices).map(|v| std::array::from_fn(|k| f64_at(&data, (3 * v + k) * 8))).collect();
    let at = vertices * 24;
    let colours_at = at + faces * 12;
    let marks_at = colours_at + vertices * 3;
    let colour =
        |v: usize| (data[marks_at + v] != 0).then(|| std::array::from_fn(|k| data[colours_at + 3 * v + k]));
    let mut out = Vec::with_capacity(faces);
    for f in 0..faces {
        let t: [usize; 3] = std::array::from_fn(|k| u32_at(&data, at + (3 * f + k) * 4) as usize);
        if t.iter().any(|v| *v >= vertices) {
            return Err(EngineError::Project(ProjectError::Damaged(format!(
                "the display tree: node {i} has a face past its vertices"
            ))));
        }
        out.push(SurfaceFace { positions: t.map(|v| positions[v]), colours: t.map(colour) });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The file of a display tree reads back to the tree it was made of: the nodes with their
    /// boxes, children and errors, and each node's faces with their stored positions and the
    /// colours of their stored vertices (none where the vertex is not observed); a file of another
    /// surface or rule does not read.
    #[test]
    fn a_display_tree_file_reads_back() {
        let tree = DisplayTree {
            nodes: vec![parallaxcraft_meshproc::display::DisplayNode {
                lo: [0.0; 3],
                hi: [1.0, 1.0, 0.0],
                children: None,
                error: 0.0,
                positions: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
                source: vec![3, 0, 1, 2],
                triangles: vec![[0, 1, 2], [1, 3, 2]],
            }],
            source_faces: 2,
            unreduced: 0,
        };
        let colours = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]];
        let observed = [true, false, true, true];
        let header = ContentHash::from_bytes([7; 32]);
        let bytes = Arc::new(encode(&header, &tree, Some(&colours), Some(&observed)));
        let index = read_index(&header, Bytes::Memory(bytes.clone())).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(index.tiles.stored_faces, 2);
        assert_eq!(index.tiles.nodes[0].faces, 2);
        let faces = node_faces(&index, 0).unwrap_or_default();
        assert_eq!(faces.len(), 2);
        assert_eq!(faces[1].positions, [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]);
        assert_eq!(faces[0].colours, [Some([10, 11, 12]), Some([1, 2, 3]), None]);
        assert!(node_faces(&index, 1).is_err());
        let other = ContentHash::from_bytes([8; 32]);
        assert!(read_index(&other, Bytes::Memory(bytes.clone())).is_err());
        let short = Arc::new(bytes[..bytes.len() - 1].to_vec());
        assert!(read_index(&header, Bytes::Memory(short)).is_err());
    }
}
