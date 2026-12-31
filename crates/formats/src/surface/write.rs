//! The writers of a surface export in bounded memory (pxc-3e1l; plans/fv/formats.md §7.2 "Large
//! meshes", "Staged export"). Each planned file is a list of pieces: bytes made whole (a header,
//! a glTF JSON), and runs of records (vertices, faces, buffer views, the entries of a long array
//! of a side file) that are encoded in groups side by side and given to the sink in their order.
//! The bytes are those of a file made whole in memory, at any thread count.

use std::io::Write as _;
use std::ops::Range;
use std::sync::Arc;

use rayon::prelude::*;
use serde_json::{Value as Json, json};

use super::check::SurfaceCheck;
use super::{
    GltfNode, NO_NORMAL, PartView, PlyEncoding, PositionType, SetContext, SurfaceFileRole, SurfaceFormat,
    SurfaceMesh, SurfaceMeta, SurfacePlan, SurfaceRequest, Written, local_f32, losses_of, origin_rule,
    parts_rule,
};
use crate::frame::gltf_axes;
use crate::{ExportError, ExportTransform, PROFILE_VERSION};

/// Where the bytes of a file go, in order, in pieces of any size.
pub type Sink<'o> = dyn FnMut(&[u8]) -> Result<(), ExportError> + Send + 'o;

/// The encoder of a run of records: appends records `range` to the bytes.
type Encode<'a> = dyn Fn(Range<usize>, &mut Vec<u8>) -> Result<(), ExportError> + Sync + 'a;

/// A piece of a file.
pub(super) enum Piece<'a> {
    Bytes(Vec<u8>),
    Records(usize, Box<Encode<'a>>),
}

/// The records that one thread encodes at a time: with the threads of the pool, the bytes in
/// flight are two groups a thread (a group of text vertices is a few MB).
const GROUP: usize = 1 << 13;

/// Gives the pieces to `out` in order. The groups of a run of records are encoded side by side,
/// one batch (a group a thread) while the batch before it goes to `out`.
pub(super) fn stream(pieces: Vec<Piece<'_>>, out: &mut Sink<'_>) -> Result<(), ExportError> {
    fn drain(batch: &mut Vec<Result<Vec<u8>, ExportError>>, out: &mut Sink<'_>) -> Result<(), ExportError> {
        for bytes in batch.drain(..) {
            let bytes = bytes?;
            if !bytes.is_empty() {
                out(&bytes)?;
            }
        }
        Ok(())
    }
    let threads = rayon::current_num_threads().max(1);
    let mut pending = Vec::new();
    for piece in pieces {
        match piece {
            Piece::Bytes(bytes) => {
                drain(&mut pending, out)?;
                if !bytes.is_empty() {
                    out(&bytes)?;
                }
            }
            Piece::Records(count, encode) => {
                let groups: Vec<Range<usize>> =
                    (0..count).step_by(GROUP).map(|s| s..(s + GROUP).min(count)).collect();
                for batch in groups.chunks(threads) {
                    let mut previous = std::mem::take(&mut pending);
                    let (encoded, drained) = rayon::join(
                        || {
                            batch
                                .par_iter()
                                .map(|r| {
                                    let mut bytes = Vec::new();
                                    encode(r.clone(), &mut bytes).map(|()| bytes)
                                })
                                .collect::<Vec<_>>()
                        },
                        || drain(&mut previous, out),
                    );
                    drained?;
                    pending = encoded;
                }
            }
        }
    }
    drain(&mut pending, out)
}

/// A JSON array as pieces: `[`, the `count` items that `item` writes, `,` between them, `]`.
fn array<'a>(count: usize, item: impl Fn(usize, &mut Vec<u8>) + Sync + 'a) -> Vec<Piece<'a>> {
    vec![
        Piece::Bytes(b"[".to_vec()),
        Piece::Records(
            count,
            Box::new(move |r, out| {
                for i in r {
                    if i > 0 {
                        out.push(b',');
                    }
                    item(i, out);
                }
                Ok(())
            }),
        ),
        Piece::Bytes(b"]".to_vec()),
    ]
}

/// The canonical bytes of `doc` and a newline, with each array of `arrays` written in place of
/// its sentinel string: the long arrays of a side file stream and are never held as JSON values.
fn spliced<'a>(doc: &Json, arrays: Vec<(String, Vec<Piece<'a>>)>) -> Result<Vec<Piece<'a>>, ExportError> {
    let mut bytes = crate::json_bytes(doc)?;
    bytes.push(b'\n');
    let mut cuts = Vec::new();
    for (sentinel, pieces) in arrays {
        let pattern = crate::json_bytes(&Json::String(sentinel.clone()))?;
        let at = bytes
            .windows(pattern.len())
            .position(|w| w == pattern.as_slice())
            .ok_or_else(|| ExportError::Input(format!("{sentinel} is not in the document")))?;
        cuts.push((at, at + pattern.len(), pieces));
    }
    cuts.sort_by_key(|c| c.0);
    let mut out = Vec::new();
    let mut from = 0;
    for (at, end, pieces) in cuts {
        out.push(Piece::Bytes(bytes[from..at].to_vec()));
        out.extend(pieces);
        from = end;
    }
    out.push(Piece::Bytes(bytes[from..].to_vec()));
    Ok(out)
}

fn srgb_to_linear(v: u8) -> f32 {
    let c = f64::from(v) / 255.0;
    (if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }) as f32
}

/// A coordinate of a text format (the bytes of [`super::text_coord`], with no allocation).
fn push_coord(out: &mut Vec<u8>, v: f64, digits: Option<u8>) {
    let _ = match digits {
        None => write!(out, "{v}"),
        Some(d) => write!(out, "{v:.*}", usize::from(d)),
    };
}

fn push_f32(out: &mut Vec<u8>, values: impl IntoIterator<Item = f32>) {
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// The local indices of the corners of face `f` in its part.
fn local3(view: &PartView<'_>, f: [u32; 3]) -> Result<[u32; 3], ExportError> {
    let mut out = [0; 3];
    for (slot, i) in out.iter_mut().zip(f) {
        *slot = view.local(i).ok_or_else(|| {
            ExportError::Input("a part of the plan does not hold the vertices of its faces".into())
        })?;
    }
    Ok(out)
}

/// Where the data of a glTF node is in its buffer.
#[derive(Clone, Copy, Debug)]
struct NodeLayout {
    position: u64,
    colour: Option<u64>,
    normal: Option<u64>,
    indices: u64,
}

/// The glTF scene of a plan: its JSON (with a newline) and where each node's data is.
struct Scene {
    json: Vec<u8>,
    layouts: Vec<NodeLayout>,
    buffers: Vec<u64>,
}

/// The writer of the staged set of a surface export: each planned file, in pieces, to a sink.
pub struct SurfaceWriter<'a> {
    cx: SetContext<'a>,
    w: Written<'a>,
    request: &'a SurfaceRequest,
    meta: &'a SurfaceMeta,
    losses: Vec<String>,
    scene: Option<Scene>,
}

impl std::fmt::Debug for SurfaceWriter<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SurfaceWriter").field("files", &self.cx.plan.files).finish_non_exhaustive()
    }
}

impl<'a> SurfaceWriter<'a> {
    /// The writer of the files of `plan`. A mesh with no face is an export with no usable
    /// content: [`ExportError::CheckFailed`], nothing published.
    pub fn new(
        mesh: &'a SurfaceMesh,
        plan: &'a SurfacePlan,
        request: &'a SurfaceRequest,
        t: &ExportTransform,
        meta: &'a SurfaceMeta,
    ) -> Result<SurfaceWriter<'a>, ExportError> {
        let cx = SetContext::new(mesh, plan, t)?;
        if mesh.faces.is_empty() {
            return Err(ExportError::CheckFailed(
                "no_valid_solution: the surface has no face, nothing is published".into(),
            ));
        }
        let w = Written::of(mesh, plan);
        let losses = losses_of(&w, plan);
        let mut writer = SurfaceWriter { cx, w, request, meta, losses, scene: None };
        if plan.format.is_gltf() {
            writer.scene = Some(writer.make_scene()?);
        }
        Ok(writer)
    }

    /// A check of the files that this writer makes, to be given the same bytes.
    pub fn check(&self) -> SurfaceCheck<'_> {
        SurfaceCheck::new(&self.cx)
    }

    /// Writes planned file `i` (`plan.files[i]`) to `out`.
    pub fn write(&self, i: usize, out: &mut Sink<'_>) -> Result<(), ExportError> {
        let plan = self.cx.plan;
        let Some((_, role)) = plan.files.get(i) else {
            return Err(ExportError::Input(format!("the plan has no file {i}")));
        };
        let rank = plan.files[..i].iter().filter(|(_, r)| r == role).count();
        let base = self.request.base_name.as_str();
        let nodes = if plan.format.is_gltf() { self.cx.gltf_nodes(base)? } else { Vec::new() };
        let pieces = match (role, plan.format) {
            (SurfaceFileRole::Main, SurfaceFormat::Ply(enc)) => self.ply(rank, enc)?,
            (SurfaceFileRole::Main, SurfaceFormat::Obj) => self.obj(rank)?,
            (SurfaceFileRole::Main, SurfaceFormat::Gltf) => vec![Piece::Bytes(self.scene()?.json.clone())],
            (SurfaceFileRole::Main, SurfaceFormat::Glb) => self.glb(&nodes)?,
            (SurfaceFileRole::Buffer, SurfaceFormat::Gltf) => self.buffer(&nodes, rank)?,
            (SurfaceFileRole::Index, _) => self.index(&nodes)?,
            (SurfaceFileRole::Side, _) => self.side()?,
            _ => {
                return Err(ExportError::Input("the plan names a file that its format does not have".into()));
            }
        };
        stream(pieces, out)
    }

    fn scene(&self) -> Result<&Scene, ExportError> {
        self.scene
            .as_ref()
            .ok_or_else(|| ExportError::Input("the plan of a glTF has no origin or scale".into()))
    }

    // -----------------------------------------------------------------------------------------
    // PLY and OBJ.
    // -----------------------------------------------------------------------------------------

    /// The comment of a part of a split file, after the colour comment (none for one part).
    fn part_note(&self, k: usize) -> Option<String> {
        let n = self.cx.plan.size_parts.len();
        let p = self.cx.plan.size_parts.get(k)?;
        (n > 1).then(|| {
            format!(
                "part {} of {n}: surface vertices {} to {}, then {} repeated vertices of later parts; {}.parts.json lists the parts",
                k + 1,
                p.first,
                u64::from(p.first) + u64::from(p.count) - 1,
                p.repeated.len(),
                self.request.base_name
            )
        })
    }

    fn ply(&self, k: usize, enc: PlyEncoding) -> Result<Vec<Piece<'_>>, ExportError> {
        let (mesh, plan, w) = (self.cx.mesh, self.cx.plan, &self.w);
        let base = &self.request.base_name;
        let view = Arc::new(self.cx.size_view(k)?);
        let pos_ty = if plan.position == PositionType::F32 { "float" } else { "double" };
        let mut h = String::new();
        h.push_str("ply\n");
        h.push_str(if enc == PlyEncoding::Ascii {
            "format ascii 1.0\n"
        } else {
            "format binary_little_endian 1.0\n"
        });
        h.push_str(&format!(
            "comment {} surface {base}: export frame, model units, scale not known\n",
            parallaxcraft_types::APP_NAME
        ));
        h.push_str(match (w.colours, &mesh.colours) {
            (Some(_), _) => {
                "comment red green blue are stored sRGB values; not_observed is 1 where no image gave the colour\n"
            }
            (None, None) => "comment no vertex colours: the surface was made without them\n",
            (None, Some(_)) => "comment no vertex colours: the colours setting is off\n",
        });
        if let Some(note) = self.part_note(k) {
            h.push_str(&format!("comment {note}\n"));
        }
        h.push_str(&format!("element vertex {}\n", view.vertex_count()));
        for a in ["x", "y", "z"] {
            h.push_str(&format!("property {pos_ty} {a}\n"));
        }
        if w.normals.is_some() {
            for a in ["nx", "ny", "nz"] {
                h.push_str(&format!("property float {a}\n"));
            }
        }
        if w.colours.is_some() {
            h.push_str(
                "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar not_observed\n",
            );
        }
        if w.support.is_some() {
            h.push_str("property uchar support\n");
        }
        h.push_str(&format!("element face {}\n", view.face_count()));
        h.push_str("property list uchar uint vertex_indices\nend_header\n");
        let (vertices, faces) = (view.clone(), view.clone());
        Ok(vec![
            Piece::Bytes(h.into_bytes()),
            Piece::Records(
                view.vertex_count(),
                Box::new(move |r, out| {
                    for j in r {
                        self.ply_vertex(vertices.global(j), enc, out);
                    }
                    Ok(())
                }),
            ),
            Piece::Records(
                view.face_count(),
                Box::new(move |r, out| {
                    for j in r {
                        let l = local3(&faces, mesh.faces[faces.face(j) as usize])?;
                        match enc {
                            PlyEncoding::BinaryLittleEndian => {
                                out.push(3);
                                for i in l {
                                    out.extend_from_slice(&i.to_le_bytes());
                                }
                            }
                            PlyEncoding::Ascii => {
                                let _ = writeln!(out, "3 {} {} {}", l[0], l[1], l[2]);
                            }
                        }
                    }
                    Ok(())
                }),
            ),
        ])
    }

    fn ply_vertex(&self, g: u32, enc: PlyEncoding, out: &mut Vec<u8>) {
        let (w, i) = (&self.w, g as usize);
        let p = self.cx.pts.get(g);
        let n = w.normals.as_ref().map(|v| self.cx.t.normal(v[i]));
        let colour = w.colours.map(|c| (c.colors[i], u8::from(c.not_observed[i])));
        match enc {
            PlyEncoding::BinaryLittleEndian => {
                for v in p {
                    if self.cx.plan.position == PositionType::F32 {
                        out.extend_from_slice(&(v as f32).to_le_bytes());
                    } else {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                if let Some(n) = n {
                    push_f32(out, n.map(|v| v as f32));
                }
                if let Some((c, obs)) = colour {
                    out.extend_from_slice(&[c[0], c[1], c[2], obs]);
                }
                if let Some(s) = w.support {
                    out.push(s[i]);
                }
            }
            PlyEncoding::Ascii => {
                let d = self.cx.plan.text_digits;
                push_coord(out, p[0], d);
                out.push(b' ');
                push_coord(out, p[1], d);
                out.push(b' ');
                push_coord(out, p[2], d);
                if let Some(n) = n {
                    let _ = write!(out, " {} {} {}", n[0] as f32, n[1] as f32, n[2] as f32);
                }
                if let Some((c, obs)) = colour {
                    let _ = write!(out, " {} {} {} {obs}", c[0], c[1], c[2]);
                }
                if let Some(s) = w.support {
                    let _ = write!(out, " {}", s[i]);
                }
                out.push(b'\n');
            }
        }
    }

    fn obj(&self, k: usize) -> Result<Vec<Piece<'_>>, ExportError> {
        let (mesh, w) = (self.cx.mesh, &self.w);
        let base = &self.request.base_name;
        let view = Arc::new(self.cx.size_view(k)?);
        let mut h = format!(
            "# {} surface {base}: export frame, model units, scale not known\n",
            parallaxcraft_types::APP_NAME
        );
        h.push_str(match (w.colours, &mesh.colours) {
            (Some(_), _) => {
                "# vertex colours (v x y z r g b, stored sRGB value / 255) are an extension of OBJ\n"
            }
            (None, None) => "# no vertex colours: the surface was made without them\n",
            (None, Some(_)) => "# no vertex colours: the colours setting is off\n",
        });
        if let Some(note) = self.part_note(k) {
            h.push_str(&format!("# {note}\n"));
        }
        let d = self.cx.plan.text_digits;
        let (vertices, normals, faces) = (view.clone(), view.clone(), view.clone());
        let mut pieces = vec![
            Piece::Bytes(h.into_bytes()),
            Piece::Records(
                view.vertex_count(),
                Box::new(move |r, out| {
                    for j in r {
                        let g = vertices.global(j);
                        let p = self.cx.pts.get(g);
                        out.extend_from_slice(b"v ");
                        push_coord(out, p[0], d);
                        out.push(b' ');
                        push_coord(out, p[1], d);
                        out.push(b' ');
                        push_coord(out, p[2], d);
                        if let Some(colours) = self.w.colours {
                            let c = colours.colors[g as usize];
                            let _ = write!(
                                out,
                                " {:.6} {:.6} {:.6}",
                                f64::from(c[0]) / 255.0,
                                f64::from(c[1]) / 255.0,
                                f64::from(c[2]) / 255.0
                            );
                        }
                        out.push(b'\n');
                    }
                    Ok(())
                }),
            ),
        ];
        if let Some(ns) = &w.normals {
            pieces.push(Piece::Records(
                view.vertex_count(),
                Box::new(move |r, out| {
                    for j in r {
                        let n = self.cx.t.normal(ns[normals.global(j) as usize]);
                        let _ = writeln!(out, "vn {} {} {}", n[0] as f32, n[1] as f32, n[2] as f32);
                    }
                    Ok(())
                }),
            ));
        }
        let with_normals = w.normals.is_some();
        pieces.push(Piece::Records(
            view.face_count(),
            Box::new(move |r, out| {
                for j in r {
                    let [a, b, c] = local3(&faces, mesh.faces[faces.face(j) as usize])?.map(|i| i + 1);
                    if with_normals {
                        let _ = writeln!(out, "f {a}//{a} {b}//{b} {c}//{c}");
                    } else {
                        let _ = writeln!(out, "f {a} {b} {c}");
                    }
                }
                Ok(())
            }),
        ));
        Ok(pieces)
    }

    // -----------------------------------------------------------------------------------------
    // glTF and GLB.
    // -----------------------------------------------------------------------------------------

    /// The scene: each node is a mesh of one primitive; each of its vertex attributes and its
    /// indices are one buffer view and one accessor, in the order of its buffer. A size part's
    /// main node has no translation; with one part, the first node holds every vertex in the
    /// order of the surface and the layout is that of a one-primitive glTF.
    fn make_scene(&self) -> Result<Scene, ExportError> {
        let plan = self.cx.plan;
        let (Some(origin), Some(scale)) = (plan.origin, plan.gltf_scale) else {
            return Err(ExportError::Input("the plan of a glTF has no origin or scale".into()));
        };
        let base = self.request.base_name.as_str();
        let nodes = self.cx.gltf_nodes(base)?;
        let buffer_count = nodes.iter().map(|n| n.buffer + 1).max().unwrap_or(1);
        let mut lengths = vec![0u64; buffer_count];
        let w = &self.w;
        let layouts: Vec<NodeLayout> = nodes
            .iter()
            .map(|node| {
                let at = &mut lengths[node.buffer];
                let n = node.view.vertex_count() as u64;
                let mut take = |bytes: u64| {
                    let start = *at;
                    *at += bytes;
                    start
                };
                let position = take(12 * n);
                let colour = w.colours.map(|_| take(12 * n));
                let normal = w.normals.as_ref().map(|_| take(12 * n));
                let indices = take(12 * node.view.face_count() as u64);
                NodeLayout { position, colour, normal, indices }
            })
            .collect();
        let mut views = Vec::new();
        let mut accessors = Vec::new();
        let mut meshes = Vec::new();
        let mut node_json = Vec::new();
        for (i, (node, layout)) in nodes.iter().zip(&layouts).enumerate() {
            let n = node.view.vertex_count();
            let (lo, hi) = (0..n)
                .into_par_iter()
                .map(|j| local_f32(self.cx.pts.get(node.view.global(j)), origin, node.translation))
                .fold(
                    || ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
                    |(mut lo, mut hi), p| {
                        for k in 0..3 {
                            lo[k] = lo[k].min(f64::from(p[k]));
                            hi[k] = hi[k].max(f64::from(p[k]));
                        }
                        (lo, hi)
                    },
                )
                .reduce(
                    || ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
                    |a, b| {
                        (
                            std::array::from_fn(|k| a.0[k].min(b.0[k])),
                            std::array::from_fn(|k| a.1[k].max(b.1[k])),
                        )
                    },
                );
            let mut attributes = serde_json::Map::new();
            let mut vertex_view = |name: &str, start: u64, bounds: bool| {
                views.push(json!({"buffer": node.buffer, "byteOffset": start, "byteLength": 12 * n, "target": 34962}));
                let mut acc =
                    json!({"bufferView": views.len() - 1, "componentType": 5126, "count": n, "type": "VEC3"});
                if bounds {
                    acc["min"] = json!(lo);
                    acc["max"] = json!(hi);
                }
                accessors.push(acc);
                attributes.insert(name.to_string(), json!(accessors.len() - 1));
            };
            vertex_view("POSITION", layout.position, true);
            if let Some(at) = layout.colour {
                vertex_view("COLOR_0", at, false);
            }
            if let Some(at) = layout.normal {
                vertex_view("NORMAL", at, false);
            }
            let faces = node.view.face_count();
            views.push(json!({"buffer": node.buffer, "byteOffset": layout.indices, "byteLength": 12 * faces, "target": 34963}));
            accessors.push(json!({"bufferView": views.len() - 1, "componentType": 5125, "count": faces * 3, "type": "SCALAR"}));
            meshes.push(
                json!({"primitives": [{"attributes": attributes, "indices": accessors.len() - 1, "material": 0, "mode": 4}]}),
            );
            node_json.push(if node.precision {
                json!({"mesh": i, "name": node.name, "translation": node.translation})
            } else {
                json!({"mesh": i, "name": node.name})
            });
        }
        let buffers: Vec<Json> = match plan.format {
            SurfaceFormat::Gltf => {
                let names = plan.files.iter().filter(|(_, r)| *r == SurfaceFileRole::Buffer).map(|(n, _)| n);
                names.zip(&lengths).map(|(uri, len)| json!({"uri": uri, "byteLength": len})).collect()
            }
            _ => lengths.iter().map(|len| json!({"byteLength": len})).collect(),
        };
        if buffers.len() != buffer_count {
            return Err(ExportError::Input("the plan does not name a buffer file for each part".into()));
        }
        let doc = json!({
            "asset": {
                "version": "2.0",
                "generator": parallaxcraft_types::APP_NAME,
                "extras": {
                    "scale": "assumed, for viewing only",
                    "viewing_scale": scale,
                    "frame_status": "scale_not_known",
                    "units": "model_units",
                    "colour": match (w.colours.is_some(), self.cx.mesh.colours.is_some()) {
                        (true, _) => "COLOR_0 is linear light",
                        (false, false) => "none: the surface was made without vertex colours",
                        (false, true) => "none: the colours setting is off",
                    },
                },
            },
            "scene": 0,
            "scenes": [{"nodes": (0..node_json.len()).collect::<Vec<_>>()}],
            "nodes": node_json,
            "meshes": meshes,
            // A primitive without a material is a metal in glTF (metallicFactor 1), which shows
            // reflections in place of its colours.
            "materials": [{"pbrMetallicRoughness": {"metallicFactor": 0}}],
            "accessors": accessors,
            "bufferViews": views,
            "buffers": buffers,
        });
        let mut json = crate::json_bytes(&doc)?;
        json.push(b'\n');
        Ok(Scene { json, layouts, buffers: lengths })
    }

    /// The records of node `i` in its buffer: positions, colours, normals, indices.
    fn node_pieces<'n>(
        &'n self,
        node: &GltfNode<'n>,
        layout: NodeLayout,
    ) -> Result<Vec<Piece<'n>>, ExportError> {
        let origin = self
            .cx
            .plan
            .origin
            .ok_or_else(|| ExportError::Input("the plan of a glTF has no origin".into()))?;
        let n = node.view.vertex_count();
        let translation = node.translation;
        let mut pieces = Vec::new();
        let view = node.view.clone();
        pieces.push(Piece::Records(
            n,
            Box::new(move |r, out| {
                for j in r {
                    push_f32(out, local_f32(self.cx.pts.get(view.global(j)), origin, translation));
                }
                Ok(())
            }),
        ));
        if let (Some(colours), Some(_)) = (self.w.colours, layout.colour) {
            let view = node.view.clone();
            pieces.push(Piece::Records(
                n,
                Box::new(move |r, out| {
                    for j in r {
                        push_f32(out, colours.colors[view.global(j) as usize].map(srgb_to_linear));
                    }
                    Ok(())
                }),
            ));
        }
        if let (Some(ns), Some(_)) = (&self.w.normals, layout.normal) {
            let view = node.view.clone();
            pieces.push(Piece::Records(
                n,
                Box::new(move |r, out| {
                    for j in r {
                        let v = gltf_axes(self.cx.t.normal(ns[view.global(j) as usize]));
                        push_f32(out, v.map(|x| x as f32));
                    }
                    Ok(())
                }),
            ));
        }
        let view = node.view.clone();
        pieces.push(Piece::Records(
            view.face_count(),
            Box::new(move |r, out| {
                for j in r {
                    for i in local3(&view, self.cx.mesh.faces[view.face(j) as usize])? {
                        out.extend_from_slice(&i.to_le_bytes());
                    }
                }
                Ok(())
            }),
        ));
        Ok(pieces)
    }

    /// The buffer file of size part `k` of a glTF.
    fn buffer<'n>(&'n self, nodes: &[GltfNode<'n>], k: usize) -> Result<Vec<Piece<'n>>, ExportError> {
        let scene = self.scene()?;
        let mut pieces = Vec::new();
        for (node, layout) in nodes.iter().zip(&scene.layouts).filter(|(n, _)| n.buffer == k) {
            pieces.extend(self.node_pieces(node, *layout)?);
        }
        Ok(pieces)
    }

    /// One GLB file (glTF 2.0 §4.4): the 12-byte header, the JSON chunk padded with spaces and the
    /// BIN chunk padded with zeros to 4 bytes. A scene over the 32-bit length is `unrepresentable`,
    /// never another format.
    fn glb<'n>(&'n self, nodes: &[GltfNode<'n>]) -> Result<Vec<Piece<'n>>, ExportError> {
        let scene = self.scene()?;
        let pad = |n: u64| n.div_ceil(4) * 4;
        let json = &scene.json;
        let bin = scene.buffers.first().copied().unwrap_or(0);
        let (json_len, bin_len) = (pad(json.len() as u64), pad(bin));
        let total = 12u64
            .checked_add(8 + json_len)
            .and_then(|v| v.checked_add(8 + bin_len))
            .filter(|&v| v <= u64::from(u32::MAX))
            .ok_or_else(|| {
                ExportError::Unrepresentable("the scene does not fit the 32-bit length of a GLB".into())
            })?;
        let mut head = Vec::with_capacity(28 + json_len as usize);
        for v in [GLB_MAGIC, 2, total as u32, json_len as u32, GLB_JSON] {
            head.extend_from_slice(&v.to_le_bytes());
        }
        head.extend_from_slice(json);
        head.resize(head.len() + (json_len as usize - json.len()), b' ');
        for v in [bin_len as u32, GLB_BIN] {
            head.extend_from_slice(&v.to_le_bytes());
        }
        let mut pieces = vec![Piece::Bytes(head)];
        for (node, layout) in nodes.iter().zip(&scene.layouts) {
            pieces.extend(self.node_pieces(node, *layout)?);
        }
        pieces.push(Piece::Bytes(vec![0; (bin_len - bin) as usize]));
        Ok(pieces)
    }

    // -----------------------------------------------------------------------------------------
    // The index and the side file.
    // -----------------------------------------------------------------------------------------

    /// The index of a split export: the parts in order, with their files or nodes, their own runs
    /// of surface vertices, their repeated vertices and their faces.
    fn index<'n>(&'n self, nodes: &[GltfNode<'n>]) -> Result<Vec<Piece<'n>>, ExportError> {
        let plan = self.cx.plan;
        let base = &self.request.base_name;
        let mains: Vec<&String> =
            plan.files.iter().filter(|(_, r)| *r == SurfaceFileRole::Main).map(|(n, _)| n).collect();
        let buffers: Vec<&String> =
            plan.files.iter().filter(|(_, r)| *r == SurfaceFileRole::Buffer).map(|(n, _)| n).collect();
        let main_nodes: Vec<usize> =
            nodes.iter().enumerate().filter(|(_, n)| !n.precision).map(|(i, _)| i).collect();
        let mut arrays = Vec::new();
        let mut parts = Vec::new();
        for (k, p) in plan.size_parts.iter().enumerate() {
            let sentinel = format!("@@parallaxcraft.repeated.{k}@@");
            let mut entry = json!({
                "part": k + 1,
                "first_vertex": p.first,
                "vertices": p.count,
                "faces": p.faces,
                "repeated": sentinel,
            });
            match plan.format {
                SurfaceFormat::Ply(_) | SurfaceFormat::Obj => entry["file"] = json!(mains.get(k)),
                SurfaceFormat::Gltf => {
                    entry["node"] = json!(main_nodes.get(k));
                    entry["buffer"] = json!(buffers.get(k));
                }
                SurfaceFormat::Glb => entry["node"] = json!(main_nodes.get(k)),
            }
            parts.push(entry);
            let repeated = &p.repeated;
            arrays.push((
                sentinel,
                array(repeated.len(), move |i, out| {
                    let _ = write!(out, "{}", repeated[i]);
                }),
            ));
        }
        let doc = json!({
            "schema": "parallaxcraft.surface-parts",
            "schema_version": 1,
            "profile_version": PROFILE_VERSION,
            "format": plan.format.name(),
            "side_file": format!("{base}.surface.json"),
            "vertices": plan.vertices,
            "faces": plan.faces,
            "rule": parts_rule(plan),
            "part_rule": "part k owns the surface vertices first_vertex .. first_vertex + vertices, written first in this order, and the faces whose smallest vertex it owns, in the order of the surface; the vertices of those faces that later parts own follow, ascending (repeated); every face is in exactly one part and its indices are local to its part",
            "parts": parts,
        });
        spliced(&doc, arrays)
    }

    fn side(&self) -> Result<Vec<Piece<'_>>, ExportError> {
        let (mesh, plan, w, t) = (self.cx.mesh, self.cx.plan, &self.w, &self.cx.t);
        let base = &self.request.base_name;
        const COUNTS: &str = "@@parallaxcraft.support.counts@@";
        const NOT_OBSERVED: &str = "@@parallaxcraft.not_observed@@";
        let mut arrays = Vec::new();
        // PLY holds the flag as a property; OBJ and glTF cannot, so the side file lists the vertices.
        let flag_in_file = matches!(plan.format, SurfaceFormat::Ply(_));
        let axes = if plan.format.is_gltf() { "(x, y, z) -> (x, z, -y)" } else { "none" };
        let support = match (w.support, plan.format) {
            (Some(s), SurfaceFormat::Ply(_)) => {
                json!({"in_file": "support", "carried_from": mesh.support_carried_from, "max": s.iter().copied().max()})
            }
            (Some(s), _) => {
                arrays.push((
                    COUNTS.to_string(),
                    array(s.len(), move |i, out| {
                        let _ = write!(out, "{}", s[i]);
                    }),
                ));
                json!({"counts": COUNTS, "carried_from": mesh.support_carried_from})
            }
            (None, _) => Json::Null,
        };
        let colour = match (w.colours.is_some(), mesh.colours.is_some(), plan.format) {
            (false, false, _) => "none: the surface was made without vertex colours",
            (false, true, _) => "not written (the colours setting is off)",
            (true, _, SurfaceFormat::Gltf | SurfaceFormat::Glb) => {
                "COLOR_0 is linear light, f32, base colour factor 1"
            }
            (true, _, SurfaceFormat::Obj) => "stored sRGB value / 255; vertex colour in OBJ is an extension",
            (true, _, SurfaceFormat::Ply(_)) => "stored sRGB, uchar",
        };
        let not_observed = match w.colours {
            Some(c) => {
                let count = c.not_observed.iter().filter(|&&o| o).count();
                let vertices = if flag_in_file {
                    Json::Null
                } else {
                    let flags = &c.not_observed;
                    let first = flags.iter().position(|&o| o);
                    arrays.push((
                        NOT_OBSERVED.to_string(),
                        vec![
                            Piece::Bytes(b"[".to_vec()),
                            Piece::Records(
                                flags.len(),
                                Box::new(move |r, out| {
                                    for i in r.filter(|&i| flags[i]) {
                                        if Some(i) != first {
                                            out.push(b',');
                                        }
                                        let _ = write!(out, "{i}");
                                    }
                                    Ok(())
                                }),
                            ),
                            Piece::Bytes(b"]".to_vec()),
                        ],
                    ));
                    json!(NOT_OBSERVED)
                };
                json!({
                    "count": count,
                    "in_file": if flag_in_file { json!("not_observed") } else { Json::Null },
                    "vertices": vertices,
                })
            }
            None => Json::Null,
        };
        let mut doc = json!({
            "schema": "parallaxcraft.surface-export",
            "schema_version": 1,
            "profile_version": PROFILE_VERSION,
            "format": plan.format.name(),
            "files": plan.files.iter().map(|(n, _)| n).collect::<Vec<_>>(),
            "base_name": base,
            "frame": {
                "status": "scale_not_known",
                "units": "model_units",
                "crs": Json::Null,
                "export_transform": t,
                "export_transform_form": "x_file = s * Q * x_internal + d",
                "axes_after_transform": axes,
            },
            "ids": {"surface": self.meta.surface, "component": self.meta.component},
            "effective_confidence_threshold": self.meta.effective_threshold,
            "position_type": plan.position,
            "stated_resolution_model_units": mesh.resolution,
            "origin": plan.origin,
            "origin_note": plan.origin.map(|_| "glTF positions are local to this origin, in glTF units; add it to get the file frame"),
            "gltf_viewing_scale": plan.gltf_scale.map(|s| json!({"value": s, "assumed": true, "for_viewing_only": true})),
            "colour": colour,
            "vertices": plan.vertices,
            "faces": plan.faces,
            "not_observed": not_observed,
            "support": support,
            "losses": self.losses,
        });
        // The keys of the settings are written only when a setting is not its default, so a default
        // export keeps the bytes of the format profile.
        if plan.shift != [0.0; 3] {
            doc["shift"] = json!({
                "value": plan.shift,
                "units": "file units",
                "rule": "subtracted from every position in f64 before the cast; the d of export_transform includes it",
            });
        }
        if let Some(d) = plan.text_digits {
            doc["position_digits"] = json!(d);
        }
        if !plan.parts.is_empty() {
            let one = plan.size_parts.len() <= 1;
            doc["origin_rule"] = json!(origin_rule(plan));
            let nodes = self.cx.gltf_nodes(base)?;
            let precision_nodes = nodes.iter().enumerate().filter(|(_, n)| n.precision).map(|(i, _)| i);
            doc["parts"] = json!(
                plan.parts
                    .iter()
                    .zip(precision_nodes)
                    .map(|(p, node)| {
                        let mut e = json!({
                            "node": node,
                            "translation": p.translation,
                            "faces": p.faces,
                            "vertices": p.vertices,
                        });
                        if !one {
                            e["size_part"] = json!(p.size_part + 1);
                        }
                        e
                    })
                    .collect::<Vec<_>>()
            );
            doc["parts_note"] = json!(if one {
                "node 0 holds every vertex, in the order of the surface, and the faces of no other part; each other node holds the listed faces with its listed surface vertices (repeated), local to origin + translation"
            } else {
                "the main node of each size part holds its vertices and the faces of no other part; each node listed here holds the listed faces with its listed surface vertices (repeated), local to origin + translation"
            });
        }
        if plan.size_parts.len() > 1 {
            doc["parts_index"] = json!(format!("{base}.parts.json"));
            doc["size_parts"] = json!(plan.size_parts.len());
        }
        if w.normals.is_some() {
            doc["normals"] = json!({
                "source": if plan.computed_normals { "computed from the faces, area-weighted" } else { "the surface" },
                "vertices_with_no_face_area": if plan.computed_normals { json!(w.no_area) } else { Json::Null },
                "their_normal_in_the_internal_frame": if plan.computed_normals { json!(NO_NORMAL) } else { Json::Null },
            });
        }
        if mesh.support.is_some() && w.support.is_none() {
            doc["support"] = json!("not written (the confidence setting is off)");
        }
        spliced(&doc, arrays)
    }
}

/// The GLB magic (`glTF`), the chunk types `JSON` and `BIN\0` (glTF 2.0 §4.4).
pub(super) const GLB_MAGIC: u32 = 0x4654_6C67;
pub(super) const GLB_JSON: u32 = 0x4E4F_534A;
pub(super) const GLB_BIN: u32 = 0x004E_4942;
