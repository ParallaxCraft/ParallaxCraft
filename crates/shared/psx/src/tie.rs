//! The tie points (`point_cloud`): `doc.xml` names `<tracks path count>` (a colour per track),
//! `<points component_id path count>` (x y z in the internal frame and the track id) and
//! `<projections camera_id path count>` (x y in photo pixels, the key point size and the track
//! id, -1 for a projection with no track). The counts in the document are not trusted: the
//! payload's own count is the one read.

use std::collections::BTreeMap;

use crate::chunk::Frame;
use crate::ply;
use crate::{Error, Limits, Result, Source, Zip, attr_u32, parse_xml, read_file};

/// A tie point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TiePoint {
    pub position: [f64; 3],
    pub track: u32,
}

/// A key point of a photo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Projection {
    pub xy: [f64; 2],
    pub size: f64,
    /// The track, or `None` for a key point of no track.
    pub track: Option<u32>,
}

/// The tie-point product.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TiePoints {
    /// The points of each component.
    pub points: BTreeMap<u32, Vec<TiePoint>>,
    /// The colour of each track, by track id.
    pub track_colours: Vec<[u8; 3]>,
    /// The key points of each camera.
    pub projections: BTreeMap<u32, Vec<Projection>>,
}

/// Reads the frame's tie points; `None` when it has none.
pub fn read(source: &dyn Source, frame: &Frame, limits: &Limits) -> Result<Option<TiePoints>> {
    let Some(path) = frame.product("point_cloud") else { return Ok(None) };
    let bytes = read_file(source, path, limits)?;
    let mut zip = Zip::open(path, &bytes, limits)?;
    let doc = parse_xml(path, &zip.need("doc.xml")?)?;
    let mut out = TiePoints::default();
    let ply_of = |zip: &mut Zip<'_>, el: &craft_xml::El| -> Result<ply::Ply> {
        let name = el.attr("path").ok_or_else(|| Error::format(path, "an entry without a path"))?;
        ply::parse(&format!("{path}:{name}"), &zip.need(name)?, limits)
    };
    for el in doc.elements() {
        match el.local() {
            "tracks" => {
                let p = ply_of(&mut zip, el)?;
                if let (Some(r), Some(g), Some(b)) =
                    (p.column("vertex", "red"), p.column("vertex", "green"), p.column("vertex", "blue"))
                {
                    out.track_colours = (0..r.values.len())
                        .map(|i| [r.values[i] as u8, g.values[i] as u8, b.values[i] as u8])
                        .collect();
                }
            }
            "points" => {
                let p = ply_of(&mut zip, el)?;
                let cols = ["x", "y", "z", "id"].map(|n| p.column("vertex", n));
                let [Some(x), Some(y), Some(z), Some(id)] = cols else {
                    return Err(Error::format(path, "points without x y z id"));
                };
                let pts = (0..x.values.len())
                    .map(|i| TiePoint {
                        position: [x.values[i], y.values[i], z.values[i]],
                        track: id.values[i] as u32,
                    })
                    .collect();
                out.points.insert(el.attr_u32("component_id").unwrap_or(0), pts);
            }
            "projections" => {
                let camera = attr_u32(path, el, "camera_id")?;
                let p = ply_of(&mut zip, el)?;
                let cols = ["x", "y", "size", "id"].map(|n| p.column("vertex", n));
                let [Some(x), Some(y), Some(s), Some(id)] = cols else {
                    return Err(Error::format(path, "projections without x y size id"));
                };
                let proj = (0..x.values.len())
                    .map(|i| Projection {
                        xy: [x.values[i], y.values[i]],
                        size: s.values[i],
                        track: (id.values[i] >= 0.0).then_some(id.values[i] as u32),
                    })
                    .collect();
                out.projections.insert(camera, proj);
            }
            _ => {}
        }
    }
    Ok(Some(out))
}
