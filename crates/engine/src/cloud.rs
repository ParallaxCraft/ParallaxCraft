//! Queries of a published dense cloud: the support histogram and the points that a confidence
//! threshold keeps (plans/fv/dense.md §5.11; app subplan §3.5, §6.5; MVP-C7).
//!
//! Every query is read-only. It names a cloud (a product header of this project), and a
//! threshold: a value, or the one saved in a revision (the head when none is named). The
//! counts come from the stored support histogram, so a change of the value in a dialog never
//! reads the cloud; a cloud with no histogram gives "not known", never 0. A page of points
//! reads only the support column of the blocks to find the kept points, then the blocks that
//! hold them. Nothing in a stored cloud is changed, copied, or deleted.
//!
//! `cloud.levels` gives the octree of the cloud (`parallaxcraft_pointcloud::levels`, M4-04) to the
//! 3D view, for display only: its nodes, or the points of one node, a read of that node's block
//! alone. It takes no threshold (the view does not filter).

use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;

use parallaxcraft_artifact::product::ProductContent;
use parallaxcraft_commands::{
    CloudLevelNode, CloudLevels, CloudPoint, Query, QueryResult, Status, SupportCounts, ThresholdChoice,
};
use parallaxcraft_pointcloud::CloudError;
use parallaxcraft_pointcloud::block::{self, Point, PointBlock, SUPPORT_CHUNK};
use parallaxcraft_pointcloud::cloud::{CLOUD_PRODUCT, CloudRefs};
use parallaxcraft_pointcloud::histogram::SupportHistogram;
use parallaxcraft_pointcloud::levels::{self, Levels};
use parallaxcraft_pointcloud::page::{self, KeyPage, MAX_PAGE, PointKey, Spread};
use parallaxcraft_project::{OpenMode, Project, ProjectError, Revision};
use parallaxcraft_store::{ArtifactStore, READ_BUDGET};
use parallaxcraft_types::{ConfidenceFilter, ConfidenceThreshold, ContentHash};

use crate::decoded::LastDecoded;
use crate::{Engine, EngineError};

/// The octree the view reads (one slot, as the decoded surface of `surface.mesh`): the view asks for
/// it node after node.
static OCTREE: LastDecoded<Octree> = LastDecoded::new();

/// The octree of a cloud as `cloud.levels` gives it.
#[derive(Debug)]
struct Octree {
    levels: CloudLevels,
    /// The block of each node.
    blocks: Vec<ContentHash>,
}

/// A page of the points that a threshold keeps.
#[derive(Clone, Debug, PartialEq)]
pub struct PointsPage {
    /// The points in the order of the cloud.
    pub points: Vec<(PointKey, Point)>,
    /// The first point of the next page, when there is one.
    pub next: Option<PointKey>,
}

impl From<CloudError> for EngineError {
    fn from(e: CloudError) -> Self {
        match e {
            CloudError::Invalid(_) | CloudError::ZeroSupport { .. } => EngineError::Refused(e.to_string()),
            CloudError::Damaged(_) => EngineError::Project(ProjectError::Damaged(e.to_string())),
        }
    }
}

fn store_error(e: parallaxcraft_store::StoreError) -> EngineError {
    EngineError::Project(ProjectError::from(e))
}

impl Engine {
    /// The filter of a query (the threshold and the maximum, when there is one), and the
    /// revision it was read from (none for a given value).
    pub fn resolve_threshold(
        &self,
        choice: &ThresholdChoice,
    ) -> Result<(ConfidenceFilter, Option<ContentHash>), EngineError> {
        resolve_threshold(self.project(), None, choice)
    }

    /// The support histogram of a published cloud, or none: not known.
    pub fn cloud_histogram(&self, cloud: &ContentHash) -> Result<Option<SupportHistogram>, EngineError> {
        let refs = cloud_refs(self.project(), &self.project().current_head()?.1, cloud)?;
        cloud_histogram(self.project(), &refs)
    }

    /// A page of the points of the sample `spread` that `filter` keeps, from `from` (inclusive)
    /// on, at most `limit` (1 to [`MAX_PAGE`]). The filter reads the support column only.
    pub fn cloud_points_page(
        &self,
        cloud: &ContentHash,
        filter: impl Into<ConfidenceFilter>,
        spread: &Spread,
        from: Option<PointKey>,
        limit: usize,
    ) -> Result<PointsPage, EngineError> {
        if !(1..=MAX_PAGE).contains(&limit) {
            return Err(EngineError::Refused(format!("limit: a page holds 1 to {MAX_PAGE} points")));
        }
        let refs = cloud_refs(self.project(), &self.project().current_head()?.1, cloud)?;
        cloud_points_page(self.project(), &refs, filter.into(), spread, from, limit)
    }
}

/// The filter of `choice` and the revision it was read from; `head` (the current revision, read
/// once by the caller, else here) is needed for the saved value of the head only.
fn resolve_threshold(
    project: &Project,
    head: Option<&(ContentHash, Revision)>,
    choice: &ThresholdChoice,
) -> Result<(ConfidenceFilter, Option<ContentHash>), EngineError> {
    let refuse = |e: parallaxcraft_types::ThresholdError| EngineError::Refused(format!("threshold: {e}"));
    match choice {
        ThresholdChoice::Value { value } => {
            Ok((ConfidenceThreshold::new(*value).map_err(refuse)?.into(), None))
        }
        ThresholdChoice::Range { min, max } => {
            let min = ConfidenceThreshold::new(*min).map_err(refuse)?;
            let max = ConfidenceThreshold::new(*max).map_err(refuse)?;
            Ok((ConfidenceFilter::new(min, Some(max)).map_err(refuse)?, None))
        }
        ThresholdChoice::Saved { revision } => {
            let (hash, revision) = match (revision, head) {
                (Some(text), _) => {
                    let hash = parse_hash(text, "revision")?;
                    (hash, project.read_revision(&hash)?)
                }
                (None, Some((hash, revision))) => (*hash, revision.clone()),
                (None, None) => project.current_head()?,
            };
            Ok((revision.effective_confidence_filter().map_err(refuse)?, Some(hash)))
        }
    }
}

/// Refuses a product that this project did not publish, or that is not a dense cloud.
fn check_published(head: &Revision, cloud: &ContentHash) -> Result<(), EngineError> {
    let published = head
        .block(Revision::SETTINGS_BLOCK)
        .is_some_and(|b| b.products.iter().any(|p| p.header == *cloud && p.kind == CLOUD_PRODUCT));
    if published {
        Ok(())
    } else {
        Err(EngineError::Refused(format!("{cloud} is not a published dense cloud of this project")))
    }
}

/// The octree of a published cloud, checked against the cloud's points; refused for a cloud made
/// without one.
fn read_octree(project: &Project, head: &Revision, cloud: &ContentHash) -> Result<Octree, EngineError> {
    let refs = cloud_refs(project, head, cloud)?;
    let Some(name) = refs.levels else {
        return Err(EngineError::Refused(format!("the dense cloud {cloud} has no levels of detail")));
    };
    let bytes = project.store().get(&name, &levels::READ_BUDGET).map_err(store_error)?;
    let octree = Levels::decode(&name, &bytes)?;
    octree.check(refs.points)?;
    let mut nodes: Vec<CloudLevelNode> = octree
        .nodes
        .iter()
        .map(|n| {
            let cube = octree.cube.of(&n.key);
            CloudLevelNode {
                lo: cube.min,
                hi: cube.min.map(|v| v + cube.side),
                children: Vec::new(),
                error: 0.0,
                points: u64::from(n.points),
            }
        })
        .collect();
    // The nodes are in key order (`check`), so the children of a node come in one order.
    for (i, n) in octree.nodes.iter().enumerate() {
        let parent = n.key.parent().and_then(|p| octree.nodes.binary_search_by(|m| m.key.cmp(&p)).ok());
        if let (Some(p), Ok(i)) = (parent.and_then(|p| nodes.get_mut(p)), u32::try_from(i)) {
            p.children.push(i);
            p.error = (p.hi[0] - p.lo[0]) / f64::from(1u32 << octree.grid_bits);
        }
    }
    let blocks = octree.nodes.iter().map(|n| n.hash).collect();
    Ok(Octree { levels: CloudLevels { stored_points: refs.points, nodes }, blocks })
}

/// The header of a published cloud and what it names. A product that this project did not
/// publish, or that is not a dense cloud, is refused.
fn cloud_refs(project: &Project, head: &Revision, cloud: &ContentHash) -> Result<CloudRefs, EngineError> {
    check_published(head, cloud)?;
    let bytes = project.store().get(cloud, &READ_BUDGET).map_err(store_error)?;
    let content = ProductContent::decode(cloud, &bytes).map_err(|e| EngineError::Refused(e.to_string()))?;
    Ok(CloudRefs::from_content(&content)?)
}

/// The support histogram of a cloud, or none: not known.
fn cloud_histogram(project: &Project, refs: &CloudRefs) -> Result<Option<SupportHistogram>, EngineError> {
    let Some(name) = refs.histogram else {
        return Ok(None);
    };
    let bytes = project.store().get(&name, &READ_BUDGET).map_err(store_error)?;
    let histogram = SupportHistogram::from_bytes(&bytes)?;
    if histogram.total() != refs.points {
        return Err(CloudError::Damaged(format!(
            "the histogram counts {} points, the cloud header {}",
            histogram.total(),
            refs.points
        ))
        .into());
    }
    Ok(Some(histogram))
}

/// A page of the points of a cloud (see [`Engine::cloud_points_page`]; `limit` is checked).
/// The blocks that hold its points are read and checked in parallel, each once.
fn cloud_points_page(
    project: &Project,
    refs: &CloudRefs,
    filter: ConfidenceFilter,
    spread: &Spread,
    from: Option<PointKey>,
    limit: usize,
) -> Result<PointsPage, EngineError> {
    let start = from.unwrap_or(PointKey { block: 0, index: 0 });
    if start.block as usize > refs.blocks.len().saturating_sub(1)
        && (from.is_some() || !refs.blocks.is_empty())
    {
        return Err(EngineError::Refused(format!("from: {start} is not a point of this cloud")));
    }
    let store = project.store();
    // The support column of a block: a ranged read, checked.
    let column = |b: usize| -> Result<Vec<u8>, EngineError> {
        let name = refs.blocks.get(b).ok_or_else(|| CloudError::Damaged("a block is missing".into()))?;
        let head = store.head(name, &block::READ_BUDGET).map_err(store_error)?;
        let count = block::check_head(&head)?;
        let support = store.chunk(name, &head, SUPPORT_CHUNK, &block::READ_BUDGET).map_err(store_error)?;
        if support.len() as u64 != count {
            return Err(CloudError::Damaged("the support column has the wrong length".into()).into());
        }
        block::check_support(&support)?;
        Ok(support)
    };
    let KeyPage { keys, next } = page::page(refs.blocks.len(), column, filter, spread, from, limit)?;
    // The blocks that hold a point of the page, read and checked in parallel, each once.
    let wanted: Vec<u32> = keys.iter().map(|k| k.block).collect::<BTreeSet<_>>().into_iter().collect();
    let read: Vec<(u32, PointBlock)> = wanted
        .par_iter()
        .map(|&b| {
            let name = refs
                .blocks
                .get(b as usize)
                .ok_or_else(|| CloudError::Damaged("a kept point is in no block".into()))?;
            let bytes = store.get(name, &block::READ_BUDGET).map_err(store_error)?;
            Ok((b, PointBlock::decode(name, &bytes)?))
        })
        .collect::<Result<_, EngineError>>()?;
    let blocks: BTreeMap<u32, PointBlock> = read.into_iter().collect();
    let mut points = Vec::with_capacity(keys.len());
    for key in keys {
        let point = blocks
            .get(&key.block)
            .and_then(|b| b.point(key.index as usize))
            .ok_or_else(|| CloudError::Damaged(format!("the point {key} is not in its block")))?;
        points.push((key, point));
    }
    Ok(PointsPage { points, next })
}

fn parse_hash(text: &str, what: &str) -> Result<ContentHash, EngineError> {
    text.parse().map_err(|_| EngineError::Refused(format!("{what}: {text:?} is not an artifact name")))
}

/// A point of an answer, by its `key`.
fn wire_point(key: String, p: &Point) -> CloudPoint {
    CloudPoint { key, position: p.position, normal: p.normal, colour: p.colour, support: p.support }
}

/// Answers a query for the in-process client: it opens the project read-only, alone (no job
/// state is loaded), and reads its heads once.
pub(crate) fn answer(node: &str, query: Query) -> QueryResult {
    let name = match &query {
        Query::CloudHistogram { .. } => "cloud.histogram",
        Query::CloudPoints { .. } => "cloud.points",
        Query::CloudLevels { .. } => "cloud.levels",
        _ => "cloud",
    };
    run(node, query).unwrap_or_else(|e| {
        let status = match &e {
            EngineError::Refused(_) | EngineError::Conflict(_) => Status::Refused,
            EngineError::Project(ProjectError::NotAProject(_)) => Status::Refused,
            _ => Status::Failed,
        };
        QueryResult::refused(name, status, e.to_string())
    })
}

fn run(node: &str, query: Query) -> Result<QueryResult, EngineError> {
    match query {
        Query::CloudHistogram { project, cloud, threshold } => {
            let project = Project::open(&project, OpenMode::ReadOnly, node)?;
            let head = project.current_head()?;
            let cloud = parse_hash(&cloud, "cloud")?;
            let (filter, revision) = resolve_threshold(&project, Some(&head), &threshold)?;
            let mut r = QueryResult::new("cloud.histogram", Status::Ok);
            r.cloud = Some(cloud.to_hex());
            r.revision = revision.map(|h| h.to_hex());
            r.threshold = Some(filter.min.get());
            r.threshold_max = filter.max.map(ConfidenceThreshold::get);
            match cloud_histogram(&project, &cloud_refs(&project, &head.1, &cloud)?)? {
                Some(h) => {
                    r.counts = Some(SupportCounts {
                        total: h.total(),
                        kept: h.kept_in(filter),
                        below: h.below(filter.min),
                        above: h.above(filter),
                    });
                    r.histogram = Some(h.counts().to_vec());
                }
                None => r.reasons.push("not known: the cloud has no stored support histogram".into()),
            }
            Ok(r)
        }
        Query::CloudPoints { project, cloud, threshold, from, limit, spread } => {
            let project = Project::open(&project, OpenMode::ReadOnly, node)?;
            let head = project.current_head()?;
            let cloud = parse_hash(&cloud, "cloud")?;
            let (filter, revision) = resolve_threshold(&project, Some(&head), &threshold)?;
            let from = from
                .map(|text| {
                    PointKey::parse(&text)
                        .ok_or_else(|| EngineError::Refused(format!("from: {text:?} is not a point key")))
                })
                .transpose()?;
            let limit = usize::try_from(limit)
                .map_err(|_| EngineError::Refused(format!("limit: a page holds 1 to {MAX_PAGE} points")))?;
            let spread = match spread {
                None => Spread::ALL,
                Some(s) => {
                    let number = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
                    Spread::new(number(s.stride), number(s.first_rank)..number(s.end_rank))
                        .map_err(|e| EngineError::Refused(format!("spread: {e}")))?
                }
            };
            if !(1..=MAX_PAGE).contains(&limit) {
                return Err(EngineError::Refused(format!("limit: a page holds 1 to {MAX_PAGE} points")));
            }
            let refs = cloud_refs(&project, &head.1, &cloud)?;
            let page = cloud_points_page(&project, &refs, filter, &spread, from, limit)?;
            let mut r = QueryResult::new("cloud.points", Status::Ok);
            r.cloud = Some(cloud.to_hex());
            r.revision = revision.map(|h| h.to_hex());
            r.threshold = Some(filter.min.get());
            r.threshold_max = filter.max.map(ConfidenceThreshold::get);
            r.points = page.points.into_iter().map(|(key, p)| wire_point(key.to_string(), &p)).collect();
            r.next = page.next.map(|k| k.to_string());
            Ok(r)
        }
        Query::CloudLevels { project, cloud, node: wanted } => {
            let project = Project::open(&project, OpenMode::ReadOnly, node)?;
            let (_, head) = project.current_head()?;
            let cloud = parse_hash(&cloud, "cloud")?;
            check_published(&head, &cloud)?;
            let octree = OCTREE.get(&cloud, || read_octree(&project, &head, &cloud))?;
            let mut r = QueryResult::new("cloud.levels", Status::Ok);
            r.cloud = Some(cloud.to_hex());
            let Some(wanted) = wanted else {
                r.cloud_levels = Some(Box::new(octree.levels.clone()));
                return Ok(r);
            };
            let name = octree.blocks.get(wanted as usize).ok_or_else(|| {
                EngineError::Refused(format!("node {wanted}: the octree has {} nodes", octree.blocks.len()))
            })?;
            let bytes = project.store().get(name, &block::READ_BUDGET).map_err(store_error)?;
            let block = PointBlock::decode(name, &bytes)?;
            r.points = (0..block.len())
                .filter_map(|i| block.point(i))
                .map(|p| wire_point(format!("point:{:016x}", levels::priority(&p)), &p))
                .collect();
            Ok(r)
        }
        _ => Err(EngineError::Refused("not a cloud query".into())),
    }
}
