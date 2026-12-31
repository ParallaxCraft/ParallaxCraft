//! The payloads of a `dense_cloud` product header that C7 reads (see the crate document).

use parallaxcraft_artifact::product::ProductContent;
use parallaxcraft_types::ContentHash;

use crate::CloudError;
use crate::levels::LEVELS_ROLE;

/// The product kind of a dense cloud.
pub const CLOUD_PRODUCT: &str = "dense_cloud";
/// The role of block `n`: `points:` and `n` as six decimal digits.
pub const BLOCK_ROLE_PREFIX: &str = "points:";
/// The role of the support histogram.
pub const HISTOGRAM_ROLE: &str = "support_histogram";
/// The `usable` entry that holds the number of points.
pub const USABLE_POINTS: &str = "points";
/// The `usable` entry with the number of points that have a colour: all of them, or 0 for a
/// cloud made with the C6 setting `colours = off` (its blocks have no colour column). A cloud
/// without the entry has colours.
pub const USABLE_COLOURED: &str = "coloured_points";

/// The role of block `index`.
pub fn block_role(index: u32) -> String {
    format!("{BLOCK_ROLE_PREFIX}{index:06}")
}

/// What a cloud header names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CloudRefs {
    /// The blocks, in point order.
    pub blocks: Vec<ContentHash>,
    /// The support histogram, when the cloud has one.
    pub histogram: Option<ContentHash>,
    /// The hierarchy of its octree with levels of detail ([`crate::levels`]), when it has one.
    pub levels: Option<ContentHash>,
    /// The number of points that the header states.
    pub points: u64,
}

impl CloudRefs {
    /// Reads the payload roles of a cloud header. The block roles must run from 0 with no gap
    /// and no repeat; a header of another product kind is refused.
    pub fn from_content(content: &ProductContent) -> Result<Self, CloudError> {
        if content.product != CLOUD_PRODUCT {
            return Err(CloudError::Invalid(format!("a {} is not a dense cloud", content.product)));
        }
        let mut blocks: Vec<(&str, ContentHash)> = Vec::new();
        let (mut histogram, mut levels) = (None, None);
        for p in &content.payloads {
            if p.role == HISTOGRAM_ROLE {
                if histogram.replace(p.hash).is_some() {
                    return Err(CloudError::Invalid("two support histograms".into()));
                }
            } else if p.role == LEVELS_ROLE {
                if levels.replace(p.hash).is_some() {
                    return Err(CloudError::Invalid("two octrees".into()));
                }
            } else if p.role.starts_with(BLOCK_ROLE_PREFIX) {
                blocks.push((p.role.as_str(), p.hash));
            }
        }
        blocks.sort();
        for (n, (role, _)) in blocks.iter().enumerate() {
            if u32::try_from(n).map(block_role).as_deref() != Ok(*role) {
                return Err(CloudError::Invalid(format!("the block roles are not 0, 1, 2, ...: {role}")));
            }
        }
        let points = content
            .usable
            .get(USABLE_POINTS)
            .and_then(|t| parallaxcraft_types::u64_text::parse(t))
            .ok_or_else(|| CloudError::Invalid("the cloud header states no number of points".into()))?;
        Ok(Self { blocks: blocks.into_iter().map(|(_, h)| h).collect(), histogram, levels, points })
    }
}
