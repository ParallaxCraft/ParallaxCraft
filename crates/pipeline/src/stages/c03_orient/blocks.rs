//! The tracks of a plan ([`super::OrientPlan`]) in blocks, each a container of its own that the
//! plan names (pxc-jp5z). Almost all of a plan is tracks: the plan task writes them block by
//! block as it reads them from the matches ([`BlockWriter`]), and a task of either chain reads
//! those of its own part ([`TrackSlice`]: a growth the observations in the images of its
//! component or sub-model, which are those that [`super::ComponentSize`] counts; an adjustment
//! the tracks that its group sees), one block at a time, so neither holds the tracks of the
//! whole set. The order of a plan is that of the track ids, in every slice; the link task, which
//! rebuilds the tracks of some parts, writes those first and the others after them, so the blocks
//! may have another.

use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::container::ContainerWriter;
use parallaxcraft_artifact::schema::Schema;
use parallaxcraft_sfm::{ObsIn, TrackIn, TrackSlice};
use parallaxcraft_store::{ArtifactStore, READ_BUDGET, TempScope};
use parallaxcraft_types::ContentHash;

use super::{plan_chunk, plan_error, words, wrong_input};
use crate::task::TaskFailure;

const BLOCK_KIND: &str = "c03.plan_block";
const TRACKS: u32 = 1;
const OBSERVATIONS: u32 = 2;
const IMAGES: u32 = 3;
const TRACK_LEN: usize = 12;
const OBSERVATION_LEN: usize = 24;
const IMAGE_LEN: usize = 4;

/// The observations of a block: it is full with the track that reaches them. A reader holds one
/// block beside its slice (24 MB of observations).
pub const BLOCK_OBSERVATIONS: usize = 1 << 20;

/// A block of the tracks of a plan.
///
/// | Chunk | One element (little-endian) |
/// | --- | --- |
/// | `tracks` | track id `u32`, number of observations `u32`, flags `u32` (bit 0: a stationary candidate, [`TrackIn::stationary`]; else the track is of the tie-point selection) |
/// | `observations` | image `u32`, pixel `f32` × 2, scale `f32`, as the matches product has them, location id `u32`, flags `u32` (bit 0: added by the orientation, [`ObsIn::added`]) |
/// | `images` | the images of the observations `u32`, each once, ascending |
pub const BLOCK_SCHEMA: Schema = Schema {
    kind: BLOCK_KIND,
    version: 1,
    chunks: &[
        plan_chunk(TRACKS, "tracks", Some(TRACK_LEN as u64)),
        plan_chunk(OBSERVATIONS, "observations", Some(OBSERVATION_LEN as u64)),
        plan_chunk(IMAGES, "images", Some(IMAGE_LEN as u64)),
    ],
    max_references: 0,
    record_order: "tracks as they were written (a reader orders them by id); observations by track, in the order of the track",
};

/// A block as the plan names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub name: ContentHash,
    pub tracks: u64,
    pub observations: u64,
}

impl Block {
    /// The length of a stored [`Block`]: its name, its tracks and observations `u64`.
    pub const LEN: usize = 48;

    pub fn encode(blocks: &[Self]) -> Vec<u8> {
        let mut out = Vec::with_capacity(blocks.len() * Self::LEN);
        for b in blocks {
            out.extend_from_slice(b.name.as_bytes());
            out.extend_from_slice(&b.tracks.to_le_bytes());
            out.extend_from_slice(&b.observations.to_le_bytes());
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Vec<Self> {
        let count = |r: &[u8]| u64::from_le_bytes(r.try_into().unwrap_or_default());
        bytes
            .as_chunks::<{ Self::LEN }>()
            .0
            .iter()
            .map(|r| Self {
                name: ContentHash::from_bytes(r[..32].try_into().unwrap_or_default()),
                tracks: count(&r[32..40]),
                observations: count(&r[40..48]),
            })
            .collect()
    }
}

/// Writes the tracks of a plan as blocks while they come.
#[derive(Debug)]
pub struct BlockWriter<'a> {
    store: &'a dyn ArtifactStore,
    scope: &'a TempScope,
    /// The observations that fill a block ([`BLOCK_OBSERVATIONS`]; fewer in the tests).
    full: usize,
    tracks: Vec<u8>,
    observations: Vec<u8>,
    /// Whether each image has an observation in the block.
    images: Vec<bool>,
    blocks: Vec<Block>,
}

impl<'a> BlockWriter<'a> {
    pub fn new(store: &'a dyn ArtifactStore, scope: &'a TempScope, full: usize) -> Self {
        let (tracks, observations, images) = Default::default();
        Self { store, scope, full, tracks, observations, images, blocks: vec![] }
    }

    /// The next track of the plan.
    pub fn push(&mut self, t: &TrackIn) -> Result<(), TaskFailure> {
        if t.selected == t.stationary {
            return Err(plan_error(format!("track {} is not one of the selection or the candidates", t.id)));
        }
        let len = u32::try_from(t.obs.len()).map_err(plan_error)?;
        for v in [t.id, len, u32::from(t.stationary)] {
            self.tracks.extend_from_slice(&v.to_le_bytes());
        }
        for o in &t.obs {
            let i = o.image as usize;
            if i >= self.images.len() {
                self.images.resize(i + 1, false);
            }
            self.images[i] = true;
            self.observations.extend_from_slice(&o.image.to_le_bytes());
            for v in [o.pixel[0], o.pixel[1], o.scale] {
                // The values come from the `f32` of the matches product, so this loses nothing.
                let stored = v as f32;
                if f64::from(stored).to_bits() != v.to_bits() {
                    return Err(plan_error(format!("track {}: {v} is not a 32-bit value", t.id)));
                }
                self.observations.extend_from_slice(&stored.to_le_bytes());
            }
            self.observations.extend_from_slice(&o.location.to_le_bytes());
            self.observations.extend_from_slice(&u32::from(o.added).to_le_bytes());
        }
        if self.observations.len() / OBSERVATION_LEN >= self.full { self.flush() } else { Ok(()) }
    }

    fn flush(&mut self) -> Result<(), TaskFailure> {
        let tracks = (self.tracks.len() / TRACK_LEN) as u64;
        if tracks == 0 {
            return Ok(());
        }
        let observations = (self.observations.len() / OBSERVATION_LEN) as u64;
        let seen = std::mem::take(&mut self.images);
        let images: Vec<u8> =
            (0u32..).zip(seen).filter(|(_, seen)| *seen).flat_map(|(i, _)| i.to_le_bytes()).collect();
        let mut w = ContainerWriter::new(BLOCK_KIND, BLOCK_SCHEMA.version).map_err(plan_error)?;
        w.chunk(TRACKS, tracks, std::mem::take(&mut self.tracks))
            .and_then(|w| w.chunk(OBSERVATIONS, observations, std::mem::take(&mut self.observations)))
            .and_then(|w| w.chunk(IMAGES, (images.len() / IMAGE_LEN) as u64, images))
            .map_err(plan_error)?;
        let (_, bytes) = w.finish().map_err(plan_error)?;
        let name = self.store.put(self.scope, &bytes, NameRule::Container)?.name;
        self.blocks.push(Block { name, tracks, observations });
        Ok(())
    }

    /// The blocks of the tracks, in the order they came.
    pub fn finish(mut self) -> Result<Vec<Block>, TaskFailure> {
        self.flush()?;
        Ok(self.blocks)
    }
}

/// Reads the tracks of `slice` from the blocks of a plan, checked, in the order of the plan.
pub fn read_tracks(
    store: &dyn ArtifactStore,
    blocks: &[Block],
    slice: &TrackSlice,
) -> Result<Vec<TrackIn>, TaskFailure> {
    let mut out = Vec::new();
    each_track(store, blocks, slice, &mut |t| {
        out.push(t);
        Ok(())
    })?;
    if !out.is_sorted_by_key(|t| t.id) {
        out.sort_by_key(|t| t.id);
    }
    Ok(out)
}

/// Gives the tracks of `slice` in the order of the blocks, holding one block at a time. Of a
/// block with no image of the slice only the images are read.
pub fn each_track(
    store: &dyn ArtifactStore,
    blocks: &[Block],
    slice: &TrackSlice,
    each: &mut dyn FnMut(TrackIn) -> Result<(), TaskFailure>,
) -> Result<(), TaskFailure> {
    let mut obs: Vec<ObsIn> = Vec::new();
    for b in blocks {
        let bad = |e: String| wrong_input(format!("the plan's block {}: {e}", b.name));
        let mut c = store.open_container(&b.name, &READ_BUDGET)?;
        BLOCK_SCHEMA.check_head(c.head()).map_err(|e| bad(e.to_string()))?;
        let images = c.chunk(IMAGES, &READ_BUDGET)?;
        let mut images = images.as_chunks::<IMAGE_LEN>().0.iter().map(|w| u32::from_le_bytes(*w));
        if !images.any(|i| slice.asks(i)) {
            continue;
        }
        let chunks = c.chunks(&[TRACKS, OBSERVATIONS], &READ_BUDGET)?;
        let [tracks, observations] = chunks.as_slice() else { return Err(bad("two chunks".into())) };
        let (tracks, records) =
            (tracks.as_chunks::<TRACK_LEN>().0, observations.as_chunks::<OBSERVATION_LEN>().0);
        if (tracks.len() as u64, records.len() as u64) != (b.tracks, b.observations) {
            return Err(bad("other counts than the plan's".into()));
        }
        let mut rest = records;
        for t in tracks {
            let [id, len, flags] = words(t);
            let (records, after) = rest
                .split_at_checked(len as usize)
                .ok_or_else(|| bad(format!("track {id} is longer than the observations")))?;
            rest = after;
            obs.clear();
            obs.extend(records.iter().map(|o| {
                let [image, x, y, scale, location, flags] = words(o);
                let value = |bits: u32| f64::from(f32::from_bits(bits));
                let pixel = [value(x), value(y)];
                ObsIn { image, pixel, scale: value(scale), location, added: flags & 1 != 0 }
            }));
            if slice.take(&mut obs) {
                let stationary = flags & 1 != 0;
                // Copied to its own length: a filtered list would keep the room of its growth.
                each(TrackIn { id, selected: !stationary, obs: obs.to_vec(), stationary })?;
            }
        }
        if !rest.is_empty() {
            return Err(bad(format!("{} observations of no track", rest.len())));
        }
    }
    Ok(())
}
