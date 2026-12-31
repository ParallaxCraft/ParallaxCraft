//! The step after the reconstructions, one cluster of parts at a time (pxc-jp5z): the merge of
//! the sub-models ([`crate::merge`]), then the link decision ([`crate::link`]). Both compare
//! parts only by what they share, so parts that share nothing are never needed at once: a set of
//! many separate components needs the memory of its largest cluster, not that of the set.
//!
//! **Clusters** ([`clusters`]). Two images are in one cluster when a verified pair, a track, a
//! provisional link or a candidate match of an image with no start joins them, directly or
//! through others. A reconstruction chain is so in one cluster with every part that it can meet.
//! A continued run is one cluster: its base has points and cameras all over the set.
//!
//! **One chain at a time in the review mode** (pxc-l3tw). There the parts of a cluster stay
//! apart, so nothing needs two of them at once: the merge reads what they share
//! ([`crate::merge::decide`]: the shared cameras, and the points of the shared tracks with their
//! tolerances), and makes each part from its own chain and the observations that the chain grew
//! on. A partitioned component then needs the memory of its largest sub-model and of the borders.
//! With the global adjustment on, the cluster is held: the merged part is one state of the whole
//! component, which the images left over are grown from and the final adjustment holds too.
//!
//! **One result.** Each cluster runs the functions of the whole set on its own tracks
//! ([`link_clusters`]). What they read of parts elsewhere is small and gathered over all of them
//! first: the calibration of a sensor in its largest part, for an image that no part oriented
//! ([`crate::link`]); in the review mode the one copy of each sensor
//! ([`crate::merge::hold_calibration`]); and the start of a sensor from its attached images
//! ([`crate::attach`]). The trials of an image on a part are seeded by the part's lowest image,
//! not by its place. The result is so that of one cluster of everything, but for the order of
//! the decisions in the records (cluster by cluster) and the numbers of the tracks built from
//! the matches of loops.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use parallaxcraft_camera::Camera;
use serde::{Deserialize, Serialize};

use crate::end::{CalibrationChoice, CalibrationCopy};
use crate::input::{BUILT_TRACKS, SfmInput, TrackImages, TrackIn, TrackSlice, next_built_track};
use crate::link::{Calibrations, LinkRecord, Outcome, PartView, RunOf, apart, decide_in};
use crate::merge::{self, MergeRecord, Parts, calibration_copies, hold_calibration};
use crate::model::Ctx;
use crate::params::Params;
use crate::partition::Partition;
use crate::{ReconRecord, attach, merge_parts, primary_submodels};

/// Images that share tracks, pairs, links or candidate matches with no image outside.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cluster {
    /// Ascending.
    pub images: Vec<u32>,
    /// Its tracks, their observations, and the stationary candidates among them.
    pub tracks: u64,
    pub observations: u64,
    pub stationary: u64,
}

/// The clusters of an input (its tracks are those of `tracks`), by their lowest image: every
/// image is in one, and every track in that of its images.
pub fn clusters(input: &SfmInput, tracks: &TrackImages) -> Vec<Cluster> {
    let mut images: Vec<u32> = input.images.iter().map(|i| i.id).collect();
    images.sort_unstable();
    let place: HashMap<u32, usize> = images.iter().enumerate().map(|(k, i)| (*i, k)).collect();
    let mut parent: Vec<usize> = (0..images.len()).collect();
    fn root(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let mut join = |a: u32, b: u32| {
        let (Some(&a), Some(&b)) = (place.get(&a), place.get(&b)) else { return };
        let (a, b) = (root(&mut parent, a), root(&mut parent, b));
        parent[a.max(b)] = a.min(b);
    };
    let mut waiting: HashMap<u32, Vec<u32>> = HashMap::new();
    for w in &input.waiting {
        for m in &w.matches {
            waiting.entry(m.track).or_default().push(w.image);
        }
    }
    for t in tracks.iter() {
        let Some((first, rest)) = t.images.split_first() else { continue };
        rest.iter().for_each(|i| join(*first, *i));
        waiting.get(&t.id).into_iter().flatten().for_each(|w| join(*first, *w));
    }
    let edges = input.pairs.iter().map(|p| (p.a, p.b)).chain(input.links.iter().map(|l| (l.a, l.b)));
    edges.for_each(|(a, b)| join(a, b));
    if let Some((first, rest)) = images.split_first().filter(|_| input.base.is_some()) {
        rest.iter().for_each(|i| join(*first, *i));
    }
    let mut out: Vec<Cluster> = Vec::new();
    let mut at: HashMap<usize, usize> = HashMap::new();
    let mut cluster_of: HashMap<u32, usize> = HashMap::with_capacity(images.len());
    for (k, i) in images.iter().enumerate() {
        let c = *at.entry(root(&mut parent, k)).or_insert_with(|| {
            out.push(Cluster::default());
            out.len() - 1
        });
        out[c].images.push(*i);
        cluster_of.insert(*i, c);
    }
    for t in tracks.iter() {
        let Some(&c) = t.images.first().and_then(|i| cluster_of.get(i)) else { continue };
        out[c].tracks += 1;
        out[c].observations += t.images.len() as u64;
        out[c].stationary += u64::from(!t.selected);
    }
    out
}

/// Where the step reads the tracks and the reconstructions of a cluster, and puts what it makes
/// of them, so that no two clusters are held at once.
pub trait ClusterStore {
    /// A part that is put away.
    type Part: Clone;
    type Error;

    /// The tracks of a cluster (its place in the list of clusters), in their order.
    fn tracks(&self, cluster: usize) -> Result<Vec<TrackIn>, Self::Error>;
    /// The observations that a chain of `images` grew on, in the order of their tracks
    /// ([`TrackSlice::growth`]).
    fn grown_on(&self, images: &BTreeSet<u32>) -> Result<Vec<TrackIn>, Self::Error>;
    /// The end of the reconstruction chain of a component or sub-model.
    fn unit(&self, unit: usize) -> Result<ReconRecord, Self::Error>;
    fn put(&mut self, part: ReconRecord) -> Result<Self::Part, Self::Error>;
    fn part(&self, part: &Self::Part) -> Result<ReconRecord, Self::Error>;
    /// The tracks of a cluster after its joins, in the place of [`ClusterStore::tracks`].
    fn rebuilt(&mut self, cluster: usize, tracks: Vec<TrackIn>) -> Result<(), Self::Error>;
}

/// The chains of the step, as the plan has them.
#[derive(Clone, Copy, Debug)]
pub struct Units<'a> {
    /// The images of each chain, in their order: a component or a sub-model.
    pub images: &'a [Vec<u32>],
    /// The partition of each component when the parts of the sub-models are merged
    /// ([`crate::merges`]); else empty.
    pub partitions: &'a [Partition],
}

/// What the step made.
#[derive(Clone, Debug)]
pub struct Linked<P> {
    pub record: LinkRecord,
    /// The merge, when there are partitions.
    pub merge: Option<MergeRecord>,
    /// The parts after the step in their order, when a merge or a join made others than those of
    /// the reconstructions ([`ReconRecord::parts`]).
    pub parts: Option<Vec<P>>,
    /// The input after the joins without its tracks ([`ClusterStore::rebuilt`] has those that
    /// changed); `None`: the input stays.
    pub joined: Option<SfmInput>,
}

/// A part before the link decision.
struct Entry<P> {
    cluster: usize,
    /// `None`: the next part of its chain, in the order of the entries.
    put: Option<P>,
    /// Its lowest image (`u32::MAX` with none), and its oriented images.
    lowest: u32,
    poses: usize,
    cameras: BTreeMap<usize, Camera>,
}

impl<P> Entry<P> {
    fn of(cluster: usize, put: Option<P>, input: &SfmInput, part: &ReconRecord) -> Self {
        let lowest = part.images.first().copied().unwrap_or(u32::MAX);
        let cameras = part.cameras(input).unwrap_or_default();
        Self { cluster, put, lowest, poses: part.poses.len(), cameras }
    }
}

/// What a cluster holds of the whole input: the images, pairs, links and waiting images.
struct Shares {
    clusters: Vec<SfmInput>,
}

impl Shares {
    fn of(input: &SfmInput, clusters: &[Cluster]) -> Self {
        let of: HashMap<u32, usize> =
            clusters.iter().enumerate().flat_map(|(c, x)| x.images.iter().map(move |i| (*i, c))).collect();
        let mut out = vec![SfmInput::default(); clusters.len()];
        let mut each = |i: u32, put: &mut dyn FnMut(&mut SfmInput)| {
            if let Some(share) = of.get(&i).and_then(|c| out.get_mut(*c)) {
                put(share);
            }
        };
        input.images.iter().for_each(|x| each(x.id, &mut |s| s.images.push(*x)));
        input.pairs.iter().for_each(|x| each(x.a, &mut |s| s.pairs.push(x.clone())));
        input.links.iter().for_each(|x| each(x.a, &mut |s| s.links.push(x.clone())));
        input.waiting.iter().for_each(|x| each(x.image, &mut |s| s.waiting.push(x.clone())));
        input.loop_pairs.iter().for_each(|x| each(x.0, &mut |s| s.loop_pairs.push(*x)));
        Self { clusters: out }
    }

    /// The input of a cluster on its tracks.
    fn input(&self, whole: &SfmInput, cluster: usize, tracks: Vec<TrackIn>) -> SfmInput {
        SfmInput {
            sensors: whole.sensors.clone(),
            base: whole.base.clone(),
            tracks,
            ..self.clusters[cluster].clone()
        }
    }
}

/// Merges the parts of the reconstructions where there are partitions, then decides the links
/// and the joins (in the review mode none), cluster by cluster. `input` needs no tracks. `keep`:
/// [`crate::link::decide_with`].
pub fn link_clusters<S: ClusterStore>(
    input: &SfmInput,
    params: &Params,
    clusters: &[Cluster],
    units: Units<'_>,
    keep: bool,
    store: &mut S,
) -> Result<Linked<S::Part>, S::Error> {
    let shares = Shares::of(input, clusters);
    let cluster_of: HashMap<u32, usize> =
        clusters.iter().enumerate().flat_map(|(c, x)| x.images.iter().map(move |i| (*i, c))).collect();
    let mut units_of: Vec<Vec<usize>> = vec![vec![]; clusters.len()];
    for (u, images) in units.images.iter().enumerate() {
        if let Some(c) = images.first().and_then(|i| cluster_of.get(i)) {
            units_of[*c].push(u);
        }
    }
    let run = Run { input, params, clusters, shares, units, units_of };
    let (mut entries, merge) = if units.partitions.is_empty() {
        (run.parts_of_chains(units.images.len(), store)?, None)
    } else {
        let (entries, record) = run.merge(units.partitions, store)?;
        (entries, Some(record))
    };
    if !params.global_adjustment {
        let n = entries.len() as u32;
        let record = LinkRecord { round: 1, parts_in: n, parts_out: n, ..Default::default() };
        let parts = merge.is_some().then(|| entries.iter_mut().filter_map(|e| e.put.take()).collect());
        return Ok(Linked { record, merge, parts, joined: None });
    }
    let (record, joined) = run.decide(&entries, keep, store)?;
    let (parts, joined) = match joined {
        Some((input, parts)) => (Some(parts), Some(input)),
        None if merge.is_some() => (Some(entries.into_iter().filter_map(|e| e.put).collect()), None),
        None => (None, None),
    };
    Ok(Linked { record, merge, parts, joined })
}

struct Run<'a> {
    input: &'a SfmInput,
    params: &'a Params,
    clusters: &'a [Cluster],
    shares: Shares,
    units: Units<'a>,
    /// The chains of each cluster.
    units_of: Vec<Vec<usize>>,
}

/// A part after the merge of its cluster.
struct Merged<P> {
    entry: Entry<P>,
    /// Its calibrations, for the one copy that the review mode holds; else none.
    copies: Vec<CalibrationCopy>,
    /// The parts it was made of, numbered in the cluster.
    of: Vec<u32>,
    /// Its chain, when it is a part of that alone.
    unit: Option<usize>,
}

/// The parts of the chains of a cluster, one chain in memory at a time with the observations
/// that it grew on ([`crate::merge::decide`]).
struct Chains<'r, 'a, S> {
    run: &'r Run<'a>,
    cluster: usize,
    store: &'r S,
}

impl<S: ClusterStore> Parts for Chains<'_, '_, S> {
    type Error = S::Error;

    fn records(&self, read: &mut dyn FnMut(usize, &ReconRecord)) -> Result<(), S::Error> {
        for (n, &u) in self.run.units_of[self.cluster].iter().enumerate() {
            let parts = self.store.unit(u)?.parts();
            parts.iter().for_each(|p| read(n, p));
        }
        Ok(())
    }

    fn states(&self, read: &mut dyn FnMut(&Ctx<'_>, usize, &PartView)) -> Result<(), S::Error> {
        let mut k = 0;
        for &u in &self.run.units_of[self.cluster] {
            let input = self.run.chain_input(self.cluster, u, self.store)?;
            let ctx = Ctx::new(&input, self.run.params);
            // Bound first: in the head of the loop the record they come from would live as long.
            let parts = self.store.unit(u)?.parts();
            for part in parts {
                let state = part.recon(&input);
                drop(part);
                if let Some(state) = state {
                    read(&ctx, k, &PartView::new(state));
                }
                k += 1;
            }
        }
        Ok(())
    }
}

/// The parts after a cluster's decision.
struct After<P> {
    /// The number of its first part in the run, and the part.
    root: u32,
    part: P,
}

impl Run<'_> {
    /// Whether the merge joins no parts and reads no base (the review mode; a continued run has
    /// none, but its merge holds the kept cameras of the base with the parts).
    fn apart(&self) -> bool {
        !self.params.global_adjustment && self.input.base.is_none()
    }

    fn cluster_input<S: ClusterStore>(&self, c: usize, store: &S) -> Result<SfmInput, S::Error> {
        Ok(self.shares.input(self.input, c, store.tracks(c)?))
    }

    /// What the parts of chain `u` of cluster `c` are read with: the sensors, the images, and
    /// the observations that the chain grew on.
    fn chain_input<S: ClusterStore>(&self, c: usize, u: usize, store: &S) -> Result<SfmInput, S::Error> {
        Ok(SfmInput {
            sensors: self.input.sensors.clone(),
            images: self.shares.clusters[c].images.clone(),
            tracks: store.grown_on(&self.units.images[u].iter().copied().collect())?,
            ..SfmInput::default()
        })
    }

    /// The merge of cluster `c` in the review mode, which joins no parts: what the parts share is
    /// read first, then each is made from its own chain, so one chain is in memory at a time
    /// ([`crate::merge::decide`]). `counts`: the parts of each chain.
    fn merge_apart<S: ClusterStore>(
        &self,
        c: usize,
        partitions: &[&Partition],
        counts: &mut [u32],
        merged: &mut Vec<Merged<S::Part>>,
        store: &mut S,
    ) -> Result<MergeRecord, S::Error> {
        let primary = primary_submodels(partitions.iter().copied());
        let chains = Chains { run: self, cluster: c, store: &*store };
        let mut sets = merge::decide(self.input, self.params, &primary, false, &chains)?;
        let mut k = 0;
        for &u in &self.units_of[c] {
            let input = self.chain_input(c, u, store)?;
            let ctx = Ctx::new(&input, self.params);
            let parts = store.unit(u)?.parts();
            counts[u] = parts.len() as u32;
            for part in parts {
                let state = part.recon(&input).map(PartView::new);
                let made = sets.part(&ctx, k, &[(k, &part, state.as_ref())]);
                drop((part, state));
                if let Some(made) = made {
                    let copies =
                        made.recon(&input).map(|x| CalibrationCopy::of(&ctx, &x)).unwrap_or_default();
                    let mut entry = Entry::of(c, None, self.input, &made);
                    entry.put = Some(store.put(made)?);
                    merged.push(Merged { entry, copies, of: vec![k as u32], unit: Some(u) });
                }
                k += 1;
            }
        }
        Ok(MergeRecord { merged: vec![], ..sets.record })
    }

    /// The parts of the chains as they are, in their order.
    fn parts_of_chains<S: ClusterStore>(
        &self,
        units: usize,
        store: &S,
    ) -> Result<Vec<Entry<S::Part>>, S::Error> {
        let mut cluster = vec![0usize; units];
        for (c, us) in self.units_of.iter().enumerate() {
            us.iter().for_each(|u| cluster[*u] = c);
        }
        let mut out = Vec::with_capacity(units);
        for (u, &c) in cluster.iter().enumerate() {
            let record = store.unit(u)?;
            let parts = record.earlier.iter().chain([&record]);
            out.extend(parts.map(|p| Entry::of(c, None, self.input, p)));
        }
        Ok(out)
    }

    /// The parts after the merge of each cluster, put away, in the order of their lowest image;
    /// in the review mode with the one calibration of each sensor.
    #[expect(clippy::type_complexity, reason = "the two results of the step")]
    fn merge<S: ClusterStore>(
        &self,
        partitions: &[Partition],
        store: &mut S,
    ) -> Result<(Vec<Entry<S::Part>>, MergeRecord), S::Error> {
        // The partition of each chain.
        let owner: Vec<usize> =
            partitions.iter().enumerate().flat_map(|(p, x)| vec![p; x.submodels.len()]).collect();
        let mut merged: Vec<Merged<S::Part>> = Vec::new();
        let mut records: Vec<MergeRecord> = Vec::new();
        let mut counts = vec![0u32; owner.len()];
        for (c, us) in self.units_of.iter().enumerate() {
            let mut record = MergeRecord::default();
            let own: BTreeSet<usize> = us.iter().filter_map(|u| owner.get(*u)).copied().collect();
            let own: Vec<&Partition> = own.into_iter().map(|p| &partitions[p]).collect();
            if self.apart() {
                record = self.merge_apart(c, &own, &mut counts, &mut merged, store)?;
            } else if !us.is_empty() {
                let input = self.cluster_input(c, store)?;
                let chains = us.iter().map(|&u| store.unit(u)).collect::<Result<Vec<_>, _>>()?;
                for (u, r) in us.iter().zip(&chains) {
                    counts[*u] = 1 + r.earlier.len() as u32;
                }
                let (parts, made) = merge_parts(&input, self.params, own, &chains);
                drop(chains);
                record = made;
                let copies = if self.params.global_adjustment {
                    vec![vec![]; parts.len()]
                } else {
                    calibration_copies(&input, self.params, &parts)
                };
                let of = std::mem::take(&mut record.merged);
                for ((part, copies), of) in parts.into_iter().zip(copies).zip(of) {
                    let mut entry = Entry::of(c, None, self.input, &part);
                    entry.put = Some(store.put(part)?);
                    merged.push(Merged { entry, copies, of, unit: None });
                }
            }
            records.push(record);
        }
        merged.sort_by_key(|m| m.entry.lowest);
        // The numbers of the run: a chain's parts come after those of the chains before it.
        let mut first = Vec::with_capacity(counts.len());
        let mut next = 0;
        for n in &counts {
            first.push(next);
            next += n;
        }
        let numbers: Vec<Vec<u32>> = (self.units_of.iter())
            .map(|us| us.iter().flat_map(|&u| first[u]..first[u] + counts[u]).collect())
            .collect();
        let mut total = MergeRecord::default();
        for ((r, numbers), us) in records.into_iter().zip(&numbers).zip(&self.units_of) {
            let number = |k: &mut u32| *k = numbers.get(*k as usize).copied().unwrap_or(*k);
            total.decisions.extend(r.decisions.into_iter().map(|mut d| {
                d.parts.iter_mut().for_each(number);
                d.submodels = d.submodels.map(|u| us.get(u as usize).map_or(u, |u| *u as u32));
                d
            }));
            total.solves.extend(r.solves.into_iter().map(|mut s| {
                s.parts.iter_mut().for_each(number);
                s
            }));
            total.copies_replaced += r.copies_replaced;
            total.copies_removed += r.copies_removed;
            total.posed_after.extend(r.posed_after);
        }
        total.posed_after.sort_unstable();
        total.merged = merged
            .iter()
            .map(|m| {
                let numbers = &numbers[m.entry.cluster];
                m.of.iter().map(|k| numbers.get(*k as usize).copied().unwrap_or(*k)).collect()
            })
            .collect();
        if !self.params.global_adjustment {
            self.hold_calibration(&mut merged, store)?;
        }
        Ok((merged.into_iter().map(|m| m.entry).collect(), total))
    }

    /// The one calibration of each sensor over all parts, given to every part
    /// ([`crate::merge::hold_calibration`]).
    fn hold_calibration<S: ClusterStore>(
        &self,
        parts: &mut [Merged<S::Part>],
        store: &mut S,
    ) -> Result<(), S::Error> {
        let mut chosen = CalibrationChoice::default();
        parts.iter().for_each(|m| chosen.add(&m.copies));
        let differs = |e: &Entry<S::Part>| {
            e.cameras.iter().any(|(s, own)| chosen.get(s).is_some_and(|c| c.terms() != own.terms()))
        };
        // The parts to fit, by what they are read with: their chain alone, else their cluster.
        let mut changed: BTreeMap<(usize, Option<usize>), Vec<usize>> = BTreeMap::new();
        for (k, m) in parts.iter().enumerate().filter(|(_, m)| differs(&m.entry)) {
            changed.entry((m.entry.cluster, m.unit)).or_default().push(k);
        }
        for ((c, unit), list) in changed {
            let input = match unit {
                Some(u) => self.chain_input(c, u, store)?,
                None => self.cluster_input(c, store)?,
            };
            for k in list {
                let Some(put) = &parts[k].entry.put else { continue };
                let mut part = [store.part(put)?];
                hold_calibration(&input, self.params, &mut part, &chosen);
                let [part] = part;
                parts[k].entry.put = Some(store.put(part)?);
            }
        }
        Ok(())
    }

    /// The parts of a cluster, in the order of their numbers.
    fn load<S: ClusterStore>(
        &self,
        c: usize,
        own: &[usize],
        entries: &[Entry<S::Part>],
        store: &S,
    ) -> Result<Vec<ReconRecord>, S::Error> {
        let mut out = Vec::with_capacity(own.len());
        if own.iter().all(|&k| entries[k].put.is_some()) {
            for p in own.iter().filter_map(|&k| entries[k].put.as_ref()) {
                out.push(store.part(p)?);
            }
        } else {
            for &u in &self.units_of[c] {
                out.extend(store.unit(u)?.parts());
            }
        }
        Ok(out)
    }

    /// The link decision of each cluster on the parts `entries`, numbered by their place there;
    /// when one joined something, the input after the joins and all parts after them.
    #[expect(clippy::type_complexity, reason = "the two results of the step")]
    fn decide<S: ClusterStore>(
        &self,
        entries: &[Entry<S::Part>],
        keep: bool,
        store: &mut S,
    ) -> Result<(LinkRecord, Option<(SfmInput, Vec<S::Part>)>), S::Error> {
        let mut calibrations = Calibrations::default();
        entries.iter().for_each(|e| calibrations.add(e.poses, &e.cameras));
        let mut own: Vec<Vec<usize>> = vec![vec![]; self.clusters.len()];
        entries.iter().enumerate().for_each(|(k, e)| own[e.cluster].push(k));
        // The record of each cluster that has something to decide, and what it joined.
        let mut records: Vec<(usize, LinkRecord, usize)> = Vec::new();
        let mut joined: BTreeMap<usize, SfmInput> = BTreeMap::new();
        let mut after: Vec<(usize, After<S::Part>)> = Vec::new();
        let mut next_track = BUILT_TRACKS;
        for (c, own) in own.iter().enumerate() {
            let share = &self.shares.clusters[c];
            let decides = !share.links.is_empty() || !share.waiting.is_empty();
            if own.len() < 2 && !decides && self.clusters[c].stationary == 0 {
                continue;
            }
            let input = self.cluster_input(c, store)?;
            let parts = self.load(c, own, entries, store)?;
            let numbers: Vec<u32> = own.iter().map(|k| *k as u32).collect();
            let of = RunOf { numbers: &numbers, calibrations: &calibrations, next_track };
            let decided = decide_in(&input, self.params, &parts, keep, &of);
            drop((input, parts));
            if let Some(mut j) = decided.joins {
                next_track = next_built_track(&j.input.tracks).max(next_track);
                store.rebuilt(c, std::mem::take(&mut j.input.tracks))?;
                for (root, part) in j.roots.into_iter().zip(j.parts) {
                    after.push((c, After { root, part: store.put(part)? }));
                }
                joined.insert(c, j.input);
            }
            records.push((c, decided.record, decided.after));
        }
        if joined.is_empty() {
            let numbers = |c: usize| own[c].iter().map(|k| *k as u32).collect();
            let record = total_record(records, entries.len(), entries.len(), &numbers);
            return Ok((record, None));
        }
        // The parts of the clusters that joined nothing, as they are.
        for (c, own) in own.iter().enumerate().filter(|(c, _)| !joined.contains_key(c)) {
            if let [k] = own.as_slice()
                && let Some(put) = &entries[*k].put
            {
                after.push((c, After { root: *k as u32, part: put.clone() }));
                continue;
            }
            let mut parts = self.load(c, own, entries, store)?;
            apart(&mut parts);
            for (k, part) in own.iter().zip(parts) {
                after.push((c, After { root: *k as u32, part: store.put(part)? }));
            }
        }
        // The numbers of the parts after the joins: by their first part.
        let mut numbers: Vec<Vec<u32>> = vec![vec![]; self.clusters.len()];
        let mut order: Vec<usize> = (0..after.len()).collect();
        order.sort_by_key(|&k| after[k].1.root);
        let mut place = vec![0u32; after.len()];
        order.iter().zip(0..).for_each(|(&k, n)| place[k] = n);
        after.iter().zip(&place).for_each(|((c, _), n)| numbers[*c].push(*n));
        let record = total_record(records, entries.len(), after.len(), &|c| numbers[c].clone());
        after.sort_by_key(|(_, a)| a.root);
        let mut parts: Vec<(usize, S::Part)> = after.into_iter().map(|(c, a)| (c, a.part)).collect();

        let mut out = self.input.clone();
        let accepted: BTreeSet<(u32, u32)> = record
            .decisions
            .iter()
            .filter(|d| d.outcome == Outcome::Accepted)
            .flat_map(|d| d.links.iter().copied())
            .collect();
        let mut left: HashMap<(u32, u32), crate::LinkIn> =
            joined.values_mut().flat_map(|j| std::mem::take(&mut j.links)).map(|l| ((l.a, l.b), l)).collect();
        out.links.retain_mut(|l| {
            if let Some(after) = left.remove(&(l.a, l.b)) {
                *l = after;
            }
            !accepted.contains(&(l.a, l.b))
        });
        out.waiting.clear();
        for j in joined.values() {
            out.loop_pairs.extend(j.loop_pairs.iter().copied());
            if j.base.is_some() {
                out.base.clone_from(&j.base);
            }
        }
        out.loop_pairs.sort_unstable();
        out.loop_pairs.dedup();
        self.start_sensors(&mut out, &record, &joined, &mut parts, store)?;
        Ok((record, Some((out, parts.into_iter().map(|(_, p)| p).collect()))))
    }

    /// The sensors of the attached images start from the median focal length over all of them; a
    /// part whose cluster attached some of a sensor's images only has the start of those.
    fn start_sensors<S: ClusterStore>(
        &self,
        out: &mut SfmInput,
        record: &LinkRecord,
        joined: &BTreeMap<usize, SfmInput>,
        parts: &mut [(usize, S::Part)],
        store: &mut S,
    ) -> Result<(), S::Error> {
        let starts = attach::start_sensors(out, &record.attached);
        let sensor_of: HashMap<u32, usize> = out.images.iter().map(|i| (i.id, i.sensor)).collect();
        let mut fix: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for a in &record.attached {
            let (Some(p), Some(&s)) = (a.part, sensor_of.get(&a.image)) else { continue };
            let own = parts.get(p as usize).and_then(|(c, _)| joined.get(c)).map(|j| j.sensors[s].terms);
            if own.is_some() && own != starts.get(&s).copied() {
                fix.entry(p as usize).or_default().insert(s);
            }
        }
        for (p, sensors) in fix {
            let mut part = store.part(&parts[p].1)?;
            for (s, terms) in part.sensors.iter_mut().filter(|(s, _)| sensors.contains(s)) {
                if let Some(start) = starts.get(s) {
                    *terms = *start;
                }
            }
            parts[p].1 = store.put(part)?;
        }
        Ok(())
    }
}

/// The records of the clusters as one; `numbers`: those of the parts of a cluster after the
/// joins.
fn total_record(
    records: Vec<(usize, LinkRecord, usize)>,
    parts_in: usize,
    parts_out: usize,
    numbers: &dyn Fn(usize) -> Vec<u32>,
) -> LinkRecord {
    let mut out =
        LinkRecord { round: 1, parts_in: parts_in as u32, parts_out: parts_out as u32, ..Default::default() };
    let mut last = Vec::new();
    for (c, mut r, after) in records {
        let numbers = numbers(c);
        let number = |k: &mut u32| *k = numbers.get(*k as usize).copied().unwrap_or(*k);
        let mut ends = r.decisions.split_off(after.min(r.decisions.len()));
        ends.iter_mut().flat_map(|d| &mut d.parts).for_each(number);
        for a in &mut r.attached {
            a.part.iter_mut().chain(&mut a.passed).for_each(number);
        }
        out.decisions.extend(r.decisions);
        last.extend(ends);
        out.open.extend(r.open);
        out.attached.extend(r.attached);
        out.tracks_joined += r.tracks_joined;
        out.joins_refused += r.joins_refused;
        out.stationary_candidates += r.stationary_candidates;
        out.stationary_removed += r.stationary_removed;
    }
    out.decisions.extend(last);
    out
}

/// The step on an input with its tracks and reconstructions in memory: the record, the merge,
/// the parts, and the input after the joins with its tracks ([`Linked`]).
pub fn link_in_memory(
    input: &SfmInput,
    params: &Params,
    clusters: &[Cluster],
    units: Units<'_>,
    records: &[ReconRecord],
    keep: bool,
) -> Linked<ReconRecord> {
    let of: HashMap<u32, usize> =
        clusters.iter().enumerate().flat_map(|(c, x)| x.images.iter().map(move |i| (*i, c))).collect();
    let cluster_of = |t: &TrackIn| t.obs.first().and_then(|o| of.get(&o.image)).copied();
    let mut store = InMemory { input, records, cluster_of: &cluster_of, rebuilt: BTreeMap::new() };
    let header = SfmInput { tracks: vec![], ..input.clone() };
    let mut out = match link_clusters(&header, params, clusters, units, keep, &mut store) {
        Ok(out) => out,
        Err(never) => match never {},
    };
    if let Some(joined) = out.joined.as_mut() {
        let rebuilt = store.rebuilt;
        let stay = |t: &&TrackIn| cluster_of(t).is_none_or(|c| !rebuilt.contains_key(&c));
        joined.tracks = input.tracks.iter().filter(stay).cloned().collect();
        joined.tracks.extend(rebuilt.values().flatten().cloned());
        joined.tracks.sort_by_key(|t| t.id);
    }
    out
}

struct InMemory<'a> {
    input: &'a SfmInput,
    records: &'a [ReconRecord],
    cluster_of: &'a dyn Fn(&TrackIn) -> Option<usize>,
    rebuilt: BTreeMap<usize, Vec<TrackIn>>,
}

impl ClusterStore for InMemory<'_> {
    type Part = ReconRecord;
    type Error = std::convert::Infallible;

    fn tracks(&self, cluster: usize) -> Result<Vec<TrackIn>, Self::Error> {
        Ok(self.input.tracks.iter().filter(|t| (self.cluster_of)(t) == Some(cluster)).cloned().collect())
    }

    fn grown_on(&self, images: &BTreeSet<u32>) -> Result<Vec<TrackIn>, Self::Error> {
        let slice = TrackSlice::growth(images);
        let cut = |t: &TrackIn| {
            let mut t = t.clone();
            slice.take(&mut t.obs).then_some(t)
        };
        Ok(self.input.tracks.iter().filter_map(cut).collect())
    }

    fn unit(&self, unit: usize) -> Result<ReconRecord, Self::Error> {
        Ok(self.records[unit].clone())
    }

    fn put(&mut self, part: ReconRecord) -> Result<ReconRecord, Self::Error> {
        Ok(part)
    }

    fn part(&self, part: &ReconRecord) -> Result<ReconRecord, Self::Error> {
        Ok(part.clone())
    }

    fn rebuilt(&mut self, cluster: usize, tracks: Vec<TrackIn>) -> Result<(), Self::Error> {
        self.rebuilt.insert(cluster, tracks);
        Ok(())
    }
}
