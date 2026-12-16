//! The depth task groups of C5 (plans/fv/jobs.md §4.4 "Depth tasks are groups", §4.7 "Depth
//! working sets"; dense row M4-03; pxc-diy0): which reference views a pass A task computes, in
//! which order, and in which slot of the task's images on the device each image it reads stays.
//!
//! A pass A task of one view read its reference and 16 neighbour images, each a packed view of
//! the scratch cache (81 MB at 1/2 on `gopro-415`), and wrote them to the device: 7,041 reads for
//! 415 tasks. A group of views that share their neighbours reads an image once while it stays
//! on the device for the next view that reads it. The plan cuts the neighbour graph into groups
//! ([`cut`]); a task keeps its images in as many slots as one view reads at most, so it holds no
//! more device memory than a task of one view, and [`slot_plan`] gives each image the slot whose
//! image is read again last (the furthest next use, which needs the fewest reads for a known
//! order of single reads). Counted on the view plan of `gopro-415` at 1/2 (415 views, 16 neighbours;
//! reads per view): one view a task 16.97; groups of 4 views 7.86, 8 views 6.46, 13 views 6.09,
//! 16 views 6.00, 26 views 5.87. A filter starts only when the groups of its view and of its
//! neighbours have their end, so groups of fewer views end in rounds that the filters overlap
//! ([`MOST_VIEWS`]).
//!
//! All of it is work splitting (settings.md, pxc-m8j row 1): the maps are the same, whatever the
//! groups.

use std::collections::{BTreeMap, BTreeSet};

/// The most views of a group. Measured on 64 photos of `gopro-415` at 1/2 (pxc-diy0, one GPU
/// node of 7 places): one round of 7 groups of 9 or 10 views read 4.6 images a view, not 16.8,
/// and ran pass A in 398 s of tasks, not 498 s; but no filter started before the groups ended at
/// 60 s (before, two ran beside pass A from 10 s), so C5 took 119.6 s, not 123.5 s. A model of the
/// node with these costs (pass A by the reads of its group, a filter waits for its items' groups):
/// on `gopro-415`, at most 4 views 671 s, 8 views 668 s, 16 views 677 s, one view 727 s; on the 64
/// photos 105 s, 109 s, 113 s, 109 s. Groups of 8 views read 6.5 images a view on `gopro-415`
/// (module doc), and a task of them takes about 50 s.
pub const MOST_VIEWS: usize = 8;

/// The number of groups of `views` views for a node that runs `places` pass A tasks at once: a
/// multiple of `places`, so each round of groups fills the node, with groups of at most
/// [`MOST_VIEWS`] views, and never more groups than views. 415 views on 8 places: 56 groups of 7
/// or 8; 64 views: 8 of 8; 28 views: 8 of 3 or 4.
pub fn group_count(views: usize, places: usize) -> usize {
    let places = places.max(1);
    let rounds = views.div_ceil(places.saturating_mul(MOST_VIEWS)).max(1);
    rounds.saturating_mul(places).min(views).max(1)
}

/// Cuts units (each a physical image with its views) into `count` groups (plans/fv/jobs.md §4.4:
/// most neighbours of a reference in its own group). `reads[u]`: the images unit `u` reads (its
/// own and its neighbours', as indices of any numbering); `views[u]`: its views. A group grows
/// from the first unit not yet taken by the unit that reads the most images the group reads
/// already (the first of equals; with none, the first not taken), until it holds its share of
/// the views. Each unit is in one group; the groups are in the order they were cut, their units
/// in the order they were taken, which is the order the task computes them in ([`slot_plan`]).
pub fn cut(reads: &[Vec<usize>], views: &[usize], count: usize) -> Vec<Vec<usize>> {
    let total: usize = views.iter().sum();
    let count = count.clamp(1, reads.len().max(1));
    // The units that read each image.
    let mut readers: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (u, r) in reads.iter().enumerate() {
        for i in r.iter().collect::<BTreeSet<_>>() {
            readers.entry(*i).or_default().push(u);
        }
    }
    let mut taken = vec![false; reads.len()];
    let mut groups = Vec::with_capacity(count);
    let (mut placed, mut next) = (0usize, 0usize);
    for g in 0..count {
        if next >= reads.len() {
            break;
        }
        // The views this group takes: its share of those left, so the sizes differ by one view.
        let share = (total - placed).div_ceil(count - g);
        let mut group = Vec::new();
        let mut held: BTreeSet<usize> = BTreeSet::new();
        // Per unit not taken: how many of its images the group reads.
        let mut shared: BTreeMap<usize, usize> = BTreeMap::new();
        let mut size = 0usize;
        while size < share {
            let best = shared.iter().max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0))).map(|(u, _)| *u);
            let unit = match best {
                Some(u) => u,
                None => {
                    while next < reads.len() && taken[next] {
                        next += 1;
                    }
                    if next >= reads.len() {
                        break;
                    }
                    next
                }
            };
            taken[unit] = true;
            shared.remove(&unit);
            group.push(unit);
            size += views[unit];
            for i in &reads[unit] {
                if held.insert(*i) {
                    for r in readers.get(i).into_iter().flatten().filter(|r| !taken[**r]) {
                        *shared.entry(*r).or_default() += 1;
                    }
                }
            }
        }
        placed += size;
        groups.push(group);
    }
    // Units the shares left (only with fewer views than units can none remain).
    let rest: Vec<usize> = (0..reads.len()).filter(|u| !taken[*u]).collect();
    if let Some(last) = groups.last_mut() {
        last.extend(rest);
    }
    groups.retain(|g| !g.is_empty());
    groups
}

/// The pass A tasks of a stage (plans/fv/jobs.md §4.4), in plan order, by name with their
/// items: `items[u]` the items (views) of image `u`, `reads[u]` the images it reads (itself and
/// its neighbours, as image indices), `grouped[u]` whether it goes in a group. The grouped
/// images are [`cut`] into `count` groups `a-g<k>`; each view of any other image is a task of its
/// own, `a-<item>`, as a view's task was before groups.
pub fn batches(
    items: &[Vec<String>],
    reads: &[Vec<usize>],
    grouped: &[bool],
    count: usize,
) -> Vec<(String, Vec<String>)> {
    let units: Vec<usize> = (0..items.len()).filter(|u| grouped[*u]).collect();
    let unit_reads: Vec<Vec<usize>> = units.iter().map(|u| reads[*u].clone()).collect();
    let sizes: Vec<usize> = units.iter().map(|u| items[*u].len()).collect();
    let mut out: Vec<(String, Vec<String>)> = cut(&unit_reads, &sizes, count)
        .into_iter()
        .enumerate()
        .map(|(g, members)| {
            (format!("a-g{g}"), members.iter().flat_map(|k| items[units[*k]].clone()).collect())
        })
        .collect();
    for u in (0..items.len()).filter(|u| !grouped[*u]) {
        out.extend(items[u].iter().map(|i| (format!("a-{i}"), vec![i.clone()])));
    }
    out
}

/// Where an image of a step of [`slot_plan`] is: its key, its slot, and whether the step writes
/// it there first (else it is there from an earlier step).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    pub key: usize,
    pub slot: usize,
    pub write: bool,
}

/// The slots of the images of a task's steps (its views in order; `steps[t]` the keys of the
/// images view t reads, each once): an image in a slot stays there until a later step needs the
/// slot; a step that reads an image not in a slot writes it to an empty slot, else to the slot
/// whose image is needed again last, never to one that the step reads itself. With at least as
/// many `slots` as a step reads, each image of a step is in a slot when it runs; None when a step
/// reads more images than there are slots.
pub fn slot_plan(steps: &[Vec<usize>], slots: usize) -> Option<Vec<Vec<Placement>>> {
    // The steps that read each key, in order.
    let mut uses: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (t, keys) in steps.iter().enumerate() {
        for k in keys {
            uses.entry(*k).or_default().push(t);
        }
    }
    let next_use = |key: usize, after: usize| -> usize {
        uses.get(&key).and_then(|u| u.iter().find(|t| **t > after).copied()).unwrap_or(usize::MAX)
    };
    let mut held: Vec<Option<usize>> = vec![None; slots];
    let mut out = Vec::with_capacity(steps.len());
    for (t, keys) in steps.iter().enumerate() {
        if keys.iter().collect::<BTreeSet<_>>().len() > slots {
            return None;
        }
        let mut step = Vec::with_capacity(keys.len());
        for k in keys {
            if step.iter().any(|p: &Placement| p.key == *k) {
                continue;
            }
            if let Some(slot) = held.iter().position(|h| *h == Some(*k)) {
                step.push(Placement { key: *k, slot, write: false });
                continue;
            }
            let slot = match held.iter().position(Option::is_none) {
                Some(slot) => slot,
                None => {
                    // The slot whose image this step does not read and is read again last (the
                    // first of equals).
                    let free = |h: &Option<usize>| h.is_some_and(|h| !keys.contains(&h));
                    let (slot, _) = held
                        .iter()
                        .enumerate()
                        .filter(|(_, h)| free(h))
                        .map(|(s, h)| (s, h.map_or(usize::MAX, |h| next_use(h, t))))
                        .max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)))?;
                    slot
                }
            };
            held[slot] = Some(*k);
            step.push(Placement { key: *k, slot, write: true });
        }
        out.push(step);
    }
    Some(out)
}

/// A mask kept in bits while its image waits to be a reference of its group: the mask of an
/// image at the size the propagation reads is a byte a pixel (27 MB for a `gopro-415` photo),
/// its bits an eighth.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bits {
    words: Vec<u64>,
    len: usize,
}

impl Bits {
    pub fn of(mask: &[bool]) -> Self {
        let mut words = vec![0u64; mask.len().div_ceil(64)];
        for (i, _) in mask.iter().enumerate().filter(|(_, m)| **m) {
            words[i / 64] |= 1 << (i % 64);
        }
        Self { words, len: mask.len() }
    }

    pub fn to_mask(&self) -> Vec<bool> {
        (0..self.len).map(|i| self.words[i / 64] >> (i % 64) & 1 == 1).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A strip of `n` photos each seeing its `k` nearest on each side: the reads of each unit.
    fn strip(n: usize, k: usize) -> Vec<Vec<usize>> {
        (0..n).map(|u| (u.saturating_sub(k)..(u + k + 1).min(n)).collect()).collect()
    }

    /// Every unit is in exactly one group, the groups take their shares of the views (sizes that
    /// differ by at most a unit's views), and a group of a strip is a run of neighbours: a cut
    /// that scattered its units would read nearly every image of each again.
    #[test]
    fn a_cut_owns_each_unit_once_in_even_groups_of_neighbours() {
        let reads = strip(40, 3);
        for count in [1, 3, 8, 40, 60] {
            let groups = cut(&reads, &[1; 40], count);
            let mut all: Vec<usize> = groups.iter().flatten().copied().collect();
            all.sort_unstable();
            assert_eq!(all, (0..40).collect::<Vec<_>>(), "count {count}");
            assert_eq!(groups.len(), count.min(40), "count {count}");
            let sizes: Vec<usize> = groups.iter().map(Vec::len).collect();
            assert!(sizes.iter().max().unwrap() - sizes.iter().min().unwrap() <= 1, "{sizes:?}");
            for g in &groups {
                let (lo, hi) = (g.iter().min().unwrap(), g.iter().max().unwrap());
                assert_eq!(hi - lo + 1, g.len(), "count {count}: a group of a strip is a run, {g:?}");
            }
        }
        // A unit of several views counts them: 10 units of 3 views in 3 groups of 10 views.
        let groups = cut(&strip(10, 2), &[3; 10], 3);
        assert_eq!(groups.iter().map(|g| g.len() * 3).collect::<Vec<_>>(), [12, 9, 9]);
    }

    /// Checks a slot plan of `steps` step by step: each step finds every image it reads in its
    /// slot, one image a slot, and writes a slot only when its image changes. The writes.
    fn checked_writes(steps: &[Vec<usize>], slots: usize) -> usize {
        let plan = slot_plan(steps, slots).expect("the slots hold a step");
        let mut held = vec![None; slots];
        let mut writes = 0;
        for (t, step) in plan.iter().enumerate() {
            let mut keys: Vec<usize> = step.iter().map(|p| p.key).collect();
            keys.sort_unstable();
            let mut want = steps[t].clone();
            want.sort_unstable();
            want.dedup();
            assert_eq!(keys, want, "step {t} places each image it reads once");
            for p in step {
                if p.write {
                    assert_ne!(held[p.slot], Some(p.key), "step {t} writes a slot that holds its image");
                    held[p.slot] = Some(p.key);
                    writes += 1;
                }
            }
            for p in step {
                assert_eq!(held[p.slot], Some(p.key), "step {t} runs without its image {}", p.key);
            }
        }
        writes
    }

    /// The writes when a step evicts the image read least recently (the usual cache rule).
    fn lru_writes(steps: &[Vec<usize>], slots: usize) -> usize {
        let mut held: Vec<(usize, usize)> = Vec::new(); // (key, last step)
        let mut writes = 0;
        for (t, step) in steps.iter().enumerate() {
            for k in step {
                if let Some(h) = held.iter_mut().find(|h| h.0 == *k) {
                    h.1 = t;
                    continue;
                }
                if held.len() == slots {
                    let (i, _) =
                        held.iter().enumerate().filter(|(_, h)| h.1 < t).min_by_key(|(_, h)| h.1).unwrap();
                    held.remove(i);
                }
                held.push((*k, t));
                writes += 1;
            }
        }
        writes
    }

    /// Each step finds its images in their slots, and giving a slot the image read again last
    /// writes no more often than the usual rule and less on reads that come back (a group's
    /// views whose neighbours recur), on a strip read twice and on scattered reads.
    #[test]
    fn the_slot_plan_holds_each_steps_images_and_writes_least() {
        let reads = strip(12, 2);
        let twice: Vec<Vec<usize>> = (0..12).chain(0..12).map(|u| reads[u].clone()).collect();
        // Pass 2 reads seven images before it reaches those pass 1 left: all are written again.
        assert_eq!(checked_writes(&twice, 5), 24);
        let mut seed = 7u64;
        let mut next = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        let (mut ours, mut usual) = (0, 0);
        for _ in 0..20 {
            let steps: Vec<Vec<usize>> = (0..30)
                .map(|_| {
                    let mut s: Vec<usize> = (0..1 + next(5)).map(|_| next(14) as usize).collect();
                    s.sort_unstable();
                    s.dedup();
                    s
                })
                .collect();
            let (a, b) = (checked_writes(&steps, 6), lru_writes(&steps, 6));
            assert!(a <= b, "{a} writes, the usual rule {b}: {steps:?}");
            (ours, usual) = (ours + a, usual + b);
        }
        assert!(ours < usual, "{ours} writes, the usual rule {usual}");
        assert_eq!(slot_plan(&twice, 4), None, "a step of five images on four slots");
    }

    /// Each view is in one pass A task, an image's views in the same one; an image not grouped
    /// gives a task of each view by its old name; the groups are the cut's.
    #[test]
    fn pass_a_tasks_hold_each_view_once_and_an_images_views_together() {
        let mut items: Vec<Vec<String>> = (0..10).map(|u| vec![u.to_string()]).collect();
        items[3].push("3/1".into());
        let mut grouped = [true; 10];
        grouped[6] = false;
        let tasks = batches(&items, &strip(10, 2), &grouped, 3);
        let names: Vec<&str> = tasks.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["a-g0", "a-g1", "a-g2", "a-6"]);
        let mut all: Vec<&String> = tasks.iter().flat_map(|(_, i)| i).collect();
        all.sort_unstable();
        let mut want: Vec<&String> = items.iter().flatten().collect();
        want.sort_unstable();
        assert_eq!(all, want, "each view in one task");
        let together = |i: &[String]| ["3", "3/1"].iter().all(|v| i.iter().any(|x| x == v));
        assert!(tasks.iter().any(|(_, i)| together(i)), "the views of image 3 in one task");
        let alone = batches(&items, &strip(10, 2), &[false; 10], 3);
        assert_eq!(alone.len(), 11);
        assert!(alone.iter().all(|(n, i)| i.len() == 1 && *n == format!("a-{}", i[0])));
    }

    #[test]
    fn group_counts_fill_the_places_with_groups_of_at_most_most_views() {
        assert_eq!(group_count(415, 8), 56);
        assert_eq!(group_count(64, 8), 8);
        assert_eq!(group_count(28, 8), 8);
        assert_eq!(group_count(5, 8), 5);
        assert_eq!(group_count(2047, 4), 256);
        assert!(415usize.div_ceil(group_count(415, 1)) <= MOST_VIEWS);
    }

    #[test]
    fn bits_keep_a_mask() {
        let mask: Vec<bool> = (0..131).map(|i| i % 3 == 0 || i == 130).collect();
        assert_eq!(Bits::of(&mask).to_mask(), mask);
    }
}
