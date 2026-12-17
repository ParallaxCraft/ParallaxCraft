//! The job-system cases of depth work on stub artifacts (plans/fv/jobs.md §4.4 "Depth tasks are
//! groups", the test `depth_tasks_read_final_neighbour_maps`; §4.5 "Lifetime and clean-up", the
//! depth cases of `cleanup_never_removes_reachable_artifacts`; row M4-10). Pure state: the depth
//! tasks of one stage as the dense plan makes them, with distinguishable stub outputs.
//!
//! Three groups of reference images: g1 (0, 1, 2), whose image 2 has neighbour 3 of g2; g2 (3, 4,
//! 5), whose image 3 has neighbour 2 of g1; and g3 (6, 7), unrelated to both. Pass A and pass B
//! are layers (keep until their consumers end); the filter is the product's payload (kept).

use std::collections::BTreeSet;

use parallaxcraft_jobs::ItemRef;
use parallaxcraft_types::{ItemResult, ItemSpec};

use super::*;

/// A group: name, reference images, the neighbours in other groups (group, image).
type Group = (&'static str, &'static [&'static str], &'static [(&'static str, &'static str)]);

/// The groups.
const GROUPS: [Group; 3] = [
    ("g1", &["0", "1", "2"], &[("g2", "3")]),
    ("g2", &["3", "4", "5"], &[("g1", "2")]),
    ("g3", &["6", "7"], &[]),
];

/// The stub output of a pass (`a`, `b`, `f`) for an image: distinguishable by pass and image.
fn out(pass: &str, image: &str) -> ContentHash {
    let base = match pass {
        "a" => 100,
        "b" => 140,
        _ => 180,
    };
    hash(base + image.parse::<u8>().unwrap())
}

/// The item manifest of a group task.
fn manifest(id: &TaskId) -> ContentHash {
    let mut bytes = [0xee; 32];
    for (b, c) in bytes.iter_mut().zip(id.as_str().bytes()) {
        *b = c;
    }
    ContentHash::from_bytes(bytes)
}

/// A group task of `pass` reading the items of `reads` (the pass before) over the neighbourhood
/// of its group: its own references and their neighbours in other groups.
fn group(pass: &str, g: usize, reads: Option<&str>) -> TaskSpec {
    let (name, refs, others) = GROUPS[g];
    let mut spec = task(&format!("s/{pass}-{name}"), false, refs);
    spec.item_specs = vec![ItemSpec::default(); refs.len()];
    if pass != "f" {
        spec.keep = KeepRule::UntilConsumersEnd;
    }
    if let Some(r) = reads {
        let at = |group: &str, item: &str| ItemRef {
            task: TaskId::new(&format!("s/{r}-{group}")).unwrap(),
            item: item.to_string(),
        };
        spec.after_items =
            refs.iter().map(|i| at(name, i)).chain(others.iter().map(|(g, i)| at(g, i))).collect();
    }
    spec
}

/// The plan of a variant: pass A, (pass B,) filter.
fn plan(with_b: bool) -> Vec<TaskSpec> {
    let mut tasks: Vec<TaskSpec> = (0..3).map(|g| group("a", g, None)).collect();
    let last = if with_b {
        tasks.extend((0..3).map(|g| group("b", g, Some("a"))));
        "b"
    } else {
        "a"
    };
    tasks.extend((0..3).map(|g| group("f", g, Some(last))));
    tasks
}

/// The commit of a group attempt: each item its stub output, except `failed` (a declared input
/// error of that image).
fn commit_group(run: &Run, attempt: AttemptId, failed: &[&str]) -> AttemptEnd {
    let t = &run.state.tasks[&run.task_of(attempt)];
    let pass = t.spec.id.as_str().trim_start_matches("s/").split('-').next().unwrap().to_string();
    let items = t
        .spec
        .items
        .iter()
        .map(|i| {
            if failed.contains(&i.as_str()) {
                ItemResult::error(i, "invalid_data")
            } else {
                ItemResult::output(i, out(&pass, i))
            }
        })
        .collect();
    AttemptEnd::Committed { output: manifest(&t.spec.id), chain: None, stats: Default::default(), items }
}

/// The grants of a round, by task.
fn grant_by_task(run: &mut Run) -> Vec<(String, AttemptId)> {
    let mut out: Vec<(String, AttemptId)> =
        run.grant().into_iter().map(|a| (run.task_of(a).as_str().to_string(), a)).collect();
    out.sort();
    out
}

fn names(grants: &[(String, AttemptId)]) -> Vec<&str> {
    grants.iter().map(|(t, _)| t.as_str()).collect()
}

fn id(text: &str) -> TaskId {
    TaskId::new(text).unwrap()
}

/// The outputs of a pass for these images.
fn outs(pass: &str, images: &[&str]) -> BTreeSet<ContentHash> {
    images.iter().map(|i| out(pass, i)).collect()
}

fn bound(run: &Run, task: &str) -> BTreeSet<ContentHash> {
    run.state.bound_inputs(&run.state.tasks[&id(task)].spec).into_iter().collect()
}

fn released(run: &Run) -> BTreeSet<ContentHash> {
    run.state.released_layers().into_iter().collect()
}

mod depth_tasks_read_final_neighbour_maps {
    use super::*;

    /// Variant A (no pass B): a filter group waits only for the pass A groups of its
    /// neighbourhood, never for an unrelated one; an image that failed in one group skips
    /// nothing in another (the filter of its neighbour runs with that neighbour absent: the
    /// reduced-input rule of the kind, never a forced result); each filter binds the final
    /// pass A maps of its references and their neighbours.
    #[test]
    fn variant_a_groups_wait_for_their_neighbourhood_only() {
        let mut run = Run::new(plan(false));
        let first = grant_by_task(&mut run);
        assert_eq!(names(&first), ["s/a-g1", "s/a-g2", "s/a-g3"], "no filter before its pass A");
        let a = |name: &str| first.iter().find(|(t, _)| t == name).unwrap().1;

        let end = commit_group(&run, a("s/a-g3"), &[]);
        run.report(a("s/a-g3"), end);
        assert_eq!(names(&grant_by_task(&mut run)), ["s/f-g3"], "g3's filter starts beside the open groups");

        // Image 3 fails in pass A: a declared input error of that item only.
        let end = commit_group(&run, a("s/a-g2"), &["3"]);
        run.report(a("s/a-g2"), end);
        assert!(grant_by_task(&mut run).is_empty(), "f-g2 reads image 2 of g1, which has no end yet");
        let end = commit_group(&run, a("s/a-g1"), &[]);
        run.report(a("s/a-g1"), end);
        assert_eq!(names(&grant_by_task(&mut run)), ["s/f-g1", "s/f-g2"]);

        // f-g1 reads image 3 of g2, which has no map: absent, not skipped.
        assert_eq!(bound(&run, "s/f-g1"), outs("a", &["0", "1", "2"]));
        assert_eq!(bound(&run, "s/f-g2"), outs("a", &["4", "5", "2"]));
        assert!(skipped(&run).is_empty(), "a failed image skips nothing in another group");
        assert_eq!(run.replayed(), run.state);
    }

    /// Variant A+B: a pass B group waits only for the pass A groups of its neighbourhood (none
    /// for an unrelated group), binds the pass A maps of its references and their neighbours,
    /// and each filter group the pass B maps it needs.
    #[test]
    fn variant_a_b_pass_b_binds_its_neighbourhood() {
        let mut run = Run::new(plan(true));
        let first = grant_by_task(&mut run);
        assert_eq!(names(&first), ["s/a-g1", "s/a-g2", "s/a-g3"]);
        let end = commit_group(&run, first[2].1, &[]);
        run.report(first[2].1, end);
        let next = grant_by_task(&mut run);
        assert_eq!(names(&next), ["s/b-g3"], "no pass B waits for an unrelated group");
        for (_, a) in &first[..2] {
            let end = commit_group(&run, *a, &[]);
            run.report(*a, end);
        }
        let b = grant_by_task(&mut run);
        assert_eq!(names(&b), ["s/b-g1", "s/b-g2"], "no filter before the pass B of its neighbourhood");
        assert_eq!(bound(&run, "s/b-g1"), outs("a", &["0", "1", "2", "3"]));
        assert_eq!(bound(&run, "s/b-g2"), outs("a", &["3", "4", "5", "2"]));
        for (_, attempt) in b.iter().chain(&next) {
            let end = commit_group(&run, *attempt, &[]);
            run.report(*attempt, end);
        }
        assert_eq!(names(&grant_by_task(&mut run)), ["s/f-g1", "s/f-g2", "s/f-g3"]);
        assert_eq!(bound(&run, "s/f-g1"), outs("b", &["0", "1", "2", "3"]));
        assert_eq!(bound(&run, "s/f-g3"), outs("b", &["6", "7"]));
        assert_eq!(run.replayed(), run.state);
    }

    /// A pass A group that fails as a whole on one image is split before anything is skipped;
    /// the filter binds the item outputs of the parts, the one bad image is the only skip, and
    /// each image has one owner after the split (a fisheye image's virtual views are inside its
    /// item, so a split never cuts them apart).
    #[test]
    fn a_split_group_keeps_the_bindings_of_its_readers() {
        let mut run = Run::new(plan(false));
        let mut owners: Vec<String> = Vec::new();
        for _ in 0..40 {
            let grants = grant_by_task(&mut run);
            if grants.is_empty() {
                break;
            }
            for (_, attempt) in grants {
                let items = run.state.tasks[&run.task_of(attempt)].spec.items.clone();
                let end = if run.task_of(attempt).as_str().starts_with("s/a-g1")
                    && items.iter().any(|i| i == "1")
                {
                    error("invalid_data")
                } else {
                    commit_group(&run, attempt, &[])
                };
                run.report(attempt, end);
            }
        }
        assert_eq!(skipped(&run), vec![vec!["1".to_string()]], "only the bad image is skipped");
        for t in
            run.state.tasks.values().filter(|t| !t.superseded && t.spec.id.as_str().starts_with("s/a-g1"))
        {
            owners.extend(t.spec.items.clone());
        }
        owners.sort();
        assert_eq!(owners, ["0", "1", "2"], "each image of the split group has one owner");
        assert_eq!(bound(&run, "s/f-g1"), outs("a", &["0", "2", "3"]));
        assert!(run.state.stage_done(&run.state.stages[0]));
        assert_eq!(run.replayed(), run.state);
    }
}

mod cleanup_never_removes_reachable_artifacts {
    use super::*;

    /// Grants every ready task, and commits in rounds the open attempts of the tasks whose id
    /// starts with one of `only` (all with none), until none of them is left: the others stay
    /// open, so the release can be seen between them.
    fn commit_all(run: &mut Run, only: &[&str]) {
        loop {
            run.grant();
            let open: Vec<AttemptId> = run
                .state
                .attempts
                .iter()
                .filter(|(_, a)| a.open())
                .filter(|(_, a)| only.is_empty() || only.iter().any(|o| a.task.as_str().starts_with(o)))
                .map(|(id, _)| *id)
                .collect();
            if open.is_empty() {
                return;
            }
            for attempt in open {
                let end = commit_group(run, attempt, &[]);
                run.report(attempt, end);
            }
        }
    }

    /// The layer of a pass: the item maps of its groups and their manifests.
    fn layer(pass: &str, groups: &[usize]) -> BTreeSet<ContentHash> {
        groups
            .iter()
            .flat_map(|&g| {
                let (name, refs, _) = GROUPS[g];
                let m = manifest(&id(&format!("s/{pass}-{name}")));
                refs.iter().map(move |i| out(pass, i)).chain(std::iter::once(m))
            })
            .collect()
    }

    /// Variant A: each pass A group goes once the filter groups that read it have ended (g3 as
    /// soon as its own filter ends, g1 and g2 only after both of theirs), item maps with their
    /// manifest; the filtered maps are never released, and stay live until the stage ends.
    #[test]
    fn variant_a_releases_pass_a_by_its_readers() {
        let mut run = Run::new(plan(false));
        commit_all(&mut run, &["s/a-", "s/f-g3"]);
        assert_eq!(released(&run), layer("a", &[2]));
        commit_all(&mut run, &["s/f-g1"]);
        assert_eq!(released(&run), layer("a", &[2]), "f-g2 still reads g1's image 2");
        commit_all(&mut run, &[]);
        assert_eq!(released(&run), layer("a", &[0, 1, 2]));
        let live: BTreeSet<ContentHash> = run.state.live_artifacts().into_iter().collect();
        assert!(live.is_disjoint(&layer("a", &[0, 1, 2])), "a released map is not live");
        assert!(
            outs("f", &["0", "1", "2", "3", "4", "5", "6", "7"]).is_subset(&live),
            "the filtered maps stay"
        );
        assert_eq!(run.replayed().released_layers(), run.state.released_layers());
    }

    /// Variant A+B: pass A goes when the pass B groups that read it have ended, before any
    /// filter has run; pass B goes after the filters; the filtered maps stay.
    #[test]
    fn variant_a_b_releases_each_layer_by_its_own_readers() {
        let mut run = Run::new(plan(true));
        commit_all(&mut run, &["s/a-", "s/b-"]);
        assert_eq!(released(&run), layer("a", &[0, 1, 2]), "pass A goes before the filters run");
        commit_all(&mut run, &[]);
        let all: BTreeSet<ContentHash> =
            layer("a", &[0, 1, 2]).union(&layer("b", &[0, 1, 2])).copied().collect();
        assert_eq!(released(&run), all);
        assert!(released(&run).is_disjoint(&outs("f", &["0", "1", "2", "3", "4", "5", "6", "7"])));
    }

    /// A replacement plan that needs a released layer again: the repair of a filter group after
    /// its pass A went binds those maps again, so the layer is no longer released; the repair of
    /// the pass A group (which the coordinator plans before any grant, `remake_released`) runs
    /// first, the filter binds the remade maps, and they go again when the filter has ended.
    #[test]
    fn a_replacement_plan_makes_a_released_layer_again() {
        let mut run = Run::new(plan(false));
        commit_all(&mut run, &[]);
        assert!(layer("a", &[2]).is_subset(&released(&run)));
        // The filtered maps of g3 are lost before the stage ends: the filter runs again.
        let repair = run.state.repair(&id("s/f-g3")).unwrap();
        run.write(vec![repair]);
        assert!(released(&run).is_disjoint(&outs("a", &["6", "7"])), "the maps are needed again");
        let remake = run.state.repair(&id("s/a-g3")).unwrap();
        run.write(vec![remake]);
        let grants = grant_by_task(&mut run);
        assert_eq!(names(&grants), ["s/a-g3.r1"], "the filter waits for the remade maps");
        let end = commit_group(&run, grants[0].1, &[]);
        run.report(grants[0].1, end);
        let grants = grant_by_task(&mut run);
        assert_eq!(names(&grants), ["s/f-g3.r1"]);
        assert_eq!(bound(&run, "s/f-g3.r1"), outs("a", &["6", "7"]));
        let end = commit_group(&run, grants[0].1, &[]);
        run.report(grants[0].1, end);
        assert!(outs("a", &["6", "7"]).is_subset(&released(&run)), "the remade maps go again");
        assert!(released(&run).contains(&manifest(&id("s/a-g3.r1"))));
        assert_eq!(run.replayed(), run.state);
    }
}

/// The storage check before the first grant of a depth stage (plans/fv/jobs.md §4.12
/// "Preflight", checked again at stage planning): layers that the stage's own plan declares and
/// that the free space cannot hold pause the job with the shortfall before any grant; a
/// provisional count does not stop it; once the stage has started it is not checked again (its
/// layers are on disk as they are written). A wrong check either starts a run the disk cannot
/// hold or stops one that fits.
#[test]
fn a_disk_too_small_for_the_depth_layers_stops_before_the_first_grant() {
    use parallaxcraft_types::DeclaredStorage;
    let declared = |bytes: u64, provisional: bool| {
        move |_: &parallaxcraft_jobs::StageState| {
            Some(DeclaredStorage { bytes, provisional, what: "depth layers".into(), offer: None })
        }
    };
    let mut run = Run::new(plan(true));
    let pause = run.state.storage_shortfall(999, declared(1000, false)).expect("a known shortfall stops");
    let JobRecord::Pause { reason, detail, .. } = &pause else { panic!("{pause:?}") };
    assert_eq!(*reason, PauseReason::ResourceShortfall);
    assert!(detail.contains("1 short"), "{detail}");
    assert!(run.state.storage_shortfall(999, declared(1000, true)).is_none(), "provisional: no stop");
    assert!(run.state.storage_shortfall(1000, declared(1000, false)).is_none(), "it fits");
    run.grant();
    assert!(run.state.storage_shortfall(0, declared(1000, false)).is_none(), "a started stage");
}
