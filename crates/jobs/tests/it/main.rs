//! Tier-0 tests of the job rules (plans/fv/jobs.md §4.6 "Tests"; the one-writer logic cases).
//! Pure state, no IO: a few tasks, records folded in order.

use parallaxcraft_jobs::{
    AttemptEnd, AttemptId, BlockReason, FailurePolicy, JobId, JobRecord, JobState, PauseReason, Refusal,
    Report, ResourceClass, Segment, StageSpec, TaskId, TaskSpec,
};
use parallaxcraft_types::{ChainStatus, ContentHash, KeepRule};
use proptest::prelude::*;

mod depth;

const JOB: JobId = JobId(7);

fn hash(n: u8) -> ContentHash {
    ContentHash::from_bytes([n; 32])
}

/// The commit of an ordinary task.
fn commit(output: ContentHash) -> AttemptEnd {
    AttemptEnd::Committed { output, chain: None, stats: Default::default(), items: vec![] }
}

fn task(id: &str, required: bool, items: &[&str]) -> TaskSpec {
    TaskSpec {
        id: TaskId::new(id).unwrap(),
        kind: "test.kind".into(),
        kind_version: 1,
        required,
        input_errors: vec!["invalid_data".into()],
        terminal_outcomes: vec![],
        resources: vec![],
        items: items.iter().map(|s| s.to_string()).collect(),
        item_specs: vec![],
        inputs: vec![],
        after: vec![],
        after_items: vec![],
        keep: Default::default(),
        params: Default::default(),
        method: None,
        variants: 1,
        profiles: vec![],
        replaces: None,
        redo_of: None,
        segment: None,
        reads_sources: false,
        splits: false,
        cpu_per_gpu_milli: 0,
        cpu_work: 0,
        gpu_work: 0,
    }
}

/// The index of open tasks that the scans of a pass read (pxc-tpdp) is what a scan of every
/// task of the stage gives, in plan order, after each record: plans, supersessions, hits,
/// commits, skips, terminal ends, and segment additions.
fn index_holds(state: &JobState) {
    for stage in &state.stages {
        let indexed: Vec<&TaskId> = state.open_tasks(stage).map(|t| &t.spec.id).collect();
        let scanned: Vec<&TaskId> =
            state.active_tasks(stage).filter(|t| !t.closed()).map(|t| &t.spec.id).collect();
        assert_eq!(indexed, scanned, "the open tasks of stage {}", stage.spec.id);
        let begun =
            state.active_tasks(stage).any(|t| t.generation == stage.generation && !t.attempts.is_empty());
        assert_eq!(
            state.generation_begun(stage),
            begun,
            "a grant in the newest generation of {}",
            stage.spec.id
        );
    }
}

/// A job with one stage and these tasks; every record goes through its TOML form first, as
/// replay reads it.
struct Run {
    state: JobState,
    log: Vec<JobRecord>,
}

impl Run {
    fn new(tasks: Vec<TaskSpec>) -> Self {
        Self::with_plan(tasks, true)
    }

    /// A job whose first plan round is `complete` or not.
    fn with_plan(tasks: Vec<TaskSpec>, complete: bool) -> Self {
        let created = JobRecord::Created {
            job: JOB,
            request_id: "req-1".into(),
            request_hash: hash(1),
            revision: hash(2),
            stages: vec![StageSpec { id: "s".into(), kind: "test.stage".into(), after: vec![] }],
            policy: FailurePolicy::Stop,
        };
        let state = JobState::created(&created).unwrap();
        let mut run = Self { state, log: vec![created] };
        run.write(vec![JobRecord::StagePlan {
            job: JOB,
            stage: "s".into(),
            generation: 1,
            tasks,
            supersedes: vec![],
            complete,
            key: None,
            rebinds: None,
        }]);
        run
    }

    fn write(&mut self, records: Vec<JobRecord>) {
        for r in records {
            let text = toml::to_string(&r).unwrap();
            let back: JobRecord = toml::from_str(&text).unwrap();
            assert_eq!(back, r, "the record survives its file form: {text}");
            self.state.apply(&back).unwrap();
            self.log.push(back);
            index_holds(&self.state);
        }
    }

    fn grant(&mut self) -> Vec<AttemptId> {
        let grants = self.state.grants("node-1", 8);
        let ids = grants
            .iter()
            .filter_map(|g| match g {
                JobRecord::Grant { attempt, .. } => Some(*attempt),
                _ => None,
            })
            .collect();
        self.write(grants);
        ids
    }

    fn report(&mut self, attempt: AttemptId, end: AttemptEnd) -> Report {
        let report = self.state.report(attempt, end);
        if let Report::Accept(records) = &report {
            self.write(records.clone());
        }
        report
    }

    fn task_of(&self, attempt: AttemptId) -> TaskId {
        self.state.attempts[&attempt].task.clone()
    }

    /// Runs until no grant is left; `outcome` gives each attempt's end from its items.
    fn drain(&mut self, mut outcome: impl FnMut(&[String]) -> AttemptEnd) {
        let mut rounds = 0;
        loop {
            let grants = self.grant();
            if grants.is_empty() {
                return;
            }
            rounds += 1;
            assert!(rounds <= 200, "the run did not end");
            for a in grants {
                let items = self.state.tasks[&self.task_of(a)].spec.items.clone();
                self.report(a, outcome(&items));
            }
        }
    }

    fn replayed(&self) -> JobState {
        let mut state = JobState::created(&self.log[0]).unwrap();
        for r in &self.log[1..] {
            state.apply(r).unwrap();
        }
        state
    }
}

#[derive(Clone, Debug)]
enum Op {
    Grant,
    Commit(usize, u8),
    Fail(usize, bool),
    Resource(usize),
    Lost(usize),
    Repeat(usize),
    Cancel,
    Pause,
    Resume,
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        3 => Just(Op::Grant),
        3 => (0..12usize, 0..3u8).prop_map(|(a, k)| Op::Commit(a, k)),
        2 => (0..12usize, any::<bool>()).prop_map(|(a, d)| Op::Fail(a, d)),
        1 => (0..12usize).prop_map(Op::Resource),
        2 => (0..12usize).prop_map(Op::Lost),
        2 => (0..12usize).prop_map(Op::Repeat),
        1 => Just(Op::Cancel),
        1 => Just(Op::Pause),
        1 => Just(Op::Resume),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    /// Duplicate, late, backup, retired, and lease-expired results give at most one commit per
    /// logical task, only from an attempt that may still commit; nothing enters a cancelled
    /// job or replaces a skip; a repeated report gets its stored answer and changes nothing;
    /// replay of the records gives the same state.
    #[test]
    fn at_most_one_commit_per_task(ops in proptest::collection::vec(op(), 1..60)) {
        let mut run = Run::new(vec![task("s/one", true, &["a"]), task("s/two", false, &["b", "c"])]);
        let mut last: Vec<(AttemptId, AttemptEnd)> = Vec::new();
        for op in ops {
            let attempt = |i: usize, run: &Run| {
                let ids: Vec<AttemptId> = run.state.attempts.keys().copied().collect();
                (!ids.is_empty()).then(|| ids[i % ids.len()])
            };
            match op {
                Op::Grant => { run.grant(); }
                Op::Commit(i, _) | Op::Fail(i, _) | Op::Resource(i) if attempt(i, &run).is_none() => {}
                Op::Commit(i, k) => {
                    let a = attempt(i, &run).unwrap();
                    let before = run.state.clone();
                    let end = commit(hash(10 + k));
                    let report = run.report(a, end.clone());
                    if let Report::Accept(_) = report {
                        prop_assert_eq!(before.may_commit(a), Ok(()));
                        prop_assert!(!before.cancelled && !before.tasks[&run.task_of(a)].closed());
                    }
                    last.push((a, end));
                }
                Op::Fail(i, declared) => {
                    let a = attempt(i, &run).unwrap();
                    let code = if declared { "invalid_data" } else { "kernel_fault" };
                    let end = AttemptEnd::Error { code: code.into(), detail: String::new() };
                    run.report(a, end.clone());
                    last.push((a, end));
                }
                Op::Resource(i) => {
                    let a = attempt(i, &run).unwrap();
                    run.report(a, AttemptEnd::Resource { class: ResourceClass::NodeSide, detail: String::new(), used: None });
                }
                Op::Lost(i) => {
                    if let Some(a) = attempt(i, &run) {
                        let records = run.state.lost(a);
                        run.write(records);
                    }
                }
                Op::Repeat(i) => {
                    if !last.is_empty() {
                        let (a, end) = last[i % last.len()].clone();
                        let before = run.state.clone();
                        if let Report::Stored(stored) = run.report(a, end.clone()) {
                            prop_assert_eq!(stored, end);
                            prop_assert_eq!(&before, &run.state);
                        }
                    }
                }
                Op::Cancel => { let r = run.state.cancel(); run.write(r); }
                Op::Pause => {
                    if run.state.pause.is_none() && !run.state.cancelled {
                        run.write(vec![JobRecord::Pause { job: JOB, reason: PauseReason::User, task: None, detail: String::new() }]);
                    }
                }
                Op::Resume => { let r = run.state.resume(); run.write(r); }
            }
            for (id, t) in &run.state.tasks {
                let commits = run.state.attempts.values()
                    .filter(|a| a.task == *id && matches!(a.end, Some(AttemptEnd::Committed { .. })))
                    .count();
                prop_assert!(commits <= 1, "task {} has {} commits", id, commits);
                prop_assert!(!(t.skip.is_some() && t.commit.is_some()), "a commit and a skip of {}", id);
            }
            if run.state.cancelled {
                prop_assert!(run.state.grants("node-1", 8).is_empty());
            }
        }
        prop_assert_eq!(run.replayed(), run.state);
    }
}

#[test]
fn at_most_one_commit_per_task_named_cases() {
    let mut run = Run::new(vec![task("s/one", true, &["a"])]);
    let a1 = run.grant()[0];
    // The lease of a1 ends with no report: a backup attempt may run; a1 may still commit.
    let lost = run.state.lost(a1);
    run.write(lost);
    let a2 = run.grant()[0];
    assert!(matches!(run.report(a1, commit(hash(3))), Report::Accept(_)));
    // The backup's result is refused with no retirement record: the commit closed the door.
    assert_eq!(run.report(a2, commit(hash(4))), Report::Refused(Refusal::TaskClosed));
    // A repeated report of the committed attempt gets the stored answer.
    assert_eq!(run.report(a1, commit(hash(3))), Report::Stored(commit(hash(3))));

    // Only the active plan generation commits: a result of a task that a new generation
    // replaced is refused, also as its first report; the new task's result is accepted.
    let mut run = Run::new(vec![task("s/one", true, &["a"])]);
    let old = run.grant()[0];
    run.write(vec![JobRecord::StagePlan {
        job: JOB,
        stage: "s".into(),
        generation: 2,
        tasks: vec![task("s/one-b", true, &["a"])],
        supersedes: vec![TaskId::new("s/one").unwrap()],
        complete: true,
        key: None,
        rebinds: None,
    }]);
    assert_eq!(run.report(old, commit(hash(7))), Report::Refused(Refusal::Superseded));
    let new = run.grant()[0];
    assert!(matches!(run.report(new, commit(hash(8))), Report::Accept(_)));

    // A paused job accepts a valid in-flight result, and grants nothing new.
    let mut run = Run::new(vec![task("s/one", true, &["a"]), task("s/two", true, &["b"])]);
    let granted = run.grant();
    run.write(vec![JobRecord::Pause {
        job: JOB,
        reason: PauseReason::User,
        task: None,
        detail: String::new(),
    }]);
    assert!(matches!(run.report(granted[0], commit(hash(5))), Report::Accept(_)));
    assert!(run.state.grants("node-1", 8).is_empty());
    // A cancel retires the other attempt: its late result cannot commit.
    let cancel = run.state.cancel();
    run.write(cancel);
    assert_eq!(run.report(granted[1], commit(hash(6))), Report::Refused(Refusal::Retired));
}

fn error(code: &str) -> AttemptEnd {
    AttemptEnd::Error { code: code.into(), detail: String::new() }
}

/// The skips of a run, by their items.
fn skipped(run: &Run) -> Vec<Vec<String>> {
    run.state.tasks.values().filter(|t| t.skip.is_some()).map(|t| t.spec.items.clone()).collect()
}

fn committed_items(run: &Run) -> Vec<String> {
    let mut items: Vec<String> = run
        .state
        .tasks
        .values()
        .filter(|t| t.commit.is_some() && !t.superseded)
        .flat_map(|t| t.spec.items.clone())
        .collect();
    items.sort();
    items
}

#[test]
fn failures_never_skip_good_input() {
    // A batch with one bad item splits until only that item is skipped; the good results stay.
    let mut run = Run::new(vec![task("s/batch", false, &["a", "b", "c", "d", "e"])]);
    run.drain(|items| if items.iter().any(|i| i == "c") { error("invalid_data") } else { commit(hash(9)) });
    assert_eq!(skipped(&run), vec![vec!["c".to_string()]]);
    assert_eq!(committed_items(&run), ["a", "b", "d", "e"]);
    assert!(run.state.pause.is_none());
    assert!(run.state.stage_done(&run.state.stages[0]));
    assert_eq!(run.replayed(), run.state);

    // An undeclared error on every item pauses with no skip and no split.
    let mut run = Run::new(vec![task("s/batch", false, &["a", "b"])]);
    run.drain(|_| error("kernel_fault"));
    assert_eq!(run.state.pause.as_ref().map(|p| p.reason), Some(PauseReason::TaskFailed));
    assert!(skipped(&run).is_empty());
    assert_eq!(run.state.tasks.len(), 1, "no split");

    // A mixed history (an undeclared error, then the declared one) pauses.
    let mut run = Run::new(vec![task("s/one", false, &["a"])]);
    let mut n = 0;
    run.drain(|_| {
        n += 1;
        error(if n == 1 { "kernel_fault" } else { "invalid_data" })
    });
    assert_eq!(run.state.pause.as_ref().map(|p| p.reason), Some(PauseReason::TaskFailed));
    assert!(skipped(&run).is_empty());

    // A required task with a declared input error pauses with its reason.
    let mut run = Run::new(vec![task("s/one", true, &["a"])]);
    run.drain(|_| error("invalid_data"));
    assert_eq!(run.state.pause.as_ref().map(|p| p.reason), Some(PauseReason::TaskFailed));
    assert!(skipped(&run).is_empty());

    // Resource errors use no retry budget: the variants end, the job pauses, nothing is
    // skipped; a resume chooses from all variants again.
    let mut spec = task("s/one", false, &["a"]);
    spec.variants = 2;
    let mut run = Run::new(vec![spec]);
    run.drain(|_| AttemptEnd::Resource {
        class: ResourceClass::TaskSized,
        detail: String::new(),
        used: None,
    });
    assert_eq!(run.state.pause.as_ref().map(|p| p.reason), Some(PauseReason::ResourceExhausted));
    assert_eq!(run.state.attempts.len(), 2, "one attempt per variant");
    let resume = run.state.resume();
    run.write(resume);
    assert!(matches!(run.state.grants("node-1", 1)[..], [JobRecord::Grant { variant: 0, .. }]));

    // A storage or source end uses no retry budget and is never an item result: the job
    // pauses; after a resume the task has its whole budget.
    for (reason, pause) in [
        (BlockReason::Storage, PauseReason::Storage),
        (BlockReason::SourceChanged, PauseReason::SourceChanged),
        (BlockReason::Access, PauseReason::Access),
    ] {
        let mut run = Run::new(vec![task("s/one", false, &["a"]), task("s/two", false, &["b"])]);
        let granted = run.grant();
        run.report(granted[0], commit(hash(4)));
        run.report(granted[1], AttemptEnd::Blocked { reason, detail: String::new(), damaged: None });
        assert_eq!(run.state.pause.as_ref().map(|p| p.reason), Some(pause));
        assert!(skipped(&run).is_empty());
        assert_eq!(committed_items(&run), ["a"], "committed results from checked bytes stay");
        let resume = run.state.resume();
        run.write(resume);
        let mut fails = 0;
        run.drain(|_| {
            fails += 1;
            if fails < parallaxcraft_jobs::RETRY_LIMIT { error("kernel_fault") } else { commit(hash(8)) }
        });
        assert!(run.state.pause.is_none(), "{reason:?} used no budget");
    }

    // Repeated losses pause, never skip.
    let mut run = Run::new(vec![task("s/one", false, &["a"])]);
    for _ in 0..parallaxcraft_jobs::LOST_LIMIT {
        let a = run.grant()[0];
        let lost = run.state.lost(a);
        run.write(lost);
    }
    assert_eq!(run.state.pause.as_ref().map(|p| p.reason), Some(PauseReason::LostAttemptBudgetExhausted));
    assert!(run.state.attempts.values().all(|a| !a.open()), "every attempt that may commit is retired");
    assert!(skipped(&run).is_empty());
}

/// Segment `index` of chain `chain` (the stage plan names segment 1).
fn segment(id: &str, chain: &str, max: u32) -> TaskSpec {
    TaskSpec {
        inputs: vec![hash(50)],
        segment: Some(Segment { chain: chain.into(), index: 1, max }),
        ..task(id, true, &[])
    }
}

fn state_end(output: ContentHash, status: ChainStatus) -> AttemptEnd {
    AttemptEnd::Committed { output, chain: Some(status), stats: Default::default(), items: vec![] }
}

fn additions(records: &[JobRecord]) -> Vec<(TaskId, u32)> {
    records
        .iter()
        .filter_map(|r| match r {
            JobRecord::SegmentAdded { task, .. } => Some((task.id.clone(), task.segment.as_ref()?.index)),
            _ => None,
        })
        .collect()
}

/// The segment cases of `coordinator_replay_restores_graph` (plans/fv/jobs.md §4.3 "A chain in
/// the frozen plan"), on the pure state: a chain grows by one segment after each committed
/// `continue`, also when replay finds the commit with no addition; never after `done`, never
/// from a superseded state, and `continue` at the maximum length is an invalid result.
#[test]
fn coordinator_replay_restores_graph() {
    // A chain of three: each `continue` adds the next segment in the batch of its commit; the
    // next segment reads the plan inputs, then the state of the one before; a consumer of the
    // chain waits for its `done` and reads only its end state.
    let mut reduce = task("s/reduce", true, &[]);
    reduce.after = vec![TaskId::new("s/rec").unwrap()];
    let mut run = Run::new(vec![segment("s/rec", "rec", 5), reduce]);
    let mut outputs = Vec::new();
    for (n, status) in
        [ChainStatus::Continue, ChainStatus::Continue, ChainStatus::Converged].into_iter().enumerate()
    {
        let granted = run.grant();
        assert_eq!(granted.len(), 1, "only the next segment is ready (round {n})");
        let a = granted[0];
        let spec = run.state.tasks[&run.task_of(a)].spec.clone();
        let mut expected = vec![hash(50)];
        expected.extend(outputs.last().copied());
        assert_eq!(run.state.bound_inputs(&spec), expected, "segment {} reads the state before it", n + 1);
        let output = hash(60 + n as u8);
        let Report::Accept(records) = run.report(a, state_end(output, status)) else { panic!("refused") };
        let added = additions(&records);
        assert_eq!(added.len(), usize::from(status == ChainStatus::Continue), "one addition per continue");
        outputs.push(output);
    }
    let rec: Vec<&str> =
        run.state.tasks.keys().map(TaskId::as_str).filter(|t| t.starts_with("s/rec")).collect();
    assert_eq!(rec, ["s/rec", "s/rec/2", "s/rec/3"]);
    let reduce = run.state.tasks[&TaskId::new("s/reduce").unwrap()].spec.clone();
    assert_eq!(run.state.bound_inputs(&reduce), [hash(62)], "the reduce binds only the end state");
    let a = run.grant()[0];
    run.report(a, commit(hash(70)));
    assert!(run.state.stage_done(&run.state.stages[0]));
    assert_eq!(run.replayed(), run.state);

    // `continue` at the maximum length is an invalid result: an execution error under the
    // retry rules (a required segment pauses), never a commit, a skip, or a split.
    let mut run = Run::new(vec![segment("s/adj", "adj", 1)]);
    run.drain(|_| state_end(hash(80), ChainStatus::Continue));
    assert_eq!(run.state.pause.as_ref().map(|p| p.reason), Some(PauseReason::TaskFailed));
    let adj = &run.state.tasks[&TaskId::new("s/adj").unwrap()];
    assert!(adj.commit.is_none() && adj.skip.is_none() && run.state.tasks.len() == 1);
    assert!(run.state.attempts.values().all(|a| matches!(
        &a.end,
        Some(AttemptEnd::Error { code, .. }) if code == parallaxcraft_jobs::INVALID_RESULT
    )));
    // A segment output with no chain status is invalid too.
    let mut run = Run::new(vec![segment("s/adj", "adj", 3)]);
    let a = run.grant()[0];
    let Report::Accept(records) = run.report(a, commit(hash(81))) else { panic!("refused") };
    assert!(matches!(&records[0], JobRecord::End { end: AttemptEnd::Error { .. }, .. }));

    // A stop between the commit of segment 1 (`attempts/`) and its addition (`plans/`):
    // replay finds the pending addition and records it once; a second pass adds nothing.
    let mut run = Run::new(vec![segment("s/rec", "rec", 4)]);
    let a = run.grant()[0];
    run.write(vec![JobRecord::End { job: JOB, attempt: a, end: state_end(hash(90), ChainStatus::Continue) }]);
    let replayed = run.replayed();
    assert!(
        !replayed.stage_settled(&replayed.stages[0]),
        "a chain that waits for its addition is not settled"
    );
    let pending = replayed.pending_decisions();
    assert_eq!(additions(&pending), [(TaskId::new("s/rec/2").unwrap(), 2)]);
    run.write(pending);
    assert!(run.replayed().pending_decisions().is_empty(), "a record that exists is not added again");
    assert_eq!(run.grant().len(), 1);

    // A superseded `continue` adds nothing: a new plan generation replaced segment 1 before
    // its addition was recorded.
    let mut run = Run::new(vec![segment("s/rec", "rec", 4)]);
    let a = run.grant()[0];
    run.write(vec![JobRecord::End { job: JOB, attempt: a, end: state_end(hash(91), ChainStatus::Continue) }]);
    run.write(vec![JobRecord::StagePlan {
        job: JOB,
        stage: "s".into(),
        generation: 2,
        tasks: vec![segment("s/rec-b", "rec-b", 4)],
        supersedes: vec![TaskId::new("s/rec").unwrap()],
        complete: true,
        key: None,
        rebinds: None,
    }]);
    assert!(additions(&run.state.pending_decisions()).is_empty());
    // After `done` no segment is planned, also on a resume.
    let a = run.grant()[0];
    run.report(a, state_end(hash(92), ChainStatus::Stalled));
    let resume = run.state.resume();
    run.write(resume);
    assert!(run.state.grants("node-1", 8).is_empty());
    assert!(run.state.stage_done(&run.state.stages[0]), "`stalled` ends the chain: the stage decides");

    // A repaired segment (plans/fv/jobs.md §4.3 "A chain in the frozen plan"; §4.5 rule 5):
    // the state of segment 2 is lost after segment 3 converged and the reduce was granted on
    // the end state. The repair plans segment 2 again under a new id. A stop falls between its
    // commit and the decisions that it requires; replay records them once. With the original
    // hash, segment 3 and the reduce keep their results; with another hash, segment 3 and the
    // reduce that bound the old end state are superseded, and the repaired state decides again:
    // `continue` adds segment 3 once, `converged` ends the chain at 2.
    let id = |s: &str| TaskId::new(s).unwrap();
    for (output, status) in [
        (hash(61), ChainStatus::Continue),
        (hash(71), ChainStatus::Continue),
        (hash(72), ChainStatus::Converged),
    ] {
        let case = format!("repair of segment 2 gives {:?} {status:?}", output.as_bytes()[0]);
        let mut reduce = task("s/reduce", true, &[]);
        reduce.after = vec![id("s/rec")];
        let mut run = Run::new(vec![segment("s/rec", "rec", 5), reduce]);
        for (n, status) in
            [ChainStatus::Continue, ChainStatus::Continue, ChainStatus::Converged].into_iter().enumerate()
        {
            let a = run.grant()[0];
            run.report(a, state_end(hash(60 + n as u8), status));
        }
        let bound = run.grant()[0];
        assert_eq!(run.task_of(bound), id("s/reduce"));
        let repair = run.state.repair(&id("s/rec/2")).unwrap();
        run.write(vec![repair]);
        assert!(run.state.tasks[&id("s/rec/2")].superseded, "{case}");
        assert_eq!(run.state.tasks[&id("s/rec/2.r1")].spec.redo_of, Some(id("s/rec/2")), "{case}");
        let granted = run.grant();
        assert_eq!(granted.iter().map(|a| run.task_of(*a)).collect::<Vec<_>>(), [id("s/rec/2.r1")], "{case}");
        run.write(vec![JobRecord::End { job: JOB, attempt: granted[0], end: state_end(output, status) }]);
        let pending = run.replayed().pending_decisions();
        run.write(pending);
        let again = run.replayed().pending_decisions();
        assert!(again.is_empty(), "{case}: no decision twice: {again:?}");
        let superseded = |t: &str| run.state.tasks[&id(t)].superseded;
        if output == hash(61) {
            assert!(!superseded("s/rec/3") && !superseded("s/reduce"), "{case}: the same hash keeps them");
            run.report(bound, commit(hash(80)));
        } else {
            assert!(superseded("s/rec/3") && superseded("s/reduce"), "{case}");
            assert_eq!(run.report(bound, commit(hash(80))), Report::Refused(Refusal::Superseded), "{case}");
            let mut chain: Vec<&str> = run
                .state
                .tasks
                .values()
                .filter(|t| !t.superseded && t.spec.segment.is_some())
                .map(|t| t.spec.id.as_str())
                .collect();
            chain.sort_unstable();
            let expected: &[&str] = match status {
                ChainStatus::Continue => &["s/rec", "s/rec/2.r1", "s/rec/3.2"],
                _ => &["s/rec", "s/rec/2.r1"],
            };
            assert_eq!(chain, expected, "{case}");
            loop {
                let granted = run.grant();
                if granted.is_empty() {
                    break;
                }
                for a in granted {
                    let segment = run.state.tasks[&run.task_of(a)].spec.segment.is_some();
                    let end =
                        if segment { state_end(hash(90), ChainStatus::Converged) } else { commit(hash(95)) };
                    run.report(a, end);
                }
            }
            let end = if status == ChainStatus::Continue { hash(90) } else { output };
            let reduce = run.state.tasks[&id("s/reduce.r1")].spec.clone();
            assert_eq!(
                run.state.bound_inputs(&reduce),
                [end],
                "{case}: the new reduce binds the new end state"
            );
        }
        assert!(run.state.stage_done(&run.state.stages[0]), "{case}");
        assert_eq!(run.replayed(), run.state, "{case}");
        assert!(run.replayed().pending_decisions().is_empty(), "{case}: tasks bound after the repair stay");
    }
}

/// A layer (keep rule "until its consumers end", plans/fv/jobs.md §4.5 "Lifetime and clean-up")
/// is released only when its consumer set is closed and every consumer has ended: while the
/// plan can still add a reader, or while one reader still runs, its bytes stay live. A released
/// layer leaves the live set of the job; the consumers' own outputs stay in it.
#[test]
fn a_layer_is_released_only_after_its_last_consumer_ends() {
    let layer = TaskSpec { keep: KeepRule::UntilConsumersEnd, ..task("s/layer", true, &["layer"]) };
    let reader = |id: &str| TaskSpec { after: vec![layer.id.clone()], ..task(id, true, &[id]) };
    let mut run = Run::with_plan(vec![layer.clone(), reader("s/a"), reader("s/b")], false);
    let first = run.grant();
    assert_eq!(first.len(), 1, "the readers wait for the layer");
    run.report(first[0], commit(hash(10)));
    let readers = run.grant();
    assert_eq!(readers.len(), 2);
    run.report(readers[0], commit(hash(11)));
    assert!(run.state.released_layers().is_empty(), "the plan is open and a reader runs");
    run.report(readers[1], commit(hash(12)));
    assert!(run.state.released_layers().is_empty(), "the plan can still add a reader");
    assert!(run.state.live_artifacts().contains(&hash(10)));

    // The last plan round: it adds no task (a round that supersedes none keeps the generation).
    run.write(vec![JobRecord::StagePlan {
        job: JOB,
        stage: "s".into(),
        generation: 1,
        tasks: vec![],
        supersedes: vec![],
        complete: true,
        key: None,
        rebinds: None,
    }]);
    assert_eq!(run.state.released_layers(), [hash(10)]);
    let live = run.state.live_artifacts();
    assert!(!live.contains(&hash(10)) && live.contains(&hash(11)) && live.contains(&hash(12)), "{live:?}");
    assert_eq!(run.replayed().released_layers(), [hash(10)], "replay gives the same release");
}

/// The grant order (pxc-7d3s; plans/fv/jobs.md §4.7): a short stage that runs beside a long one
/// gets the free slot before the long stage's waiting tasks, though it comes later in the plan.
/// In stage order a 0.1 s export check waited for every depth task of `phone-28` (150–240 s).
/// Between stages with as many open tasks, plan order holds.
#[test]
fn a_short_stage_beside_a_long_one_is_granted_first() {
    let stage = |id: &str| StageSpec { id: id.into(), kind: "test.stage".into(), after: vec![] };
    let created = JobRecord::Created {
        job: JOB,
        request_id: "req-1".into(),
        request_hash: hash(1),
        revision: hash(2),
        stages: vec![stage("long"), stage("short"), stage("other")],
        policy: FailurePolicy::Stop,
    };
    let mut state = JobState::created(&created).unwrap();
    let plan = |stage: &str, ids: &[&str]| JobRecord::StagePlan {
        job: JOB,
        stage: stage.into(),
        generation: 1,
        tasks: ids.iter().map(|id| task(id, true, &[])).collect(),
        supersedes: vec![],
        complete: true,
        key: None,
        rebinds: None,
    };
    state.apply(&plan("long", &["long/0", "long/1", "long/2", "long/3"])).unwrap();
    state.apply(&plan("short", &["short/check"])).unwrap();
    state.apply(&plan("other", &["other/check"])).unwrap();
    let granted: Vec<String> = state
        .grants("node-1", 3)
        .iter()
        .filter_map(|g| match g {
            JobRecord::Grant { task, .. } => Some(task.to_string()),
            _ => None,
        })
        .collect();
    assert_eq!(granted, ["short/check", "other/check", "long/0"]);
}

/// A GPU variant that runs out of resources beside other GPU tasks runs once more alone on the
/// GPU (its whole places and memory, after the others end) before its CPU variant (pxc-bojt:
/// falling straight back to the CPU cost 29 times the time).
#[test]
fn a_gpu_out_of_memory_runs_once_alone_before_the_cpu() {
    use parallaxcraft_types::Resources;
    let full =
        Resources { gpu: Resources::GPU_PLACES, gpu_memory: 4 << 30, ..Resources::cpu(8, 32 << 30, 0) };
    let gpu_task = |id: &str| TaskSpec {
        variants: 2,
        resources: vec![Resources::TASK_DEFAULT.with_gpu(1, 1 << 30), Resources::TASK_DEFAULT],
        profiles: vec!["gpu:gpu".into(), "cpu".into()],
        ..task(id, true, &[])
    };
    let mut run = Run::new(vec![gpu_task("s/a"), gpu_task("s/b")]);
    let grant = |run: &mut Run, free: &Resources| -> Vec<(String, u32)> {
        let grants = run.state.grants_within("node-1", 8, free, &full);
        let out = grants
            .iter()
            .filter_map(|g| match g {
                JobRecord::Grant { task, variant, .. } => Some((task.to_string(), *variant)),
                _ => None,
            })
            .collect();
        run.write(grants);
        out
    };
    let attempt = |run: &Run, id: &str| {
        run.state
            .attempts
            .iter()
            .filter(|(_, a)| a.task.as_str() == id && a.end.is_none())
            .map(|(i, _)| *i)
            .next()
    };
    let oom = || AttemptEnd::Resource {
        class: ResourceClass::TaskSized,
        detail: "out of memory".into(),
        used: None,
    };
    assert_eq!(grant(&mut run, &full), [("s/a".into(), 0), ("s/b".into(), 0)]);
    run.report(attempt(&run, "s/a").unwrap(), oom());
    // While b holds a GPU place, a waits for the whole GPU.
    let b_need = run.state.resources_of_attempt(&run.state.tasks[&TaskId::new("s/b").unwrap()], 0, &full);
    assert!(grant(&mut run, &full.minus(&b_need)).is_empty());
    let a = &run.state.tasks[&TaskId::new("s/a").unwrap()];
    let alone = run.state.resources_of_attempt(a, 0, &full);
    assert_eq!((alone.gpu, alone.gpu_memory), (full.gpu, full.gpu_memory));
    run.report(attempt(&run, "s/b").unwrap(), commit(hash(9)));
    assert_eq!(grant(&mut run, &full), [("s/a".into(), 0)]);
    // Out of memory alone too: the CPU variant.
    run.report(attempt(&run, "s/a").unwrap(), oom());
    assert_eq!(grant(&mut run, &full), [("s/a".into(), 1)]);
}

/// Two GPU slots (plans/fv/jobs.md §4.7 "GPU slots", §4.3 "Retry budget"; row M4-10): the GPU
/// grants of a pass spread over both GPUs, each within its own memory; one that fits neither
/// waits and the attempts after it follow on with no gap; after an out-of-memory end the
/// whole-GPU try asks for the larger GPU and goes there. Catches one node-wide GPU sum (three
/// 5 GiB tasks granted onto an 8 GiB GPU), a second GPU left idle, and a retry on the GPU that
/// was already too small.
#[test]
fn gpu_grants_spread_over_two_gpus_and_the_larger_slot_takes_the_retry() {
    use parallaxcraft_types::Resources;
    let gib = 1u64 << 30;
    let full = Resources::cpu(32, 64 * gib, 0).with_gpus(&[8 * gib, 12 * gib]);
    let slots = |a: Resources, b: Resources| vec![("A".to_string(), a), ("B".to_string(), b)];
    let whole = |memory: u64| Resources::default().with_gpu(Resources::GPU_PLACES, memory);
    let gpu_task = |id: &str| TaskSpec {
        variants: 2,
        resources: vec![
            Resources::TASK_DEFAULT.with_gpu(Resources::GPU_TASK_PLACES, 5 * gib),
            Resources::TASK_DEFAULT,
        ],
        profiles: vec!["gpu:gpu".into(), "cpu".into()],
        ..task(id, true, &[])
    };
    let mut run = Run::new((0..4).map(|i| gpu_task(&format!("s/{i}"))).collect());
    let named = |grants: &[JobRecord]| -> Vec<(u64, String, Option<String>)> {
        grants
            .iter()
            .filter_map(|g| match g {
                JobRecord::Grant { attempt, task, device, .. } => {
                    Some((attempt.0, task.to_string(), device.clone()))
                }
                _ => None,
            })
            .collect()
    };
    // The node's sum takes four (20 GiB / 5); the GPUs take one and two.
    let mut grants = run.state.grants_within("node-1", 8, &full, &full);
    assert_eq!(grants.len(), 4);
    let first = run.state.next_attempt().0;
    run.state.name_devices(&mut grants, &slots(whole(8 * gib), whole(12 * gib)), &full);
    let b = Some("B".to_string());
    let a = Some("A".to_string());
    assert_eq!(
        named(&grants),
        [
            (first, "s/0".into(), b.clone()),
            (first + 1, "s/1".into(), a.clone()),
            (first + 2, "s/2".into(), b.clone())
        ]
    );
    run.write(grants);
    // s/1 ran out of GPU memory on A: its next try asks for one whole GPU, the larger one.
    let on_a = run.state.attempts.iter().find(|(_, x)| x.task.as_str() == "s/1").map(|(i, _)| *i).unwrap();
    run.report(
        on_a,
        AttemptEnd::Resource { class: ResourceClass::TaskSized, detail: "out of memory".into(), used: None },
    );
    let t = &run.state.tasks[&TaskId::new("s/1").unwrap()];
    let alone = run.state.resources_of_attempt(t, 0, &full);
    assert_eq!((alone.gpu, alone.gpu_memory), (Resources::GPU_PLACES, 12 * gib));
    for id in ["s/0", "s/2"] {
        let x = run
            .state
            .attempts
            .iter()
            .find(|(_, x)| x.task.as_str() == id && x.end.is_none())
            .map(|(i, _)| *i);
        run.report(x.unwrap(), commit(hash(9)));
    }
    let mut grants = run.state.grants_within("node-1", 8, &full, &full);
    run.state.name_devices(&mut grants, &slots(whole(8 * gib), whole(12 * gib)), &full);
    let retry: Vec<_> = named(&grants).into_iter().filter(|(_, t, _)| t == "s/1").collect();
    assert_eq!(retry.len(), 1);
    assert_eq!(retry[0].2, b, "the whole-GPU try goes to the larger GPU");
}

/// A runner ended for memory (pxc-76jb): the next attempt of the same variant reserves what the
/// task was seen to use, with room, never more than the node; a second memory end uses the
/// variant up, and with none left the job pauses with the shortfall and the amount. Never a
/// node-side retry at the same size (catches the old 3 runs at the declared size).
#[test]
fn a_memory_end_runs_once_larger_then_pauses_with_the_amount() {
    use parallaxcraft_types::Resources;
    let full = Resources::cpu(8, 12 << 30, 0);
    let spec = TaskSpec { resources: vec![Resources::cpu(1, 1 << 30, 0)], ..task("s/a", true, &[]) };
    let mut run = Run::new(vec![spec]);
    let memory_end = |used: u64| AttemptEnd::Resource {
        class: ResourceClass::TaskSized,
        detail: "the runner was ended for memory".into(),
        used: Some(used),
    };
    let need = |run: &Run| {
        let t = &run.state.tasks[&TaskId::new("s/a").unwrap()];
        run.state.resources_of_attempt(t, 0, &full).memory
    };
    assert_eq!(need(&run), 1 << 30);
    let first = run.grant();
    run.report(first[0], memory_end(3 << 30));
    assert_eq!(need(&run), (9 << 30) / 2, "1.5 times what it was seen to use");
    let second = run.grant();
    assert_eq!(second.len(), 1, "the same variant once more");
    assert_eq!(run.state.attempts[&second[0]].variant, 0);
    run.report(second[0], memory_end(5 << 30));
    assert!(run.grant().is_empty());
    let pause = run.state.pause.as_ref().unwrap();
    assert_eq!(pause.reason, PauseReason::ResourceShortfall);
    assert!(pause.detail.contains("5120 MiB"), "{}", pause.detail);
    // Capped at the node: a task seen at 10 GiB reserves the whole 12 GiB, not 15.
    let spec = TaskSpec { resources: vec![Resources::cpu(1, 1 << 30, 0)], ..task("s/a", true, &[]) };
    let mut run = Run::new(vec![spec]);
    let first = run.grant();
    run.report(first[0], memory_end(10 << 30));
    assert_eq!(need(&run), 12 << 30);
    assert_eq!(run.replayed(), run.state, "replay derives the same reservation");
}

/// A task whose kind splits (pxc-8rsu) does not pause at its second memory end: the shortfall
/// check names it for the host, which supersedes it with its parts in a new plan generation, and
/// the reader of the task binds the parts' outputs in order (catches a pause of a task that
/// could be cut, and a split whose reader waits for the superseded task).
#[test]
fn a_task_that_splits_is_superseded_by_its_parts_after_its_second_memory_end() {
    use parallaxcraft_types::Resources;
    let full = Resources::cpu(8, 12 << 30, 0);
    let spec =
        TaskSpec { resources: vec![Resources::cpu(1, 1 << 30, 0)], splits: true, ..task("s/a", true, &[]) };
    let reader = TaskSpec { after: vec![spec.id.clone()], ..task("s/r", true, &[]) };
    let mut run = Run::new(vec![spec.clone(), reader]);
    let memory_end = AttemptEnd::Resource {
        class: ResourceClass::TaskSized,
        detail: "the runner was ended for memory".into(),
        used: Some(3 << 30),
    };
    for _ in 0..2 {
        let a = run.grant();
        assert_eq!(a.len(), 1);
        run.report(a[0], memory_end.clone());
    }
    assert!(run.state.pause.is_none(), "no pause for a task that can be cut");
    let Some(JobRecord::Pause { reason, task: Some(named), detail, .. }) = run.state.shortfall(&full) else {
        panic!("the shortfall check names the task")
    };
    assert_eq!((reason, &named), (PauseReason::ResourceShortfall, &spec.id));
    assert!(detail.contains("3072 MiB"), "{detail}");
    let part = |n: u32| TaskSpec { id: TaskId::new(&format!("s/a-{n}")).unwrap(), ..spec.clone() };
    run.write(run.state.split(&spec.id, vec![part(1), part(2)]));
    assert!(run.state.shortfall(&full).is_none());
    run.drain(|items| commit(hash(60 + items.len() as u8)));
    let ids = |names: &[&str]| names.iter().map(|n| TaskId::new(n).unwrap()).collect::<Vec<_>>();
    let committed: Vec<TaskId> =
        run.state.tasks.values().filter(|t| t.commit.is_some()).map(|t| t.spec.id.clone()).collect();
    assert_eq!(committed, ids(&["s/a-1", "s/a-2", "s/r"]));
    let reader = &run.state.tasks[&TaskId::new("s/r").unwrap()].spec;
    assert_eq!(run.state.bound_inputs(reader).len(), 2, "the reader binds both parts");
    assert_eq!(run.replayed(), run.state);
}

/// What ready work waits for (plans/fv/jobs.md §4.7 "Waiting is shown"): the class whose slot
/// is missing, for a stage with nothing in flight; tasks queued behind their own stage's
/// attempts are progress, not a wait.
#[test]
fn waiting_names_the_missing_slot_of_a_stage_with_nothing_in_flight() {
    use parallaxcraft_types::Resources;
    let stage = |id: &str| StageSpec { id: id.into(), kind: "test.stage".into(), after: vec![] };
    let created = JobRecord::Created {
        job: JOB,
        request_id: "req-1".into(),
        request_hash: hash(1),
        revision: hash(2),
        stages: vec![stage("gpu"), stage("cpu")],
        policy: FailurePolicy::Stop,
    };
    let mut state = JobState::created(&created).unwrap();
    let full = Resources {
        gpu: Resources::GPU_PLACES,
        gpu_memory: 8 << 30,
        ..Resources::cpu(8, 64 << 30, 64 << 30)
    };
    let gpu_task = |id: &str| TaskSpec {
        resources: vec![Resources {
            gpu: Resources::GPU_TASK_PLACES,
            gpu_memory: 1 << 30,
            ..Resources::cpu(1, 1 << 30, 0)
        }],
        ..task(id, true, &[])
    };
    let cpu_task =
        |id: &str| TaskSpec { resources: vec![Resources::cpu(1, 1 << 30, 0)], ..task(id, true, &[]) };
    let plan = |stage: &str, tasks: Vec<TaskSpec>| JobRecord::StagePlan {
        job: JOB,
        stage: stage.into(),
        generation: 1,
        tasks,
        supersedes: vec![],
        complete: true,
        key: None,
        rebinds: None,
    };
    state.apply(&plan("gpu", vec![gpu_task("gpu/0")])).unwrap();
    state.apply(&plan("cpu", vec![cpu_task("cpu/0"), cpu_task("cpu/1")])).unwrap();

    // Other processes hold the GPU places: the GPU stage waits for a GPU slot; the CPU stage
    // runs one task and the other queues behind it (no wait).
    let free = Resources { gpu: 1, ..full };
    let grants = state.grants_within("node-1", 1, &free, &full);
    let waits = state.waiting_for(&grants, 1, &free, &full).unwrap();
    assert!(waits.starts_with("waiting for a GPU slot (task gpu/0)"), "{waits}");
    for g in &grants {
        state.apply(g).unwrap();
    }
    let free = Resources { gpu: Resources::GPU_PLACES, memory: 1 << 20, ..full };
    let grants = state.grants_within("node-1", 4, &free, &full);
    assert_eq!(
        state.waiting_for(&grants, 4, &free, &full).as_deref(),
        Some("waiting for memory (task gpu/0)")
    );
    // With the GPU free, the GPU task is granted; the CPU task left waits behind its own stage.
    let grants = state.grants_within("node-1", 1, &full, &full);
    assert_eq!(state.waiting_for(&grants, 1, &full, &full), None);
}

/// CPU slots are the most a task can use (plans/fv/platform.md §3.10 rule 4, pxc-0qk1): a task
/// that declares the whole node starts with the free slots once a quarter of the node is free,
/// and the tasks of one pass each get their least before the rest goes to them in grant order.
/// Catches the platform audit's wait (pxc-srrt): C8's whole-node plan waited 65 s of a 213 s run
/// for C6's GPU tasks that declared every slot and kept 2-3 cores busy.
#[test]
fn a_whole_node_task_starts_on_a_part_beside_another_stage() {
    use parallaxcraft_types::Resources;
    let stage = |id: &str| StageSpec { id: id.into(), kind: "test.stage".into(), after: vec![] };
    let created = JobRecord::Created {
        job: JOB,
        request_id: "req-1".into(),
        request_hash: hash(1),
        revision: hash(2),
        stages: vec![stage("dense"), stage("mesh")],
        policy: FailurePolicy::Stop,
    };
    let mut state = JobState::created(&created).unwrap();
    let full = Resources {
        gpu: Resources::GPU_PLACES,
        gpu_memory: 8 << 30,
        ..Resources::cpu(32, 64 << 30, 64 << 30)
    };
    let whole = Resources { cpu: u32::MAX, ..Resources::cpu(1, 1 << 30, 0) };
    let on_gpu = whole.with_gpu(Resources::GPU_TASK_PLACES, 1 << 30);
    let with = |r: Resources, id: &str| TaskSpec { resources: vec![r], ..task(id, true, &[]) };
    let plan = |stage: &str, tasks: Vec<TaskSpec>| JobRecord::StagePlan {
        job: JOB,
        stage: stage.into(),
        generation: 1,
        tasks,
        supersedes: vec![],
        complete: true,
        key: None,
        rebinds: None,
    };
    state.apply(&plan("dense", vec![with(on_gpu, "dense/0"), with(on_gpu, "dense/1")])).unwrap();
    state.apply(&plan("mesh", vec![with(whole, "mesh/0")])).unwrap();
    let cpus = |grants: &[JobRecord]| -> Vec<(String, u32)> {
        grants
            .iter()
            .filter_map(|g| match g {
                JobRecord::Grant { task, cpu, .. } => Some((task.to_string(), *cpu)),
                _ => None,
            })
            .collect()
    };
    // Every slot free: the mesh (fewer open tasks) and both dense tasks start, a quarter each,
    // and the mesh gets the quarter left.
    let grants = state.grants_within("n", 8, &full, &full);
    let expected = [("mesh/0".to_string(), 16), ("dense/0".to_string(), 8), ("dense/1".to_string(), 8)];
    assert_eq!(cpus(&grants), expected);
    // A dense task in flight on 24 slots: the mesh starts on the 8 left; the other dense task
    // waits for its quarter. With less than a quarter free nothing starts, and the mesh waits for
    // CPU cores.
    let free = Resources { cpu: 8, ..full };
    assert_eq!(cpus(&state.grants_within("n", 8, &free, &full)), [("mesh/0".to_string(), 8)]);
    let free = Resources { cpu: 7, ..full };
    let none = state.grants_within("n", 8, &free, &full);
    assert!(none.is_empty());
    let waits = state.waiting_for(&none, 8, &free, &full).unwrap();
    assert!(waits.starts_with("waiting for CPU cores (task mesh/0)"), "{waits}");
    // The attempt keeps the slots of its grant, in its file form too: its runner's thread pool.
    let first = toml::from_str::<JobRecord>(&toml::to_string(&grants[0]).unwrap()).unwrap();
    state.apply(&first).unwrap();
    assert_eq!(state.attempts.values().map(|a| a.cpu).collect::<Vec<_>>(), [16]);
    assert_eq!(state.granted(&first, &full).map(|r| r.cpu), Some(16));
}

/// A grant keeps its CPU slots for its whole attempt, so beyond its least it leaves each other
/// stage that wants slots a quarter of the node (pxc-mve9), and the stage that holds the fewest
/// slots gets the slots that free up first. Catches the platform audit's run (pxc-srrt): a C6
/// fuse tile alone in its pass took all 32 slots for 91-201 s while it kept 7-17 cores busy, and
/// C8's tasks that were ready a moment later waited for the tile's end.
#[test]
fn a_lone_grant_leaves_another_stage_its_share() {
    use parallaxcraft_types::Resources;
    let stage = |id: &str| StageSpec { id: id.into(), kind: "test.stage".into(), after: vec![] };
    let created = |stages: Vec<StageSpec>| JobRecord::Created {
        job: JOB,
        request_id: "req-1".into(),
        request_hash: hash(1),
        revision: hash(2),
        stages,
        policy: FailurePolicy::Stop,
    };
    let mut state = JobState::created(&created(vec![stage("dense"), stage("mesh")])).unwrap();
    let full = Resources::cpu(32, 64 << 30, 64 << 30);
    let whole = Resources { cpu: u32::MAX, ..Resources::cpu(1, 1 << 30, 0) };
    let with = |id: &str| TaskSpec { resources: vec![whole], ..task(id, true, &[]) };
    let plan = |stage: &str, tasks: Vec<TaskSpec>| JobRecord::StagePlan {
        job: JOB,
        stage: stage.into(),
        generation: 1,
        tasks,
        supersedes: vec![],
        complete: true,
        key: None,
        rebinds: None,
    };
    let cpus = |grants: &[JobRecord]| -> Vec<(String, u32)> {
        grants
            .iter()
            .filter_map(|g| match g {
                JobRecord::Grant { task, cpu, .. } => Some((task.to_string(), *cpu)),
                _ => None,
            })
            .collect()
    };
    state.apply(&plan("dense", vec![with("dense/0"), with("dense/1"), with("dense/2")])).unwrap();
    // The mesh may run but is not planned yet: the first dense task leaves it a quarter.
    let first = state.grants_within("n", 1, &full, &full);
    assert_eq!(cpus(&first), [("dense/0".to_string(), 24)]);
    state.apply(&first[0]).unwrap();
    // Its task, ready a moment later, starts on that quarter.
    state.apply(&plan("mesh", vec![with("mesh/0"), with("mesh/1"), with("mesh/2"), with("mesh/3")])).unwrap();
    let free = Resources { cpu: 8, ..full };
    let grants = state.grants_within("n", 8, &free, &full);
    assert_eq!(cpus(&grants), [("mesh/0".to_string(), 8)]);
    // Slots that free up go to the mesh first (it holds 8 against 24), though the dense stage
    // has fewer open tasks.
    state.apply(&grants[0]).unwrap();
    let free = Resources { cpu: 16, ..full };
    let grants = state.grants_within("n", 8, &free, &full);
    assert_eq!(cpus(&grants), [("mesh/1".to_string(), 8), ("mesh/2".to_string(), 8)]);
    // A stage alone gets every free slot up to its declaration.
    let mut alone = JobState::created(&created(vec![stage("dense")])).unwrap();
    alone.apply(&plan("dense", vec![with("dense/0")])).unwrap();
    assert_eq!(cpus(&alone.grants_within("n", 1, &full, &full)), [("dense/0".to_string(), 32)]);
}

/// Between two stages that hold no slots, the one with fewer ready tasks goes first: tasks that
/// wait for a task of their own stage do not count. Catches gopro-415 on a node with 40 GiB for
/// tasks (pxc-zbe8): C8's last solve, with its meshes open behind it, came after C6 at each fuse
/// tile's end, the next tile took the memory, and C8 to C10 ran after C6 (806 s).
#[test]
fn a_chain_head_goes_before_a_stage_with_more_ready_tasks() {
    use parallaxcraft_types::Resources;
    let stage = |id: &str| StageSpec { id: id.into(), kind: "test.stage".into(), after: vec![] };
    let created = JobRecord::Created {
        job: JOB,
        request_id: "req-1".into(),
        request_hash: hash(1),
        revision: hash(2),
        stages: vec![stage("dense"), stage("mesh")],
        policy: FailurePolicy::Stop,
    };
    let mut state = JobState::created(&created).unwrap();
    let full = Resources::cpu(20, 40 << 30, 64 << 30);
    let with = |id: &str, gib: u64, after: &[&str]| TaskSpec {
        resources: vec![Resources::cpu(4, gib << 30, 0)],
        after: after.iter().map(|a| TaskId::new(a).unwrap()).collect(),
        ..task(id, true, &[])
    };
    let plan = |stage: &str, tasks: Vec<TaskSpec>| JobRecord::StagePlan {
        job: JOB,
        stage: stage.into(),
        generation: 1,
        tasks,
        supersedes: vec![],
        complete: true,
        key: None,
        rebinds: None,
    };
    state.apply(&plan("dense", (0..3).map(|i| with(&format!("dense/{i}"), 30, &[])).collect())).unwrap();
    let mut mesh = vec![with("mesh/solve", 12, &[])];
    mesh.extend((0..4).map(|i| with(&format!("mesh/{i}"), 1, &["mesh/solve"])));
    state.apply(&plan("mesh", mesh)).unwrap();
    // The dense stage has 3 open tasks, the mesh 5; but 3 ready against 1.
    let grants = state.grants_within("n", 8, &full, &full);
    let tasks: Vec<String> = grants
        .iter()
        .filter_map(|g| match g {
            JobRecord::Grant { task, .. } => Some(task.to_string()),
            _ => None,
        })
        .collect();
    assert_eq!(tasks, ["mesh/solve"]);
}

/// The speed rule (plans/fv/jobs.md §4.7): with the GPU busy, a task runs its CPU variant only
/// when the measured speeds say it ends before the GPU would end it (the GPU work ahead
/// included), never with no measurement, and never on CPU slots that a ready CPU task needs.
#[test]
fn a_cpu_variant_runs_for_a_busy_gpu_only_when_it_ends_first() {
    use parallaxcraft_types::Resources;
    let stage = |id: &str| StageSpec { id: id.into(), kind: "test.stage".into(), after: vec![] };
    let created = |stages| JobRecord::Created {
        job: JOB,
        request_id: "req-1".into(),
        request_hash: hash(1),
        revision: hash(2),
        stages,
        policy: FailurePolicy::Stop,
    };
    let full = Resources {
        gpu: Resources::GPU_PLACES,
        gpu_memory: 8 << 30,
        ..Resources::cpu(8, 64 << 30, 64 << 30)
    };
    let on_gpu =
        Resources { gpu: Resources::GPU_PLACES, gpu_memory: 1 << 30, ..Resources::cpu(1, 1 << 30, 0) };
    let gpu_task = |id: &str| TaskSpec {
        kind: "test.gpu".into(),
        variants: 2,
        profiles: vec!["gpu:gpu".into(), "cpu".into()],
        resources: vec![on_gpu, Resources::cpu(1, 1 << 30, 0)],
        ..task(id, true, &[])
    };
    let plan = |stage: &str, tasks: Vec<TaskSpec>| JobRecord::StagePlan {
        job: JOB,
        stage: stage.into(),
        generation: 1,
        tasks,
        supersedes: vec![],
        complete: true,
        key: None,
        rebinds: None,
    };
    let granted = |records: &[JobRecord]| -> Vec<(String, u32)> {
        records
            .iter()
            .filter_map(|g| match g {
                JobRecord::Grant { task, variant, .. } => Some((task.to_string(), *variant)),
                _ => None,
            })
            .collect()
    };
    let mut state = JobState::created(&created(vec![stage("s")])).unwrap();
    state.apply(&plan("s", vec![gpu_task("s/0"), gpu_task("s/1"), gpu_task("s/2")])).unwrap();
    // The GPU takes one task; the next waits 100 ms for it and 100 ms of its own.
    let ms = |cpu_ms: Option<f64>| {
        move |spec: &TaskSpec, v: u32| if spec.profile_of(v) == "cpu" { cpu_ms } else { Some(100.0) }
    };
    // The grants that the rule adds to `grants` ([`JobState::cpu_instead`]).
    let rule =
        |state: &JobState, grants: &[JobRecord], slots: usize, ms: &dyn Fn(&TaskSpec, u32) -> Option<f64>| {
            let mut all = grants.to_vec();
            let times = parallaxcraft_jobs::PassTimes { ms, ran: &|_| None, device: &|_, _| None };
            state.cpu_instead("n", &mut all, slots, &full, &full, &times);
            assert_eq!(all[..grants.len()], *grants, "no grant of the pass changes with no device time");
            all.split_off(grants.len())
        };
    let grants = state.grants_within("n", 3, &full, &full);
    assert_eq!(granted(&grants), [("s/0".to_string(), 0)]);
    let faster = ms(Some(150.0));
    let instead = rule(&state, &grants, 3, &faster);
    // s/1 ends at 150 ms on the CPU, before 200 ms on the GPU; s/2 too (the GPU queue is the
    // same 100 ms ahead, as s/1 left it).
    assert_eq!(granted(&instead), [("s/1".to_string(), 1), ("s/2".to_string(), 1)]);
    let mut after = state.clone();
    for g in grants.iter().chain(&instead) {
        after.apply(g).unwrap();
    }
    // At 250 ms on the CPU, s/1 waits for the GPU (200 ms there) and s/2 behind it would end at
    // 300 ms: s/2 runs on the CPU. Slower still, or not measured: both wait for the GPU.
    let slower = rule(&state, &grants, 3, &ms(Some(250.0)));
    assert_eq!(granted(&slower), [("s/2".to_string(), 1)]);
    assert!(rule(&state, &grants, 3, &ms(Some(350.0))).is_empty());
    assert!(rule(&state, &grants, 3, &ms(None)).is_empty());
    // The CPU variant not measured, of a kind that declares it 1.5 times the GPU's time (150 ms):
    // as measured at 150 ms; at 3.5 times (350 ms) the tasks wait for the GPU (pxc-nwvs).
    let declared = |milli: u32| {
        let mut state = JobState::created(&created(vec![stage("s")])).unwrap();
        let tasks = (0..3).map(|i| TaskSpec { cpu_per_gpu_milli: milli, ..gpu_task(&format!("s/{i}")) });
        state.apply(&plan("s", tasks.collect())).unwrap();
        state
    };
    let (cheap, dear) = (declared(1500), declared(3500));
    assert_eq!(granted(&rule(&cheap, &grants, 3, &ms(None))), granted(&instead));
    assert!(rule(&dear, &grants, 3, &ms(None)).is_empty());
    // Declared that slow, a task stays with the GPU also once its class is measured faster: the
    // C8 solve blocks of many leaves took the slots and memory of the GPU's (pxc-j4u1).
    assert!(rule(&dear, &grants, 3, &faster).is_empty());
    // No slot left for it.
    assert!(rule(&state, &grants, 1, &faster).is_empty());

    // A ready CPU task that got no slot keeps the CPU: a stage before with a CPU task.
    let mut state = JobState::created(&created(vec![stage("c"), stage("s")])).unwrap();
    state.apply(&plan("c", vec![task("c/0", true, &[]), task("c/1", true, &[])])).unwrap();
    state.apply(&plan("s", vec![gpu_task("s/0"), gpu_task("s/1")])).unwrap();
    let grants = state.grants_within("n", 1, &full, &full);
    assert_eq!(grants.len(), 1);
    assert!(rule(&state, &grants, 2, &faster).is_empty());

    // GPU tasks that take a quarter of the places each (the depth tasks, pxc-aol6): four run side
    // by side, so the fifth starts when one of them ends, at 100 ms, and ends at 200 ms on the
    // GPU, not at 500 ms as if the four ran one after the other. A CPU variant of 250 ms would
    // end after it: the task waits for the GPU; one of 150 ms ends first and runs.
    let part = |id: &str| TaskSpec {
        resources: vec![
            Resources { gpu: Resources::GPU_PLACES / 4, ..on_gpu },
            Resources::cpu(1, 1 << 30, 0),
        ],
        ..gpu_task(id)
    };
    let mut state = JobState::created(&created(vec![stage("s")])).unwrap();
    state.apply(&plan("s", (0..5).map(|i| part(&format!("s/{i}"))).collect())).unwrap();
    let grants = state.grants_within("n", 8, &full, &full);
    assert_eq!(granted(&grants).len(), 4);
    assert!(rule(&state, &grants, 8, &ms(Some(250.0))).is_empty());
    assert_eq!(granted(&rule(&state, &grants, 8, &faster)), [("s/4".to_string(), 1)]);
}

/// The device queue in the speed rule (pxc-4d3d; plans/fv/jobs.md §4.7): a GPU task granted a
/// GPU place waits at the device behind the measured holds of the GPU tasks ahead of it, so it
/// takes its CPU variant when that ends first. Catches the round-2 gopro-415 run (pxc-b7ak): C8
/// solve blocks granted beside three C6 prepare tasks waited up to 105 s for the device on their
/// CPU slots, with the machine at 3 to 10 of 32 cores.
#[test]
fn a_gpu_grant_that_would_wait_for_the_device_takes_its_faster_cpu_variant() {
    use parallaxcraft_jobs::{DeviceTime, PassTimes};
    use parallaxcraft_types::Resources;
    let stage = |id: &str| StageSpec { id: id.into(), kind: "test.stage".into(), after: vec![] };
    let gib = 1u64 << 30;
    let full =
        Resources { gpu: Resources::GPU_PLACES, gpu_memory: 16 * gib, ..Resources::cpu(32, 110 * gib, 0) };
    let gpu_task = |id: &str, kind: &str, places: u32| TaskSpec {
        kind: kind.into(),
        variants: 2,
        profiles: vec!["gpu:gpu".into(), "cpu".into()],
        resources: vec![
            Resources { gpu: places, gpu_memory: gib, ..Resources::cpu(8, gib, 0) },
            Resources::cpu(8, gib, 0),
        ],
        ..task(id, true, &[])
    };
    let plan = |stage: &str, tasks: Vec<TaskSpec>| JobRecord::StagePlan {
        job: JOB,
        stage: stage.into(),
        generation: 1,
        tasks,
        supersedes: vec![],
        complete: true,
        key: None,
        rebinds: None,
    };
    let mut state = JobState::created(&JobRecord::Created {
        job: JOB,
        request_id: "req-1".into(),
        request_hash: hash(1),
        revision: hash(2),
        stages: vec![stage("dense"), stage("mesh"), stage("index")],
        policy: FailurePolicy::Stop,
    })
    .unwrap();
    // Three prepare tasks of 2 places in flight; four solve blocks of 1 place ready: two fit.
    state
        .apply(&plan("dense", (0..3).map(|i| gpu_task(&format!("dense/{i}"), "prepare", 2)).collect()))
        .unwrap();
    for g in state.grants_within("n", 3, &full, &full) {
        state.apply(&g).unwrap();
    }
    state.apply(&plan("mesh", (0..4).map(|i| gpu_task(&format!("mesh/{i}"), "solve", 1)).collect())).unwrap();
    let free = Resources { gpu: 2, cpu: 16, memory: 107 * gib, gpu_memory: 13 * gib, ..full };
    let pass = state.grants_within("n", 32, &free, &full);
    let variants = |grants: &[JobRecord]| -> Vec<(String, u32)> {
        grants
            .iter()
            .filter_map(|g| match g {
                JobRecord::Grant { task, variant, .. } => Some((task.to_string(), *variant)),
                _ => None,
            })
            .collect()
    };
    assert_eq!(variants(&pass), [("mesh/0".to_string(), 0), ("mesh/1".to_string(), 0)]);
    // A prepare holds the device 11 s of its 26 s; a solve block 5 s, its measured 8 s on the GPU
    // holding a 3 s wait for the device.
    let ms = |cpu_ms: f64| {
        move |spec: &TaskSpec, v: u32| match (spec.kind.as_str(), spec.profile_of(v)) {
            ("prepare", "cpu") => None,
            ("prepare", _) => Some(26_000.0),
            (_, "cpu") => Some(cpu_ms),
            _ => Some(8_000.0),
        }
    };
    let device = |spec: &TaskSpec, _: u32| {
        Some(match spec.kind.as_str() {
            "prepare" => DeviceTime { wait_ms: 0.0, held_ms: 11_000.0 },
            _ => DeviceTime { wait_ms: 3_000.0, held_ms: 5_000.0 },
        })
    };
    let rule = |state: &JobState, cpu_ms: f64, device: &dyn Fn(&TaskSpec, u32) -> Option<DeviceTime>| {
        let mut grants = pass.clone();
        let ms = ms(cpu_ms);
        let times = PassTimes { ms: &ms, ran: &|_| None, device };
        state.cpu_instead("n", &mut grants, 32, &free, &full, &times);
        grants
    };
    // The prepares ahead hold the device 16.5 s (half done, on the average); with its own 5 s a
    // block ends at 21.5 s on the GPU: on the CPU at 12 s it ends first, both blocks.
    let fast = rule(&state, 12_000.0, &device);
    assert_eq!(variants(&fast), [("mesh/0".to_string(), 1), ("mesh/1".to_string(), 1)]);
    assert!(fast.iter().all(|g| matches!(g, JobRecord::Grant { cpu: 8, device: None, .. })));
    // At 22 s on the CPU the first block stays on the GPU (21.5 s there) and the second, behind
    // its 5 s hold (26.5 s), takes the CPU. Its 3 s wait in its measured 8 s counts once, as the
    // wait ahead of it: counted again, the first would end at 24.5 s and take the CPU too.
    assert_eq!(
        variants(&rule(&state, 22_000.0, &device)),
        [("mesh/0".to_string(), 0), ("mesh/1".to_string(), 1)]
    );
    // With no measured holds the blocks that hold a place run at once, as before: 12 s on the
    // CPU against their 8 s on the GPU.
    assert_eq!(variants(&rule(&state, 12_000.0, &|_, _| None)), variants(&pass));
    // A ready CPU task with no slot keeps the CPU slots: no block changes.
    state.apply(&plan("index", vec![task("index/0", true, &[])])).unwrap();
    assert_eq!(variants(&rule(&state, 12_000.0, &device)), variants(&pass));
}

/// The room held for a waiting task (pxc-81h9; plans/fv/jobs.md §4.7 "Small tasks can fill
/// gaps"): a large task that waits for memory starts when the room frees, not after a stream of
/// small tasks that each take the GPU place an end freed; a task that ends before the room frees
/// fills the gap. Catches the platform audit's gopro-415 run (pxc-d0st): C6 fuse-0005 waited
/// 200 s on the critical path while each freed GPU place went to the next C10 colour task.
#[test]
fn a_waiting_task_keeps_the_room_that_frees_for_it() {
    use parallaxcraft_jobs::PassTimes;
    use parallaxcraft_types::Resources;
    let stage = |id: &str| StageSpec { id: id.into(), kind: "test.stage".into(), after: vec![] };
    let mut state = JobState::created(&JobRecord::Created {
        job: JOB,
        request_id: "req-1".into(),
        request_hash: hash(1),
        revision: hash(2),
        stages: vec![stage("dense"), stage("ortho"), stage("index")],
        policy: FailurePolicy::Stop,
    })
    .unwrap();
    let gib = 1u64 << 30;
    let full =
        Resources { gpu: Resources::GPU_PLACES, gpu_memory: 16 * gib, ..Resources::cpu(32, 110 * gib, gib) };
    let on_gpu =
        |places: u32, memory: u64| Resources { gpu: places, gpu_memory: gib, ..Resources::cpu(2, memory, 0) };
    let with = |id: &str, r: Resources, kind: &str| TaskSpec {
        kind: kind.into(),
        profiles: vec![if r.gpu > 0 { "gpu:gpu".into() } else { "cpu".into() }],
        resources: vec![r],
        ..task(id, true, &[])
    };
    let plan = |stage: &str, tasks: Vec<TaskSpec>| JobRecord::StagePlan {
        job: JOB,
        stage: stage.into(),
        generation: 1,
        tasks,
        supersedes: vec![],
        complete: true,
        key: None,
        rebinds: None,
    };
    let names = |grants: &[JobRecord]| -> Vec<String> {
        grants
            .iter()
            .filter_map(|g| match g {
                JobRecord::Grant { task, .. } => Some(task.to_string()),
                _ => None,
            })
            .collect()
    };
    // Six colour tasks of 1 place and 1 GiB in flight, 10 s into their 50 s; ten more ready.
    let colour: Vec<TaskSpec> =
        (0..16).map(|i| with(&format!("ortho/{i:02}"), on_gpu(1, gib), "colour")).collect();
    state.apply(&plan("ortho", colour)).unwrap();
    let first = state.grants_within("n", 6, &full, &full);
    assert_eq!(first.len(), 6);
    for g in &first {
        state.apply(g).unwrap();
    }
    // The fuse tile needs 2 places and 105 GiB; 104 GiB are free. A short CPU task of 1 GiB
    // (10 s) is ready behind the colour tasks.
    state.apply(&plan("dense", vec![with("dense/tile", on_gpu(2, 105 * gib), "fuse")])).unwrap();
    state.apply(&plan("index", vec![with("index/0", Resources::cpu(1, gib, 0), "index")])).unwrap();
    let free = |state: &JobState| {
        let held = state.attempts.values().filter(|a| a.open()).count() as u64;
        Resources {
            cpu: 32 - 2 * held as u32,
            memory: (110 - held) * gib,
            gpu: 8 - held as u32,
            gpu_memory: (16 - held) * gib,
            ..full
        }
    };
    let ms = |spec: &TaskSpec, _: u32| match spec.kind.as_str() {
        "colour" => Some(50_000.0),
        "fuse" => Some(200_000.0),
        _ => Some(10_000.0),
    };
    let ran = |_: AttemptId| Some(10_000.0);
    let times = PassTimes { ms: &ms, ran: &ran, device: &|_, _| None };
    // With no times nothing is held: the two free places go to colour tasks.
    let old = state.grants_within("n", 32, &free(&state), &full);
    assert_eq!(names(&old), ["index/0", "ortho/06", "ortho/07"]);
    // Held: the tile's room frees at the first colour end (40 s); a colour task (50 s) would end
    // after it and waits; the index task (10 s) ends before it and fills the gap.
    let pass = state.grant_pass("n", 32, &free(&state), &full, Some(&times));
    assert_eq!(names(&pass.grants), ["index/0"]);
    assert_eq!(pass.held.map(|r| (r.gpu, r.memory)), Some((2, 105 * gib)));
    for g in &pass.grants {
        state.apply(g).unwrap();
    }
    // A colour task ends (the index task too): the tile starts, before the ten colour tasks.
    let colour_attempt =
        state.attempts.iter().find(|(_, a)| a.task.as_str() == "ortho/00").map(|(id, _)| *id);
    let index_attempt = state.attempts.iter().find(|(_, a)| a.task.as_str() == "index/0").map(|(id, _)| *id);
    for (a, n) in [colour_attempt, index_attempt].into_iter().flatten().zip(3..) {
        state.apply(&JobRecord::End { job: JOB, attempt: a, end: commit(hash(n)) }).unwrap();
    }
    let pass = state.grant_pass("n", 32, &free(&state), &full, Some(&times));
    assert_eq!(names(&pass.grants)[0], "dense/tile");
}
