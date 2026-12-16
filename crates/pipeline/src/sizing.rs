//! One way for every stage to cut its work to the node's memory (pxc-8rsu; plans/fv/jobs.md §4.3
//! "Memory bound", §4.12 "Preflight"): the share of the node a task plans for ([`Room`]), a work
//! unit that knows its memory and how to halve itself ([`Unit`]), and the cut of a list of units
//! until each fits ([`fit`]). The same [`Unit::split`] gives a task kind's run-time split
//! ([`crate::task::TaskKind::split`]), which the job system takes instead of pausing where a task
//! does not fit the node that runs it, or ended for memory again with the larger reservation.
//!
//! A unit that does not fit at its smallest is a typed shortfall with the memory it needs
//! ([`Fitted::or_shortfall`], [`crate::stage::StageError::Shortfall`]): the job pauses before any
//! grant of the stage, never with a task planned over the budget.

use parallaxcraft_types::Resources;

use crate::stage::StageError;

/// The share of a node that one task plans for, of `lanes` side by side: its memory less an eighth
/// for what an estimate misses, its CPU slots (at least one) and its GPU memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Room {
    pub memory: u64,
    pub cpu: u32,
    pub gpu_memory: u64,
}

impl Room {
    /// The room of one of `lanes` tasks side by side on a node with the budget `node` (the plan
    /// task's: the node's budget, never the size of the machine that plans).
    pub fn of(node: &Resources, lanes: u64) -> Self {
        let lanes = lanes.max(1);
        let memory = node.memory / lanes;
        Room {
            memory: memory - memory / 8,
            cpu: u32::try_from(u64::from(node.cpu).div_ceil(lanes)).unwrap_or(u32::MAX).max(1),
            gpu_memory: node.gpu_memory / lanes,
        }
    }

    /// The room left after `fixed` bytes that the task holds whatever its unit.
    #[must_use]
    pub fn less(self, fixed: u64) -> Self {
        Room { memory: self.memory.saturating_sub(fixed), ..self }
    }

    /// A task of `need` bytes that is one unit (its work cannot be cut): `Ok` when the room holds
    /// it, else the shortfall with what it needs, `what` naming the work.
    pub fn holds(&self, need: u64, what: &str) -> Result<(), StageError> {
        if need <= self.memory {
            return Ok(());
        }
        Err(StageError::Shortfall {
            need,
            detail: format!(
                "{what} needs {} MiB in one task; a task has {} MiB on this node",
                need >> 20,
                self.memory >> 20
            ),
        })
    }

    /// How many things of `bytes` each a task holds at once (images read, neighbours drawn) so that
    /// together they take at most a quarter of the room: at least one, at most `threads`.
    pub fn at_once(&self, bytes: u64, threads: u64) -> u64 {
        (self.memory / 4 / bytes.max(1)).clamp(1, threads.max(1))
    }
}

/// A unit of a stage's work: what one task does.
pub trait Unit: Sized {
    /// The memory a task of this unit needs (its declaration).
    fn need(&self) -> u64;
    /// The unit cut into smaller ones (in their order, each needing less) that together do its
    /// work; `Err` with the unit itself at its smallest.
    fn split(self) -> Result<Vec<Self>, Self>;
}

/// The units after [`fit`], in order: each fits the room, or is at its smallest ([`Fitted::short`]).
#[derive(Debug)]
pub struct Fitted<U> {
    pub units: Vec<U>,
    pub room: u64,
}

impl<U: Unit> Fitted<U> {
    /// The units that do not fit the room even at their smallest.
    pub fn short(&self) -> impl Iterator<Item = &U> + '_ {
        self.units.iter().filter(|u| u.need() > self.room)
    }

    /// The units, or the shortfall of the largest that does not fit: what it needs against the
    /// room, with `what` naming the work.
    pub fn or_shortfall(self, what: &str) -> Result<Vec<U>, StageError> {
        let (count, need) = self.short().fold((0usize, 0u64), |(n, m), u| (n + 1, m.max(u.need())));
        if count == 0 {
            return Ok(self.units);
        }
        Err(StageError::Shortfall {
            need,
            detail: format!(
                "{count} of {what} cannot be cut to fit the {} MiB a task has on this node; the largest needs {} MiB",
                self.room >> 20,
                need >> 20
            ),
        })
    }
}

/// Cuts each unit until it needs at most `room` bytes or is at its smallest, in order: a unit's
/// parts take its place.
pub fn fit<U: Unit>(units: impl IntoIterator<Item = U>, room: u64) -> Fitted<U> {
    let mut out = Vec::new();
    // Depth first, so the parts keep the order of the units.
    let mut stack: Vec<U> = units.into_iter().collect();
    stack.reverse();
    while let Some(unit) = stack.pop() {
        if unit.need() <= room {
            out.push(unit);
            continue;
        }
        match unit.split() {
            Ok(parts) => stack.extend(parts.into_iter().rev()),
            Err(smallest) => out.push(smallest),
        }
    }
    Fitted { units: out, room }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A run of `len` cells of `per` bytes each beside a fixed `base`, halved down to one cell.
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Run {
        first: u64,
        len: u64,
        per: u64,
        base: u64,
    }

    impl Unit for Run {
        fn need(&self) -> u64 {
            self.base + self.len * self.per
        }
        fn split(self) -> Result<Vec<Self>, Self> {
            if self.len < 2 {
                return Err(self);
            }
            let half = self.len / 2;
            Ok(vec![
                Run { len: half, ..self.clone() },
                Run { first: self.first + half, len: self.len - half, ..self },
            ])
        }
    }

    /// Every unit fits or is returned at its smallest, the parts cover each unit once and in order
    /// (a split loop that stops early, loses or repeats work, or never ends).
    #[test]
    fn units_fit_or_come_back_at_their_smallest() {
        let units = vec![
            Run { first: 0, len: 1, per: 10, base: 5 },
            Run { first: 1, len: 37, per: 10, base: 5 },
            Run { first: 38, len: 3, per: 100, base: 5 },
        ];
        let fitted = fit(units.clone(), 60);
        // The cells of 100 bytes do not fit even alone.
        let short: Vec<&Run> = fitted.short().collect();
        assert_eq!(short.len(), 3);
        assert!(short.iter().all(|u| u.len == 1 && u.per == 100));
        assert!(fitted.units.iter().all(|u| u.need() <= 60 || u.len == 1));
        let cells: Vec<u64> = fitted.units.iter().flat_map(|u| u.first..u.first + u.len).collect();
        assert_eq!(cells, (0..41).collect::<Vec<_>>());
        // Halved only while too large: no part of the 10-byte cells below half of the 5 that fit.
        assert!(fitted.units.iter().filter(|u| u.per == 10).skip(1).all(|u| u.len >= 3));
        let err = fitted.or_shortfall("the runs").unwrap_err();
        assert!(matches!(err, StageError::Shortfall { need: 105, .. }), "{err}");
        // Everything fits a larger room as it is.
        let whole = fit(units.clone(), 1000);
        assert_eq!(whole.units, units);
        assert!(whole.or_shortfall("the runs").is_ok());
    }

    /// One formula for a task's room: a part of the node per lane, an eighth kept back.
    #[test]
    fn the_room_is_a_lane_of_the_node_less_an_eighth() {
        let node = Resources { cpu: 7, memory: 16 << 30, gpu_memory: 8 << 30, ..Resources::TASK_DEFAULT };
        let room = Room::of(&node, 2);
        assert_eq!(room, Room { memory: 7 << 30, cpu: 4, gpu_memory: 4 << 30 });
        assert_eq!(room.less(3 << 30).memory, 4 << 30);
        assert_eq!(room.less(8 << 30).memory, 0);
        assert_eq!(room.less(3 << 30).at_once(1 << 28, 16), 4);
        assert_eq!(room.less(8 << 30).at_once(1 << 28, 16), 1);
    }
}
