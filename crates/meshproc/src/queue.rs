//! The candidate queue of decimation: a binary min-heap of small keys (the cost and the stable
//! ids of an edge's ends) with the rest of each entry kept beside it, so that the heap moves
//! 32 bytes per step and not the whole entry.
//!
//! The heap is our own, not the standard one, for a reason beyond speed: when two entries have
//! equal keys (one edge queued twice), which comes out first follows the heap's own moves. With
//! a heap of our own those moves are fixed by this file and never change with the toolchain
//! (D24). The moves are those of the classic array heap: a push sifts up; a pop takes the root,
//! puts the last entry at the root, moves the hole down along the better child to the bottom,
//! and sifts that entry up from there; building from a list sifts down from the middle.

use std::cmp::Ordering;

/// The order key: the cost, then the stable ids of the ends (smaller pair first).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Key {
    pub cost: f64,
    pub ids: (u64, u64),
}

impl Key {
    pub(crate) fn order(&self, o: &Self) -> Ordering {
        self.cost.total_cmp(&o.cost).then(self.ids.cmp(&o.ids))
    }
}

#[derive(Clone, Copy, Debug)]
struct Slot {
    key: Key,
    at: u32,
}

/// A min-heap of `(Key, T)`.
#[derive(Debug)]
pub(crate) struct Queue<T> {
    heap: Vec<Slot>,
    items: Vec<Option<T>>,
    free: Vec<u32>,
}

impl<T> Queue<T> {
    /// "`a` goes out before `b`, or with it": the heap's comparison.
    fn first(a: &Slot, b: &Slot) -> bool {
        a.key.order(&b.key) != Ordering::Greater
    }

    fn store(&mut self, item: T) -> u32 {
        match self.free.pop() {
            Some(at) => {
                self.items[at as usize] = Some(item);
                at
            }
            None => {
                self.items.push(Some(item));
                (self.items.len() - 1) as u32
            }
        }
    }

    /// A queue of all `entries`, built in place.
    pub fn from_entries(entries: Vec<(Key, T)>) -> Self {
        let mut q = Self { heap: Vec::with_capacity(entries.len()), items: Vec::new(), free: Vec::new() };
        for (key, item) in entries {
            let at = q.store(item);
            q.heap.push(Slot { key, at });
        }
        let mut n = q.heap.len() / 2;
        while n > 0 {
            n -= 1;
            q.sift_down(n);
        }
        q
    }

    pub fn push(&mut self, key: Key, item: T) {
        let at = self.store(item);
        self.heap.push(Slot { key, at });
        let pos = self.heap.len() - 1;
        self.sift_up(0, pos);
    }

    pub fn pop(&mut self) -> Option<(Key, T)> {
        let mut top = self.heap.pop()?;
        if !self.heap.is_empty() {
            std::mem::swap(&mut top, &mut self.heap[0]);
            self.sift_down_to_bottom(0);
        }
        let item = self.items[top.at as usize].take()?;
        self.free.push(top.at);
        Some((top.key, item))
    }

    fn sift_up(&mut self, start: usize, mut pos: usize) {
        let moving = self.heap[pos];
        while pos > start {
            let parent = (pos - 1) / 2;
            // Stop unless the moving entry goes out strictly before its parent.
            if moving.key.order(&self.heap[parent].key) != Ordering::Less {
                break;
            }
            self.heap[pos] = self.heap[parent];
            pos = parent;
        }
        self.heap[pos] = moving;
    }

    /// The better child of `pos` (the right one on a tie), when there are two.
    fn better(&self, child: usize) -> usize {
        child + usize::from(Self::first(&self.heap[child + 1], &self.heap[child]))
    }

    fn sift_down_to_bottom(&mut self, start: usize) {
        let end = self.heap.len();
        let moving = self.heap[start];
        let mut pos = start;
        let mut child = 2 * pos + 1;
        while child <= end.saturating_sub(2) {
            child = self.better(child);
            self.heap[pos] = self.heap[child];
            pos = child;
            child = 2 * pos + 1;
        }
        if child == end - 1 {
            self.heap[pos] = self.heap[child];
            pos = child;
        }
        self.heap[pos] = moving;
        self.sift_up(start, pos);
    }

    fn sift_down(&mut self, start: usize) {
        let end = self.heap.len();
        let moving = self.heap[start];
        let mut pos = start;
        let mut child = 2 * pos + 1;
        while child <= end.saturating_sub(2) {
            child = self.better(child);
            // Stop when the moving entry goes out no later than the better child.
            if Self::first(&moving, &self.heap[child]) {
                self.heap[pos] = moving;
                return;
            }
            self.heap[pos] = self.heap[child];
            pos = child;
            child = 2 * pos + 1;
        }
        if child == end - 1 && !Self::first(&moving, &self.heap[child]) {
            self.heap[pos] = self.heap[child];
            pos = child;
        }
        self.heap[pos] = moving;
    }
}
