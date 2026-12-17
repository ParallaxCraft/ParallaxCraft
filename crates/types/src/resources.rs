//! The resources that one attempt of a task reserves on a node (plans/fv/jobs.md §4.7
//! "Admission on the worker", "GPU slots").

use serde::{Deserialize, Serialize};

/// The reservation of one attempt, or a budget: CPU slots (the task's thread count, which
/// admission never lowers), peak memory in bytes, scratch bytes (temporary files and the
/// outputs that the task keeps until its final answer), and for a GPU variant a GPU slot and
/// its GPU memory. A reservation with no GPU writes no GPU fields, so the records of CPU tasks
/// are what they were before GPU variants existed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Resources {
    pub cpu: u32,
    #[serde(with = "crate::u64_text")]
    pub memory: u64,
    #[serde(with = "crate::u64_text")]
    pub scratch: u64,
    /// GPU places: in a budget, [`Self::GPU_PLACES`] for the node's GPU; a GPU variant asks for
    /// [`Self::GPU_TASK_PLACES`], or fewer where its kind declares so. The device itself goes to
    /// one task at a time, for its device part only (plans/speed.md §S3 "Who holds the GPU
    /// when").
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub gpu: u32,
    /// GPU memory in bytes.
    #[serde(default, skip_serializing_if = "is_zero_u64", with = "crate::u64_text")]
    pub gpu_memory: u64,
    /// GPU memory in bytes that the task holds only while it holds the device lease (its
    /// buffers made and freed under it, the runner's idle ones trimmed at its drop): the device
    /// goes to one task at a time, so tasks in flight together need the largest of theirs, not
    /// the sum (plans/speed.md §S3 "Who holds the GPU when"). In a sum of reservations
    /// ([`Self::plus`]) and in what is left of a budget ([`Self::minus`]): the largest counted so
    /// far, which a further task's lease memory needs only its excess over.
    #[serde(default, skip_serializing_if = "is_zero_u64", with = "crate::u64_text")]
    pub gpu_lease_memory: u64,
    /// In a budget: the GPU shares the system memory (unified memory: Apple silicon, an
    /// integrated GPU; plans/fv/jobs.md §4.7 "no memory is counted twice"). GPU memory is then
    /// drawn from `memory` too: GPU and CPU reservations together never pass it, and
    /// `gpu_memory` only caps the GPU side. Never set in a reservation.
    #[serde(default, skip_serializing_if = "is_false")]
    pub unified: bool,
    /// In a budget of a node with several GPUs (plans/fv/jobs.md §4.7 "GPU slots": one slot per
    /// physical GPU, each with its own GPU-memory budget): their count; `gpu` and `gpu_memory`
    /// are then the sums of the GPUs, and one task's GPU side must fit one of them
    /// ([`Self::fits`]: at most [`Self::GPU_PLACES`] places and [`Self::gpu_memory_of_one`]).
    /// 0 or 1: one GPU. Never set in a reservation.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub gpu_devices: u32,
    /// With several GPUs: the GPU-memory budget of the largest. Never set in a reservation.
    #[serde(default, skip_serializing_if = "is_zero_u64", with = "crate::u64_text")]
    pub gpu_device_memory: u64,
}

/// The bytes a planned stage declares that its layers write to the project store
/// (plans/fv/jobs.md §4.12 "Preflight": the depth count of the dense stages, with the schema of
/// each layer and no compression gain). The preflight adds them to the project root; the host
/// checks them against the free space before it grants the stage's first task.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeclaredStorage {
    pub bytes: u64,
    /// Counted before the stage's own plan exists (for depth: one view per photo): checked
    /// again when the stage plans, so a shortfall it shows is a warning, not a stop.
    pub provisional: bool,
    /// What the bytes are, for a person (`depth layers pass A and filtered of 28 views`).
    pub what: String,
    /// What a person can ask for instead when the bytes do not fit, each a new request
    /// (plans/plan.md §3.5: a smaller problem; the surface: a smaller work volume or a coarser
    /// result). The pause names it with the share of the bytes that fits.
    pub offer: Option<String>,
}

fn is_false(v: &bool) -> bool {
    !*v
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

impl Resources {
    /// The reservation of a task kind that declares none: one CPU slot and 512 MiB (a choice
    /// where the plan is silent; a kind with a larger working set declares it).
    pub const TASK_DEFAULT: Resources = Resources::cpu(1, 512 << 20, 0);

    /// The reservation of a kind whose loops run in parallel on every CPU slot it gets: up to
    /// as many as the node has (the scheduler grants at most the node's CPU budget, and the slots
    /// that are free when fewer are, down to a quarter of the node), and the memory of
    /// [`Self::TASK_DEFAULT`] (plans/fv/platform.md §3.10 rule 4).
    pub const TASK_PARALLEL: Resources = Resources { cpu: u32::MAX, ..Self::TASK_DEFAULT };

    /// The GPU places of one GPU in the budget of a node (plans/speed.md §S3 "Who holds the GPU
    /// when").
    pub const GPU_PLACES: u32 = 8;

    /// The GPU places of a GPU task unless its kind declares fewer: a quarter of a GPU, so four
    /// such tasks are in flight on it while one holds the device. Measured on `phone-28` C2
    /// features (RTX 4090): the device is busy 38 % of the features phase with one task in
    /// flight, 60–92 % with three, 89–91 % with four. The GPU-memory budget still bounds them
    /// (two features tasks on a 2 GiB budget).
    pub const GPU_TASK_PLACES: u32 = 2;

    /// No limit.
    pub const UNLIMITED: Resources = Resources {
        cpu: u32::MAX,
        memory: u64::MAX,
        scratch: u64::MAX,
        gpu: u32::MAX,
        gpu_memory: u64::MAX,
        gpu_lease_memory: 0,
        unified: false,
        gpu_devices: 0,
        gpu_device_memory: 0,
    };

    /// A reservation or budget with no GPU.
    pub const fn cpu(cpu: u32, memory: u64, scratch: u64) -> Resources {
        Resources {
            cpu,
            memory,
            scratch,
            gpu: 0,
            gpu_memory: 0,
            gpu_lease_memory: 0,
            unified: false,
            gpu_devices: 0,
            gpu_device_memory: 0,
        }
    }

    /// This reservation or budget with `slots` GPU slots and `memory` bytes of GPU memory.
    pub const fn with_gpu(self, slots: u32, memory: u64) -> Resources {
        Resources { gpu: slots, gpu_memory: memory, ..self }
    }

    /// This budget with several GPUs, [`Self::GPU_PLACES`] each and the GPU-memory budget of
    /// each in `memories` (plans/fv/jobs.md §4.7 "GPU slots"); with one, [`Self::with_gpu`].
    pub fn with_gpus(self, memories: &[u64]) -> Resources {
        match memories {
            [] => self,
            [one] => self.with_gpu(Self::GPU_PLACES, *one),
            many => {
                let n = u32::try_from(many.len()).unwrap_or(u32::MAX);
                Resources {
                    gpu: Self::GPU_PLACES.saturating_mul(n),
                    gpu_memory: many.iter().fold(0u64, |a, m| a.saturating_add(*m)),
                    gpu_devices: n,
                    gpu_device_memory: many.iter().copied().max().unwrap_or(0),
                    ..self
                }
            }
        }
    }

    /// The GPU places of one GPU of this full budget (the largest slot a task can have).
    pub fn gpu_places_of_one(&self) -> u32 {
        if self.gpu_devices > 1 { Self::GPU_PLACES.min(self.gpu) } else { self.gpu }
    }

    /// The GPU-memory budget of the largest GPU of this budget.
    pub fn gpu_memory_of_one(&self) -> u64 {
        if self.gpu_devices > 1 { self.gpu_device_memory } else { self.gpu_memory }
    }

    /// How many GPU tasks of `gpu` places and `gpu_memory` bytes this full budget runs side by
    /// side: on each GPU as many as its places and its memory hold (with several GPUs, the
    /// average GPU's memory), times the GPUs; `None` for a task with no GPU places.
    pub fn gpu_tasks_side_by_side(&self, gpu: u32, gpu_memory: u64) -> Option<u32> {
        let devices = self.gpu_devices.max(1);
        let places = if self.gpu > 0 { self.gpu / devices } else { Self::GPU_PLACES };
        let mut n = places.checked_div(gpu)?.max(1);
        let memory = self.gpu_memory / u64::from(devices);
        if memory > 0 && gpu_memory > 0 {
            n = n.min(u32::try_from(memory / gpu_memory).unwrap_or(u32::MAX).max(1));
        }
        Some(n.saturating_mul(devices))
    }

    /// This budget on a GPU that shares the system memory ([`Self::unified`]): the GPU side is
    /// at most the system memory, never added to it.
    pub const fn unified_gpu(self, slots: u32, memory: u64) -> Resources {
        let gpu_memory = if memory < self.memory { memory } else { self.memory };
        Resources { gpu: slots, gpu_memory, unified: true, ..self }
    }

    /// This budget as a stage plans one task by it: on unified memory a GPU task needs its host
    /// memory and its GPU memory from the one pool, so the plan sees the pool split (the GPU side
    /// at most half of it) and a task planned to the full of both sides still fits. Admission
    /// shares the pool by use, never by this split. Other budgets are as they are.
    pub fn planned(&self) -> Resources {
        if !self.unified {
            return *self;
        }
        let gpu_memory = self.gpu_memory.min(self.memory / 2);
        Resources { memory: self.memory - gpu_memory, gpu_memory, unified: false, ..*self }
    }

    /// The GPU memory that this reservation holds at most: its own and its lease memory.
    pub fn gpu_memory_held(&self) -> u64 {
        self.gpu_memory.saturating_add(self.gpu_lease_memory)
    }

    /// The GPU memory that this reservation draws from `free`: its own, and of its lease memory
    /// what passes the lease memory `free` has already counted.
    pub fn gpu_memory_from(&self, free: &Resources) -> u64 {
        self.gpu_memory.saturating_add(self.gpu_lease_memory.saturating_sub(free.gpu_lease_memory))
    }

    /// The system memory that this reservation draws from `free`: on unified memory its GPU
    /// memory too.
    pub fn memory_from(&self, free: &Resources) -> u64 {
        if free.unified { self.memory.saturating_add(self.gpu_memory_from(free)) } else { self.memory }
    }

    /// Fits in `free`, in every resource.
    pub fn fits(&self, free: &Resources) -> bool {
        self.cpu <= free.cpu
            && self.memory_from(free) <= free.memory
            && self.scratch <= free.scratch
            && self.gpu <= free.gpu
            && self.gpu_memory_from(free) <= free.gpu_memory
            && (free.gpu_devices <= 1
                || (self.gpu <= Self::GPU_PLACES && self.gpu_memory_held() <= free.gpu_device_memory))
    }

    /// The sum of two reservations; of their lease memory the larger.
    pub fn plus(&self, other: &Resources) -> Resources {
        Resources {
            cpu: self.cpu.saturating_add(other.cpu),
            memory: self.memory.saturating_add(other.memory),
            scratch: self.scratch.saturating_add(other.scratch),
            gpu: self.gpu.saturating_add(other.gpu),
            gpu_memory: self.gpu_memory.saturating_add(other.gpu_memory),
            gpu_lease_memory: self.gpu_lease_memory.max(other.gpu_lease_memory),
            unified: self.unified,
            gpu_devices: self.gpu_devices.max(other.gpu_devices),
            gpu_device_memory: self.gpu_device_memory.max(other.gpu_device_memory),
        }
    }

    /// What is left of this budget after `other`. On unified memory the GPU memory of `other`
    /// comes out of the system memory too, and the GPU side left is at most the system memory
    /// left.
    pub fn minus(&self, other: &Resources) -> Resources {
        let memory = self.memory.saturating_sub(other.memory_from(self));
        let gpu_memory = self.gpu_memory.saturating_sub(other.gpu_memory_from(self));
        Resources {
            cpu: self.cpu.saturating_sub(other.cpu),
            memory,
            scratch: self.scratch.saturating_sub(other.scratch),
            gpu: self.gpu.saturating_sub(other.gpu),
            gpu_memory: if self.unified { gpu_memory.min(memory) } else { gpu_memory },
            gpu_lease_memory: self.gpu_lease_memory.max(other.gpu_lease_memory),
            unified: self.unified,
            gpu_devices: self.gpu_devices,
            gpu_device_memory: self.gpu_device_memory,
        }
    }

    /// What does not fit in `free`: each resource with the amount asked for and the amount
    /// free; `None` when it fits.
    pub fn shortfall(&self, free: &Resources) -> Option<String> {
        let mut parts = Vec::new();
        if self.cpu > free.cpu {
            parts.push(format!("cpu slots: asks {}, {} free", self.cpu, free.cpu));
        }
        if self.memory_from(free) > free.memory {
            let asks = self.memory_from(free);
            let shared = if free.unified { " (with its GPU memory: unified memory)" } else { "" };
            parts.push(format!("memory: asks {asks} bytes{shared}, {} free", free.memory));
        }
        if self.scratch > free.scratch {
            parts.push(format!("scratch: asks {} bytes, {} free", self.scratch, free.scratch));
        }
        if self.gpu > free.gpu {
            parts.push(format!("gpu slots: asks {}, {} free", self.gpu, free.gpu));
        }
        if self.gpu_memory_from(free) > free.gpu_memory {
            let asks = self.gpu_memory_from(free);
            parts.push(format!("gpu memory: asks {asks} bytes, {} free", free.gpu_memory));
        }
        if free.gpu_devices > 1 && self.gpu_memory_held() > free.gpu_device_memory {
            let asks = self.gpu_memory_held();
            parts.push(format!(
                "gpu memory: asks {asks} bytes, the largest GPU has {}",
                free.gpu_device_memory
            ));
        }
        (!parts.is_empty()).then(|| parts.join("; "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The estimate's GPU tasks side by side (plans/fv/jobs.md §4.7 "GPU slots"; row M4-10): per
    /// GPU, then times the GPUs. Two 8 GiB GPUs run one 5 GiB task each, not three on their sum;
    /// small tasks run four per GPU by the places, eight on two.
    #[test]
    fn gpu_tasks_side_by_side_count_per_gpu() {
        let gib = |g: u64| g << 30;
        let one = Resources::cpu(32, gib(64), 0).with_gpus(&[gib(16)]);
        let two = Resources::cpu(32, gib(64), 0).with_gpus(&[gib(8), gib(8)]);
        assert_eq!(one.gpu_tasks_side_by_side(2, gib(5)), Some(3));
        assert_eq!(two.gpu_tasks_side_by_side(2, gib(5)), Some(2));
        assert_eq!(two.gpu_tasks_side_by_side(2, gib(1)), Some(8));
        assert_eq!(two.gpu_tasks_side_by_side(0, gib(1)), None);
    }

    /// GPU memory held only under the device lease (pxc-70qv): two such tasks are in flight
    /// together when each fits the GPU memory alone, a resident task's GPU memory comes on top of
    /// the largest lease, and the worker's sum of the reservations in flight leaves what granting
    /// them one by one in any order leaves. Catches a lease counted per task (C6 batches one at
    /// a time) or not at all (a resident task granted into the lease holder's memory).
    #[test]
    fn lease_memory_counts_the_largest_once() {
        let gib = |g: u64| g << 30;
        let budget = Resources::cpu(32, gib(80), 0).with_gpu(Resources::GPU_PLACES, gib(12));
        let lease =
            |g: u64| Resources { gpu_lease_memory: gib(g), ..Resources::cpu(16, gib(4), 0).with_gpu(2, 0) };
        let (a, b, c) = (lease(10), lease(8), lease(11));
        let resident = |g: u64| Resources::cpu(0, gib(1), 0).with_gpu(1, gib(g));
        let after_a = budget.minus(&a);
        assert!(b.fits(&after_a), "{after_a:?}");
        assert!(!resident(3).fits(&after_a) && resident(2).fits(&after_a));
        assert!(c.fits(&after_a.minus(&resident(1))) && !c.fits(&after_a.minus(&resident(2))));
        let all = [a, b, resident(1), c];
        let sum = all.iter().fold(Resources::default(), |s, r| s.plus(r));
        for order in [[0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1]] {
            let left = order.iter().fold(budget, |free, i| free.minus(&all[*i]));
            assert_eq!(left, budget.minus(&sum));
        }
        assert_eq!(budget.minus(&sum).gpu_memory, 0);
        // On unified memory the lease is drawn from the pool once too.
        let pool = Resources::cpu(32, gib(40), 0).unified_gpu(Resources::GPU_PLACES, gib(30));
        assert_eq!(pool.minus(&a).minus(&b).memory, gib(40 - 8 - 10));
    }

    /// On unified memory the GPU and the CPU reservations draw from one pool (pxc-divi): taken in
    /// any order, the grants that fit never hold more together than the shared budget, and the
    /// GPU side never passes its own cap. Catches counting the memory twice, or a fixed split.
    #[test]
    fn unified_memory_is_one_pool_shared_by_use() {
        let gib = |g: u64| g << 30;
        let budget = Resources::cpu(64, gib(40), 0).unified_gpu(Resources::GPU_PLACES, gib(30));
        assert_eq!(budget.gpu_memory, gib(30));
        assert_eq!(
            Resources::cpu(4, gib(8), 0).unified_gpu(8, gib(30)).gpu_memory,
            gib(8),
            "capped by the pool"
        );
        let gpu_task = Resources::cpu(1, gib(3), 0).with_gpu(2, gib(5));
        let cpu_task = Resources::cpu(4, gib(6), 0);
        for order in [[gpu_task, cpu_task], [cpu_task, gpu_task]] {
            let mut free = budget;
            let mut held = Resources::default();
            for _ in 0..20 {
                for r in order {
                    if r.fits(&free) {
                        free = free.minus(&r);
                        held = held.plus(&r);
                    }
                }
            }
            assert!(held.memory + held.gpu_memory <= budget.memory, "{held:?}");
            assert!(held.gpu_memory <= budget.gpu_memory, "{held:?}");
            assert!(
                held.memory + held.gpu_memory > gib(34),
                "the pool is used, not split in advance: {held:?}"
            );
            assert!(free.gpu_memory <= free.memory);
        }
        // A GPU task alone may take most of the pool, which a 50/50 split refused.
        let big = Resources::cpu(1, gib(4), 0).with_gpu(2, gib(28));
        assert!(big.fits(&budget));
        assert!(
            big.shortfall(&budget.minus(&cpu_task.plus(&cpu_task))).is_some_and(|s| s.contains("unified"))
        );
        // A stage plans one task on the pool split, so a task planned to both sides fits.
        let plan = budget.planned();
        assert_eq!(plan.memory + plan.gpu_memory, budget.memory);
        assert!(Resources::cpu(1, plan.memory, 0).with_gpu(2, plan.gpu_memory).fits(&budget));
        // A discrete GPU's memory is its own.
        let discrete = Resources::cpu(64, gib(40), 0).with_gpu(8, gib(30));
        assert_eq!(discrete.minus(&big).memory, gib(36));
    }
}
