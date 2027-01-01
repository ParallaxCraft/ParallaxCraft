//! The device's ray answers with the device held for each batch only (plans/speed.md §S3 "Who
//! holds the GPU when"): what the colour tasks of C8, C9 and C10 ask their ray tests of. Their
//! index stays on the device for the whole task (its GPU memory is reserved while the task is in
//! flight), and the CPU work between two batches (the photo reads, the candidates, the
//! confirmations) runs beside the other GPU tasks' device work.
//!
//! A batch that waited [`DEVICE_PATIENCE`] for the device (another task holds it for long) is
//! answered on the CPU instead: every answer is the device's "close" (and its kin), so the caller
//! decides each query as the CPU variant does, with the same bytes (plans/fv/dense.md §5.14a), on
//! the task's own threads. A lease that cannot be had (a cancel, a lost device) is kept as the
//! task's failure ([`HeldRays::failure`]).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use nalgebra::Vector3;
use parallaxcraft_gpu::GpuError;
use parallaxcraft_gpu::runner::KeptIdle;
use parallaxcraft_texture::colour::PixelRays;
use parallaxcraft_texture::gpu::GpuTaps;
use parallaxcraft_texture::taps::{TapImage, TapVertex, Taps, undecided_word};
use parallaxcraft_visibility::gpu::GpuRays;
use parallaxcraft_visibility::rays::{
    Beam, FIRST_WORDS, Facing, FirstAnswer, FrontAnswer, OrientedBox, Ray, RayService, Segment, SegmentAnswer,
};

use crate::task::{GpuLease, TaskEnv, TaskFailure};

/// How long a batch waits for the device before the CPU answers it: longer than the other colour
/// tasks' holds (99 % under 50 ms, all under 0.52 s on `gopro-415`), far shorter than a hold of
/// another stage (a C6 fuse tile held it 88 to 121 s, pxc-2qe1).
const DEVICE_PATIENCE: Duration = Duration::from_millis(250);

/// How long a batch waits after one whose wait ran out, until a batch has the device again: the
/// device is most likely still held for long, so the batch takes it only when it is free now.
const BUSY_PATIENCE: Duration = Duration::from_millis(2);

/// The ray queries of one task on the device, held for each call only (the module document).
pub(crate) struct HeldRays<'a> {
    rays: &'a GpuRays<'a>,
    env: &'a dyn TaskEnv,
    failure: Mutex<Option<TaskFailure>>,
    /// The last batch's wait for the device ran out.
    busy: AtomicBool,
    /// The batches answered on the CPU because the device was held, and their queries that
    /// nobody else counts ([`HeldRays::on_cpu`]).
    on_cpu: Mutex<(u64, u64)>,
}

impl<'a> HeldRays<'a> {
    pub(crate) fn new(rays: &'a GpuRays<'a>, env: &'a dyn TaskEnv) -> Self {
        Self {
            rays,
            env,
            failure: Mutex::new(None),
            busy: AtomicBool::new(false),
            on_cpu: Mutex::new((0, 0)),
        }
    }

    /// The device for one batch, or `None` when it stayed held by another task: the batch, of
    /// `queries` queries to count here, is then the CPU's.
    fn hold(&self, queries: usize) -> Result<Option<GpuLease>, GpuError> {
        let patience = if self.busy.load(Ordering::Relaxed) { BUSY_PATIENCE } else { DEVICE_PATIENCE };
        let lease = self.env.gpu_within(patience).map_err(|f| {
            let e = match &f {
                TaskFailure::Cancelled => GpuError::Cancelled,
                other => GpuError::DeviceLost(other.to_string()),
            };
            *self.failure.lock().unwrap_or_else(PoisonError::into_inner) = Some(f);
            e
        })?;
        self.busy.store(lease.is_none(), Ordering::Relaxed);
        if lease.is_none() {
            let mut c = self.on_cpu.lock().unwrap_or_else(PoisonError::into_inner);
            *c = (c.0 + 1, c.1 + queries as u64);
        }
        Ok(lease)
    }

    /// `answer` of the device, or `n` answers `close` (the CPU decides) when the device stayed
    /// held.
    fn answer<T: Clone>(
        &self,
        n: usize,
        close: T,
        answer: impl FnOnce() -> Result<Vec<T>, GpuError>,
    ) -> Result<Vec<T>, GpuError> {
        let Some(lease) = self.hold(n)? else { return Ok(vec![close; n]) };
        let answers = answer();
        drop(lease);
        answers
    }

    /// The failure of a lease that could not be had, if one could not.
    pub(crate) fn failure(&self) -> Option<TaskFailure> {
        self.failure.lock().unwrap_or_else(PoisonError::into_inner).take()
    }

    /// The batches answered on the CPU because the device was held, and their queries. The
    /// queries of a tap batch are not among them: the colour pass counts those as decided on the
    /// CPU itself ([`Taps::decided_on_cpu`]).
    pub(crate) fn on_cpu(&self) -> (u64, u64) {
        *self.on_cpu.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl RayService for HeldRays<'_> {
    fn segments(&self, queries: &[Segment]) -> Result<Vec<SegmentAnswer>, GpuError> {
        self.answer(queries.len(), SegmentAnswer::Close, || self.rays.segments(queries))
    }

    fn first_hits(&self, rays: &[Ray]) -> Result<Vec<FirstAnswer>, GpuError> {
        self.answer(rays.len(), FirstAnswer::Close, || self.rays.first_hits(rays))
    }

    fn first_hits_from(
        &self,
        origin: &Vector3<f64>,
        beams: &[Beam],
        answers: &mut Vec<FirstAnswer>,
    ) -> Result<(), GpuError> {
        let Some(lease) = self.hold(beams.len())? else {
            answers.resize(answers.len() + beams.len(), FirstAnswer::Close);
            return Ok(());
        };
        let done = self.rays.first_hits_from(origin, beams, answers);
        drop(lease);
        done
    }

    fn front_hits(
        &self,
        rays: &[Ray],
        volume: &OrientedBox,
        merge: f64,
        facing: Facing,
    ) -> Result<Vec<FrontAnswer>, GpuError> {
        self.answer(rays.len(), FrontAnswer::Close, || self.rays.front_hits(rays, volume, merge, facing))
    }
}

/// The tap path of the colour pass ([`parallaxcraft_texture::taps`]) with the device held for each
/// batch only.
pub(crate) struct HeldTaps<'a> {
    taps: GpuTaps<'a>,
    held: &'a HeldRays<'a>,
    /// The turn of the batches: the threads of a task share one lease, so batches side by side
    /// would each keep it for the others.
    turn: Mutex<()>,
    /// Each batch takes the buffers of the batch before.
    _buffers: KeptIdle<'a>,
}

impl<'a> HeldTaps<'a> {
    /// The taps over the index of `held`, whose faces from `fins` on are fins.
    pub(crate) fn new(held: &'a HeldRays<'a>, fins: u32) -> Self {
        let buffers = held.rays.runner().keep_idle();
        Self { taps: GpuTaps::new(held.rays, fins), held, turn: Mutex::new(()), _buffers: buffers }
    }
}

impl Taps for HeldTaps<'_> {
    fn rays(&self) -> &dyn RayService {
        self.held
    }

    /// Uploads only, which run no pass: without the device, as the index.
    fn tables(&self, cameras: &[&PixelRays]) -> Result<Vec<Option<usize>>, GpuError> {
        self.taps.tables(cameras)
    }

    fn table_size(&self, table: usize) -> (u32, u32) {
        self.taps.table_size(table)
    }

    fn most_vertices(&self) -> usize {
        self.taps.most_vertices()
    }

    fn batch(
        &self,
        image: &TapImage,
        segments: &[Segment],
        vertices: &[TapVertex],
        words: &mut Vec<u32>,
        listed: &mut Vec<(u32, [u32; FIRST_WORDS])>,
    ) -> Result<(), GpuError> {
        if vertices.is_empty() {
            return Ok(());
        }
        // The words are encoded and staged before the hold and the answers read after it.
        let staged = self.taps.stage(image, segments, vertices)?;
        let turn = self.turn.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(lease) = self.held.hold(0)? else {
            words.extend(vertices.iter().map(undecided_word));
            return Ok(());
        };
        let answered = self.taps.run(&staged);
        // The lease first: the next batch's would else be the same hold.
        drop(lease);
        drop(turn);
        self.taps.read(answered?, words, listed)
    }

    fn decided_on_cpu(&self, n: u64) {
        self.taps.decided_on_cpu(n);
    }
}
