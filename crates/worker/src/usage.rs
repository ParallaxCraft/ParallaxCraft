//! What a task used beside its times (plans/fv/platform.md §3.10 rule 7; plans/fv/jobs.md §4.9):
//! the bytes it read and wrote through the artifact store, and the peak memory of its runner.

use std::sync::atomic::{AtomicU64, Ordering};

use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::container::{ChunkCoder, Head, Outline, ReadBudget, StoredChunk};
use parallaxcraft_store::{
    ArtifactStore, ContainerRead, ContainerWrite, Existence, PlainWriter, Put, StoreError, TempScope,
};
use parallaxcraft_types::ContentHash;

/// The store of a task, counting the bytes that pass: whole reads and chunks read, bytes
/// published. A published name that existed already wrote nothing.
#[derive(Debug)]
pub(crate) struct Counted<S> {
    inner: S,
    read: AtomicU64,
    written: AtomicU64,
}

impl<S> Counted<S> {
    pub(crate) fn new(inner: S) -> Self {
        Self { inner, read: AtomicU64::new(0), written: AtomicU64::new(0) }
    }

    /// Adds bytes read outside the store (source files).
    pub(crate) fn add_read(&self, bytes: u64) {
        self.read.fetch_add(bytes, Ordering::Relaxed);
    }

    /// The bytes read and written so far.
    pub(crate) fn bytes(&self) -> (u64, u64) {
        (self.read.load(Ordering::Relaxed), self.written.load(Ordering::Relaxed))
    }
}

fn len(bytes: &[u8]) -> u64 {
    u64::try_from(bytes.len()).unwrap_or(u64::MAX)
}

impl<S: ArtifactStore> ArtifactStore for Counted<S> {
    fn put(&self, scope: &TempScope, bytes: &[u8], rule: NameRule) -> Result<Put, StoreError> {
        let put = self.inner.put(scope, bytes, rule)?;
        if !put.existed {
            self.written.fetch_add(len(bytes), Ordering::Relaxed);
        }
        Ok(put)
    }

    fn writer<'a>(&'a self, scope: &TempScope) -> Result<Box<dyn PlainWriter + 'a>, StoreError> {
        Ok(Box::new(CountedWriter { inner: self.inner.writer(scope)?, written: &self.written }))
    }

    fn create_container<'a>(
        &'a self,
        scope: &TempScope,
        outline: Outline,
    ) -> Result<Box<dyn ContainerWrite + 'a>, StoreError> {
        let inner = self.inner.create_container(scope, outline)?;
        Ok(Box::new(CountedChunks { inner, len: 0, written: &self.written }))
    }

    fn get(&self, name: &ContentHash, budget: &ReadBudget) -> Result<Vec<u8>, StoreError> {
        let bytes = self.inner.get(name, budget)?;
        self.read.fetch_add(len(&bytes), Ordering::Relaxed);
        Ok(bytes)
    }

    fn read_parts(
        &self,
        name: &ContentHash,
        part: &mut dyn FnMut(&[u8]) -> std::io::Result<()>,
    ) -> Result<u64, StoreError> {
        let read = self.inner.read_parts(name, part)?;
        self.read.fetch_add(read, Ordering::Relaxed);
        Ok(read)
    }

    fn head(&self, name: &ContentHash, budget: &ReadBudget) -> Result<Head, StoreError> {
        self.inner.head(name, budget)
    }

    fn chunk(
        &self,
        name: &ContentHash,
        head: &Head,
        id: u32,
        budget: &ReadBudget,
    ) -> Result<Vec<u8>, StoreError> {
        let bytes = self.inner.chunk(name, head, id, budget)?;
        self.read.fetch_add(len(&bytes), Ordering::Relaxed);
        Ok(bytes)
    }

    fn chunk_parts(
        &self,
        name: &ContentHash,
        head: &Head,
        id: u32,
        budget: &ReadBudget,
        part: &mut dyn FnMut(&[u8]) -> std::io::Result<()>,
    ) -> Result<u64, StoreError> {
        let read = self.inner.chunk_parts(name, head, id, budget, part)?;
        self.read.fetch_add(read, Ordering::Relaxed);
        Ok(read)
    }

    fn chunks(
        &self,
        name: &ContentHash,
        head: &Head,
        ids: &[u32],
        budget: &ReadBudget,
    ) -> Result<Vec<Vec<u8>>, StoreError> {
        let chunks = self.inner.chunks(name, head, ids, budget)?;
        self.read.fetch_add(chunks.iter().map(|c| len(c)).sum(), Ordering::Relaxed);
        Ok(chunks)
    }

    fn open_container<'a>(
        &'a self,
        name: &ContentHash,
        budget: &ReadBudget,
    ) -> Result<Box<dyn ContainerRead + 'a>, StoreError> {
        Ok(Box::new(CountedContainer { inner: self.inner.open_container(name, budget)?, read: &self.read }))
    }

    fn check(&self, name: &ContentHash) -> Result<Existence, StoreError> {
        self.inner.check(name)
    }

    fn list(&self) -> Result<Vec<ContentHash>, StoreError> {
        self.inner.list()
    }
}

/// A container open through a [`Counted`] store: its chunks count as read.
struct CountedContainer<'a> {
    inner: Box<dyn ContainerRead + 'a>,
    read: &'a AtomicU64,
}

impl ContainerRead for CountedContainer<'_> {
    fn head(&self) -> &Head {
        self.inner.head()
    }

    fn chunks(&mut self, ids: &[u32], budget: &ReadBudget) -> Result<Vec<Vec<u8>>, StoreError> {
        let chunks = self.inner.chunks(ids, budget)?;
        self.read.fetch_add(chunks.iter().map(|c| len(c)).sum(), Ordering::Relaxed);
        Ok(chunks)
    }

    fn stored(&mut self, id: u32, budget: &ReadBudget) -> Result<StoredChunk, StoreError> {
        let chunk = self.inner.stored(id, budget)?;
        self.read.fetch_add(len(chunk.bytes()), Ordering::Relaxed);
        Ok(chunk)
    }
}

/// A container written through a [`Counted`] store: its stored chunks count as written when they
/// publish a new name.
struct CountedChunks<'a> {
    inner: Box<dyn ContainerWrite + 'a>,
    len: u64,
    written: &'a AtomicU64,
}

impl ContainerWrite for CountedChunks<'_> {
    fn coder(&self) -> ChunkCoder {
        self.inner.coder()
    }

    fn stored(&mut self, chunk: StoredChunk) -> Result<(), StoreError> {
        self.len += len(chunk.bytes());
        self.inner.stored(chunk)
    }

    fn finish(self: Box<Self>) -> Result<Put, StoreError> {
        let put = self.inner.finish()?;
        if !put.existed {
            self.written.fetch_add(self.len, Ordering::Relaxed);
        }
        Ok(put)
    }
}

/// The writer of a [`Counted`] store: its bytes count as written when they publish a new name.
struct CountedWriter<'a> {
    inner: Box<dyn PlainWriter + 'a>,
    written: &'a AtomicU64,
}

impl std::io::Write for CountedWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.inner.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

impl PlainWriter for CountedWriter<'_> {
    fn written(&self) -> u64 {
        self.inner.written()
    }

    fn finish(self: Box<Self>) -> Result<Put, StoreError> {
        let (len, written) = (self.inner.written(), self.written);
        let put = self.inner.finish()?;
        if !put.existed {
            written.fetch_add(len, Ordering::Relaxed);
        }
        Ok(put)
    }
}

/// The file work of an attempt, each kind with its count and microseconds, as an instant of the
/// run's trace (nothing while no trace is written): where a task's I/O time went (creations,
/// folder checks, reads, writes, flushes of files and folders, publications).
pub(crate) fn trace_io(attempt: &str, io: &parallaxcraft_store::io_counts::IoCounts) {
    tracing::info!(
        mark = "attempt.io",
        attempt,
        created = io.created.n,
        created_us = io.created.us,
        folders = io.folders.n,
        folders_us = io.folders.us,
        reads = io.reads.n,
        reads_us = io.reads.us,
        writes = io.writes.n,
        writes_us = io.writes.us,
        opens = io.opens.n,
        opens_us = io.opens.us,
        syncs = io.native.syncs.n,
        syncs_us = io.native.syncs.us,
        dir_syncs = io.native.dir_syncs.n,
        dir_syncs_us = io.native.dir_syncs.us,
        publishes = io.native.publishes.n,
        publishes_us = io.native.publishes.us,
    );
}

/// The peak resident memory of this process, reset per task (Linux: the high-water mark
/// `VmHWM` that writing `5` to `/proc/self/clear_refs` resets to the current size). A runner
/// process runs one task at a time, so the mark after a reset at a task's start is that task's
/// peak, with what the runner holds from before. Elsewhere no reset exists without `unsafe`
/// (a counting allocator), so there is no figure: never the peak of another task.
pub(crate) mod peak {
    /// Resets the high-water mark; `false` where it cannot be reset.
    #[cfg(target_os = "linux")]
    pub(crate) fn reset() -> bool {
        std::fs::write("/proc/self/clear_refs", b"5").is_ok()
    }

    #[cfg(not(target_os = "linux"))]
    pub(crate) fn reset() -> bool {
        false
    }

    /// The high-water mark in bytes.
    #[cfg(target_os = "linux")]
    pub(crate) fn read() -> Option<u64> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
        let kib: u64 = line.trim_start_matches("VmHWM:").trim().trim_end_matches("kB").trim().parse().ok()?;
        kib.checked_mul(1024)
    }

    #[cfg(not(target_os = "linux"))]
    pub(crate) fn read() -> Option<u64> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The counts equal the sizes of what passed: a new artifact written, the same bytes again
    /// (they existed: nothing written), a whole read, and source bytes (catches miscounting).
    #[test]
    fn the_bytes_are_those_that_passed() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = cap_std::fs::Dir::open_ambient_dir(tmp.path(), cap_std::ambient_authority()).unwrap();
        let store = Counted::new(parallaxcraft_store::LocalFolder::open(dir).unwrap());
        let scope = TempScope::new("node", "j1-a1").unwrap();
        let bytes = vec![7u8; 3000];
        let put = store.put(&scope, &bytes, NameRule::Plain).unwrap();
        store.put(&scope, &bytes, NameRule::Plain).unwrap();
        assert_eq!(store.get(&put.name, &ReadBudget::unlimited()).unwrap().len(), 3000);
        store.add_read(500);
        assert_eq!(store.bytes(), (3500, 3000));
    }

    /// The task's store forwards batched and open-container reads to its inner store, counting
    /// their bytes (pxc-40ub: the default `chunks` read each chunk through `chunk`, one open of
    /// the file each, 6.2 M reads in C6 prepare on gopro-415).
    #[test]
    fn batched_reads_reach_the_inner_store() {
        #[derive(Debug, Default)]
        struct Calls {
            inner: Option<parallaxcraft_store::LocalFolder>,
            single: AtomicU64,
        }
        impl ArtifactStore for Calls {
            fn put(&self, scope: &TempScope, bytes: &[u8], rule: NameRule) -> Result<Put, StoreError> {
                self.inner.as_ref().unwrap().put(scope, bytes, rule)
            }
            fn writer<'a>(&'a self, scope: &TempScope) -> Result<Box<dyn PlainWriter + 'a>, StoreError> {
                self.inner.as_ref().unwrap().writer(scope)
            }
            fn create_container<'a>(
                &'a self,
                scope: &TempScope,
                outline: Outline,
            ) -> Result<Box<dyn ContainerWrite + 'a>, StoreError> {
                self.inner.as_ref().unwrap().create_container(scope, outline)
            }
            fn get(&self, name: &ContentHash, budget: &ReadBudget) -> Result<Vec<u8>, StoreError> {
                self.inner.as_ref().unwrap().get(name, budget)
            }
            fn read_parts(
                &self,
                name: &ContentHash,
                part: &mut dyn FnMut(&[u8]) -> std::io::Result<()>,
            ) -> Result<u64, StoreError> {
                self.inner.as_ref().unwrap().read_parts(name, part)
            }
            fn head(&self, name: &ContentHash, budget: &ReadBudget) -> Result<Head, StoreError> {
                self.inner.as_ref().unwrap().head(name, budget)
            }
            fn chunk(
                &self,
                name: &ContentHash,
                head: &Head,
                id: u32,
                budget: &ReadBudget,
            ) -> Result<Vec<u8>, StoreError> {
                self.single.fetch_add(1, Ordering::Relaxed);
                self.inner.as_ref().unwrap().chunk(name, head, id, budget)
            }
            fn chunk_parts(
                &self,
                name: &ContentHash,
                head: &Head,
                id: u32,
                budget: &ReadBudget,
                part: &mut dyn FnMut(&[u8]) -> std::io::Result<()>,
            ) -> Result<u64, StoreError> {
                self.inner.as_ref().unwrap().chunk_parts(name, head, id, budget, part)
            }
            fn chunks(
                &self,
                name: &ContentHash,
                head: &Head,
                ids: &[u32],
                budget: &ReadBudget,
            ) -> Result<Vec<Vec<u8>>, StoreError> {
                self.inner.as_ref().unwrap().chunks(name, head, ids, budget)
            }
            fn open_container<'a>(
                &'a self,
                name: &ContentHash,
                budget: &ReadBudget,
            ) -> Result<Box<dyn ContainerRead + 'a>, StoreError> {
                self.inner.as_ref().unwrap().open_container(name, budget)
            }
            fn check(&self, name: &ContentHash) -> Result<Existence, StoreError> {
                self.inner.as_ref().unwrap().check(name)
            }
            fn list(&self) -> Result<Vec<ContentHash>, StoreError> {
                self.inner.as_ref().unwrap().list()
            }
        }
        let tmp = tempfile::tempdir().unwrap();
        let dir = cap_std::fs::Dir::open_ambient_dir(tmp.path(), cap_std::ambient_authority()).unwrap();
        let inner =
            Calls { inner: Some(parallaxcraft_store::LocalFolder::open(dir).unwrap()), ..Calls::default() };
        let store = Counted::new(inner);
        let mut w = parallaxcraft_artifact::container::ContainerWriter::new("test.ranged", 1).unwrap();
        w.chunk(1, 1, vec![1; 100]).unwrap();
        w.chunk(2, 1, vec![2; 200]).unwrap();
        let (_, bytes) = w.finish().unwrap();
        let scope = TempScope::new("node", "j1-a1").unwrap();
        let name = store.put(&scope, &bytes, NameRule::Container).unwrap().name;
        let budget = ReadBudget::unlimited();
        let head = store.head(&name, &budget).unwrap();
        assert_eq!(store.chunks(&name, &head, &[1, 2], &budget).unwrap().len(), 2);
        let mut read = store.open_container(&name, &budget).unwrap();
        assert_eq!(read.chunks(&[2, 1], &budget).unwrap()[0], vec![2; 200]);
        drop(read);
        assert_eq!(store.inner.single.load(Ordering::Relaxed), 0, "a batched read went chunk by chunk");
        assert_eq!(store.bytes().0, 600);
    }

    /// The peak after a reset follows a buffer touched after it, not an earlier larger one
    /// (catches a peak that is the process's, not the task's).
    #[test]
    #[cfg(target_os = "linux")]
    fn the_peak_is_reset_per_task() {
        let big = vec![1u8; 192 << 20];
        std::hint::black_box(&big);
        drop(big);
        assert!(peak::reset(), "clear_refs cannot be written");
        let before = peak::read().unwrap();
        let small = vec![1u8; 16 << 20];
        std::hint::black_box(&small);
        let after = peak::read().unwrap();
        drop(small);
        // Without the reset the mark would stay at the earlier buffer's, above both figures.
        assert!(after >= before + (12 << 20), "the peak was not reset: {before} -> {after}");
    }
}
