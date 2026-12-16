//! The product-reading interface of the views (app subplan §6.6, first three bullets).
//!
//! A view reads bounded parts of committed products only, off the UI thread, through a
//! bounded queue, and keeps them within a memory budget. A part that does not fit the budget
//! is not kept, and the view says that it shows less. The Raster view of MVP-C10 and the later
//! levels of detail use this one interface: they give their own [`PartSource`].

use std::collections::BTreeMap;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::sync::{Arc, Mutex};

use crate::layer::Geometry;

/// A request for one bounded part of a committed product.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PartRequest {
    /// The product header.
    pub product: String,
    /// The index of the part (the source decides what a part holds).
    pub part: u64,
    /// The most bytes the part may take.
    pub max_bytes: u64,
}

/// One part of a product, as drawn geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub product: String,
    pub part: u64,
    /// What it takes in memory.
    pub bytes: u64,
    pub geometry: Vec<Geometry>,
    /// The product holds more than this part.
    pub more: bool,
}

/// Reads parts of committed products (the engine's bounded reads). It runs off the UI thread.
pub trait PartSource: Send + Sync {
    fn read(&self, request: &PartRequest) -> Result<Part, String>;
}

/// Why a request was not taken.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refused {
    /// The queue holds its most requests: ask again later.
    QueueFull,
}

/// The parts a view holds, within its budget, and the reads in flight.
pub struct Reader {
    budget: u64,
    resident: u64,
    queue_limit: usize,
    in_flight: usize,
    parts: BTreeMap<(String, u64), Part>,
    /// Products of which a part was not kept, with the reason.
    less: BTreeMap<String, String>,
    send: Option<Sender<PartRequest>>,
    receive: Receiver<(PartRequest, Result<Part, String>)>,
    /// The read thread, joined when the reader is dropped.
    thread: Option<std::thread::JoinHandle<()>>,
}

impl std::fmt::Debug for Reader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reader")
            .field("budget", &self.budget)
            .field("resident", &self.resident)
            .field("in_flight", &self.in_flight)
            .finish()
    }
}

impl Reader {
    /// A reader over `source` with a memory budget and a queue of at most `queue_limit` reads.
    /// The reads run in one thread of their own.
    pub fn new(source: Arc<dyn PartSource>, budget: u64, queue_limit: usize) -> Self {
        let (send, requests) = channel::<PartRequest>();
        let (answer, receive) = channel();
        let requests = Mutex::new(requests);
        let thread = std::thread::spawn(move || {
            loop {
                let next = match requests.lock() {
                    Ok(r) => r.recv(),
                    Err(_) => return,
                };
                let Ok(request) = next else { return };
                let part = source.read(&request);
                if answer.send((request, part)).is_err() {
                    return;
                }
            }
        });
        Self {
            budget,
            resident: 0,
            queue_limit: queue_limit.max(1),
            in_flight: 0,
            parts: BTreeMap::new(),
            less: BTreeMap::new(),
            send: Some(send),
            receive,
            thread: Some(thread),
        }
    }

    /// Asks for a part. The answer comes in a later [`Reader::poll`].
    pub fn request(&mut self, request: PartRequest) -> Result<(), Refused> {
        if self.in_flight >= self.queue_limit {
            return Err(Refused::QueueFull);
        }
        let request = PartRequest { max_bytes: request.max_bytes.min(self.budget), ..request };
        if let Some(send) = &self.send
            && send.send(request).is_ok()
        {
            self.in_flight += 1;
        }
        Ok(())
    }

    /// Takes the answers that have come. A part that would pass the budget is not kept, and its
    /// product shows less; a failed read is kept as the reason.
    pub fn poll(&mut self) {
        loop {
            match self.receive.try_recv() {
                Ok((request, answer)) => {
                    self.in_flight = self.in_flight.saturating_sub(1);
                    self.take(request, answer);
                }
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => return,
            }
        }
    }

    fn take(&mut self, request: PartRequest, answer: Result<Part, String>) {
        match answer {
            Ok(part) if self.resident.saturating_add(part.bytes) <= self.budget => {
                if part.more {
                    self.less.insert(part.product.clone(), "the view shows a part of the product".into());
                }
                self.resident += part.bytes;
                if let Some(old) = self.parts.insert((part.product.clone(), part.part), part) {
                    self.resident -= old.bytes;
                }
            }
            Ok(part) => {
                self.less.insert(part.product, "the view memory budget is used: it shows less".into());
            }
            Err(reason) => {
                self.less.insert(request.product, format!("a part cannot be read: {reason}"));
            }
        }
    }

    /// Frees the parts of a product that the view no longer shows.
    pub fn drop_product(&mut self, product: &str) {
        let keys: Vec<_> = self.parts.keys().filter(|(p, _)| p == product).cloned().collect();
        for k in keys {
            if let Some(part) = self.parts.remove(&k) {
                self.resident -= part.bytes;
            }
        }
        self.less.remove(product);
    }

    /// The parts held of a product.
    pub fn parts(&self, product: &str) -> impl Iterator<Item = &Part> {
        self.parts.iter().filter(move |((p, _), _)| p == product).map(|(_, part)| part)
    }

    /// Why a product shows less than it holds, if it does.
    pub fn shows_less(&self, product: &str) -> Option<&str> {
        self.less.get(product).map(String::as_str)
    }

    /// The bytes held.
    pub fn resident(&self) -> u64 {
        self.resident
    }

    pub fn in_flight(&self) -> usize {
        self.in_flight
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        // Closing the request channel ends the read thread after the read in hand.
        self.send = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parts of 400 bytes each: as many as asked, one more part each time.
    struct Sized;

    impl PartSource for Sized {
        fn read(&self, r: &PartRequest) -> Result<Part, String> {
            Ok(Part {
                product: r.product.clone(),
                part: r.part,
                bytes: 400,
                geometry: Vec::new(),
                more: false,
            })
        }
    }

    /// The injected budget is never passed: the parts that do not fit are not kept, and the view
    /// says that it shows less.
    #[test]
    fn an_injected_budget_is_never_passed() {
        let mut reader = Reader::new(Arc::new(Sized), 1000, 4);
        for part in 0..4 {
            reader.request(PartRequest { product: "p".into(), part, max_bytes: 4000 }).expect("queue room");
        }
        assert_eq!(
            reader.request(PartRequest { product: "p".into(), part: 9, max_bytes: 1 }),
            Err(Refused::QueueFull)
        );
        while reader.in_flight() > 0 {
            reader.poll();
            std::thread::yield_now();
        }
        assert_eq!(reader.resident(), 800, "two parts of 400 fit 1000");
        assert_eq!(reader.parts("p").count(), 2);
        assert!(reader.shows_less("p").is_some_and(|r| r.contains("budget")));
        reader.drop_product("p");
        assert_eq!(reader.resident(), 0);
    }
}
