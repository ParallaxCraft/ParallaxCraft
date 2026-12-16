//! How the GUI reaches the engine: requests with tickets, answered later, off the UI thread.
//!
//! The panels never call the engine themselves: they ask the [`Shell`](crate::Shell), which sends
//! each command or query through a [`Backend`]. The desktop app gives a [`ThreadBackend`] over
//! two in-process clients (one runs commands and their jobs, one answers queries, so the lists
//! page while a job runs); the web build gives [`NoEngine`], which runs nothing (D12.2).

use std::sync::Arc;

use parallaxcraft_client::{Command, CommandResult, JobControl, Query, QueryResult, Status};

/// A request of the GUI.
#[derive(Clone, Debug, PartialEq)]
// One request per ticket, moved once from the shell to the backend: not kept in bulk.
#[allow(clippy::large_enum_variant)]
pub enum Request {
    Command(Command),
    Query(Query),
}

/// The answer to a request.
#[derive(Clone, Debug, PartialEq)]
// One answer per request, moved once from the backend to the shell: not kept in bulk.
#[allow(clippy::large_enum_variant)]
pub enum Answer {
    Command(CommandResult),
    Query(QueryResult),
}

/// A way to the engine.
pub trait Backend {
    /// Sends a request; its answer comes from a later [`Backend::poll`] with the same ticket.
    fn submit(&mut self, ticket: u64, request: Request);

    /// The answers that have come.
    fn poll(&mut self) -> Vec<(u64, Answer)>;

    /// The control of the job that a command of this backend runs, if it runs jobs here.
    fn control(&self) -> Option<Arc<JobControl>>;
}

/// The backend of a build that runs no commands (the web shell).
#[derive(Debug, Default)]
pub struct NoEngine {
    answers: Vec<(u64, Answer)>,
}

impl Backend for NoEngine {
    fn submit(&mut self, ticket: u64, request: Request) {
        const WHY: &str = "This build runs no commands.";
        let answer = match request {
            Request::Command(c) => Answer::Command(CommandResult::refused(c.id(), Status::Unsupported, WHY)),
            Request::Query(_) => Answer::Query(QueryResult::refused("query", Status::Unsupported, WHY)),
        };
        self.answers.push((ticket, answer));
    }

    fn poll(&mut self) -> Vec<(u64, Answer)> {
        std::mem::take(&mut self.answers)
    }

    fn control(&self) -> Option<Arc<JobControl>> {
        None
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use threads::ThreadBackend;

#[cfg(not(target_arch = "wasm32"))]
mod threads {
    use std::sync::mpsc::{Receiver, Sender, channel};
    use std::sync::{Arc, OnceLock};
    use std::thread::JoinHandle;

    use parallaxcraft_client::{EngineClient, JobControl};

    use super::{Answer, Backend, Request};

    /// What a thread calls after it sent an answer: the app wakes its window, so the answer is
    /// taken at once and not at the next repaint (a paged read asks its next page then).
    pub type Wake = Arc<OnceLock<Box<dyn Fn() + Send + Sync>>>;

    /// Two threads, each with its own client: one runs commands (and so their jobs), one
    /// answers queries. Dropping the backend closes both queues and waits for the threads: a
    /// command in hand ends first (the close rule has paused or cancelled its job by then).
    pub struct ThreadBackend {
        wake: Wake,
        commands: Option<Sender<(u64, Request)>>,
        queries: Option<Sender<(u64, Request)>>,
        answers: Receiver<(u64, Answer)>,
        control: Option<Arc<JobControl>>,
        threads: Vec<JoinHandle<()>>,
    }

    impl Drop for ThreadBackend {
        fn drop(&mut self) {
            self.commands = None;
            self.queries = None;
            for thread in self.threads.drain(..) {
                let _ = thread.join();
            }
        }
    }

    impl std::fmt::Debug for ThreadBackend {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("ThreadBackend").finish_non_exhaustive()
        }
    }

    fn serve(
        mut client: Box<dyn EngineClient + Send>,
        requests: Receiver<(u64, Request)>,
        answers: Sender<(u64, Answer)>,
        wake: Wake,
    ) {
        while let Ok((ticket, request)) = requests.recv() {
            let answer = match request {
                Request::Command(c) => Answer::Command(client.execute(c)),
                Request::Query(q) => Answer::Query(client.query(q)),
            };
            if answers.send((ticket, answer)).is_err() {
                return;
            }
            if let Some(wake) = wake.get() {
                wake();
            }
        }
    }

    /// A thread that serves `requests` with `client`; the backend joins it when dropped.
    fn start(
        client: Box<dyn EngineClient + Send>,
        requests: Receiver<(u64, Request)>,
        answers: Sender<(u64, Answer)>,
        wake: Wake,
    ) -> JoinHandle<()> {
        std::thread::spawn(move || serve(client, requests, answers, wake))
    }

    impl ThreadBackend {
        /// `commands` runs the commands under `control` (the client the app built with it);
        /// `queries` answers the queries.
        pub fn new(
            commands: Box<dyn EngineClient + Send>,
            queries: Box<dyn EngineClient + Send>,
            control: Option<Arc<JobControl>>,
        ) -> Self {
            let (answer, answers) = channel();
            let (command_send, command_receive) = channel();
            let (query_send, query_receive) = channel();
            let a = answer.clone();
            let wake = Wake::default();
            let threads = vec![
                start(commands, command_receive, a, wake.clone()),
                start(queries, query_receive, answer, wake.clone()),
            ];
            Self { wake, commands: Some(command_send), queries: Some(query_send), answers, control, threads }
        }

        /// Where the app puts its wake, once its window exists.
        pub fn wake(&self) -> Wake {
            self.wake.clone()
        }
    }

    impl Backend for ThreadBackend {
        fn submit(&mut self, ticket: u64, request: Request) {
            let to = match request {
                Request::Command(_) => &self.commands,
                Request::Query(_) => &self.queries,
            };
            // A closed channel means the thread ended; the request then has no answer.
            if let Some(to) = to {
                let _ = to.send((ticket, request));
            }
        }

        fn poll(&mut self) -> Vec<(u64, Answer)> {
            self.answers.try_iter().collect()
        }

        fn control(&self) -> Option<Arc<JobControl>> {
            self.control.clone()
        }
    }
}
