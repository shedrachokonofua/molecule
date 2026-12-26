//! Session-owned jobs.
//!
//! A job is a whole bash script or a subagent. Its future, output and stop
//! token live in [`SessionJobs`], which the embedder holds for the session.
//! Dropping the per-turn Wasmtime store drops only the guest's handle. A
//! background job keeps running. A foreground job is stopped when that reply
//! ends. Neither is stopped by the other's cancel.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::{Notify, RwLock};

use crate::bindings::molecule::agent::types::{
    JobDelivery, JobDisposition, JobKind, JobLaunch, JobMode, JobOutput, JobOutputSnapshot,
    JobSnapshot, JobState,
};
use crate::process::{ChildProcess, CommandSpec, OutputChunk};
use crate::spawn::{ChildAbort, ChildHandle};

/// How many output bytes one job retains. Older bytes become an explicit gap.
const OUTPUT_RETAIN_BYTES: usize = 256 * 1024;

/// Largest output read returned to a caller. Matches the engine's 64 KiB cap.
pub const OUTPUT_READ_LIMIT: usize = 64 * 1024;

/// Maximum number of completed/terminal jobs retained in memory per session.
/// Oldest finished jobs beyond this cap are evicted; active (`Running` or
/// `Stopping`) jobs are never evicted.
pub const MAX_RETAINED_TERMINAL_JOBS: usize = 64;

/// Maximum buffered bytes retained in [`Readiness::pending`] for an unterminated
/// stdout line while watching for a service `ready.log` pattern.
const MAX_READINESS_PENDING_BYTES: usize = 64 * 1024;

/// Why a wait returned before the job ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WaitAbort {
    /// The spawning reply was interrupted. A background job is still running.
    ForegroundCanceled,
    /// This job was stopped.
    Stopped,
}

/// The admitted turn that started a job. The engine records a job's origin
/// once, at registration, so the value stays with the job for its lifetime
/// and a later turn's report cannot rewrite it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct JobOrigin {
    pub task: String,
    pub turn: u32,
}

/// A command job's contract and content, before it is registered. The
/// embedder resolves the label and working directory after the guest has
/// validated its own request.
#[derive(Debug, Clone)]
pub struct CommandJob {
    pub launch: JobLaunch,
    pub label: String,
    pub command: String,
    pub cwd: String,
    pub parent_native_id: Option<String>,
}

/// A running or finished session job.
struct Job {
    native_id: String,
    kind: JobKind,
    disposition: JobDisposition,
    label: String,
    parent_tool_call_id: String,
    parent_native_id: Option<String>,
    command: Option<String>,
    cwd: Option<String>,
    state: JobState,
    exit_code: Option<i32>,
    summary: Option<String>,
    result_json: Option<String>,
    output: OutputLog,
    mode: JobMode,
    name: String,
    ready: bool,
    body: JobBody,
    stop: Arc<AtomicBool>,
    wake: Arc<Notify>,
    /// Retained even while `wait_agent` owns the handle, so stop and session
    /// close can abort the child task.
    abort: Option<ChildAbort>,
    /// The admitted turn that started this job, captured at insertion.
    origin: JobOrigin,
    /// Monotonic sequence assigned when this job reaches a terminal state,
    /// used to evict oldest finished jobs beyond [`MAX_RETAINED_TERMINAL_JOBS`].
    finished_seq: Option<u64>,
}

enum JobBody {
    Command(Arc<tokio::sync::Mutex<ChildProcess>>),
    RemoteCommand {
        remote: Arc<dyn crate::hooks::RemoteWorkspace>,
        job_id: String,
        ctx: crate::hooks::RemoteCallContext,
    },
    Agent(Option<ChildHandle>),
    Finished,
}

/// Retained stdout/stderr text and the cursor of the first retained byte.
struct OutputLog {
    /// Absolute cursor of `text`'s first byte.
    start: u64,
    text: String,
    closed: bool,
}

impl OutputLog {
    fn new() -> Self {
        Self {
            start: 0,
            text: String::new(),
            closed: false,
        }
    }

    fn push(&mut self, bytes: &[u8]) {
        if bytes.is_empty() || self.closed {
            return;
        }
        self.text.push_str(&String::from_utf8_lossy(bytes));
        self.trim();
    }

    fn trim(&mut self) {
        if self.text.len() <= OUTPUT_RETAIN_BYTES {
            return;
        }
        let mut drop_to = self.text.len() - OUTPUT_RETAIN_BYTES;
        while !self.text.is_char_boundary(drop_to) {
            drop_to += 1;
        }
        self.text.drain(..drop_to);
        self.start = self.start.saturating_add(drop_to as u64);
    }

    fn close(&mut self) {
        self.closed = true;
    }

    fn end(&self) -> u64 {
        self.start.saturating_add(self.text.len() as u64)
    }

    fn read(&self, cursor: u64, limit: usize) -> JobOutput {
        let limit = limit.clamp(1, OUTPUT_READ_LIMIT);
        let end = self.end();
        if cursor < self.start {
            let mut from = self.boundary_before(self.text.len().min(limit));
            if from == 0 && !self.text.is_empty() {
                from = self.boundary_after(1);
            }
            return JobOutput {
                text: self.text[..from].to_string(),
                cursor,
                next_cursor: self.start.saturating_add(from as u64),
                eof: self.closed && self.start.saturating_add(from as u64) >= end,
                gap_from: Some(cursor),
                gap_to: Some(self.start),
            };
        }
        if cursor > end {
            return JobOutput {
                text: String::new(),
                cursor,
                next_cursor: end,
                eof: self.closed,
                gap_from: None,
                gap_to: None,
            };
        }
        let offset = self.boundary_after((cursor - self.start) as usize);
        let mut next = offset.saturating_add(self.text.len().saturating_sub(offset).min(limit));
        next = self.boundary_before(next);
        if next == offset && offset < self.text.len() {
            // A limit smaller than one character still returns that whole
            // character: paging must make progress without splitting UTF-8.
            next = self.boundary_after(offset + 1);
        }
        JobOutput {
            text: self.text[offset..next].to_string(),
            cursor,
            next_cursor: self.start.saturating_add(next as u64),
            eof: self.closed && next >= self.text.len(),
            gap_from: None,
            gap_to: None,
        }
    }

    fn boundary_before(&self, mut at: usize) -> usize {
        at = at.min(self.text.len());
        while at > 0 && !self.text.is_char_boundary(at) {
            at -= 1;
        }
        at
    }

    fn boundary_after(&self, mut at: usize) -> usize {
        at = at.min(self.text.len());
        while at < self.text.len() && !self.text.is_char_boundary(at) {
            at += 1;
        }
        at
    }

    /// The retained output as one bounded snapshot tail.
    ///
    /// `None` until the job has produced output. `text` is exactly the
    /// retained bytes from `base_cursor` on, with no synthetic preamble, so
    /// the cursor stays the absolute offset of its first byte; a nonzero
    /// `base_cursor` is what tells a reader earlier output exists outside the
    /// tail. `eof` mirrors the log being closed. `read` still pages the same
    /// log from any cursor.
    fn snapshot_tail(&self, limit: usize) -> Option<JobOutputSnapshot> {
        if self.text.is_empty() {
            return None;
        }
        let limit = limit.clamp(1, OUTPUT_READ_LIMIT);
        let mut from = self.text.len().saturating_sub(limit);
        while !self.text.is_char_boundary(from) {
            from += 1;
        }
        Some(JobOutputSnapshot {
            base_cursor: self.start.saturating_add(from as u64),
            text: self.text[from..].to_string(),
            eof: self.closed,
        })
    }
}

/// Receives the first durable registration of a native job, then each change
/// to a registered job. A launch must not report success until `registered`
/// returns `Ok`; a terminal `changed` is what lets the engine deliver a
/// completion after the reply that started the job has ended.
#[async_trait::async_trait]
pub trait JobObserver: Send + Sync {
    async fn registered(&self, origin: JobOrigin, snapshot: JobSnapshot) -> Result<(), String>;
    /// A registered job's snapshot changed. Repeats are allowed; the report
    /// is idempotent per snapshot revision. The origin is the one captured
    /// when the job was registered, never a later turn's.
    async fn changed(&self, origin: JobOrigin, snapshot: JobSnapshot) -> Result<(), String>;
}

impl Job {
    fn snapshot(&self) -> JobSnapshot {
        JobSnapshot {
            native_id: self.native_id.clone(),
            kind: self.kind,
            state: self.state,
            label: self.label.clone(),
            parent_tool_call_id: self.parent_tool_call_id.clone(),
            parent_native_id: self.parent_native_id.clone(),
            command: self.command.clone(),
            cwd: self.cwd.clone(),
            exit_code: self.exit_code,
            summary: self.summary.clone(),
            result_json: self.result_json.clone(),
            output_cursor: self.output.end(),
            output_snapshot: self.output.snapshot_tail(OUTPUT_READ_LIMIT),
            mode: self.mode,
            name: self.name.clone(),
            ready: self.ready,
        }
    }

    fn finish(&mut self, state: JobState, exit_code: Option<i32>, summary: Option<String>) {
        if self.state.is_terminal() {
            if summary.is_some() {
                self.summary = summary;
            }
            return;
        }
        self.state = state;
        self.exit_code = exit_code.or(self.exit_code);
        if summary.is_some() {
            self.summary = summary;
        }
        self.output.close();
        self.body = JobBody::Finished;
        self.abort = None;
        self.wake.notify_waiters();
    }
}

trait JobStateExt {
    fn is_terminal(&self) -> bool;
}

impl JobStateExt for JobState {
    fn is_terminal(&self) -> bool {
        !matches!(self, JobState::Running | JobState::Stopping)
    }
}

/// Stdout readiness of one service job. The pattern is matched against
/// stdout only, line by line, so a match cannot hide inside a partial line
/// that a later chunk completes differently. Matching never ends the job.
struct Readiness {
    pattern: Option<regex::Regex>,
    pending: String,
}

impl Readiness {
    fn new(launch: &JobLaunch) -> Result<Self, String> {
        if launch.mode != JobMode::Service {
            return Ok(Self {
                pattern: None,
                pending: String::new(),
            });
        }
        if launch.name.trim().is_empty() {
            return Err("a service job needs a name".to_string());
        }
        let pattern = if launch.ready_log.trim().is_empty() {
            None
        } else {
            Some(
                regex::Regex::new(&launch.ready_log)
                    .map_err(|error| format!("service readiness pattern: {error}"))?,
            )
        };
        Ok(Self {
            pattern,
            pending: String::new(),
        })
    }

    /// Feed one stdout chunk. Returns true on the first matching line.
    fn observe(&mut self, bytes: &[u8]) -> bool {
        let Some(pattern) = &self.pattern else {
            return false;
        };
        self.pending.push_str(&String::from_utf8_lossy(bytes));
        while let Some(end) = self.pending.find('\n') {
            let line: String = self.pending.drain(..=end).collect();
            if pattern.is_match(&line) {
                self.pending.clear();
                return true;
            }
        }
        // Bound partial-line memory when a service writes long non-newline output.
        if self.pending.len() > MAX_READINESS_PENDING_BYTES {
            let mut drop_to = self.pending.len() - MAX_READINESS_PENDING_BYTES;
            while !self.pending.is_char_boundary(drop_to) {
                drop_to += 1;
            }
            self.pending.drain(..drop_to);
        }
        // A final line without a newline can still match.
        if pattern.is_match(&self.pending) {
            self.pending.clear();
            true
        } else {
            false
        }
    }

    /// Release pending buffer and disable further regex scanning once ready.
    fn clear(&mut self) {
        self.pattern = None;
        self.pending.clear();
        self.pending.shrink_to_fit();
    }
}

/// Evict the oldest terminal jobs when their count exceeds `max_terminal`.
/// Active (`Running` / `Stopping`) jobs are never removed.
fn evict_excess_terminal_jobs(jobs: &mut BTreeMap<String, Job>, max_terminal: usize) {
    let mut terminal: Vec<(u64, String)> = jobs
        .iter()
        .filter(|(_, job)| job.state.is_terminal())
        .map(|(id, job)| (job.finished_seq.unwrap_or(0), id.clone()))
        .collect();
    if terminal.len() <= max_terminal {
        return;
    }
    terminal.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let excess = terminal.len() - max_terminal;
    for (_, id) in terminal.into_iter().take(excess) {
        jobs.remove(&id);
    }
}

/// Registry held by the session, outside any turn's Wasmtime store.
#[derive(Clone)]
pub struct SessionJobs {
    inner: Arc<SessionInner>,
}

struct SessionInner {
    next: AtomicU64,
    finish_seq: AtomicU64,
    jobs: RwLock<BTreeMap<String, Job>>,
    /// Foreground cancel of the reply that is running now, if any.
    foreground: Mutex<Option<Arc<AtomicBool>>>,
    /// Origin captured for jobs started by the reply that is running now.
    origin: Mutex<JobOrigin>,
    /// Wakes every foreground wait when the reply is interrupted.
    foreground_wake: Notify,
    /// Session close, expiry, or process replacement. Stops every job.
    session_stop: AtomicBool,
    session_wake: Notify,
    /// Durable registration. Empty only in a host that has no engine report.
    observer: std::sync::RwLock<Option<Arc<dyn JobObserver>>>,
    /// Delivery id → the admitted task it was placed in. The engine claims a
    /// completion once; this refuses a second placement in another turn, so
    /// a completion cannot enter two model contexts.
    placed: RwLock<BTreeMap<String, String>>,
}

impl Default for SessionJobs {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionJobs {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(SessionInner {
                next: AtomicU64::new(1),
                finish_seq: AtomicU64::new(0),
                jobs: RwLock::new(BTreeMap::new()),
                foreground: Mutex::new(None),
                origin: Mutex::new(JobOrigin::default()),
                foreground_wake: Notify::new(),
                session_stop: AtomicBool::new(false),
                session_wake: Notify::new(),
                observer: std::sync::RwLock::new(None),
                placed: RwLock::new(BTreeMap::new()),
            }),
        }
    }

    /// Install the observer before the first turn. Later turns share it.
    pub fn set_observer(&self, observer: Arc<dyn JobObserver>) {
        *self.inner.observer.write().expect("job observer") = Some(observer);
    }

    /// Publish the inserted job and remove it if the report is refused.
    async fn acknowledge(&self, native_id: &str) -> Result<(), String> {
        let observer = self.inner.observer.read().expect("job observer").clone();
        let Some(observer) = observer else {
            return Ok(());
        };
        let (Some(snapshot), Some(origin)) =
            (self.get(native_id).await, self.origin(native_id).await)
        else {
            return Err(format!("job {native_id} was not inserted"));
        };
        if let Err(error) = observer.registered(origin, snapshot).await {
            self.unregister(native_id).await;
            return Err(error);
        }
        Ok(())
    }

    /// Report a changed snapshot without holding the job table across the
    /// report. Session teardown is silent: the engine has already closed the
    /// session, so a late post would only be refused.
    async fn notify_changed(&self, snapshot: JobSnapshot) {
        if self.session_stopping() {
            return;
        }
        let observer = self.inner.observer.read().expect("job observer").clone();
        let Some(observer) = observer else {
            return;
        };
        let origin = self.origin(&snapshot.native_id).await.unwrap_or_default();
        let _ = observer.changed(origin, snapshot).await;
    }

    /// The admitted turn that started `native_id`, captured at insertion.
    pub async fn origin(&self, native_id: &str) -> Option<JobOrigin> {
        self.inner
            .jobs
            .read()
            .await
            .get(native_id)
            .map(|job| job.origin.clone())
    }

    fn current_origin(&self) -> JobOrigin {
        self.inner.origin.lock().expect("job origin").clone()
    }
    async fn origin_for_parent(&self, parent: Option<&str>) -> JobOrigin {
        if let Some(parent) = parent
            && let Some(origin) = self.origin(parent).await
        {
            return origin;
        }
        self.current_origin()
    }

    /// Stop a job and remove it without leaving it listed.
    async fn unregister(&self, native_id: &str) {
        let _ = self.stop(native_id).await;
        self.inner.jobs.write().await.remove(native_id);
    }

    pub fn session_stopping(&self) -> bool {
        self.inner.session_stop.load(Ordering::SeqCst)
    }

    /// Bind the reply that is starting. Its cancel flag stops only foreground
    /// jobs and foreground waits. Its origin is stamped on every job this
    /// reply starts and never changes afterwards.
    pub fn begin_reply(&self, cancel: Arc<AtomicBool>, origin: JobOrigin) {
        *self.inner.foreground.lock().expect("foreground cancel") = Some(cancel);
        *self.inner.origin.lock().expect("job origin") = origin;
    }

    /// The reply ended or was interrupted. Foreground jobs stop. Background
    /// jobs do not.
    pub async fn end_reply(&self) {
        let ids = self.foreground_ids().await;
        for id in ids {
            self.stop(&id).await;
        }
        *self.inner.foreground.lock().expect("foreground cancel") = None;
        self.inner.foreground_wake.notify_waiters();
    }

    /// Session close or expiry. Stops every job and rejects new ones.
    pub async fn stop_session(&self) {
        self.inner.session_stop.store(true, Ordering::SeqCst);
        self.inner.session_wake.notify_waiters();
        let ids: Vec<String> = self.inner.jobs.read().await.keys().cloned().collect();
        for id in ids {
            self.stop(&id).await;
        }
    }

    pub async fn list(&self) -> Vec<JobSnapshot> {
        self.inner
            .jobs
            .read()
            .await
            .values()
            .map(Job::snapshot)
            .collect()
    }

    pub async fn get(&self, native_id: &str) -> Option<JobSnapshot> {
        self.inner
            .jobs
            .read()
            .await
            .get(native_id)
            .map(Job::snapshot)
    }

    pub async fn output(&self, native_id: &str, cursor: u64, limit: u64) -> Option<JobOutput> {
        let jobs = self.inner.jobs.read().await;
        let job = jobs.get(native_id)?;
        let limit = usize::try_from(limit).unwrap_or(OUTPUT_READ_LIMIT);
        Some(job.output.read(cursor, limit))
    }

    /// Insert a command job and start draining its output. The process is
    /// prepared but does not execute until the engine accepts registration;
    /// afterwards the registry owns it.
    pub async fn insert_command(
        &self,
        job: CommandJob,
        child: ChildProcess,
    ) -> Result<String, String> {
        self.insert_command_id(self.allocate(), job, child).await
    }

    /// Insert a command whose native id was reserved before it was spawned.
    pub async fn insert_command_id(
        &self,
        native_id: String,
        job: CommandJob,
        child: ChildProcess,
    ) -> Result<String, String> {
        self.ensure_open()?;
        let origin = self
            .origin_for_parent(job.parent_native_id.as_deref())
            .await;
        let stop = Arc::new(AtomicBool::new(false));
        let wake = Arc::new(Notify::new());
        let readiness = Readiness::new(&job.launch)?;
        let mut child = child;
        child.detach();
        let child = Arc::new(tokio::sync::Mutex::new(child));
        let job = Job {
            native_id: native_id.clone(),
            kind: JobKind::Command,
            disposition: job.launch.disposition,
            label: job.label,
            parent_tool_call_id: job.launch.tool_call_id,
            parent_native_id: job.parent_native_id,
            command: Some(job.command),
            cwd: Some(job.cwd),
            state: JobState::Running,
            exit_code: None,
            summary: None,
            result_json: None,
            output: OutputLog::new(),
            mode: job.launch.mode,
            name: job.launch.name.clone(),
            ready: false,
            body: JobBody::Command(child.clone()),
            stop: stop.clone(),
            wake: wake.clone(),
            abort: None,
            origin,
            finished_seq: None,
        };
        self.inner.jobs.write().await.insert(native_id.clone(), job);
        // Register before the drainer can observe an exit. Otherwise a
        // command that finishes immediately would report its terminal state
        // before its first registration, and the engine would have no active
        // turn to authorize the origin.
        self.acknowledge(&native_id).await?;
        // The command task has waited for this gate. A refused registration
        // aborts it above without running the guest.
        child.lock().await.start();
        let jobs = self.clone();
        let id = native_id.clone();
        tokio::spawn(async move {
            jobs.drive_command(id, child, stop, wake, readiness).await;
        });
        Ok(native_id)
    }

    /// Insert a supervised remote command job already started on `remote`
    /// under `remote_job_id`, polling its ordered log until completion.
    pub async fn insert_remote_command_id(
        &self,
        native_id: String,
        job: CommandJob,
        remote: Arc<dyn crate::hooks::RemoteWorkspace>,
        remote_job_id: String,
        ctx: crate::hooks::RemoteCallContext,
    ) -> Result<String, String> {
        self.ensure_open()?;
        let origin = self
            .origin_for_parent(job.parent_native_id.as_deref())
            .await;
        let stop = Arc::new(AtomicBool::new(false));
        let wake = Arc::new(Notify::new());
        let readiness = Readiness::new(&job.launch)?;
        let record = Job {
            native_id: native_id.clone(),
            kind: JobKind::Command,
            disposition: job.launch.disposition,
            label: job.label,
            parent_tool_call_id: job.launch.tool_call_id,
            parent_native_id: job.parent_native_id,
            command: Some(job.command),
            cwd: Some(job.cwd),
            state: JobState::Running,
            exit_code: None,
            summary: None,
            result_json: None,
            output: OutputLog::new(),
            mode: job.launch.mode,
            name: job.launch.name.clone(),
            ready: false,
            body: JobBody::RemoteCommand {
                remote: Arc::clone(&remote),
                job_id: remote_job_id.clone(),
                ctx: ctx.clone(),
            },
            stop: stop.clone(),
            wake: wake.clone(),
            abort: None,
            origin,
            finished_seq: None,
        };
        self.inner
            .jobs
            .write()
            .await
            .insert(native_id.clone(), record);
        self.acknowledge(&native_id).await?;
        let jobs = self.clone();
        let id = native_id.clone();
        tokio::spawn(async move {
            jobs.drive_remote_command(id, remote, remote_job_id, ctx, stop, readiness)
                .await;
        });
        Ok(native_id)
    }

    /// Insert an agent job whose task is prepared but waits for registration.
    pub async fn insert_agent(
        &self,
        launch: JobLaunch,
        label: String,
        parent_native_id: Option<String>,
        handle: ChildHandle,
    ) -> Result<String, String> {
        self.insert_agent_id(self.allocate(), launch, label, parent_native_id, handle)
            .await
    }

    /// Insert an agent whose native id was reserved before it was spawned.
    pub async fn insert_agent_id(
        &self,
        native_id: String,
        launch: JobLaunch,
        label: String,
        parent_native_id: Option<String>,
        handle: ChildHandle,
    ) -> Result<String, String> {
        self.ensure_open()?;
        let origin = self.origin_for_parent(parent_native_id.as_deref()).await;
        let stop = Arc::new(AtomicBool::new(false));
        let wake = Arc::new(Notify::new());
        let mut handle = handle;
        handle.detach();
        let abort = handle.abort_handle();
        let job = Job {
            native_id: native_id.clone(),
            kind: JobKind::Agent,
            disposition: launch.disposition,
            label,
            parent_tool_call_id: launch.tool_call_id,
            parent_native_id,
            command: None,
            cwd: None,
            state: JobState::Running,
            exit_code: None,
            summary: None,
            result_json: None,
            output: OutputLog::new(),
            mode: JobMode::Finite,
            name: String::new(),
            ready: false,
            body: JobBody::Agent(Some(handle)),
            stop,
            wake,
            abort: Some(abort),
            origin,
            finished_seq: None,
        };
        self.inner.jobs.write().await.insert(native_id.clone(), job);
        self.acknowledge(&native_id).await?;
        self.start_agent_gate(&native_id).await;
        Ok(native_id)
    }

    async fn start_agent_gate(&self, native_id: &str) {
        let mut jobs = self.inner.jobs.write().await;
        if let Some(job) = jobs.get_mut(native_id)
            && let JobBody::Agent(Some(handle)) = &mut job.body
        {
            handle.start();
        }
    }

    /// Wait for an agent job's own task. A stop or session close aborts it.
    /// This is not the guest `wait`: the guest wait also ends on a foreground
    /// cancel and leaves a background agent running.
    pub async fn wait_agent(
        &self,
        native_id: &str,
    ) -> Result<crate::bindings::molecule::agent::types::Outcome, String> {
        let handle = {
            let mut jobs = self.inner.jobs.write().await;
            let Some(job) = jobs.get_mut(native_id) else {
                return Err("job is not registered".to_string());
            };
            match &mut job.body {
                JobBody::Agent(slot) => slot.take(),
                JobBody::Command(_) | JobBody::RemoteCommand { .. } | JobBody::Finished => None,
            }
        };
        let Some(mut handle) = handle else {
            return Err("agent job is not running".to_string());
        };
        handle.wait_job().await
    }

    /// Stop one job and its descendants. Already-terminal jobs stay as they are.
    pub async fn stop(&self, native_id: &str) -> Option<JobSnapshot> {
        self.mark_stopping(native_id).await;
        self.cancel_tree(native_id).await;
        self.inner
            .jobs
            .read()
            .await
            .get(native_id)
            .map(Job::snapshot)
    }

    /// Wait until `native_id` is terminal. A direct wait has no reply to
    /// interrupt; the guest host uses [`SessionJobs::wait_with_cancel`].
    pub async fn wait(&self, native_id: &str) -> Result<JobSnapshot, WaitAbort> {
        self.wait_with_cancel(native_id, None).await
    }

    /// Wait until `native_id` is terminal, or until the caller's reply is
    /// canceled. Only the flag belonging to the waiting reply is consulted:
    /// an earlier reply's interrupt, or an unrelated later reply's, does not
    /// abort this wait. A background job is never stopped by that cancel.
    pub async fn wait_with_cancel(
        &self,
        native_id: &str,
        caller_cancel: Option<&AtomicBool>,
    ) -> Result<JobSnapshot, WaitAbort> {
        loop {
            let Some(snapshot) = self.get(native_id).await else {
                return Err(WaitAbort::Stopped);
            };
            if snapshot.state.is_terminal() {
                return Ok(snapshot);
            }
            if self.job_stop_fired(native_id).await {
                self.stop(native_id).await;
                return Err(WaitAbort::Stopped);
            }
            if self.session_stopping() {
                self.stop(native_id).await;
                return Err(WaitAbort::Stopped);
            }
            if caller_cancel.is_some_and(|flag| flag.load(Ordering::SeqCst)) {
                return Err(WaitAbort::ForegroundCanceled);
            }
            let job_wake = self.job_wake(native_id).await;
            let job_notified = job_wake.notified();
            tokio::pin!(job_notified);
            let foreground = self.inner.foreground_wake.notified();
            let session = self.inner.session_wake.notified();
            tokio::select! {
                _ = &mut job_notified => {}
                _ = foreground => {}
                _ = session => {}
                _ = tokio::time::sleep(Duration::from_millis(250)) => {}
            }
        }
    }

    /// Wait until a service reports ready, ends, or the caller's reply is
    /// canceled. Readiness is not an exit: a ready service keeps running and
    /// this returns its still-running snapshot. A service that exits before
    /// its pattern matches returns the terminal snapshot, never ready.
    pub async fn wait_ready(&self, native_id: &str) -> Result<JobSnapshot, WaitAbort> {
        self.wait_ready_with_cancel(native_id, None).await
    }

    /// [`SessionJobs::wait_ready`] with the waiting reply's own cancel flag.
    pub async fn wait_ready_with_cancel(
        &self,
        native_id: &str,
        caller_cancel: Option<&AtomicBool>,
    ) -> Result<JobSnapshot, WaitAbort> {
        loop {
            let Some(snapshot) = self.get(native_id).await else {
                return Err(WaitAbort::Stopped);
            };
            if snapshot.ready || snapshot.state.is_terminal() {
                return Ok(snapshot);
            }
            if self.job_stop_fired(native_id).await {
                self.stop(native_id).await;
                return Err(WaitAbort::Stopped);
            }
            if self.session_stopping() {
                self.stop(native_id).await;
                return Err(WaitAbort::Stopped);
            }
            if caller_cancel.is_some_and(|flag| flag.load(Ordering::SeqCst)) {
                return Err(WaitAbort::ForegroundCanceled);
            }
            let job_wake = self.job_wake(native_id).await;
            let job_notified = job_wake.notified();
            tokio::pin!(job_notified);
            let foreground = self.inner.foreground_wake.notified();
            let session = self.inner.session_wake.notified();
            tokio::select! {
                _ = &mut job_notified => {}
                _ = foreground => {}
                _ = session => {}
                _ = tokio::time::sleep(Duration::from_millis(250)) => {}
            }
        }
    }

    /// Record that an admitted task placed these deliveries in model context.
    ///
    /// Returns the ids that named a known job. Unknown ids are refused, so a
    /// delivery cannot acknowledge work this runtime does not own. A repeat
    /// for the same task is accepted (the turn retried); a delivery already
    /// placed in a different task is refused, so one completion never enters
    /// two model contexts.
    pub async fn deliver(
        &self,
        deliveries: &[JobDelivery],
        task_id: &str,
    ) -> Result<Vec<String>, String> {
        let jobs = self.inner.jobs.read().await;
        for delivery in deliveries {
            if !jobs.contains_key(&delivery.native_id) {
                return Err(format!(
                    "delivery {} names unknown job {}",
                    delivery.id, delivery.native_id
                ));
            }
        }
        drop(jobs);
        let mut placed = self.inner.placed.write().await;
        let mut accepted = Vec::new();
        for delivery in deliveries {
            match placed.get(&delivery.id) {
                Some(prior) if prior != task_id => {
                    return Err(format!(
                        "delivery {} was already placed in task {prior}",
                        delivery.id
                    ));
                }
                _ => {
                    placed.insert(delivery.id.clone(), task_id.to_string());
                    accepted.push(delivery.id.clone());
                }
            }
        }
        Ok(accepted)
    }

    /// Undo a placement when the admitted turn failed before any model call.
    /// Only the task that placed a delivery may release it; a completed
    /// placement in another task is never removed.
    pub async fn unplace(&self, deliveries: &[JobDelivery], task_id: &str) {
        let mut placed = self.inner.placed.write().await;
        for delivery in deliveries {
            if placed
                .get(&delivery.id)
                .is_some_and(|prior| prior == task_id)
            {
                placed.remove(&delivery.id);
            }
        }
    }

    /// The task a delivery was placed in, when it was placed.
    pub async fn placed_in(&self, delivery_id: &str) -> Option<String> {
        self.inner.placed.read().await.get(delivery_id).cloned()
    }

    /// Append child progress text. This is job output, not parent text.
    pub async fn append_output(&self, native_id: &str, text: &str) {
        let mut jobs = self.inner.jobs.write().await;
        if let Some(job) = jobs.get_mut(native_id) {
            job.output.push(text.as_bytes());
            job.wake.notify_waiters();
        }
    }

    /// Observe an agent job ending. A stop that already won stays terminal,
    /// and an ending observed after a stop or session close is `canceled`
    /// rather than the failure the abort surfaces.
    pub async fn finish_agent(
        &self,
        native_id: &str,
        state: JobState,
        summary: Option<String>,
        result_json: Option<String>,
    ) {
        let snapshot = {
            let mut jobs = self.inner.jobs.write().await;
            let Some(job) = jobs.get_mut(native_id) else {
                return;
            };
            if job.state.is_terminal() {
                None
            } else {
                if job.stop.load(Ordering::SeqCst)
                    || job.state == JobState::Stopping
                    || self.session_stopping()
                {
                    job.finish(JobState::Canceled, None, Some("stopped".to_string()));
                } else {
                    if result_json.is_some() {
                        job.result_json = result_json;
                    }
                    job.finish(state, None, summary);
                }
                if job.finished_seq.is_none() {
                    job.finished_seq =
                        Some(self.inner.finish_seq.fetch_add(1, Ordering::Relaxed) + 1);
                }
                let snap = job.snapshot();
                evict_excess_terminal_jobs(&mut jobs, MAX_RETAINED_TERMINAL_JOBS);
                Some(snap)
            }
        };
        if let Some(snapshot) = snapshot {
            self.notify_changed(snapshot).await;
        }
    }

    pub async fn disposition(&self, native_id: &str) -> Option<JobDisposition> {
        self.inner
            .jobs
            .read()
            .await
            .get(native_id)
            .map(|job| job.disposition)
    }

    async fn drive_command(
        &self,
        native_id: String,
        child: Arc<tokio::sync::Mutex<ChildProcess>>,
        stop: Arc<AtomicBool>,
        wake: Arc<Notify>,
        mut readiness: Readiness,
    ) {
        loop {
            if stop.load(Ordering::SeqCst) || self.session_stopping() {
                let mut guard = child.lock().await;
                guard.terminate().await;
                let code = guard.exit_code();
                drop(guard);
                self.finish_command(
                    &native_id,
                    JobState::Canceled,
                    Some(code),
                    Some("stopped".into()),
                )
                .await;
                return;
            }
            // Register the stop wakeup before the final stop check and keep
            // it armed unconditionally: a stop that lands while the child is
            // silent (no output, still running) must still end the job. A
            // select guard evaluated before the stop would strand the reader.
            let notified = wake.notified();
            tokio::pin!(notified);
            if stop.load(Ordering::SeqCst) || self.session_stopping() {
                continue;
            }
            let chunk = {
                let mut guard = child.lock().await;
                tokio::select! {
                    biased;
                    _ = &mut notified => None,
                    chunk = guard.read() => Some(chunk),
                }
            };
            match chunk {
                None => continue,
                Some(Some(chunk @ (OutputChunk::Stdout(_) | OutputChunk::Stderr(_)))) => {
                    let (bytes, is_stdout) = match &chunk {
                        OutputChunk::Stdout(bytes) => (bytes.clone(), true),
                        OutputChunk::Stderr(bytes) => (bytes.clone(), false),
                    };
                    let matched = is_stdout && readiness.observe(&bytes);
                    let ready_snapshot = {
                        let mut jobs = self.inner.jobs.write().await;
                        if let Some(job) = jobs.get_mut(&native_id) {
                            job.output.push(&bytes);
                            if matched && !job.ready {
                                // Readiness is distinct from exit: the job
                                // stays running, readiness waiters wake.
                                job.ready = true;
                                job.wake.notify_waiters();
                                Some(job.snapshot())
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    };
                    if let Some(snapshot) = ready_snapshot {
                        readiness.clear();
                        self.notify_changed(snapshot).await;
                    }
                }
                Some(None) => {
                    let code = child.lock().await.wait().await;
                    let stopped = stop.load(Ordering::SeqCst) || self.session_stopping();
                    let state = if stopped {
                        JobState::Canceled
                    } else if code == 0 {
                        JobState::Succeeded
                    } else {
                        JobState::Failed
                    };
                    self.finish_command(
                        &native_id,
                        state,
                        Some(code),
                        Some(format!("exit {code}")),
                    )
                    .await;
                    return;
                }
            }
        }
    }

    async fn drive_remote_command(
        &self,
        native_id: String,
        remote: Arc<dyn crate::hooks::RemoteWorkspace>,
        remote_job_id: String,
        ctx: crate::hooks::RemoteCallContext,
        stop: Arc<AtomicBool>,
        mut readiness: Readiness,
    ) {
        let mut cursor = 0u64;
        let mut transient_errors = 0u32;
        loop {
            if stop.load(Ordering::SeqCst) || self.session_stopping() {
                if let Ok(stopped) = remote.stop_job(&ctx, &remote_job_id).await {
                    if !stopped.bytes.is_empty() {
                        let mut jobs = self.inner.jobs.write().await;
                        if let Some(job) = jobs.get_mut(&native_id) {
                            job.output.push(&stopped.bytes);
                        }
                    }
                    if let Some(outcome) = stopped.outcome {
                        let (state, exit_code, summary) = remote_outcome_to_job(outcome, true);
                        self.finish_command(&native_id, state, exit_code, Some(summary))
                            .await;
                        return;
                    }
                }
                self.finish_command(
                    &native_id,
                    JobState::Canceled,
                    None,
                    Some("stopped".to_string()),
                )
                .await;
                return;
            }
            match remote
                .read_job(
                    &ctx,
                    &remote_job_id,
                    cursor,
                    Duration::from_secs(15),
                    OUTPUT_READ_LIMIT,
                )
                .await
            {
                Ok(reply) => {
                    transient_errors = 0;
                    cursor = reply.next_cursor;
                    if !reply.bytes.is_empty() {
                        let matched = readiness.observe(&reply.bytes);
                        let ready_snapshot = {
                            let mut jobs = self.inner.jobs.write().await;
                            if let Some(job) = jobs.get_mut(&native_id) {
                                job.output.push(&reply.bytes);
                                if matched && !job.ready {
                                    job.ready = true;
                                    job.wake.notify_waiters();
                                    Some(job.snapshot())
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        };
                        if let Some(snapshot) = ready_snapshot {
                            readiness.clear();
                            self.notify_changed(snapshot).await;
                        }
                    }
                    if reply.state == crate::hooks::RemoteJobState::Finished {
                        let outcome = reply.outcome.unwrap_or_else(|| {
                            crate::hooks::RemoteExecOutcome::Lost(
                                "remote job finished without an outcome".to_string(),
                            )
                        });
                        let stopped = stop.load(Ordering::SeqCst) || self.session_stopping();
                        let (state, exit_code, summary) = remote_outcome_to_job(outcome, stopped);
                        self.finish_command(&native_id, state, exit_code, Some(summary))
                            .await;
                        return;
                    }
                }
                Err(error) => {
                    transient_errors = transient_errors.saturating_add(1);
                    if transient_errors >= 5 {
                        self.finish_command(
                            &native_id,
                            JobState::Lost,
                            None,
                            Some(format!("lost: {error:#}")),
                        )
                        .await;
                        return;
                    }
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
            }
        }
    }

    async fn finish_command(
        &self,
        native_id: &str,
        state: JobState,
        exit_code: Option<i32>,
        summary: Option<String>,
    ) {
        let snapshot = {
            let mut jobs = self.inner.jobs.write().await;
            let Some(job) = jobs.get_mut(native_id) else {
                return;
            };
            job.finish(state, exit_code, summary);
            if job.finished_seq.is_none() {
                job.finished_seq = Some(self.inner.finish_seq.fetch_add(1, Ordering::Relaxed) + 1);
            }
            let snap = job.snapshot();
            evict_excess_terminal_jobs(&mut jobs, MAX_RETAINED_TERMINAL_JOBS);
            snap
        };
        self.notify_changed(snapshot).await;
    }

    async fn mark_stopping(&self, native_id: &str) {
        let mut jobs = self.inner.jobs.write().await;
        if let Some(job) = jobs.get_mut(native_id)
            && !job.state.is_terminal()
        {
            job.state = JobState::Stopping;
            job.stop.store(true, Ordering::SeqCst);
            job.wake.notify_waiters();
        }
    }

    async fn cancel_tree(&self, native_id: &str) {
        let descendants: Vec<String> = {
            let jobs = self.inner.jobs.read().await;
            jobs.values()
                .filter(|job| job.parent_native_id.as_deref() == Some(native_id))
                .map(|job| job.native_id.clone())
                .collect()
        };
        for child in descendants {
            Box::pin(self.stop(&child)).await;
        }
        let cancel = {
            let jobs = self.inner.jobs.read().await;
            jobs.get(native_id).and_then(|job| {
                if let Some(abort) = &job.abort {
                    Some(JobCancel::Agent(abort.clone()))
                } else {
                    match &job.body {
                        JobBody::Command(child) => Some(JobCancel::Command(child.clone())),
                        JobBody::RemoteCommand {
                            remote,
                            job_id,
                            ctx,
                        } => Some(JobCancel::RemoteCommand {
                            remote: Arc::clone(remote),
                            job_id: job_id.clone(),
                            ctx: ctx.clone(),
                        }),
                        JobBody::Agent(_) | JobBody::Finished => None,
                    }
                }
            })
        };
        match cancel {
            Some(JobCancel::Agent(handle)) => handle.abort(),
            Some(JobCancel::Command(child)) => {
                child.lock().await.terminate().await;
            }
            Some(JobCancel::RemoteCommand {
                remote,
                job_id,
                ctx,
            }) => {
                let _ = remote.stop_job(&ctx, &job_id).await;
            }
            None => {}
        }
    }

    async fn foreground_ids(&self) -> Vec<String> {
        self.inner
            .jobs
            .read()
            .await
            .values()
            .filter(|job| job.disposition == JobDisposition::Foreground && !job.state.is_terminal())
            .map(|job| job.native_id.clone())
            .collect()
    }

    async fn job_stop_fired(&self, native_id: &str) -> bool {
        self.inner
            .jobs
            .read()
            .await
            .get(native_id)
            .is_some_and(|job| job.stop.load(Ordering::SeqCst))
    }

    async fn job_wake(&self, native_id: &str) -> Arc<Notify> {
        self.inner
            .jobs
            .read()
            .await
            .get(native_id)
            .map(|job| job.wake.clone())
            .unwrap_or_else(|| Arc::new(Notify::new()))
    }

    pub fn allocate(&self) -> String {
        let id = self.inner.next.fetch_add(1, Ordering::Relaxed);
        format!("job-{id}")
    }

    fn ensure_open(&self) -> Result<(), String> {
        if self.session_stopping() {
            Err("session is closed".to_string())
        } else {
            Ok(())
        }
    }
}

enum JobCancel {
    Agent(ChildAbort),
    Command(Arc<tokio::sync::Mutex<ChildProcess>>),
    RemoteCommand {
        remote: Arc<dyn crate::hooks::RemoteWorkspace>,
        job_id: String,
        ctx: crate::hooks::RemoteCallContext,
    },
}

fn remote_outcome_to_job(
    outcome: crate::hooks::RemoteExecOutcome,
    stopped: bool,
) -> (JobState, Option<i32>, String) {
    use crate::hooks::RemoteExecOutcome;
    if stopped {
        return match outcome {
            RemoteExecOutcome::Exited(code) => {
                (JobState::Canceled, Some(code), format!("exit {code}"))
            }
            RemoteExecOutcome::Signaled(sig) => {
                (JobState::Canceled, None, format!("killed by signal {sig}"))
            }
            other => (JobState::Canceled, None, other.as_str().to_string()),
        };
    }
    match outcome {
        RemoteExecOutcome::Exited(0) => (JobState::Succeeded, Some(0), "exit 0".to_string()),
        RemoteExecOutcome::Exited(code) => (JobState::Failed, Some(code), format!("exit {code}")),
        RemoteExecOutcome::Signaled(sig) => {
            (JobState::Failed, None, format!("killed by signal {sig}"))
        }
        RemoteExecOutcome::TimedOut => (JobState::Failed, None, "timed out".to_string()),
        RemoteExecOutcome::NotStarted(reason) => {
            (JobState::Failed, None, format!("not started: {reason}"))
        }
        RemoteExecOutcome::Lost(reason) => (JobState::Lost, None, format!("lost: {reason}")),
    }
}

/// Build the command spec for one whole bash script.
pub fn bash_script_spec(script: &str, cwd: &str, env: Vec<(String, String)>) -> CommandSpec {
    CommandSpec {
        name: "bash".to_string(),
        args: vec!["-c".to_string(), script.to_string()],
        env,
        cwd: cwd.to_string(),
        stdin: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_reads_do_not_split_utf8_or_stall() {
        let mut log = OutputLog::new();
        log.push("\u{20ac}x".as_bytes());
        let first = log.read(0, 1);
        assert_eq!(first.text, "\u{20ac}");
        assert_eq!(first.next_cursor, 3);
        let second = log.read(first.next_cursor, 1);
        assert_eq!(second.text, "x");
        assert_eq!(second.next_cursor, 4);
        let inside = log.read(1, 1);
        assert_eq!(inside.text, "x");
        assert_eq!(inside.next_cursor, 4);
    }

    #[tokio::test]
    async fn unknown_job_wait_returns_instead_of_parking() {
        let jobs = SessionJobs::new();
        assert!(matches!(
            jobs.wait("missing").await,
            Err(WaitAbort::Stopped)
        ));
    }

    #[tokio::test]
    async fn later_reply_wait_ignores_spawning_reply_cancel() {
        let jobs = SessionJobs::new();
        let first = Arc::new(AtomicBool::new(false));
        jobs.begin_reply(
            first.clone(),
            JobOrigin {
                task: "first".into(),
                turn: 1,
            },
        );
        let id = jobs
            .insert_command(
                CommandJob {
                    launch: JobLaunch {
                        disposition: JobDisposition::Background,
                        tool_call_id: "tool".into(),
                        label: "job".into(),
                        mode: JobMode::Finite,
                        name: String::new(),
                        ready_log: String::new(),
                    },
                    label: "job".into(),
                    command: "sleep 30".into(),
                    cwd: "/work".into(),
                    parent_native_id: None,
                },
                ChildProcess::still_running(),
            )
            .await
            .expect("registered");
        first.store(true, Ordering::SeqCst);
        jobs.end_reply().await;
        let second = Arc::new(AtomicBool::new(false));
        jobs.begin_reply(
            second.clone(),
            JobOrigin {
                task: "second".into(),
                turn: 2,
            },
        );
        assert!(
            tokio::time::timeout(
                Duration::from_millis(10),
                jobs.wait_with_cancel(&id, Some(second.as_ref()))
            )
            .await
            .is_err()
        );
        second.store(true, Ordering::SeqCst);
        assert!(matches!(
            jobs.wait_with_cancel(&id, Some(second.as_ref())).await,
            Err(WaitAbort::ForegroundCanceled)
        ));
        assert_eq!(
            jobs.get(&id).await.expect("retained").state,
            JobState::Running
        );
        jobs.stop_session().await;
    }

    #[test]
    fn output_gap_names_dropped_bytes() {
        let mut log = OutputLog::new();
        log.push(&vec![b'a'; OUTPUT_RETAIN_BYTES + 10]);
        let read = log.read(0, 8);
        assert_eq!(read.gap_from, Some(0));
        assert!(read.gap_to.unwrap() > 0);
        assert!(!read.text.is_empty());
    }

    #[test]
    fn snapshot_tail_carries_base_cursor_and_monotone_eof() {
        let mut log = OutputLog::new();
        assert!(log.snapshot_tail(OUTPUT_READ_LIMIT).is_none());

        log.push(b"hello ");
        let running = log.snapshot_tail(OUTPUT_READ_LIMIT).expect("tail");
        assert_eq!(running.base_cursor, 0);
        assert_eq!(running.text, "hello ");
        assert!(!running.eof, "an open log never reports eof");

        // Grow past the retained window: the tail starts at a nonzero
        // absolute cursor and never synthesizes a preamble into `text`.
        log.push(&vec![b'b'; OUTPUT_RETAIN_BYTES]);
        let trimmed = log.snapshot_tail(OUTPUT_READ_LIMIT).expect("tail");
        assert!(
            trimmed.base_cursor > 0,
            "dropped bytes move the base cursor"
        );
        assert!(trimmed.text.len() <= OUTPUT_READ_LIMIT);
        assert!(trimmed.text.bytes().all(|byte| byte == b'b'));
        assert_eq!(
            trimmed
                .base_cursor
                .saturating_add(trimmed.text.len() as u64),
            log.end(),
            "base cursor plus text is exactly the log end"
        );

        log.close();
        let ended = log.snapshot_tail(OUTPUT_READ_LIMIT).expect("tail");
        assert!(ended.eof, "a closed log reports eof");
    }

    struct Recording {
        reports: Mutex<Vec<(&'static str, JobOrigin, JobSnapshot)>>,
    }

    #[async_trait::async_trait]
    impl JobObserver for Recording {
        async fn registered(&self, origin: JobOrigin, snapshot: JobSnapshot) -> Result<(), String> {
            self.reports
                .lock()
                .expect("reports")
                .push(("registered", origin, snapshot));
            Ok(())
        }

        async fn changed(&self, origin: JobOrigin, snapshot: JobSnapshot) -> Result<(), String> {
            self.reports
                .lock()
                .expect("reports")
                .push(("changed", origin, snapshot));
            Ok(())
        }
    }

    #[tokio::test]
    async fn registration_precedes_an_immediate_exit_and_origin_is_never_rewritten() {
        let jobs = SessionJobs::new();
        let recording = Arc::new(Recording {
            reports: Mutex::new(Vec::new()),
        });
        jobs.set_observer(recording.clone());
        let first = Arc::new(AtomicBool::new(false));
        jobs.begin_reply(
            first.clone(),
            JobOrigin {
                task: "task-1".to_string(),
                turn: 1,
            },
        );
        let id = jobs
            .insert_command_id(
                jobs.allocate(),
                CommandJob {
                    launch: JobLaunch {
                        disposition: JobDisposition::Background,
                        tool_call_id: "tool-1".to_string(),
                        label: "job".to_string(),
                        mode: JobMode::Finite,
                        name: String::new(),
                        ready_log: String::new(),
                    },
                    label: "job".to_string(),
                    command: "true".to_string(),
                    cwd: "/work".to_string(),
                    parent_native_id: None,
                },
                crate::process::ChildProcess::finished(0),
            )
            .await
            .expect("command job");
        jobs.wait(&id).await.expect("terminal");
        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if recording
                    .reports
                    .lock()
                    .expect("reports")
                    .iter()
                    .any(|(kind, ..)| *kind == "changed")
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("a finished command reports its terminal state");
        {
            let reports = recording.reports.lock().expect("reports");
            assert_eq!(
                reports.first().map(|(kind, ..)| *kind),
                Some("registered"),
                "the first report is the registration, even when the command exits at once"
            );
            assert!(
                reports
                    .iter()
                    .all(|(_, origin, _)| origin.task == "task-1" && origin.turn == 1),
                "every report carries the origin captured at registration"
            );
        }
        jobs.begin_reply(
            Arc::new(AtomicBool::new(false)),
            JobOrigin {
                task: "task-2".to_string(),
                turn: 2,
            },
        );
        assert_eq!(
            jobs.origin(&id).await,
            Some(JobOrigin {
                task: "task-1".to_string(),
                turn: 1,
            }),
            "a later reply does not rewrite an existing job's origin"
        );
    }

    #[tokio::test]
    async fn a_task_releases_only_its_own_delivery_placement() {
        let jobs = SessionJobs::new();
        let cancel = Arc::new(AtomicBool::new(false));
        jobs.begin_reply(
            cancel.clone(),
            JobOrigin {
                task: "task-1".to_string(),
                turn: 1,
            },
        );
        let native_id = jobs
            .insert_command_id(
                jobs.allocate(),
                CommandJob {
                    launch: JobLaunch {
                        disposition: JobDisposition::Background,
                        tool_call_id: "tool-1".to_string(),
                        label: "job".to_string(),
                        mode: JobMode::Finite,
                        name: String::new(),
                        ready_log: String::new(),
                    },
                    label: "job".to_string(),
                    command: "true".to_string(),
                    cwd: "/work".to_string(),
                    parent_native_id: None,
                },
                crate::process::ChildProcess::still_running(),
            )
            .await
            .expect("command job");
        let delivery = JobDelivery {
            id: "delivery-1".to_string(),
            native_id,
        };
        jobs.deliver(std::slice::from_ref(&delivery), "task-1")
            .await
            .expect("places");
        assert_eq!(
            jobs.placed_in("delivery-1").await.as_deref(),
            Some("task-1")
        );
        jobs.unplace(std::slice::from_ref(&delivery), "task-1")
            .await;
        assert_eq!(jobs.placed_in("delivery-1").await, None);
        jobs.deliver(std::slice::from_ref(&delivery), "task-2")
            .await
            .expect("re-places after release");
        jobs.unplace(std::slice::from_ref(&delivery), "task-1")
            .await;
        assert_eq!(
            jobs.placed_in("delivery-1").await.as_deref(),
            Some("task-2"),
            "a task never releases another task's placement"
        );
    }

    #[tokio::test]
    async fn reply_end_stops_foreground_and_leaves_background() {
        let jobs = SessionJobs::new();
        let cancel = Arc::new(AtomicBool::new(false));
        jobs.begin_reply(
            cancel.clone(),
            JobOrigin {
                task: "task-1".to_string(),
                turn: 1,
            },
        );
        let launch = |disposition| JobLaunch {
            disposition,
            tool_call_id: "tool-1".to_string(),
            label: "job".to_string(),
            mode: JobMode::Finite,
            name: String::new(),
            ready_log: String::new(),
        };
        let background = jobs
            .insert_command_id(
                jobs.allocate(),
                CommandJob {
                    launch: launch(JobDisposition::Background),
                    label: "background".to_string(),
                    command: "sleep 30".to_string(),
                    cwd: "/work".to_string(),
                    parent_native_id: None,
                },
                crate::process::ChildProcess::finished(0),
            )
            .await
            .expect("background");
        let foreground = jobs
            .insert_command_id(
                jobs.allocate(),
                CommandJob {
                    launch: launch(JobDisposition::Foreground),
                    label: "foreground".to_string(),
                    command: "sleep 30".to_string(),
                    cwd: "/work".to_string(),
                    parent_native_id: None,
                },
                crate::process::ChildProcess::finished(0),
            )
            .await
            .expect("foreground");
        cancel.store(true, Ordering::SeqCst);
        jobs.end_reply().await;
        let listed = jobs.list().await;
        let background = listed
            .iter()
            .find(|job| job.native_id == background)
            .expect("background");
        let foreground = listed
            .iter()
            .find(|job| job.native_id == foreground)
            .expect("foreground");
        assert_eq!(background.state, JobState::Running);
        assert_eq!(foreground.state, JobState::Stopping);
    }

    #[tokio::test]
    async fn foreground_cancel_aborts_background_wait_without_stopping_it() {
        let jobs = SessionJobs::new();
        let cancel = Arc::new(AtomicBool::new(false));
        jobs.begin_reply(
            cancel.clone(),
            JobOrigin {
                task: "task-1".to_string(),
                turn: 1,
            },
        );
        let launch = JobLaunch {
            disposition: JobDisposition::Background,
            tool_call_id: "tool-1".to_string(),
            label: "job".to_string(),
            mode: JobMode::Finite,
            name: String::new(),
            ready_log: String::new(),
        };
        let id = jobs
            .insert_command_id(
                jobs.allocate(),
                CommandJob {
                    launch,
                    label: "background".to_string(),
                    command: "sleep 30".to_string(),
                    cwd: "/work".to_string(),
                    parent_native_id: None,
                },
                crate::process::ChildProcess::still_running(),
            )
            .await
            .expect("background");
        let waiting = {
            let jobs = jobs.clone();
            let id = id.clone();
            let cancel = cancel.clone();
            tokio::spawn(async move { jobs.wait_with_cancel(&id, Some(cancel.as_ref())).await })
        };
        tokio::time::sleep(Duration::from_millis(300)).await;
        cancel.store(true, Ordering::SeqCst);
        jobs.end_reply().await;
        let aborted = tokio::time::timeout(Duration::from_secs(5), waiting)
            .await
            .expect("wait returns after foreground cancel")
            .expect("wait task");
        assert!(
            matches!(aborted, Err(WaitAbort::ForegroundCanceled)),
            "wait must abort on foreground cancel, got {aborted:?}"
        );
        let snapshot = jobs.get(&id).await.expect("job retained");
        assert_eq!(snapshot.state, JobState::Running);
    }

    #[tokio::test]
    async fn terminal_jobs_evict_oldest_beyond_cap_preserving_running_jobs() {
        let jobs = SessionJobs::new();
        let make_launch = |i: usize| JobLaunch {
            disposition: JobDisposition::Background,
            tool_call_id: format!("tool-{i}"),
            label: format!("job-{i}"),
            mode: JobMode::Finite,
            name: String::new(),
            ready_log: String::new(),
        };

        // Keep 2 active running jobs that must never be evicted.
        let running_a = jobs
            .insert_command_id(
                jobs.allocate(),
                CommandJob {
                    launch: make_launch(0),
                    label: "running-a".into(),
                    command: "sleep 30".into(),
                    cwd: "/work".into(),
                    parent_native_id: None,
                },
                crate::process::ChildProcess::still_running(),
            )
            .await
            .expect("running a");
        let running_b = jobs
            .insert_command_id(
                jobs.allocate(),
                CommandJob {
                    launch: make_launch(1),
                    label: "running-b".into(),
                    command: "sleep 30".into(),
                    cwd: "/work".into(),
                    parent_native_id: None,
                },
                crate::process::ChildProcess::still_running(),
            )
            .await
            .expect("running b");

        let total_finished = MAX_RETAINED_TERMINAL_JOBS + 10;
        let mut finished_ids = Vec::with_capacity(total_finished);
        for i in 0..total_finished {
            let id = jobs
                .insert_command_id(
                    jobs.allocate(),
                    CommandJob {
                        launch: make_launch(i + 2),
                        label: format!("done-{i}"),
                        command: "true".into(),
                        cwd: "/work".into(),
                        parent_native_id: None,
                    },
                    crate::process::ChildProcess::finished(0),
                )
                .await
                .expect("finished job");
            let snap = jobs.wait(&id).await.expect("wait finished");
            assert_eq!(snap.state, JobState::Succeeded);
            finished_ids.push(id);
        }

        let listed = jobs.list().await;
        assert_eq!(listed.len(), MAX_RETAINED_TERMINAL_JOBS + 2);
        assert!(jobs.get(&running_a).await.is_some());
        assert!(jobs.get(&running_b).await.is_some());
        for evicted in &finished_ids[..10] {
            assert!(
                jobs.get(evicted).await.is_none(),
                "expected oldest finished job {evicted} to be evicted"
            );
        }
        for kept in &finished_ids[10..] {
            assert!(
                jobs.get(kept).await.is_some(),
                "expected recent finished job {kept} to be retained"
            );
        }
    }

    #[tokio::test]
    async fn readiness_pending_is_bounded_and_notify_changed_fires_on_ready() {
        let launch = JobLaunch {
            disposition: JobDisposition::Background,
            tool_call_id: "t1".into(),
            label: "svc".into(),
            mode: JobMode::Service,
            name: "api".into(),
            ready_log: "READY".into(),
        };
        let mut readiness = Readiness::new(&launch).expect("readiness");
        let giant_chunk = vec![b'x'; MAX_READINESS_PENDING_BYTES * 2];
        assert!(!readiness.observe(&giant_chunk));
        assert!(
            readiness.pending.len() <= MAX_READINESS_PENDING_BYTES,
            "pending buffer must be bounded, got {}",
            readiness.pending.len()
        );
        assert!(readiness.observe(b"\nREADY\n"));
        assert!(readiness.pending.is_empty());

        // Verify `drive_command` calls `observer.changed` when `ready` flips to true.
        struct RecordingObserver {
            changes: std::sync::Mutex<Vec<JobSnapshot>>,
        }
        #[async_trait::async_trait]
        impl JobObserver for RecordingObserver {
            async fn registered(&self, _: JobOrigin, _: JobSnapshot) -> Result<(), String> {
                Ok(())
            }
            async fn changed(&self, _: JobOrigin, snapshot: JobSnapshot) -> Result<(), String> {
                self.changes.lock().unwrap().push(snapshot);
                Ok(())
            }
        }

        let jobs = SessionJobs::new();
        let observer = Arc::new(RecordingObserver {
            changes: std::sync::Mutex::new(Vec::new()),
        });
        jobs.set_observer(observer.clone());

        let (tx, rx) = tokio::sync::mpsc::channel(4);
        let child = crate::process::ChildProcess::from_channel_for_test(rx);
        let id = jobs
            .insert_command_id(
                jobs.allocate(),
                CommandJob {
                    launch,
                    label: "svc".into(),
                    command: "serve".into(),
                    cwd: "/work".into(),
                    parent_native_id: None,
                },
                child,
            )
            .await
            .expect("insert service");

        tx.send(OutputChunk::Stdout(b"booting...\n".to_vec()))
            .await
            .unwrap();
        tx.send(OutputChunk::Stdout(b"READY\n".to_vec()))
            .await
            .unwrap();

        let ready_snap = tokio::time::timeout(Duration::from_secs(2), jobs.wait_ready(&id))
            .await
            .expect("ready within timeout")
            .expect("wait_ready ok");
        assert!(ready_snap.ready);
        assert_eq!(ready_snap.state, JobState::Running);

        // Poll briefly for the async `notify_changed` after lock drop.
        let mut saw_ready_change = false;
        for _ in 0..50 {
            if observer
                .changes
                .lock()
                .unwrap()
                .iter()
                .any(|s| s.native_id == id && s.ready && s.state == JobState::Running)
            {
                saw_ready_change = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            saw_ready_change,
            "observer.changed must fire when service readiness flips to true"
        );
        drop(tx);
    }
}
