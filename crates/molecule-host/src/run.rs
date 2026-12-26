use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::sync::{Mutex, Notify, Semaphore, mpsc, watch};
use tracing::Instrument;
use tracing::instrument::WithSubscriber;
use wasmtime::component::{Component, Linker, ResourceTable};
use wasmtime::{Store, UpdateDeadline};
use wasmtime_wasi::{WasiCtx, WasiCtxBuilder, WasiCtxView, WasiView};

use crate::bindings;
use crate::hooks::{
    ApprovalPayload, Control, ControlSource, Event, EventSink, HostConfig, JobIdentity, Outcome,
    RunRequest,
};
use crate::limits::{Limits, MemoryLimiter};
use crate::linker::{RunState, add_to_linker, add_wasi_to_linker};
use crate::workspace::Workspace;

/// One event from a run, tagged with the path of the agent that emitted it
/// (`root`, or `root/child-2` for a subagent).
#[derive(Clone, Debug)]
pub struct TaggedEvent {
    pub path: String,
    pub event: Event,
}

/// Asynchronous stream of agent events.
#[derive(Clone)]
pub struct EventStream {
    receiver: Arc<Mutex<EventReceiver>>,
}

impl EventStream {
    pub async fn next(&mut self) -> Option<TaggedEvent> {
        self.receiver.lock().await.recv().await
    }

    pub async fn recv(&mut self) -> Option<TaggedEvent> {
        self.receiver.lock().await.recv().await
    }
}

/// Events buffered for `RunHandle::events()` before the newest are dropped.
///
/// The guest's `emit` must never block or trap on an embedder that does not read,
/// so a full queue drops the event instead. The external `EventSink` still receives it.
const EVENT_QUEUE_CAPACITY: usize = 256;

/// Payload bytes buffered for `RunHandle::events()` across all queued events.
///
/// Event payloads are guest-sized strings, so the count bound alone would still let
/// queued events hold far more host memory than the guest's own limit suggests.
const EVENT_QUEUE_MAX_BYTES: usize = 4 * 1024 * 1024;

/// Bytes an event occupies in the forwarding queue, used against `EVENT_QUEUE_MAX_BYTES`.
fn content_block_bytes(block: &crate::hooks::ContentBlock) -> usize {
    match block {
        crate::hooks::ContentBlock::Text(s) => s.len(),
        crate::hooks::ContentBlock::Image(i) => i.mime_type.len() + i.data_base64.len(),
        crate::hooks::ContentBlock::ImageRef(r) => r.mime_type.len() + r.sha256.len() + 8,
        crate::hooks::ContentBlock::Audio(a) => a.mime_type.len() + a.data_base64.len(),
        crate::hooks::ContentBlock::ResourceLink(r) => {
            r.uri.len()
                + r.name.as_deref().map_or(0, str::len)
                + r.mime_type.as_deref().map_or(0, str::len)
                + r.description.as_deref().map_or(0, str::len)
        }
    }
}

fn event_payload_bytes(event: &Event) -> usize {
    match event {
        Event::Text(t) | Event::Reasoning(t) => t.msg.len() + t.text.len(),
        Event::ToolCall(c) => c.id.len() + c.name.len() + c.args_json.len(),
        Event::ToolResult(r) => {
            r.id.len() + r.output.len() + r.blocks.iter().map(content_block_bytes).sum::<usize>()
        }
        Event::Plan(p) => p.len(),
        Event::Usage(_) => 0,
        Event::Delta(d) => d.msg.len() + d.text.len(),
        Event::Checkpoint(bytes) => bytes.len(),
    }
}

struct EventReceiver {
    rx: mpsc::Receiver<TaggedEvent>,
    bytes: Arc<Semaphore>,
}

impl EventReceiver {
    async fn recv(&mut self) -> Option<TaggedEvent> {
        let tagged = self.rx.recv().await?;
        self.release(&tagged.event);
        Some(tagged)
    }

    fn release(&self, event: &Event) {
        self.bytes.add_permits(event_payload_bytes(event));
    }
}

struct ForwardingEventSink {
    tx: mpsc::Sender<TaggedEvent>,
    bytes: Arc<Semaphore>,
    external: Arc<dyn EventSink>,
}

#[async_trait::async_trait]
impl EventSink for ForwardingEventSink {
    fn model_usage_missing(&self, path: &str) {
        self.external.model_usage_missing(path);
    }

    fn estimate_cost(&self, usage: crate::hooks::Usage, writes: Option<u64>) -> Option<f64> {
        self.external.estimate_cost(usage, writes)
    }

    fn model_usage_with_cache(&self, path: &str, usage: crate::hooks::Usage, writes: Option<u64>) {
        self.external.model_usage_with_cache(path, usage, writes);
    }

    fn model_usage(&self, path: &str, usage: crate::hooks::Usage) {
        self.external.model_usage(path, usage);
    }

    async fn emit(&self, path: &str, event: Event) {
        let size = event_payload_bytes(&event);
        let tagged = TaggedEvent {
            path: path.to_string(),
            event: event.clone(),
        };
        if let Ok(permits) = u32::try_from(size)
            && let Ok(permit) = self.bytes.clone().try_acquire_many_owned(permits)
            && self.tx.try_send(tagged).is_ok()
        {
            permit.forget();
        }
        self.external.emit(path, event).await;
    }
}

fn event_channel(external: Arc<dyn EventSink>) -> (Arc<ForwardingEventSink>, EventReceiver) {
    let (tx, rx) = mpsc::channel(EVENT_QUEUE_CAPACITY);
    let bytes = Arc::new(Semaphore::new(EVENT_QUEUE_MAX_BYTES));
    (
        Arc::new(ForwardingEventSink {
            tx,
            bytes: bytes.clone(),
            external,
        }),
        EventReceiver { rx, bytes },
    )
}

struct CombinedControlSource {
    rx: Arc<Mutex<mpsc::UnboundedReceiver<Control>>>,
    external: Option<Arc<dyn ControlSource>>,
    requeued: std::sync::Mutex<HashMap<Option<JobIdentity>, VecDeque<Control>>>,
}

impl CombinedControlSource {
    fn drain_requeued(&self, job: &Option<JobIdentity>) -> Vec<Control> {
        let mut guard = self
            .requeued
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .remove(job)
            .map(|q| q.into_iter().collect())
            .unwrap_or_default()
    }
}

#[async_trait::async_trait]
impl ControlSource for CombinedControlSource {
    async fn poll(&self) -> Vec<Control> {
        let mut items = self.drain_requeued(&None);
        if let Some(ext) = &self.external {
            items.extend(ext.poll().await);
        }
        let mut rx = self.rx.lock().await;
        while let Ok(msg) = rx.try_recv() {
            items.push(msg);
        }
        items
    }

    async fn poll_for_job(&self, job: Option<JobIdentity>) -> Vec<Control> {
        let Some(job) = job else {
            return self.poll().await;
        };
        let mut items = self.drain_requeued(&Some(job.clone()));
        if let Some(external) = &self.external {
            items.extend(external.poll_for_job(Some(job)).await);
        }
        items
    }

    fn requeue_for_job(&self, job: Option<JobIdentity>, controls: Vec<Control>) -> bool {
        if controls.is_empty() {
            return true;
        }
        let mut guard = self
            .requeued
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.entry(job).or_default().extend(controls);
        true
    }
}

/// Race a run's whole execution against its hard-kill signal and absolute deadline.
///
/// The epoch callback only fires while Wasm executes, so a host import that is
/// awaiting a stalled provider never reaches it. Dropping `execution` here drops
/// any pending host future together with the Store that owns it.
async fn guard_execution<F, T>(
    execution: F,
    mut kill: watch::Receiver<bool>,
    deadline: tokio::time::Instant,
) -> anyhow::Result<T>
where
    F: Future<Output = anyhow::Result<T>>,
{
    tokio::select! {
        biased;
        _ = kill.wait_for(|value| *value) => anyhow::bail!("run canceled"),
        _ = tokio::time::sleep_until(deadline) => anyhow::bail!("epoch deadline exceeded"),
        result = execution => result,
    }
}

/// A handle to an active or completed agent run.
pub struct RunHandle {
    control_tx: mpsc::UnboundedSender<Control>,
    control_rx: Arc<Mutex<mpsc::UnboundedReceiver<Control>>>,
    event_rx: Arc<Mutex<EventReceiver>>,
    cancel_flag: Arc<AtomicBool>,
    cancel_called: Arc<AtomicBool>,
    /// `deadline_ms` handed to each child this run spawned, in spawn order.
    child_deadlines: Arc<std::sync::Mutex<Vec<u64>>>,
    finished: Arc<AtomicBool>,
    grace_period: Duration,
    /// Wakes the grace timer once the run has finished, so a cancel that landed
    /// in time does not kill the store afterwards.
    cancel_notify: Arc<Notify>,
    /// Wakes a blocked subagent wait when this run is canceled.
    run_cancel: Arc<Notify>,
    kill_tx: watch::Sender<bool>,
    join_handle: Option<tokio::task::JoinHandle<anyhow::Result<Outcome>>>,
    runtime: tokio::runtime::Handle,
}

impl RunHandle {
    /// Return an async stream of events emitted by the agent.
    pub fn events(&self) -> EventStream {
        EventStream {
            receiver: self.event_rx.clone(),
        }
    }

    /// Wait for this run's execution and foreground cleanup to finish.
    /// Unlike event-stream closure, this does not wait for detached session
    /// jobs that retain an event sink. The outcome remains available to `join`.
    pub async fn finished(&self) {
        loop {
            let notified = self.cancel_notify.notified();
            tokio::pin!(notified);
            // Register before checking: notify_waiters does not retain a
            // permit for a future that has not subscribed yet.
            notified.as_mut().enable();
            if self.finished.load(Ordering::Acquire) {
                return;
            }
            notified.await;
        }
    }

    /// `deadline_ms` handed to each child this run spawned, in spawn order.
    pub fn child_deadlines(&self) -> Vec<u64> {
        self.child_deadlines
            .lock()
            .expect("child deadlines")
            .clone()
    }

    /// Steer the agent with new instruction.
    pub fn steer(&self, msg: impl Into<String>) {
        let _ = self.control_tx.send(Control::Steer(msg.into()));
    }

    /// Approve or deny a pending tool call.
    pub fn approve(&self, id: impl Into<String>, approved: bool) {
        let _ = self.control_tx.send(Control::Approval(ApprovalPayload {
            id: id.into(),
            approved,
        }));
    }

    /// Request cooperative cancellation. If the run does not stop within the grace period,
    /// it is killed: its store traps at the next epoch check, and any host call still
    /// pending is dropped. Repeated calls have no further effect.
    ///
    /// Callable from any thread: the grace timer runs on the runtime that started the run.
    pub fn cancel(&self, reason: impl Into<String>) {
        if self.finished.load(Ordering::Relaxed) {
            return;
        }
        if self.cancel_called.swap(true, Ordering::SeqCst) {
            return;
        }
        let _ = self.control_tx.send(Control::Cancel(reason.into()));
        self.run_cancel.notify_waiters();

        let cancel_flag = self.cancel_flag.clone();
        let kill_tx = self.kill_tx.clone();
        let grace_period = self.grace_period;
        let cancel_notify = self.cancel_notify.clone();
        let finished = self.finished.clone();

        self.runtime.spawn(async move {
            tokio::select! {
                _ = tokio::time::sleep(grace_period) => {
                    if !finished.load(Ordering::Relaxed) {
                        cancel_flag.store(true, Ordering::Relaxed);
                        kill_tx.send_replace(true);
                    }
                }
                _ = cancel_notify.notified() => {}
            }
        });
    }

    /// Set a custom cancellation grace period (default 2 seconds).
    pub fn set_grace_period(&mut self, grace_period: Duration) {
        self.grace_period = grace_period;
    }

    /// Wait for the agent run to complete and return its outcome.
    pub async fn join(mut self) -> anyhow::Result<Outcome> {
        let handle = self
            .join_handle
            .take()
            .ok_or_else(|| anyhow::anyhow!("agent run already joined"))?;
        let res = handle.await?;
        self.finished.store(true, Ordering::Relaxed);
        self.cancel_notify.notify_waiters();
        res
    }
}

#[async_trait::async_trait]
impl ControlSource for RunHandle {
    async fn poll(&self) -> Vec<Control> {
        let mut rx = self.control_rx.lock().await;
        let mut items = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            items.push(msg);
        }
        items
    }
}

pub(crate) struct AgentStoreState {
    ctx: WasiCtx,
    table: ResourceTable,
    limiter: MemoryLimiter,
    run_state: Arc<RunState>,
}

impl WasiView for AgentStoreState {
    fn ctx(&mut self) -> WasiCtxView<'_> {
        WasiCtxView {
            ctx: &mut self.ctx,
            table: &mut self.table,
        }
    }
}

/// Everything one agent execution needs beyond its engine and component.
pub(crate) struct AgentExecution {
    pub workspace: Workspace,
    pub skills_dir: Option<PathBuf>,
    pub run_state: Arc<RunState>,
    pub limits: Limits,
    pub request: RunRequest,
    pub deadline_at: std::time::Instant,
    pub cancel_flag: Arc<AtomicBool>,
}

/// Run one agent component in a fresh store until it returns or the deadline
/// passes. Root runs and subagent children share this path, so both get the same
/// isolation, limits and cancel behavior.
pub(crate) async fn execute_agent(
    engine: &wasmtime::Engine,
    component: &Component,
    execution: AgentExecution,
) -> anyhow::Result<Outcome> {
    let AgentExecution {
        workspace,
        skills_dir,
        run_state,
        limits,
        request,
        deadline_at,
        cancel_flag,
    } = execution;
    // A child spawned without a named agent executes exactly this component.
    let _ = run_state.agent_component.set(component.clone());

    let mut linker = Linker::<AgentStoreState>::new(engine);
    add_wasi_to_linker(&mut linker)?;
    add_to_linker(&mut linker, |s| s.run_state.clone())?;

    let mut builder = WasiCtxBuilder::new();
    let effective_skills = skills_dir.as_deref().or_else(|| workspace.skills_dir());
    let effective_ws = workspace
        .clone()
        .with_skills_dir(effective_skills.map(std::path::Path::to_path_buf));
    effective_ws.apply_to_wasi(&mut builder)?;
    builder.envs(&run_state.agent_env);
    let wasi_ctx = builder.build();

    let limiter =
        MemoryLimiter::with_limit_and_budget(limits.memory_bytes, run_state.memory_budget.clone());
    let state = AgentStoreState {
        ctx: wasi_ctx,
        table: ResourceTable::new(),
        limiter,
        run_state,
    };

    let mut store = Store::new(engine, state);
    store.limiter(|s| &mut s.limiter);
    store.set_epoch_deadline(1);
    store.epoch_deadline_callback(move |_ctx| {
        if cancel_flag.load(Ordering::Relaxed) {
            return Err(wasmtime::Error::msg("run canceled"));
        }
        if std::time::Instant::now() >= deadline_at {
            return Err(wasmtime::Error::msg("epoch deadline exceeded"));
        }
        Ok(UpdateDeadline::YieldCustom(
            1,
            Box::pin(tokio::task::yield_now()),
        ))
    });

    let instance = linker.instantiate_async(&mut store, component).await?;
    let agent = bindings::Agent::new(&mut store, &instance)?;
    let run_res = agent
        .molecule_agent_run()
        .call_run(&mut store, &request)
        .await?;
    match run_res {
        Ok(outcome) => Ok(outcome),
        Err(err_msg) => anyhow::bail!("agent error: {err_msg}"),
    }
}

/// Molecule host runtime embedding wasmtime.
pub struct Host {
    config: HostConfig,
}

impl Host {
    pub fn new(config: HostConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &HostConfig {
        &self.config
    }

    fn effective_control(&self, control: Option<Arc<dyn ControlSource>>) -> Arc<dyn ControlSource> {
        control.unwrap_or_else(|| self.config.control_source.clone())
    }

    /// Run an agent component in a fresh store with configured limits and isolation.
    pub fn run_agent(
        &self,
        component_bytes: &[u8],
        workspace: Workspace,
        request: RunRequest,
    ) -> RunHandle {
        self.run_agent_with_control(component_bytes, workspace, request, None)
    }

    /// Run an agent component with an embedder-supplied control source.
    pub fn run_agent_with_control(
        &self,
        component_bytes: &[u8],
        workspace: Workspace,
        mut request: RunRequest,
        control: impl Into<Option<Arc<dyn ControlSource>>>,
    ) -> RunHandle {
        let control = Some(self.effective_control(control.into()));
        let engine = self.config.registry.engine().clone();
        let limits = self.config.limits;
        let cached_component = self
            .config
            .registry
            .cached_component_for_bytes(component_bytes);
        let uncached_bytes = cached_component.is_none().then(|| component_bytes.to_vec());
        let skills_dir = self.config.skills_dir.clone();

        let (control_tx, control_rx) = mpsc::unbounded_channel();
        let control_rx = Arc::new(Mutex::new(control_rx));
        let cancel_notify = Arc::new(Notify::new());
        let run_cancel = Arc::new(Notify::new());
        let cancel_called = Arc::new(AtomicBool::new(false));

        let combined_control = Arc::new(CombinedControlSource {
            rx: control_rx.clone(),
            external: control,
            requeued: std::sync::Mutex::new(HashMap::new()),
        });

        let (event_sink, event_rx) = event_channel(self.config.event_sink.clone());

        // The host epoch bounds the root store and its kill timer. The
        // request's deadline_ms is the budget a child inherits (and the
        // guest's own loop budget), not a second cap on the root store:
        // capping both at the same instant kills the parent while the child
        // it is waiting for is still compiling.
        let deadline_at = std::time::Instant::now() + limits.epoch_deadline;
        let budget_deadline_at = std::time::Instant::now()
            + limits
                .epoch_deadline
                .min(Duration::from_millis(request.config.limits.deadline_ms));
        let effective_shell = self.config.shell_enabled && request.config.shell_enabled;
        request.config.shell_enabled = effective_shell;
        let workspace = if self.config.tool_provider.is_some() {
            workspace.clone().with_remote_skills().unwrap_or_else(|error| {
                tracing::warn!(error = %format_args!("{error:#}"), "remote materialization unavailable");
                workspace
            })
        } else {
            workspace
        };
        let workspace = workspace.clone().with_scratch_tmp().unwrap_or_else(|error| {
            tracing::warn!(error = %format_args!("{error:#}"), "isolated /tmp scratch unavailable");
            workspace
        });
        let mut run_state = RunState::from_config(&self.config, workspace.clone(), "root");
        run_state.shell_enabled = effective_shell;
        run_state.deadline_at = budget_deadline_at;
        run_state.agent_config = Some(request.config.clone());
        run_state.depth_remaining = self
            .config
            .spawn_policy
            .max_depth
            .min(request.config.limits.spawn_depth_remaining);
        run_state.run_cancel = run_cancel.clone();
        run_state.cancel_called = cancel_called.clone();
        run_state.control_source = combined_control;
        run_state.event_sink = event_sink;
        let run_state_child_deadlines = run_state.child_deadlines.clone();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        run_state.cancel_flag = cancel_flag.clone();
        let run_state = Arc::new(run_state);
        let finished = Arc::new(AtomicBool::new(false));
        let (kill_tx, kill_rx) = watch::channel(false);
        let kill_tx_for_task = kill_tx.clone();
        let finished_inner = finished.clone();
        let cancel_notify_inner = cancel_notify.clone();
        let engine_for_task = engine.clone();
        let kill_deadline = tokio::time::Instant::from_std(deadline_at);
        let cleanup_state = run_state.clone();
        let cancel_flag_store = cancel_flag.clone();
        let join_handle = tokio::spawn(
            async move {
                let _kill_sender = kill_tx_for_task;
                let execution = async {
                    let component = match cached_component {
                        Some(c) => c,
                        None => {
                            let bytes = uncached_bytes.expect("uncached component bytes");
                            let registry = run_state.registry.clone();
                            tokio::task::spawn_blocking(move || {
                                registry.component_from_bytes(&bytes)
                            })
                            .await??
                        }
                    };
                    execute_agent(
                        &engine_for_task,
                        &component,
                        AgentExecution {
                            workspace,
                            skills_dir,
                            run_state,
                            limits,
                            request,
                            deadline_at,
                            cancel_flag: cancel_flag_store,
                        },
                    )
                    .await
                };
                let res = guard_execution(execution, kill_rx, kill_deadline)
                    .await
                    .map(|mut outcome| {
                        outcome.usage = cleanup_state.metered_usage();
                        outcome
                    });

                let status = res
                    .as_ref()
                    .map(|out| format!("{:?}", out.status))
                    .unwrap_or_else(|_| "error".to_owned());
                tracing::Span::current().record("molecule.outcome", status.as_str());
                cleanup_state.shutdown_children().await;
                finished_inner.store(true, Ordering::Release);
                cancel_notify_inner.notify_waiters();
                res
            }
            .instrument(tracing::info_span!(
                "gen_ai.agent",
                gen_ai.operation.name = "invoke_agent",
                molecule.agent.path = "root",
                molecule.outcome = tracing::field::Empty
            ))
            .with_current_subscriber(),
        );

        RunHandle {
            control_tx,
            control_rx,
            event_rx: Arc::new(Mutex::new(event_rx)),
            cancel_flag,
            cancel_called,
            child_deadlines: run_state_child_deadlines,
            finished,
            grace_period: Duration::from_secs(2),
            cancel_notify,
            run_cancel,
            kill_tx,
            join_handle: Some(join_handle),
            runtime: tokio::runtime::Handle::current(),
        }
    }
}

/// Helper function to run an agent with an external control source.
pub fn run_agent_with_control(
    host: &Host,
    component_bytes: &[u8],
    workspace: Workspace,
    request: RunRequest,
    control: Arc<dyn ControlSource>,
) -> RunHandle {
    host.run_agent_with_control(component_bytes, workspace, request, Some(control))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hooks::NoopEventSink;
    use crate::hooks::{ApprovalPayload, Control, ControlSource, HostConfig, ToolProvider};
    use crate::registry::Registry;
    use crate::workspace::WorkspaceMode;
    use std::sync::atomic::AtomicUsize;
    use tokio::sync::Mutex;

    #[tokio::test]
    async fn test_finished_does_not_wait_for_retained_event_sink() {
        let (_retained_sink, receiver) = event_channel(Arc::new(NoopEventSink));
        let (control_tx, control_rx) = mpsc::unbounded_channel();
        let (kill_tx, _kill_rx) = watch::channel(false);
        let handle = RunHandle {
            control_tx,
            control_rx: Arc::new(Mutex::new(control_rx)),
            event_rx: Arc::new(Mutex::new(receiver)),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            cancel_called: Arc::new(AtomicBool::new(false)),
            child_deadlines: Arc::new(std::sync::Mutex::new(Vec::new())),
            finished: Arc::new(AtomicBool::new(false)),
            grace_period: Duration::from_secs(2),
            cancel_notify: Arc::new(Notify::new()),
            run_cancel: Arc::new(Notify::new()),
            kill_tx,
            join_handle: None,
            runtime: tokio::runtime::Handle::current(),
        };
        let mut events = handle.events();
        assert!(
            tokio::time::timeout(Duration::from_millis(1), handle.finished())
                .await
                .is_err()
        );
        let completion = handle.finished();
        tokio::pin!(completion);
        tokio::select! {
            _ = &mut completion => panic!("unfinished run reported completion"),
            _ = tokio::task::yield_now() => {}
        }
        handle.finished.store(true, Ordering::Release);
        handle.cancel_notify.notify_waiters();
        tokio::time::timeout(Duration::from_secs(1), &mut completion)
            .await
            .expect("completion wakes an already subscribed waiter");
        tokio::time::timeout(Duration::from_secs(1), handle.finished())
            .await
            .expect("completion before subscription is remembered");
        assert!(
            tokio::time::timeout(Duration::from_millis(1), events.recv())
                .await
                .is_err()
        );
    }

    struct DropSentinel(Arc<AtomicUsize>);

    impl Drop for DropSentinel {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    struct StalledToolProvider {
        entered: Arc<Notify>,
        dropped: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl crate::hooks::ToolProvider for StalledToolProvider {
        async fn list(&self) -> anyhow::Result<Vec<crate::hooks::ToolSpec>> {
            let _sentinel = DropSentinel(self.dropped.clone());
            self.entered.notify_one();
            std::future::pending().await
        }

        async fn invoke(&self, _name: String, _args_json: String) -> anyhow::Result<String> {
            anyhow::bail!("not used")
        }
    }

    fn stalled_provider_call() -> (Arc<StalledToolProvider>, Arc<Notify>, Arc<AtomicUsize>) {
        let entered = Arc::new(Notify::new());
        let dropped = Arc::new(AtomicUsize::new(0));
        let provider = Arc::new(StalledToolProvider {
            entered: entered.clone(),
            dropped: dropped.clone(),
        });
        (provider, entered, dropped)
    }

    fn assert_control_sequence(actual: &[Control], expected: &[Control]) {
        assert_eq!(actual.len(), expected.len(), "control count: {actual:?}");
        for (got, want) in actual.iter().zip(expected) {
            match (got, want) {
                (Control::Steer(a), Control::Steer(b)) => assert_eq!(a, b),
                (Control::Cancel(a), Control::Cancel(b)) => assert_eq!(a, b),
                (Control::Approval(a), Control::Approval(b)) => {
                    assert_eq!((&a.id, a.approved), (&b.id, b.approved));
                }
                _ => panic!("unexpected control: got {got:?}, want {want:?}"),
            }
        }
    }

    struct FixedControlSource(Vec<Control>);

    #[async_trait::async_trait]
    impl ControlSource for FixedControlSource {
        async fn poll(&self) -> Vec<Control> {
            self.0.clone()
        }
    }

    fn empty_registry() -> Registry {
        let dir = tempfile::tempdir().expect("tempdir");
        Registry::load(dir.path()).expect("load empty registry")
    }

    fn combined_for(
        host: &Host,
        control: Option<Arc<dyn ControlSource>>,
        rx: Arc<Mutex<mpsc::UnboundedReceiver<Control>>>,
    ) -> CombinedControlSource {
        CombinedControlSource {
            rx,
            external: Some(host.effective_control(control)),
            requeued: std::sync::Mutex::new(HashMap::new()),
        }
    }

    #[tokio::test]
    async fn test_combined_control_keeps_job_approvals_and_root_queue_separate() {
        struct AddressedControl {
            queues: Mutex<std::collections::BTreeMap<String, Vec<Control>>>,
        }
        #[async_trait::async_trait]
        impl ControlSource for AddressedControl {
            async fn poll(&self) -> Vec<Control> {
                self.queues.lock().await.remove("root").unwrap_or_default()
            }
            async fn poll_for_job(&self, job: Option<JobIdentity>) -> Vec<Control> {
                let Some(job) = job else {
                    return self.poll().await;
                };
                assert_eq!(job.generation, "generation");
                self.queues
                    .lock()
                    .await
                    .remove(&job.native_id)
                    .unwrap_or_default()
            }
        }
        let approval = |id: &str| {
            Control::Approval(ApprovalPayload {
                id: id.into(),
                approved: true,
            })
        };
        let external = Arc::new(AddressedControl {
            queues: Mutex::new(std::collections::BTreeMap::from([
                ("child-a".into(), vec![approval("approval-a")]),
                ("child-b".into(), vec![approval("approval-b")]),
                ("root".into(), vec![approval("external-root")]),
            ])),
        });
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(approval("internal-root"))
            .expect("queue root approval");
        let combined = CombinedControlSource {
            rx: Arc::new(Mutex::new(rx)),
            external: Some(external),
            requeued: std::sync::Mutex::new(HashMap::new()),
        };
        for (native_id, approval_id) in [("child-a", "approval-a"), ("child-b", "approval-b")] {
            let job = JobIdentity {
                generation: "generation".into(),
                native_id: native_id.into(),
            };
            assert_control_sequence(
                &combined.poll_for_job(Some(job.clone())).await,
                &[approval(approval_id)],
            );
            assert!(combined.poll_for_job(Some(job)).await.is_empty());
        }
        assert_control_sequence(
            &combined.poll_for_job(None).await,
            &[approval("external-root"), approval("internal-root")],
        );
        assert!(combined.poll().await.is_empty());
        let isolated = CombinedControlSource {
            rx: combined.rx.clone(),
            external: None,
            requeued: std::sync::Mutex::new(HashMap::new()),
        };
        tx.send(approval("root-only"))
            .expect("queue root-only approval");
        assert!(
            isolated
                .poll_for_job(Some(JobIdentity {
                    generation: "generation".into(),
                    native_id: "child-a".into(),
                }))
                .await
                .is_empty()
        );
        assert_control_sequence(&isolated.poll_for_job(None).await, &[approval("root-only")]);
    }

    #[tokio::test]
    async fn test_configured_control_source_is_polled_without_override() {
        let configured: Vec<Control> = vec![
            Control::Steer("configured steer".to_string()),
            Control::Approval(ApprovalPayload {
                id: "tool-1".to_string(),
                approved: true,
            }),
            Control::Cancel("configured cancel".to_string()),
        ];
        let host = Host::new(
            HostConfig::new(empty_registry())
                .control_source(Arc::new(FixedControlSource(configured.clone()))),
        );
        let (internal_tx, internal_rx) = mpsc::unbounded_channel();
        internal_tx
            .send(Control::Steer("internal steer".to_string()))
            .expect("queue internal control");
        let combined = combined_for(&host, None, Arc::new(Mutex::new(internal_rx)));

        let polled = combined.poll().await;

        let mut expected = configured;
        expected.push(Control::Steer("internal steer".to_string()));
        assert_control_sequence(&polled, &expected);
    }

    #[tokio::test]
    async fn test_explicit_control_source_overrides_configured_source() {
        let explicit = vec![Control::Steer("explicit steer".to_string())];
        let host = Host::new(HostConfig::new(empty_registry()).control_source(Arc::new(
            FixedControlSource(vec![Control::Cancel("configured cancel".to_string())]),
        )));
        let (internal_tx, internal_rx) = mpsc::unbounded_channel();
        internal_tx
            .send(Control::Steer("internal steer".to_string()))
            .expect("queue internal control");
        let combined = combined_for(
            &host,
            Some(Arc::new(FixedControlSource(explicit.clone()))),
            Arc::new(Mutex::new(internal_rx)),
        );

        let polled = combined.poll().await;

        let mut expected = explicit;
        expected.push(Control::Steer("internal steer".to_string()));
        assert_control_sequence(&polled, &expected);
    }

    #[tokio::test]
    async fn test_unconsumed_events_are_bounded_and_still_reach_sink() {
        struct CountingSink(Arc<AtomicUsize>);

        #[async_trait::async_trait]
        impl EventSink for CountingSink {
            async fn emit(&self, _path: &str, _event: Event) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let external_count = Arc::new(AtomicUsize::new(0));
        let (sink, mut rx) = event_channel(Arc::new(CountingSink(external_count.clone())));
        let temp_ws = tempfile::tempdir().expect("tempdir");
        let mut run_state = RunState::new(
            Workspace::new(temp_ws.path().to_path_buf(), WorkspaceMode::ReadWrite),
            empty_registry(),
            crate::limits::Limits::default(),
            "root",
        );
        run_state.event_sink = sink;
        let mut state = Arc::new(run_state);

        let emitted = EVENT_QUEUE_CAPACITY * 4;
        for _ in 0..emitted {
            bindings::molecule::agent::events::Host::emit(&mut state, Event::Plan(String::new()))
                .await;
        }

        assert_eq!(
            external_count.load(Ordering::SeqCst),
            emitted,
            "external sink must receive every event"
        );
        let queued = drain_queued(&mut rx).await.len();
        assert!(
            queued <= EVENT_QUEUE_CAPACITY,
            "unread events must stay bounded: queued {queued} of {emitted}"
        );
    }

    #[tokio::test]
    async fn test_unconsumed_event_payload_bytes_are_bounded() {
        let (sink, mut rx) = event_channel(Arc::new(NoopEventSink));
        let mut run_state = RunState::new(
            Workspace::new(
                tempfile::tempdir().expect("tempdir").path().to_path_buf(),
                WorkspaceMode::ReadWrite,
            ),
            empty_registry(),
            crate::limits::Limits::default(),
            "root",
        );
        run_state.event_sink = sink;
        let mut state = Arc::new(run_state);

        let payload = "x".repeat(1024 * 1024);
        for _ in 0..64 {
            bindings::molecule::agent::events::Host::emit(&mut state, Event::Plan(payload.clone()))
                .await;
        }

        let queued_bytes: usize = drain_queued(&mut rx)
            .await
            .iter()
            .map(event_payload_bytes)
            .sum();
        assert!(
            queued_bytes <= EVENT_QUEUE_MAX_BYTES,
            "unread event payload must stay bounded: queued {queued_bytes} bytes"
        );

        // Receiving releases payload budget, so a consumer that keeps up keeps receiving.
        let next = Event::Plan("y".repeat(1024 * 1024));
        bindings::molecule::agent::events::Host::emit(&mut state, next).await;
        let after = drain_queued(&mut rx).await;
        assert_eq!(
            after.len(),
            1,
            "budget must be restored after the reader drains"
        );
    }

    async fn drain_queued(rx: &mut EventReceiver) -> Vec<Event> {
        let mut queued = Vec::new();
        while let Ok(Some(tagged)) =
            tokio::time::timeout(Duration::from_millis(10), rx.recv()).await
        {
            queued.push(tagged.event);
        }
        queued
    }

    #[tokio::test]
    async fn test_hard_kill_drops_pending_provider_call() {
        let (provider, entered, dropped) = stalled_provider_call();
        let (kill_tx, kill_rx) = watch::channel(false);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(30);

        let call = async move {
            let _ = provider.list().await;
            anyhow::Ok(())
        };
        let guarded = tokio::spawn(guard_execution(call, kill_rx, deadline));

        tokio::time::timeout(Duration::from_millis(500), entered.notified())
            .await
            .expect("provider call must be entered before the kill");
        kill_tx.send_replace(true);

        let res = tokio::time::timeout(Duration::from_millis(500), guarded)
            .await
            .expect("guarded call must resolve after hard kill")
            .expect("guard task must not panic");
        let err = res.expect_err("hard kill must fail the run");
        assert!(format!("{err:#}").contains("run canceled"), "got: {err:#}");
        assert_eq!(
            dropped.load(Ordering::SeqCst),
            1,
            "pending provider future must be dropped"
        );
    }

    #[tokio::test]
    async fn test_deadline_drops_pending_provider_call() {
        let (provider, _entered, dropped) = stalled_provider_call();
        let (_kill_tx, kill_rx) = watch::channel(false);
        let deadline = tokio::time::Instant::now() + Duration::from_millis(30);

        let call = async move {
            let _ = provider.list().await;
            anyhow::Ok(())
        };
        let guarded = tokio::spawn(guard_execution(call, kill_rx, deadline));

        let res = tokio::time::timeout(Duration::from_millis(500), guarded)
            .await
            .expect("guarded call must resolve at its deadline")
            .expect("guard task must not panic");
        let err = res.expect_err("deadline must fail the run");
        assert!(
            format!("{err:#}").contains("epoch deadline exceeded"),
            "got: {err:#}"
        );
        assert_eq!(
            dropped.load(Ordering::SeqCst),
            1,
            "pending provider future must be dropped"
        );
    }
}
