use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::sync::{Mutex, Notify, mpsc};
use wasmtime::component::{Component, Linker, ResourceTable};
use wasmtime::{Store, UpdateDeadline};
use wasmtime_wasi::{WasiCtx, WasiCtxBuilder, WasiCtxView, WasiView};

use crate::bindings;
use crate::hooks::{
    ApprovalPayload, Control, ControlSource, Event, EventSink, HostConfig, Outcome, RunRequest,
};
use crate::limits::MemoryLimiter;
use crate::linker::{RunState, add_to_linker, add_wasi_to_linker};
use crate::workspace::Workspace;

/// Asynchronous stream of agent events.
#[derive(Clone)]
pub struct EventStream {
    receiver: Arc<Mutex<mpsc::UnboundedReceiver<Event>>>,
}

impl EventStream {
    pub async fn next(&mut self) -> Option<Event> {
        self.receiver.lock().await.recv().await
    }

    pub async fn recv(&mut self) -> Option<Event> {
        self.receiver.lock().await.recv().await
    }
}

struct ForwardingEventSink {
    tx: mpsc::UnboundedSender<Event>,
    external: Arc<dyn EventSink>,
}

#[async_trait::async_trait]
impl EventSink for ForwardingEventSink {
    async fn emit(&self, path: &str, event: Event) {
        let _ = self.tx.send(event.clone());
        self.external.emit(path, event).await;
    }
}

struct CombinedControlSource {
    rx: Arc<Mutex<mpsc::UnboundedReceiver<Control>>>,
    external: Option<Arc<dyn ControlSource>>,
}

#[async_trait::async_trait]
impl ControlSource for CombinedControlSource {
    async fn poll(&self) -> Vec<Control> {
        let mut items = Vec::new();
        if let Some(ext) = &self.external {
            items.extend(ext.poll().await);
        }
        let mut rx = self.rx.lock().await;
        while let Ok(msg) = rx.try_recv() {
            items.push(msg);
        }
        items
    }
}

/// A handle to an active or completed agent run.
pub struct RunHandle {
    control_tx: mpsc::UnboundedSender<Control>,
    control_rx: Arc<Mutex<mpsc::UnboundedReceiver<Control>>>,
    event_rx: Arc<Mutex<mpsc::UnboundedReceiver<Event>>>,
    cancel_flag: Arc<AtomicBool>,
    cancel_called: Arc<AtomicBool>,
    finished: Arc<AtomicBool>,
    grace_period: Duration,
    cancel_notify: Arc<Notify>,
    join_handle: Option<tokio::task::JoinHandle<anyhow::Result<Outcome>>>,
}

impl RunHandle {
    /// Return an async stream of events emitted by the agent.
    pub fn events(&self) -> EventStream {
        EventStream {
            receiver: self.event_rx.clone(),
        }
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
    /// an epoch kill terminates it.
    pub fn cancel(&self, reason: impl Into<String>) {
        if self.finished.load(Ordering::Relaxed) {
            return;
        }
        if self.cancel_called.swap(true, Ordering::SeqCst) {
            return;
        }
        let _ = self.control_tx.send(Control::Cancel(reason.into()));

        let cancel_flag = self.cancel_flag.clone();
        let grace_period = self.grace_period;
        let cancel_notify = self.cancel_notify.clone();
        let finished = self.finished.clone();

        tokio::spawn(async move {
            tokio::select! {
                _ = tokio::time::sleep(grace_period) => {
                    if !finished.load(Ordering::Relaxed) {
                        cancel_flag.store(true, Ordering::Relaxed);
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

struct AgentStoreState {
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
        request: RunRequest,
        control: impl Into<Option<Arc<dyn ControlSource>>>,
    ) -> RunHandle {
        let control = control.into();
        let engine = self.config.registry.engine().clone();
        let limits = self.config.limits;
        let component_bytes = component_bytes.to_vec();
        let skills_dir = self.config.skills_dir.clone();

        let (control_tx, control_rx) = mpsc::unbounded_channel();
        let control_rx = Arc::new(Mutex::new(control_rx));
        let (event_tx, event_rx) = mpsc::unbounded_channel();
        let cancel_notify = Arc::new(Notify::new());

        let combined_control = Arc::new(CombinedControlSource {
            rx: control_rx.clone(),
            external: control,
        });

        let event_sink = Arc::new(ForwardingEventSink {
            tx: event_tx,
            external: self.config.event_sink.clone(),
        });

        let mut run_state = RunState::from_config(&self.config, workspace.clone(), "root");
        run_state.control_source = combined_control;
        run_state.event_sink = event_sink;
        let run_state = Arc::new(run_state);

        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_called = Arc::new(AtomicBool::new(false));
        let finished = Arc::new(AtomicBool::new(false));

        let cancel_flag_store = cancel_flag.clone();
        let finished_inner = finished.clone();
        let cancel_notify_inner = cancel_notify.clone();
        let engine_for_task = engine.clone();

        let join_handle = tokio::spawn(async move {
            let res = async {
                let component = Component::from_binary(&engine_for_task, &component_bytes)?;
                let mut linker = Linker::<AgentStoreState>::new(&engine_for_task);
                add_wasi_to_linker(&mut linker)?;
                add_to_linker(&mut linker, |s| s.run_state.clone())?;

                let mut builder = WasiCtxBuilder::new();
                let effective_skills = skills_dir.as_deref().or_else(|| workspace.skills_dir());
                let effective_ws = workspace
                    .clone()
                    .with_skills_dir(effective_skills.map(std::path::Path::to_path_buf));
                effective_ws.apply_to_wasi(&mut builder)?;
                let wasi_ctx = builder.build();

                let state = AgentStoreState {
                    ctx: wasi_ctx,
                    table: ResourceTable::new(),
                    limiter: MemoryLimiter::new(limits.memory_bytes),
                    run_state,
                };

                let mut store = Store::new(&engine_for_task, state);
                store.limiter(|s| &mut s.limiter);
                let deadline_at = std::time::Instant::now() + limits.epoch_deadline;
                store.set_epoch_deadline(1);
                store.epoch_deadline_callback(move |_ctx| {
                    if cancel_flag_store.load(Ordering::Relaxed) {
                        return Err(wasmtime::Error::msg("run canceled"));
                    }
                    if std::time::Instant::now() >= deadline_at {
                        return Err(wasmtime::Error::msg("epoch deadline exceeded"));
                    }
                    Ok(UpdateDeadline::Yield(1))
                });

                let agent =
                    bindings::Agent::instantiate_async(&mut store, &component, &linker).await?;
                let run_res = agent
                    .molecule_agent_run()
                    .call_run(&mut store, &request)
                    .await?;
                match run_res {
                    Ok(outcome) => Ok(outcome),
                    Err(err_msg) => anyhow::bail!("agent error: {err_msg}"),
                }
            }
            .await;

            finished_inner.store(true, Ordering::Relaxed);
            cancel_notify_inner.notify_waiters();
            res
        });

        RunHandle {
            control_tx,
            control_rx,
            event_rx: Arc::new(Mutex::new(event_rx)),
            cancel_flag,
            cancel_called,
            finished,
            grace_period: Duration::from_secs(2),
            cancel_notify,
            join_handle: Some(join_handle),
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
