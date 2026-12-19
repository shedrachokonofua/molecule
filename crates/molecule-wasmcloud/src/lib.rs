//! Molecule agent dispatch through an in-process wash-runtime host.
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, ensure};
use molecule_host::hooks::{ControlSource, HostConfig, Outcome, RunRequest};
use molecule_host::linker::RunState;
use molecule_host::workspace::Workspace;
use wash_runtime::engine::ctx::SharedCtx;
use wash_runtime::engine::dispatch::{DispatchTarget, GuestCall, GuestCallFuture};
use wash_runtime::engine::workload::{ResolvedWorkload, WorkloadItem};
use wash_runtime::plugin::{HostPlugin, WitInterfaces};
use wash_runtime::wit::{WitInterface, WitWorld};
use wasmtime::component::{Accessor, Instance};
use wasmtime_wasi::filesystem::{Descriptor, FsPerms, WasiFilesystemCtxView};
use wasmtime_wasi::p2::bindings::filesystem::preopens::Host as _;

const RUN: &str = "molecule:agent/run@0.1.0";
type Key = (String, String);

struct Binding {
    component_id: String,
    component: wasmtime::component::Component,
    target: DispatchTarget,
    active: tokio::sync::Mutex<()>,
}

pub struct MoleculePlugin {
    config: HostConfig,
    bindings: Mutex<HashMap<String, Arc<Binding>>>,
    runs: Mutex<HashMap<Key, Arc<RunState>>>,
}

impl MoleculePlugin {
    pub fn new(config: HostConfig) -> Self {
        Self {
            config,
            bindings: Mutex::default(),
            runs: Mutex::default(),
        }
    }

    /// Runs the workload's single agent. Its read-write `/work` preopen must
    /// refer to the same held directory as `workspace`.
    pub async fn run(
        &self,
        workload_id: &str,
        workspace: Workspace,
        request: RunRequest,
        control: Arc<dyn ControlSource>,
    ) -> anyhow::Result<Outcome> {
        let binding = self
            .bindings
            .lock()
            .get(workload_id)
            .cloned()
            .context("workload has no molecule agent")?;
        let _exclusive = binding.active.lock().await;
        let component_id = &binding.component_id;
        let mut state = RunState::from_config(&self.config, workspace, "root");
        state.control_source = control;
        let _ = state.agent_component.set(binding.component.clone());
        let state = Arc::new(state);
        let key = (workload_id.to_owned(), component_id.to_string());
        self.runs.lock().insert(key.clone(), state.clone());
        let _registration = Registration { plugin: self, key };
        let (reply, receiver) = tokio::sync::oneshot::channel();
        binding
            .target
            .dispatch(RunCall {
                state,
                request,
                reply,
            })
            .await?;
        receiver.await.context("agent returned no outcome")?
    }
}

struct Registration<'a> {
    plugin: &'a MoleculePlugin,
    key: Key,
}
impl Drop for Registration<'_> {
    fn drop(&mut self) {
        self.plugin.runs.lock().remove(&self.key);
    }
}

fn get(ctx: &mut SharedCtx) -> Arc<RunState> {
    let plugin = ctx.active_ctx.get_plugin::<MoleculePlugin>("molecule");
    plugin
        .runs
        .lock()
        .get(&(
            ctx.active_ctx.workload_id.to_string(),
            ctx.active_ctx.component_id.to_string(),
        ))
        .expect("molecule import outside MoleculePlugin::run")
        .clone()
}

// Inspect the actual store preopens, not manifest paths: wash-runtime holds
// directory handles, so a path replaced after deployment must not pass validation.
fn work_handle(ctx: &mut SharedCtx) -> anyhow::Result<same_file::Handle> {
    let mut view = WasiFilesystemCtxView {
        ctx: ctx.active_ctx.ctx.filesystem(),
        table: &mut ctx.table,
    };
    let directories = view.get_directories()?;
    let mut found = None;
    for (resource, name) in directories {
        let descriptor = view.table.delete(resource)?;
        if name == "/work" {
            ensure!(found.is_none(), "duplicate /work preopen");
            let Descriptor::Dir(dir) = descriptor else {
                anyhow::bail!("/work is not a directory")
            };
            ensure!(dir.perms == FsPerms::ReadWrite, "/work must be read-write");
            found = Some(same_file::Handle::from_file(dir.dir.try_clone()?)?);
        }
    }
    found.context("workload requires a read-write /work volume mount")
}

struct RunCall {
    state: Arc<RunState>,
    request: RunRequest,
    reply: tokio::sync::oneshot::Sender<anyhow::Result<Outcome>>,
}
impl GuestCall for RunCall {
    fn describe(&self) -> &str {
        "molecule:agent/run#run"
    }
    fn deadline(&self) -> std::time::Duration {
        self.state.limits.epoch_deadline
    }
    fn call<'a>(
        self: Box<Self>,
        accessor: &'a Accessor<SharedCtx>,
        instance: Instance,
    ) -> GuestCallFuture<'a> {
        Box::pin(async move {
            let function = accessor.with(|mut access| -> anyhow::Result<_> {
                let actual = work_handle(access.data_mut())?;
                let mut builder = wasmtime_wasi::WasiCtxBuilder::new();
                self.state.workspace.apply_to_wasi(&mut builder)?;
                let mut expected = SharedCtx::new(
                    wash_runtime::engine::ctx::CtxBuilder::new("validation", "validation")
                        .with_wasi_ctx(builder.build())
                        .build(),
                );
                ensure!(
                    actual == work_handle(&mut expected)?,
                    "workspace does not match workload /work mount"
                );
                let export = instance
                    .get_export(&mut access, None, RUN)
                    .context("agent run interface missing")?;
                let (_, export) = instance
                    .get_export(&mut access, Some(&export.1), "run")
                    .context("agent run function missing")?;
                Ok(
                    instance.get_typed_func::<(RunRequest,), (Result<Outcome, String>,)>(
                        &mut access,
                        export,
                    )?,
                )
            });
            let result: anyhow::Result<Outcome> = match function {
                Ok(function) => function
                    .call_concurrent(accessor, (self.request,))
                    .await?
                    .0
                    .map_err(anyhow::Error::msg),
                Err(error) => Err(error),
            };
            let failed = result.is_err();
            let _ = self.reply.send(result);
            Ok(failed.then_some("agent"))
        })
    }
}

#[async_trait::async_trait]
impl HostPlugin for MoleculePlugin {
    fn id(&self) -> &'static str {
        "molecule"
    }
    fn world(&self) -> WitWorld {
        WitWorld {
            imports: [
                "molecule:model/types,chat@0.1.0",
                "molecule:process/spawn@0.1.0",
                "molecule:policy/check@0.1.0",
                "molecule:agent/types,events,control,spawn,jobs,blobs,skill-routing@0.1.0",
                "molecule:tools/call@0.1.0",
                "molecule:workspace/remote@0.1.0",
            ]
            .into_iter()
            .map(WitInterface::from)
            .collect(),
            exports: [WitInterface::from(RUN)].into_iter().collect(),
        }
    }
    async fn on_workload_item_bind<'a>(
        &self,
        item: &mut WorkloadItem<'a>,
        _: WitInterfaces<'_>,
    ) -> anyhow::Result<()> {
        molecule_host::linker::add_to_linker::<SharedCtx>(item.linker(), get)
    }
    async fn on_workload_resolved(
        &self,
        workload: &ResolvedWorkload,
        component_id: &str,
    ) -> anyhow::Result<()> {
        let target = workload.dispatch_target(component_id, "molecule").await?;
        let component = workload
            .instantiate_pre(component_id)
            .await?
            .component()
            .clone();
        let mut bindings = self.bindings.lock();
        ensure!(
            !bindings.contains_key(workload.id()),
            "only one molecule agent per workload is supported"
        );
        bindings.insert(
            workload.id().to_owned(),
            Arc::new(Binding {
                component_id: component_id.to_owned(),
                component,
                target,
                active: tokio::sync::Mutex::new(()),
            }),
        );
        Ok(())
    }
    async fn on_workload_unbind(
        &self,
        workload_id: &str,
        _: WitInterfaces<'_>,
    ) -> anyhow::Result<()> {
        self.bindings.lock().remove(workload_id);
        Ok(())
    }
}
