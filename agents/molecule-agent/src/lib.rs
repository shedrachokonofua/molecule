//! The stock molecule agent: a thin WIT component over the `molecule` SDK.
//!
//! The SDK owns the loop, deltas, tools and policy. This crate only adapts the
//! `molecule:*` imports to the SDK's traits. The WIT bindings exist only for
//! `wasm32`, so native builds compile this crate as an empty library and the
//! SDK's unit tests run without a component toolchain.

#[cfg(target_arch = "wasm32")]
mod component {
    wit_bindgen::generate!({
        path: "../../wit",
        world: "agent",
        generate_all,
    });

    use self::molecule::agent::control as wit_control;
    use self::molecule::agent::events;
    use self::molecule::agent::types::{
        ActionSpace, Delta as WitDelta, DeltaKind as WitDeltaKind, Event, Outcome, Request,
        Status as WitStatus, WorkspaceMode as WitWorkspaceMode,
    };
    use self::molecule::model::chat;
    use self::molecule::model::types as model_types;
    use self::molecule::policy::check as policy_check;
    use self::molecule::tools::call as tool_call;
    use ::molecule::control::{Control, ControlSource};
    use ::molecule::deltas::{Delta, DeltaKind};
    use ::molecule::react::{
        self, Bounds, EventSink, ModelClient, PolicyGate, RunConfig, RunIo, StreamPiece, ToolCall,
        ToolHost, Turn, Verdict,
    };
    use ::molecule::session::SessionState;
    use serde_json::Value;

    struct Agent;
    export!(Agent);

    impl exports::molecule::agent::run::Guest for Agent {
        fn run(req: Request) -> Result<Outcome, String> {
            let schema: Option<Value> = match &req.config.answer_schema {
                Some(text) => {
                    Some(serde_json::from_str(text).map_err(|e| format!("answer-schema: {e}"))?)
                }
                None => None,
            };
            let system = system_prompt_with_skills(&req.config.system_prompt);
            // One `molecule:tools/call.list` per run: it is a host round trip
            // (for MCP, one per server), so both the model's tool specs and the
            // embedder name set below derive from this single result.
            let embedder_specs = tool_call::list();
            let embedder: Vec<String> = embedder_specs.iter().map(|t| t.name.clone()).collect();
            let tools = tool_specs(
                req.config.action_space,
                req.config.plan,
                req.config.limits.spawn_depth_remaining,
                embedder_specs,
            );
            let fixed_overhead_tokens = fixed_overhead_tokens(&system, &tools);
            let config = RunConfig {
                bounds: Bounds {
                    max_turns: req.config.limits.max_turns,
                    deadline_ms: req.config.limits.deadline_ms,
                    context_window: req.config.limits.context_window,
                    fixed_overhead_tokens,
                },
                plan_enabled: req.config.plan,
                answer_schema: schema.as_ref(),
            };

            let mut model = WitModel { system, tools };
            let mut tools = WitTools {
                builtins: if matches!(req.config.action_space, ActionSpace::Bash) {
                    ::molecule::tools::Builtins::bash_only(
                        workspace(),
                        std::sync::Arc::new(WitHost),
                    )
                } else {
                    ::molecule::tools::Builtins::new(workspace(), std::sync::Arc::new(WitHost))
                },
                embedder,
                spawn_depth_remaining: req.config.limits.spawn_depth_remaining,
            };
            let mut policy = WitPolicy;
            let mut sink = WitSink;
            let mut clock = MonotonicClock::default();

            let stored = match &req.session {
                Some(bytes) => {
                    SessionState::decode(bytes).map_err(|e| format!("request session: {e}"))?
                }
                None => SessionState::default(),
            };
            let mut control = WitControl;
            let outcome = react::run_resumed(
                &req.input,
                stored,
                &config,
                RunIo {
                    model: &mut model,
                    tools: &mut tools,
                    policy: &mut policy,
                    sink: &mut sink,
                    control: &mut control,
                },
                &mut || clock.now_ms(),
            );
            let session = outcome.session.encode();

            Ok(Outcome {
                status: match outcome.status {
                    react::Status::Completed => WitStatus::Completed,
                    react::Status::Failed => WitStatus::Failed,
                    react::Status::Stuck => WitStatus::Stuck,
                    react::Status::Canceled => WitStatus::Canceled,
                    react::Status::MaxTurns | react::Status::Deadline => WitStatus::Stuck,
                },
                answer: outcome.answer,
                session,
                usage: model_types::Usage {
                    input_tokens: 0,
                    output_tokens: 0,
                },
            })
        }
    }

    /// Milliseconds since the run started, from the WASI monotonic clock.
    #[derive(Default)]
    struct MonotonicClock {
        start_ns: Option<u64>,
    }

    impl MonotonicClock {
        fn now_ms(&mut self) -> u64 {
            let now_ns = wasi::clocks::monotonic_clock::now();
            let start_ns = *self.start_ns.get_or_insert(now_ns);
            now_ns.saturating_sub(start_ns) / 1_000_000
        }
    }

    /// Tokens every completion spends before the history: the system prompt with
    /// its skill catalog and each tool's name, description and parameter schema.
    fn fixed_overhead_tokens(system: &str, tools: &[model_types::ToolSpec]) -> u64 {
        let tool_bytes: usize = tools
            .iter()
            .map(|t| t.name.len() + t.description.len() + t.parameters_json.len())
            .sum();
        ::molecule::compaction::estimate_bytes_as_tokens(system.len() + tool_bytes)
    }

    struct WitModel {
        system: String,
        tools: Vec<model_types::ToolSpec>,
    }

    impl ModelClient for WitModel {
        fn respond(
            &mut self,
            history: &[react::Message],
            plan: Option<&str>,
            pieces: &mut dyn FnMut(StreamPiece),
        ) -> Result<Turn, String> {
            let mut messages = vec![model_types::Message {
                role: model_types::Role::System,
                content: system_content(&self.system, plan),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            }];
            messages.extend(history.iter().map(to_wit_message));

            let stream = chat::complete(&chat::ChatRequest {
                messages,
                tools: self.tools.clone(),
                max_tokens: None,
                tool_choice: chat::ToolChoice::Auto,
            })?;
            while let Some(delta) = stream.next() {
                let kind = match delta.kind {
                    chat::DeltaKind::Text => DeltaKind::Text,
                    chat::DeltaKind::Reasoning => DeltaKind::Reasoning,
                    chat::DeltaKind::ToolArgs => DeltaKind::ToolArgs,
                };
                pieces(StreamPiece {
                    block: delta.block,
                    kind,
                    text: delta.text,
                });
            }
            let completion = stream.finish()?;
            Ok(Turn {
                text: completion.message.content,
                tool_calls: completion
                    .message
                    .tool_calls
                    .into_iter()
                    .map(|c| ToolCall {
                        id: c.id,
                        name: c.name,
                        args_json: c.args_json,
                    })
                    .collect(),
            })
        }

        fn summarize(&mut self, history: &[react::Message]) -> Result<String, String> {
            let transcript: String = history
                .iter()
                .map(|message| match message {
                    // Compaction has already rendered and bounded these fragments.
                    react::Message::User(text) => text.clone(),
                    other => {
                        ::molecule::compaction::render_summary_source(std::slice::from_ref(other))
                    }
                })
                .collect();
            let messages = vec![
                model_types::Message {
                    role: model_types::Role::System,
                    content: SUMMARY_PROMPT.to_string(),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
                model_types::Message {
                    role: model_types::Role::User,
                    content: transcript,
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
            ];

            let stream = chat::complete(&chat::ChatRequest {
                messages,
                tools: Vec::new(),
                max_tokens: Some(1024),
                tool_choice: chat::ToolChoice::None,
            })?;
            let completion = stream.finish()?;
            Ok(completion.message.content)
        }
    }

    const SUMMARY_PROMPT: &str = "Summarize the work so far in a few short paragraphs: what was asked, what was learned, what was changed, and what remains. Plain text only; do not call tools.";

    /// The configured prompt followed by the skill catalog under `/skills`, if the
    /// embedder mounted any. Only names and descriptions go in; the model reads a
    /// skill's files with its tools when a task calls for it.
    fn system_prompt_with_skills(system: &str) -> String {
        let skills = ::molecule::skills::scan(std::path::Path::new("/skills"));
        let catalog = ::molecule::skills::catalog_block(&skills);
        if catalog.is_empty() {
            system.to_string()
        } else {
            format!("{system}\n\n{catalog}")
        }
    }

    fn system_content(system: &str, plan: Option<&str>) -> String {
        match plan {
            Some(plan) => format!("{system}\n\nCurrent plan:\n{plan}"),
            None => system.to_string(),
        }
    }

    fn to_wit_message(message: &react::Message) -> model_types::Message {
        let role = match message.role() {
            react::Role::User => model_types::Role::User,
            react::Role::Assistant => model_types::Role::Assistant,
            react::Role::Tool => model_types::Role::Tool,
        };
        match message {
            react::Message::User(text) | react::Message::Nudge(text) => model_types::Message {
                role,
                content: text.clone(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            react::Message::Assistant { text, tool_calls } => model_types::Message {
                role,
                content: text.clone(),
                reasoning: None,
                tool_calls: tool_calls
                    .iter()
                    .map(|c| model_types::ToolCall {
                        id: c.id.clone(),
                        name: c.name.clone(),
                        args_json: c.args_json.clone(),
                    })
                    .collect(),
                tool_call_id: None,
            },
            react::Message::Observation {
                call_id, output, ..
            } => model_types::Message {
                role,
                content: output.clone(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: Some(call_id.clone()),
            },
        }
    }

    /// Built-in tools for the action space, plus the embedder's `molecule:tools`.
    /// Built-in tools are executed by the SDK's shell and file layer; embedder
    /// tools are forwarded to the host. `update_plan` is advertised only when the
    /// plan is enabled, since the loop refuses it otherwise.
    fn tool_specs(
        action_space: ActionSpace,
        plan_enabled: bool,
        spawn_depth_remaining: u32,
        embedder_specs: Vec<model_types::ToolSpec>,
    ) -> Vec<model_types::ToolSpec> {
        let bash_only = matches!(action_space, ActionSpace::Bash);
        let mut names = ::molecule::tools::advertised_names(bash_only, spawn_depth_remaining);
        if plan_enabled {
            names.push(::molecule::tools::UPDATE_PLAN);
        }
        let task = ::molecule::task::task_tool_spec(spawn_depth_remaining);
        let mut specs: Vec<model_types::ToolSpec> = names
            .into_iter()
            .map(|name| {
                let (description, parameters_json) = match task {
                    Some((task_name, description, parameters)) if name == task_name => {
                        (description, parameters)
                    }
                    _ => (builtin_description(name), builtin_parameters(name)),
                };
                model_types::ToolSpec {
                    name: name.to_string(),
                    description: description.to_string(),
                    parameters_json: parameters_json.to_string(),
                }
            })
            .collect();
        specs.extend(embedder_specs);
        specs
    }

    fn builtin_description(name: &str) -> &'static str {
        match name {
            "bash" => "Run a bash command in the workspace.",
            "read_file" => "Read a file in the workspace.",
            "write_file" => "Create or overwrite a file in the workspace.",
            "edit_file" => "Replace exact text in a file. The old text must match once.",
            "glob" => "List files matching a glob pattern.",
            "grep" => "Search file contents with a regular expression.",
            "update_plan" => {
                "Record the plan for the task. The latest plan is shown to you on each turn."
            }
            _ => "",
        }
    }

    fn builtin_parameters(name: &str) -> &'static str {
        match name {
            "bash" => {
                r#"{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}"#
            }
            "read_file" => {
                r#"{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}"#
            }
            "write_file" => {
                r#"{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}"#
            }
            "edit_file" => {
                r#"{"type":"object","properties":{"path":{"type":"string"},"old":{"type":"string"},"new":{"type":"string"}},"required":["path","old","new"]}"#
            }
            "glob" => {
                r#"{"type":"object","properties":{"pattern":{"type":"string"}},"required":["pattern"]}"#
            }
            "grep" => {
                r#"{"type":"object","properties":{"pattern":{"type":"string"},"path":{"type":"string"}},"required":["pattern"]}"#
            }
            "update_plan" => {
                r#"{"type":"object","properties":{"plan":{"type":"string"}},"required":["plan"]}"#
            }
            _ => "{}",
        }
    }

    /// Forwards `molecule:process` to the SDK's shell: `commands()` names become
    /// forwarding builtins, and `spawn` runs a command with its output drained.
    struct WitHost;

    impl ::molecule::bash::CommandHost for WitHost {
        fn commands(&self) -> Vec<String> {
            self::molecule::process::spawn::commands()
        }

        fn spawn<'a>(
            &'a self,
            name: &'a str,
            args: Vec<String>,
            env: Vec<(String, String)>,
            cwd: String,
            stdin: Vec<u8>,
        ) -> std::pin::Pin<
            Box<
                dyn std::future::Future<Output = Result<::molecule::bash::SpawnOutput, String>>
                    + Send
                    + 'a,
            >,
        > {
            Box::pin(async move {
                let child = self::molecule::process::spawn::spawn(
                    &self::molecule::process::spawn::SpawnRequest {
                        name: name.to_string(),
                        args,
                        env,
                        cwd,
                        stdin,
                    },
                )?;
                let mut out = ::molecule::bash::SpawnOutput::default();
                while let Some(chunk) = child.read() {
                    match chunk {
                        self::molecule::process::spawn::OutputChunk::Stdout(bytes) => {
                            out.stdout.extend(bytes)
                        }
                        self::molecule::process::spawn::OutputChunk::Stderr(bytes) => {
                            out.stderr.extend(bytes)
                        }
                    }
                }
                out.exit_code = child.wait();
                Ok(out)
            })
        }
    }

    /// Built-in tools run in the SDK; every other name is an embedder tool and
    /// goes to `molecule:tools/call`.
    struct WitTools {
        builtins: ::molecule::tools::Builtins,
        embedder: Vec<String>,
        spawn_depth_remaining: u32,
    }

    impl ToolHost for WitTools {
        /// Every name the loop may run, which is wider than the advertised set in
        /// the bash space: a `read_file` or `grep` call there is accepted too.
        fn specs(&self) -> Vec<String> {
            let mut names: Vec<String> = ::molecule::tools::accepted_names(self.bash_only())
                .iter()
                .map(|n| n.to_string())
                .collect();
            if self.spawn_depth_remaining > 0 {
                names.push(::molecule::task::TASK.to_string());
            }
            names.extend(self.embedder.iter().cloned());
            names
        }

        fn is_read_only(&self, name: &str) -> bool {
            ::molecule::tools::is_builtin_read_only(name)
        }

        fn invoke(&mut self, call: &ToolCall) -> Result<String, String> {
            if self.builtins.handles(&call.name) {
                self.builtins.invoke(&call.name, &call.args_json)
            } else {
                tool_call::invoke(&call.name, &call.args_json)
            }
        }

        fn is_fan_out(&self, name: &str) -> bool {
            name == ::molecule::task::TASK
        }

        fn invoke_group(&mut self, calls: &[ToolCall]) -> Vec<(String, bool)> {
            ::molecule::task::fan_out(&mut WitSubagents, calls)
        }
    }

    /// Starts subagents through the host's `molecule:agent/spawn`. The host runs
    /// each child in its own store, so the SDK's batch only has to spawn them all
    /// before waiting on any.
    struct WitSubagents;

    struct WitChild(self::molecule::agent::spawn::Subagent);

    impl ::molecule::task::ChildRun for WitChild {
        fn wait(&mut self) -> Result<::molecule::task::SubagentOutcome, String> {
            let outcome = self.0.wait()?;
            Ok(::molecule::task::SubagentOutcome {
                answer: outcome.answer,
                status: match outcome.status {
                    WitStatus::Completed => ::molecule::task::ChildStatus::Completed,
                    WitStatus::Canceled => ::molecule::task::ChildStatus::Canceled,
                    WitStatus::Failed => ::molecule::task::ChildStatus::Failed,
                    WitStatus::Stuck => ::molecule::task::ChildStatus::Stuck,
                },
                usage: ::molecule::task::SubagentUsage {
                    input_tokens: outcome.usage.input_tokens,
                    output_tokens: outcome.usage.output_tokens,
                },
            })
        }
    }

    impl ::molecule::task::SubagentHost for WitSubagents {
        fn spawn(
            &mut self,
            request: &::molecule::task::TaskRequest,
        ) -> Result<Box<dyn ::molecule::task::ChildRun>, String> {
            let child =
                self::molecule::agent::spawn::spawn(&self::molecule::agent::types::SpawnRequest {
                    description: request.description.clone(),
                    prompt: request.prompt.clone(),
                    agent: request.agent.clone(),
                    workspace: request.workspace.map(|kind| match kind {
                        ::molecule::task::WorkspaceKind::Shared => WitWorkspaceMode::Shared,
                        ::molecule::task::WorkspaceKind::ReadOnly => WitWorkspaceMode::ReadOnly,
                        ::molecule::task::WorkspaceKind::Scratch => WitWorkspaceMode::Scratch,
                    }),
                    subpath: request.subpath.clone(),
                })?;
            Ok(Box::new(WitChild(child)))
        }
    }

    impl WitTools {
        fn bash_only(&self) -> bool {
            self.builtins.is_bash_only()
        }
    }

    /// The run's workspace, preopened by the host as `/work`.
    fn workspace() -> ::molecule::tools::Workspace {
        ::molecule::tools::Workspace::new("/work")
    }

    struct WitPolicy;

    impl PolicyGate for WitPolicy {
        fn check(&mut self, call: &ToolCall) -> Verdict {
            let wit_call = model_types::ToolCall {
                id: call.id.clone(),
                name: call.name.clone(),
                args_json: call.args_json.clone(),
            };
            match policy_check::check(&wit_call) {
                policy_check::Verdict::Allow => Verdict::Allow,
                policy_check::Verdict::Deny(reason) => Verdict::Deny(reason),
                policy_check::Verdict::Ask(id) => Verdict::Ask(id),
            }
        }
    }

    struct WitControl;

    impl ControlSource for WitControl {
        fn poll(&mut self) -> Vec<Control> {
            wit_control::poll()
                .into_iter()
                .map(|msg| match msg {
                    wit_control::ControlMsg::Steer(text) => Control::Steer(text),
                    wit_control::ControlMsg::Approval(a) => Control::Approval {
                        id: a.id,
                        approved: a.approved,
                    },
                    wit_control::ControlMsg::Cancel(reason) => Control::Cancel(reason),
                })
                .collect()
        }
    }

    struct WitSink;

    impl EventSink for WitSink {
        fn delta(&mut self, delta: Delta) {
            events::emit(&Event::Delta(WitDelta {
                msg: delta.msg,
                block: delta.block,
                kind: match delta.kind {
                    DeltaKind::Text => WitDeltaKind::Text,
                    DeltaKind::Reasoning => WitDeltaKind::Reasoning,
                    DeltaKind::ToolArgs => WitDeltaKind::ToolArgs,
                    DeltaKind::ToolOutput => WitDeltaKind::ToolOutput,
                },
                offset: delta.offset,
                text: delta.text,
            }));
        }

        fn plan(&mut self, plan: &str) {
            events::emit(&Event::Plan(plan.to_string()));
        }

        fn text(&mut self, msg: &str, block: u32, text: &str) {
            events::emit(&Event::Text(self::molecule::agent::types::TextEvent {
                msg: msg.to_string(),
                block,
                text: text.to_string(),
            }));
        }

        fn tool_call(&mut self, call: &ToolCall) {
            events::emit(&Event::ToolCall(model_types::ToolCall {
                id: call.id.clone(),
                name: call.name.clone(),
                args_json: call.args_json.clone(),
            }));
        }

        fn tool_result(&mut self, id: &str, output: &str, is_error: bool) {
            events::emit(&Event::ToolResult(
                self::molecule::agent::types::ToolResult {
                    id: id.to_string(),
                    output: output.to_string(),
                    is_error,
                },
            ));
        }
    }
}
