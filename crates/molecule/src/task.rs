//! The SDK's `task` tool: parse task calls, spawn subagents, return their answers.
//!
//! The SDK never runs children itself. It defines the [`SubagentHost`] seam, and
//! the component adapter maps it onto the host's `molecule:agent/spawn` interface.
//! The ReAct loop runs several `task` calls of one turn as one concurrent group
//! through `ToolHost::invoke_group`, so a fan-out of children starts together.

use crate::react::ToolCall;

/// Whether a `task` tool is available at all: only when the run may still spawn.
/// The tool-list builder adds the spec only when this returns `Some`.
pub fn task_tool_spec(depth_remaining: u32) -> Option<(&'static str, &'static str, &'static str)> {
    task_tool_spec_with_jobs(depth_remaining, true)
}

/// The `task` tool spec, narrowed to what the runtime can actually do: without
/// session jobs the background parameter is neither described nor accepted.
pub fn task_tool_spec_with_jobs(
    depth_remaining: u32,
    has_jobs: bool,
) -> Option<(&'static str, &'static str, &'static str)> {
    (depth_remaining > 0).then_some(if has_jobs {
        (TASK, TASK_DESCRIPTION, TASK_PARAMETERS)
    } else {
        (
            TASK,
            TASK_DESCRIPTION_FOREGROUND,
            TASK_PARAMETERS_FOREGROUND,
        )
    })
}

/// The `task` tool name.
pub const TASK: &str = "task";

/// The `task` tool description.
pub const TASK_DESCRIPTION: &str = "Run a subagent with `prompt` and return only its final answer and token usage. \
Use several `task` calls in one turn to run children in parallel. \
`agent` (optional) names a registered agent to run; it defaults to this agent. \
`workspace` (optional) is `shared`, `read-only`, or `scratch`; it defaults to \
`read-only` when several tasks run in one turn and `shared` otherwise. \
`subpath` (optional) narrows the child's workspace to a directory inside it; \
a path that escapes the workspace is refused. \
`run_in_background` (optional) starts the child as a session job and returns its id; \
the child keeps running after this reply. It is refused when the runtime has no session jobs.";

/// The `task` tool parameter schema.
pub const TASK_PARAMETERS: &str = r#"{"type":"object","properties":{"description":{"type":"string"},"prompt":{"type":"string"},"agent":{"type":"string"},"workspace":{"type":"string"},"subpath":{"type":"string"},"run_in_background":{"type":"boolean"}},"required":["description","prompt"]}"#;

/// The `task` tool description when the runtime has no session jobs.
pub const TASK_DESCRIPTION_FOREGROUND: &str = "Run a subagent with `prompt` and return only its final answer and token usage. \
Use several `task` calls in one turn to run children in parallel. \
`agent` (optional) names a registered agent to run; it defaults to this agent. \
`workspace` (optional) is `shared`, `read-only`, or `scratch`; it defaults to \
`read-only` when several tasks run in one turn and `shared` otherwise. \
`subpath` (optional) narrows the child's workspace to a directory inside it; \
a path that escapes the workspace is refused.";

/// The `task` tool parameter schema without the background parameter.
pub const TASK_PARAMETERS_FOREGROUND: &str = r#"{"type":"object","properties":{"description":{"type":"string"},"prompt":{"type":"string"},"agent":{"type":"string"},"workspace":{"type":"string"},"subpath":{"type":"string"}},"required":["description","prompt"]}"#;

/// The workspace a child gets. `Shared` is the single-task default and
/// `ReadOnly` is the parallel default, chosen by `fan_out`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceKind {
    Shared,
    ReadOnly,
    Scratch,
}

impl WorkspaceKind {
    /// The workspace named by the model's `workspace` argument, `None` when
    /// absent so the caller can apply the single/parallel default.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "shared" => Ok(WorkspaceKind::Shared),
            "read-only" => Ok(WorkspaceKind::ReadOnly),
            "scratch" => Ok(WorkspaceKind::Scratch),
            other => Err(format!(
                "unknown workspace `{other}`: expected shared, read-only, or scratch"
            )),
        }
    }

    /// The workspace mode several parallel children should get, so a fan-out
    /// never shares one mutable workspace by accident. A single task shares the
    /// parent's, and an explicit `workspace` argument always wins.
    pub fn parallel_default() -> Self {
        WorkspaceKind::ReadOnly
    }
}

/// What happened to a child run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChildStatus {
    Completed,
    Canceled,
    Failed,
    /// The child did not finish: deadline, turn, or stuck-loop limits.
    Stuck,
}

/// Model usage in tokens, mirroring the WIT `usage` record.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SubagentUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

/// The result of one child run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubagentOutcome {
    /// What the child concluded, empty when it did not complete.
    pub answer: String,
    /// How the child ended.
    pub status: ChildStatus,
    /// The child's whole model usage including its own subagents.
    pub usage: SubagentUsage,
}

/// One requested child run, parsed from a `task` tool call's arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskRequest {
    /// Why the child runs; the host may surface it to the operator.
    pub description: String,
    /// The child's user message.
    pub prompt: String,
    /// The registered agent to run, or `None` for the parent's own component.
    pub agent: Option<String>,
    /// The workspace the child gets, or `None` when the model named none.
    pub workspace: Option<WorkspaceKind>,
    /// A directory inside `workspace` the child is confined to, when set.
    pub subpath: Option<String>,
    /// Start the child as a session job and return without waiting.
    pub run_in_background: bool,
}

/// Parse a `task` tool call's arguments.
pub fn parse_task_args(args_json: &str) -> Result<TaskRequest, String> {
    let value: serde_json::Value =
        serde_json::from_str(args_json).map_err(|e| format!("task arguments: {e}"))?;
    let object = value
        .as_object()
        .ok_or_else(|| "task arguments must be a JSON object".to_string())?;
    let description = object
        .get("description")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "task arguments need a `description` string".to_string())?;
    let prompt = object
        .get("prompt")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "task arguments need a `prompt` string".to_string())?;
    let agent = object
        .get("agent")
        .and_then(|v| v.as_str())
        .map(String::from);
    let workspace = match object.get("workspace") {
        None => None,
        Some(value) => {
            let name = value
                .as_str()
                .ok_or_else(|| "task `workspace` must be a string".to_string())?;
            Some(WorkspaceKind::parse(name)?)
        }
    };
    let subpath = object
        .get("subpath")
        .and_then(|v| v.as_str())
        .map(String::from);
    let run_in_background = match object.get("run_in_background") {
        None => false,
        Some(value) => value
            .as_bool()
            .ok_or_else(|| "task `run_in_background` must be a boolean".to_string())?,
    };
    Ok(TaskRequest {
        description: description.to_string(),
        prompt: prompt.to_string(),
        agent,
        workspace,
        subpath,
        run_in_background,
    })
}

/// A started child whose result is available through `wait`. Dropping it tells
/// the host the caller no longer needs the result.
pub trait ChildRun {
    /// Wait until the child run ends.
    fn wait(&mut self) -> Result<SubagentOutcome, String>;
    /// The session job id when this child was started in the background.
    fn native_id(&self) -> Option<&str> {
        None
    }
}

/// The seam between the loop and whatever starts child runs. For the WIT agent
/// this forwards to the host's `molecule:agent/spawn`; tests use fakes.
pub trait SubagentHost {
    /// Start the child run described by `request`. Spawning returns as soon as
    /// the host accepted the child; only `wait` reports the run's result, so a
    /// batch of spawns starts all children before any wait blocks.
    ///
    /// `tool_call_id` is the `task` call that asked for this child: a
    /// background child keeps it as its job origin, so the completion can be
    /// attributed to the call that launched it.
    fn spawn(
        &mut self,
        request: &TaskRequest,
        tool_call_id: &str,
    ) -> Result<Box<dyn ChildRun>, String>;
}

/// Render a child's outcome as the `task` observation the model sees: the
/// answer plus a usage line. A child that did not complete is an error
/// observation carrying whatever answer it left.
pub fn observation(outcome: &SubagentOutcome) -> (String, bool) {
    let status = match outcome.status {
        ChildStatus::Completed => String::new(),
        ChildStatus::Canceled => "canceled: ".to_string(),
        ChildStatus::Failed => "failed: ".to_string(),
        ChildStatus::Stuck => "stuck: ".to_string(),
    };
    let text = format!(
        "{status}{}(usage: {} input tokens, {} output tokens)",
        outcome.answer, outcome.usage.input_tokens, outcome.usage.output_tokens
    );
    (text, outcome.status != ChildStatus::Completed)
}

/// Run `task` calls as one concurrent group: parse every call, spawn every
/// child, and only then wait. Calls that fail to parse get their error
/// observation; the others still run.
///
/// A missing `workspace` argument resolves to the parallel default when the
/// group holds more than one child, so a fan-out never writes one shared
/// directory by accident.
pub fn fan_out(seam: &mut dyn SubagentHost, calls: &[ToolCall]) -> Vec<(String, bool)> {
    let mut results = vec![(String::new(), true); calls.len()];
    let mut parsed: Vec<(usize, TaskRequest)> = Vec::new();
    for (index, call) in calls.iter().enumerate() {
        match parse_task_args(&call.args_json) {
            Ok(mut request) => {
                if calls.len() > 1 && request.workspace.is_none() {
                    request.workspace = Some(WorkspaceKind::parallel_default());
                }
                parsed.push((index, request));
            }
            Err(e) => results[index] = (e, true),
        }
    }
    let mut children: Vec<(usize, Box<dyn ChildRun>)> = Vec::with_capacity(parsed.len());
    let mut failed: Vec<(usize, String)> = Vec::new();
    for (index, request) in &parsed {
        match seam.spawn(request, &calls[*index].id) {
            Ok(child) => children.push((*index, child)),
            Err(e) => failed.push((*index, e)),
        }
    }
    for (index, error) in failed {
        results[index] = (error, true);
    }
    for (index, mut child) in children {
        let background = parsed
            .iter()
            .any(|(i, request)| *i == index && request.run_in_background);
        if background {
            results[index] = match child.native_id() {
                Some(id) => (format!("background job {id} started"), false),
                None => (
                    "task: run_in_background is not supported by this runtime".to_string(),
                    true,
                ),
            };
            continue;
        }
        results[index] = match child.wait() {
            Ok(outcome) => observation(&outcome),
            Err(e) => (e, true),
        };
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    fn call(args_json: &str) -> ToolCall {
        ToolCall {
            id: "c1".to_string(),
            name: TASK.to_string(),
            args_json: args_json.to_string(),
        }
    }

    #[test]
    fn test_task_tool_spec_appears_only_above_zero_depth() {
        let spec = task_tool_spec(0);
        assert!(spec.is_none(), "depth 0 must not offer the task tool");
        let (name, description, parameters) =
            task_tool_spec(1).expect("depth 1 must offer the task tool");
        assert_eq!(name, "task");
        assert!(description.contains("subagent"));
        assert!(serde_json::from_str::<serde_json::Value>(parameters).is_ok());
    }

    #[test]
    fn test_task_spec_omits_background_without_session_jobs() {
        let (_, description, parameters) =
            task_tool_spec_with_jobs(1, false).expect("depth 1 must offer the task tool");
        assert!(!description.contains("run_in_background"));
        let schema: serde_json::Value =
            serde_json::from_str(parameters).expect("the foreground schema parses");
        assert!(
            schema["properties"].get("run_in_background").is_none(),
            "a runtime without session jobs must not advertise the parameter"
        );
        let (_, description, parameters) =
            task_tool_spec_with_jobs(1, true).expect("depth 1 must offer the task tool");
        assert!(description.contains("run_in_background"));
        let schema: serde_json::Value =
            serde_json::from_str(parameters).expect("the background schema parses");
        assert!(schema["properties"].get("run_in_background").is_some());
    }

    #[test]
    fn test_parse_requires_description_and_prompt() {
        assert!(parse_task_args(r#"{"prompt":"p"}"#).is_err());
        assert!(parse_task_args(r#"{"description":"d"}"#).is_err());
        assert!(parse_task_args("not json").is_err());
        assert!(parse_task_args(r#"{"description":1,"prompt":"p"}"#).is_err());
        assert!(parse_task_args("[]").is_err());
    }

    #[test]
    fn test_parse_defaults_and_workspace_names() {
        let request = parse_task_args(r#"{"description":"d","prompt":"p"}"#).unwrap();
        assert_eq!(request.agent, None);
        assert_eq!(request.workspace, None);
        assert_eq!(request.description, "d");

        let request = parse_task_args(r#"{"description":"d","prompt":"p","agent":"researcher"}"#);
        assert_eq!(request.unwrap().agent.as_deref(), Some("researcher"));
    }

    #[test]
    fn test_parse_workspace_names() {
        for (name, kind) in [
            ("shared", WorkspaceKind::Shared),
            ("read-only", WorkspaceKind::ReadOnly),
            ("scratch", WorkspaceKind::Scratch),
        ] {
            let request = parse_task_args(&format!(
                r#"{{"description":"d","prompt":"p","workspace":"{name}"}}"#
            ));
            assert_eq!(request.unwrap().workspace, Some(kind));
        }
        assert!(parse_task_args(r#"{"description":"d","prompt":"p","workspace":"root"}"#).is_err());
    }

    #[test]
    fn test_parse_carries_the_optional_subpath() {
        let request = parse_task_args(r#"{"description":"d","prompt":"p"}"#).unwrap();
        assert_eq!(request.subpath, None);
        let request =
            parse_task_args(r#"{"description":"d","prompt":"p","subpath":"crates/molecule"}"#)
                .unwrap();
        assert_eq!(request.subpath.as_deref(), Some("crates/molecule"));
    }

    #[test]
    fn test_observation_reports_answer_usage_and_error_status() {
        let (text, is_error) = observation(&SubagentOutcome {
            answer: "42".to_string(),
            status: ChildStatus::Completed,
            usage: SubagentUsage {
                input_tokens: 12,
                output_tokens: 3,
            },
        });
        assert!(!is_error);
        assert_eq!(text, "42(usage: 12 input tokens, 3 output tokens)");

        let (text, is_error) = observation(&SubagentOutcome {
            answer: String::new(),
            status: ChildStatus::Stuck,
            usage: SubagentUsage::default(),
        });
        assert!(is_error);
        assert!(text.contains("stuck:"), "got: {text}");
    }
    #[test]
    fn test_observation_preserves_full_child_answer_for_offload() {
        let answer = format!("{}middle{}tail", "a".repeat(24_000), "b".repeat(24_000));
        let (text, _) = observation(&SubagentOutcome {
            answer: answer.clone(),
            status: ChildStatus::Completed,
            usage: SubagentUsage::default(),
        });
        assert!(text.starts_with(&answer));
    }

    /// A fake seam recording the spawn/wait order the loop actually drove.
    #[derive(Default)]
    struct FakeSeam {
        events: Rc<RefCell<Vec<String>>>,
        fail_spawn: bool,
    }

    fn workspace_label(workspace: Option<WorkspaceKind>) -> &'static str {
        match workspace {
            None => "default",
            Some(WorkspaceKind::Shared) => "shared",
            Some(WorkspaceKind::ReadOnly) => "read-only",
            Some(WorkspaceKind::Scratch) => "scratch",
        }
    }

    impl SubagentHost for FakeSeam {
        fn spawn(
            &mut self,
            request: &TaskRequest,
            tool_call_id: &str,
        ) -> Result<Box<dyn ChildRun>, String> {
            self.events.borrow_mut().push(format!(
                "spawn {} {} {tool_call_id}",
                request.prompt,
                workspace_label(request.workspace)
            ));
            if self.fail_spawn {
                return Err("refused".to_string());
            }
            let events = self.events.clone();
            let id = events.borrow().len() as u64;
            Ok(Box::new(FakeChild { id, events }))
        }
    }

    struct FakeChild {
        id: u64,
        events: Rc<RefCell<Vec<String>>>,
    }

    impl ChildRun for FakeChild {
        fn wait(&mut self) -> Result<SubagentOutcome, String> {
            self.events.borrow_mut().push(format!("wait {}", self.id));
            Ok(SubagentOutcome {
                answer: format!("answer {}", self.id),
                status: ChildStatus::Completed,
                usage: SubagentUsage {
                    input_tokens: 5,
                    output_tokens: 1,
                },
            })
        }
    }

    #[test]
    fn test_fan_out_spawns_every_child_before_waiting_on_any() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut seam = FakeSeam {
            events: events.clone(),
            fail_spawn: false,
        };
        let calls = vec![
            call(r#"{"description":"d","prompt":"a","workspace":"shared"}"#),
            call(r#"{"description":"d","prompt":"b"}"#),
        ];

        let results = fan_out(&mut seam, &calls);

        assert_eq!(
            events.borrow().clone(),
            vec![
                format!("spawn a shared {}", calls[0].id),
                format!("spawn b read-only {}", calls[1].id),
                "wait 1".to_string(),
                "wait 2".to_string(),
            ],
            "all spawns precede the waits; an omitted workspace turns read-only in a fan-out"
        );
        assert!(results.iter().all(|(_, is_error)| !*is_error));
        assert!(results[0].0.contains("answer 1"));
        assert!(
            results[0]
                .0
                .contains("usage: 5 input tokens, 1 output tokens")
        );
        assert!(results[1].0.contains("answer 2"));
    }

    #[test]
    fn test_fan_out_explicit_workspace_wins_over_the_parallel_default() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut seam = FakeSeam {
            events: events.clone(),
            fail_spawn: false,
        };
        let calls = vec![
            call(r#"{"description":"d","prompt":"a","workspace":"scratch"}"#),
            call(r#"{"description":"d","prompt":"b"}"#),
        ];

        let _ = fan_out(&mut seam, &calls);

        assert_eq!(
            events.borrow()[0],
            format!("spawn a scratch {}", calls[0].id),
            "an explicit workspace argument is never overridden"
        );
        assert_eq!(
            events.borrow()[1],
            format!("spawn b read-only {}", calls[1].id)
        );
    }

    #[test]
    fn test_fan_out_keeps_bad_args_isolated_from_good_calls() {
        let mut seam = FakeSeam::default();
        let calls = vec![
            call("{broken"),
            call(r#"{"description":"d","prompt":"good"}"#),
        ];

        let results = fan_out(&mut seam, &calls);

        assert!(results[0].1, "bad arguments are an error observation");
        assert!(!results[1].1, "the other call still runs");
    }

    #[test]
    fn test_fan_out_reports_failed_spawn_per_call() {
        let mut seam = FakeSeam {
            events: Rc::new(RefCell::new(Vec::new())),
            fail_spawn: true,
        };
        let calls = vec![call(r#"{"description":"d","prompt":"a"}"#)];

        let results = fan_out(&mut seam, &calls);

        assert_eq!(results[0], ("refused".to_string(), true));
    }

    #[test]
    fn test_fan_out_of_one_child_keeps_shared_workspace() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut seam = FakeSeam {
            events: events.clone(),
            fail_spawn: false,
        };
        let calls = vec![call(r#"{"description":"d","prompt":"a"}"#)];

        let results = fan_out(&mut seam, &calls);

        assert_eq!(
            events.borrow().clone(),
            vec![
                format!("spawn a default {}", calls[0].id),
                "wait 1".to_string(),
            ],
            "a single child leaves the workspace to the host's shared default"
        );
        assert!(!results[0].1);
    }
}
