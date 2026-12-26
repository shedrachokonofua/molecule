//! The ReAct loop: model call, then tool calls, then observations, until the
//! model answers, a limit is hit, or the run is stuck.
//!
//! The loop talks to three internal traits — [`ModelClient`], [`ToolHost`] and
//! [`PolicyGate`] — so it can be driven natively in tests and by the WIT imports
//! in the agent component. Deltas are forwarded to an [`EventSink`] and never
//! enter the history.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::time::Instant;

use crate::control::{Control, ControlSource, NoControl};
use crate::deltas::{Delta, DeltaCoalescer, DeltaKind};
use crate::session::{ASSIGNMENT_STATE_PREFIX, AssignmentState, SessionState, truncate_chars};
use crate::tools::{self, MAX_PARALLEL_READ_ONLY};

/// Message id stamped on model deltas for the turn in progress.
pub const MODEL_MSG: &str = "model";

/// Identical consecutive calls before a one-time nudge is injected.
pub const NUDGE_AFTER_IDENTICAL_CALLS: usize = 5;

pub const STUCK_NUDGE: &str = "Identify the last verified change or new evidence. If waiting, identify the live job and use its wait mechanism. Otherwise explain what failed, change approach, or report the concrete blocker. Do not repeat completed work.";
/// The observation for a call a stop left unrun. It keeps the call paired with a
/// result, so the transcript stays valid for the model on the next run.
pub const NOT_RUN: &str = "not run: the turn stopped before this call";
pub const SCHEMA_RETRY: &str =
    "Your answer did not match the required JSON schema. Reply again with JSON that matches it.";

/// Run bounds, from the agent's `config.limits`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bounds {
    pub max_turns: u32,
    pub deadline_ms: u64,
    /// Physical model context window in tokens.
    pub context_window: u32,
    /// Optional soft window for proactive compaction (default 160,000 tokens).
    pub compaction_window: Option<u32>,
    /// Tokens every completion carries outside the history: the system prompt,
    /// and the tool schemas. The current plan is counted separately.
    pub fixed_overhead_tokens: u64,
}

impl Bounds {
    fn effective_compaction_window(self) -> u32 {
        self.compaction_window
            .unwrap_or(crate::compaction::DEFAULT_COMPACTION_WINDOW)
            .min(self.context_window)
    }
}

/// How a run ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Status {
    Completed,
    Failed,
    Stuck,
    MaxTurns,
    Deadline,
    Canceled,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub args_json: String,
}

/// Rich multimodal content block carried on tool observations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContentBlock {
    Text(String),
    Image {
        mime_type: String,
        data_base64: String,
    },
    ImageRef {
        mime_type: String,
        sha256: String,
        #[serde(default)]
        bytes: u64,
    },
    Audio {
        mime_type: String,
        data_base64: String,
    },
    ResourceLink {
        uri: String,
        name: Option<String>,
        mime_type: Option<String>,
        description: Option<String>,
    },
}

/// Rich output returned by a [`ToolHost`] invocation.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ToolResultData {
    pub text: String,
    pub blocks: Vec<ContentBlock>,
    pub is_error: bool,
}

/// One message in the history the loop keeps. Deltas are never stored here.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Message {
    User(String),
    Assistant {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning_blocks_json: Option<String>,
        tool_calls: Vec<ToolCall>,
    },
    Observation {
        call_id: String,
        output: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        blocks: Vec<ContentBlock>,
        is_error: bool,
    },
    Nudge(String),
}

/// The chat role a history entry is sent under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
    Tool,
}

impl Message {
    pub fn role(&self) -> Role {
        match self {
            Message::User(_) | Message::Nudge(_) => Role::User,
            Message::Assistant { .. } => Role::Assistant,
            Message::Observation { .. } => Role::Tool,
        }
    }
}

/// Machine-readable classification of a model failure, mirroring WIT
/// `molecule:model/chat.error-kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModelErrorKind {
    Throttled,
    Overflow,
    Network,
    Truncated,
    #[default]
    Other,
}

/// A failure returned by [`ModelClient`], carrying both its structured
/// [`ModelErrorKind`] and human-readable message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelError {
    pub kind: ModelErrorKind,
    pub message: String,
}

impl ModelError {
    pub fn new(kind: ModelErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    pub fn other(message: impl Into<String>) -> Self {
        Self::new(ModelErrorKind::Other, message)
    }

    /// Whether this error indicates context-window overflow and may trigger
    /// emergency compaction.
    ///
    /// [`ModelErrorKind::Overflow`] always returns `true`.
    /// [`ModelErrorKind::Throttled`], [`ModelErrorKind::Network`], and
    /// [`ModelErrorKind::Truncated`] always return `false` so a 429 rate limit
    /// mentioning `"too many tokens"` never triggers false-positive compaction.
    /// [`ModelErrorKind::Other`] falls back to [`is_context_length_error`].
    pub fn is_overflow(&self) -> bool {
        match self.kind {
            ModelErrorKind::Overflow => true,
            ModelErrorKind::Throttled | ModelErrorKind::Network | ModelErrorKind::Truncated => {
                false
            }
            ModelErrorKind::Other => is_context_length_error(&self.message),
        }
    }
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ModelError {}

impl From<String> for ModelError {
    fn from(message: String) -> Self {
        Self::other(message)
    }
}

impl From<&str> for ModelError {
    fn from(message: &str) -> Self {
        Self::other(message)
    }
}

/// Model boundary. `respond` returns the assistant's turn, with deltas already
/// pushed to `sink`.
pub trait ModelClient {
    /// Produce one assistant turn. Each streamed piece is handed to `pieces`
    /// as it arrives; the loop coalesces and forwards them, so a model never
    /// touches the sink.
    fn respond(
        &mut self,
        history: &[Message],
        plan: Option<&str>,
        pieces: &mut dyn FnMut(StreamPiece),
    ) -> Result<Turn, ModelError>;

    /// Cache-preserving on-prefix compaction fast path.
    ///
    /// Sends the unchanged system prompt, tool specs, and full `history` prefix
    /// plus a trailing user compaction instruction (`prompt`) with
    /// `tool_choice: none` so the provider reuses its warm prompt cache.
    ///
    /// Returns `None` when the client does not implement on-prefix compaction
    /// (falling straight through to chunked [`ModelClient::summarize`]), or
    /// `Some(Result)` when attempted; any error or invalid summary falls back
    /// cleanly to chunked [`ModelClient::summarize`].
    fn compact_on_prefix(
        &mut self,
        _history: &[Message],
        _prompt: &str,
    ) -> Option<Result<String, ModelError>> {
        None
    }

    /// A tool-free call that summarizes `history` into plain text. Compaction
    /// uses it to fold the middle of a long run. A model that cannot summarize
    /// keeps the default, which triggers emergency truncation.
    fn summarize(&mut self, _history: &[Message]) -> Result<String, String> {
        Err("this model cannot summarize".to_string())
    }

    fn wrap_up(&mut self, _history: &[Message]) -> Result<String, String> {
        Err("this model cannot produce a wrap-up".to_string())
    }

    fn last_input_tokens(&self) -> Option<u64> {
        None
    }

    /// Deprecated no-op hook retained for trait compatibility. Turn/elapsed
    /// meters are appended durably to the last tool observation of each batch
    /// rather than injected as ephemeral trailing user messages, because
    /// removing an ephemeral message on the next turn mutates the preceding
    /// prefix and invalidates provider prefix-bound thinking signatures (e.g.
    /// Anthropic Claude 5.5 `thinking-binding-controls`).
    fn set_turn_meter(&mut self, _meter: Option<&str>) {}
}

/// One streamed piece of a model turn: a block of `kind`, appended with `text`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamPiece {
    pub block: u32,
    pub kind: DeltaKind,
    pub text: String,
}

/// What the model produced in one turn.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Turn {
    pub text: String,
    pub reasoning: Option<String>,
    pub reasoning_blocks_json: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

/// Tool boundary. `invoke` returns the observation text; `Err` is an error
/// observation, not a loop failure.
pub trait ToolHost {
    /// Start a fresh routing window on a new run or a committed history fold.
    fn reset_skill_routing(&mut self) {}

    /// Select at most one skill for this step. Activation remains policy gated.
    fn suggest_skill(&mut self, _input: &str, _history: &[Message], _step: u32) -> Option<String> {
        None
    }

    fn specs(&self) -> Vec<String>;
    fn is_read_only(&self, name: &str) -> bool;
    fn invoke(&mut self, call: &ToolCall) -> Result<String, String>;

    /// Invoke `call` knowing its tool-call id, so a background launch records
    /// the real origin. The default ignores the id.
    fn invoke_as(&mut self, _tool_call_id: &str, call: &ToolCall) -> Result<String, String> {
        self.invoke(call)
    }

    /// Whether `name` is a tool whose calls run as one concurrent group (for
    /// example `task`, whose children the host runs in parallel). Such calls
    /// are batched like read-only ones but run through `invoke_group`.
    fn is_fan_out(&self, _name: &str) -> bool {
        false
    }

    /// Run a group of fan-out calls and return one `(observation, is_error)`
    /// per call, in order. The default runs them one by one through `invoke`.
    /// Rich invocation returning text, multimodal content blocks, and error
    /// status. Delegates to [`ToolHost::invoke_as`] so background jobs keep
    /// their originating tool-call id.
    fn invoke_rich(&mut self, call: &ToolCall) -> ToolResultData {
        match self.invoke_as(&call.id, call) {
            Ok(text) => ToolResultData {
                text,
                blocks: Vec::new(),
                is_error: false,
            },
            Err(text) => ToolResultData {
                text,
                blocks: Vec::new(),
                is_error: true,
            },
        }
    }

    /// Optional workspace directory where oversized or compacted tool outputs
    /// are persisted losslessly instead of truncated or discarded.
    fn offload_dir(&self) -> Option<&std::path::Path> {
        None
    }

    fn invoke_group(&mut self, calls: &[ToolCall]) -> Vec<(String, bool)> {
        calls
            .iter()
            .map(|call| match self.invoke(call) {
                Ok(out) => (out, false),
                Err(e) => (e, true),
            })
            .collect()
    }

    /// Restores persisted file read ledger and seen scoped `AGENTS.md` paths
    /// from a resumed [`SessionState`].
    fn restore_session_state(
        &mut self,
        _read_ledger: &BTreeMap<String, u64>,
        _seen_agents_md: &[String],
    ) {
    }

    /// Exports the current file read ledger for persistence in [`SessionState`].
    /// Returns `None` if this tool host does not maintain a workspace ledger.
    fn export_read_ledger(&self) -> Option<BTreeMap<String, u64>> {
        None
    }

    /// Exports seen scoped `AGENTS.md` paths for persistence in [`SessionState`].
    /// Returns `None` if this tool host does not track scoped instructions.
    fn export_seen_agents_md(&self) -> Option<Vec<String>> {
        None
    }

    /// Clears tracked scoped `AGENTS.md` paths when a compaction fold commits,
    /// so subdirectory instructions re-inject on subsequent reads.
    fn reset_seen_agents_md(&mut self) {}

    /// Returns a brief deterministic note describing currently active/running
    /// background jobs, injected into compaction folds so running job IDs are
    /// not lost across compaction.
    fn active_jobs_note(&self) -> Option<String> {
        None
    }
}

/// Policy boundary: every call is checked before it runs.
pub trait PolicyGate {
    fn check(&mut self, call: &ToolCall) -> Verdict;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    Allow,
    Deny(String),
    Ask(String),
}

/// Receives events and deltas as the run progresses.
///
/// Deltas are lossy live hints; the final events (`text`, `tool_call`,
/// `tool_result`) are what an embedder records (design §2.1). The final
/// methods default to no-ops so a sink that only streams need not name them.
pub trait EventSink {
    fn delta(&mut self, delta: Delta);
    fn plan(&mut self, plan: &str);

    /// A model message's complete text, under the same `msg` and `block` as
    /// its deltas, so it replaces them.
    fn text(&mut self, msg: &str, block: u32, text: &str) {
        let _ = (msg, block, text);
    }

    /// A tool call the model made, before its policy check and execution.
    fn tool_call(&mut self, call: &ToolCall) {
        let _ = call;
    }

    /// A model message's complete reasoning text.
    fn reasoning(&mut self, msg: &str, block: u32, text: &str) {
        let _ = (msg, block, text);
    }

    /// The observation a tool call produced: its output, a refusal, or the
    /// note that it never ran.
    fn tool_result(&mut self, id: &str, output: &str, is_error: bool) {
        let _ = (id, output, is_error);
    }

    /// Rich tool result carrying multimodal content blocks. Defaults to
    /// forwarding text to [`EventSink::tool_result`].
    fn tool_result_blocks(
        &mut self,
        id: &str,
        output: &str,
        blocks: &[ContentBlock],
        is_error: bool,
    ) {
        let _ = blocks;
        self.tool_result(id, output, is_error);
    }

    /// Mid-turn durable session checkpoint emitted after each tool batch so an
    /// embedder can persist progress against crashes.
    fn checkpoint(&mut self, state: &SessionState) {
        let _ = state;
    }
}

/// Tracks identical consecutive calls and identical consecutive failures.
#[derive(Debug, Default)]
pub struct StuckTracker {
    last_key: Option<String>,
    repeats: usize,
    failing_repeats: usize,
    nudged: bool,
    max_identical_failures: Option<u32>,
}

/// What stuck tracking asks the loop to do after a turn's calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StuckAction {
    None,
    Nudge,
    Stop,
}

impl StuckTracker {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_failure_limit(limit: Option<u32>) -> Self {
        Self {
            max_identical_failures: limit,
            ..Self::default()
        }
    }

    /// Record one call and its outcome, returning the action to take.
    pub fn record(&mut self, call: &ToolCall, failed: bool) -> StuckAction {
        let key = format!("{}\u{0}{}", call.name, canonical_args(&call.args_json));
        if self.last_key.as_deref() == Some(key.as_str()) {
            self.repeats += 1;
        } else {
            self.last_key = Some(key);
            self.repeats = 1;
            self.failing_repeats = 0;
            self.nudged = false;
        }
        if failed {
            self.failing_repeats += 1;
        } else {
            self.failing_repeats = 0;
        }

        if failed
            && self
                .max_identical_failures
                .is_some_and(|limit| self.failing_repeats >= limit as usize)
        {
            StuckAction::Stop
        } else if self.repeats >= NUDGE_AFTER_IDENTICAL_CALLS && !self.nudged {
            self.nudged = true;
            StuckAction::Nudge
        } else {
            StuckAction::None
        }
    }
}

/// Arguments in a form where equal calls compare equal: parsed and written back,
/// which sorts object keys and drops insignificant whitespace. Malformed JSON
/// keeps its raw text, so it still gets a stable identity.
fn canonical_args(args_json: &str) -> String {
    match serde_json::from_str::<Value>(args_json) {
        Ok(value) => value.to_string(),
        Err(_) => args_json.to_string(),
    }
}

/// Extracts a JSON value from `answer`:
/// 1. Direct JSON parse of the trimmed answer.
/// 2. A fenced code block (` ```json ... ``` ` or ` ``` ... ``` `, `~~~`) embedded
///    in prose — requiring a single unambiguous JSON block (preferring `json`-tagged
///    fences when present).
/// 3. A single unambiguous outermost JSON object (`{...}`) or array (`[...]`)
///    embedded in prose.
pub fn extract_answer_json(answer: &str) -> Result<Value, String> {
    let trimmed = answer.trim();
    let direct_err = match serde_json::from_str::<Value>(trimmed) {
        Ok(value) => return Ok(value),
        Err(err) => err,
    };

    // 1. Scan fenced code blocks embedded in prose.
    let mut json_tagged: Vec<Value> = Vec::new();
    let mut untagged: Vec<Value> = Vec::new();
    let lines: Vec<&str> = trimmed.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i].trim_start();
        let fence = if line.starts_with("```") {
            Some("```")
        } else if line.starts_with("~~~") {
            Some("~~~")
        } else {
            None
        };
        if let Some(marker) = fence {
            let info = line[marker.len()..].trim();
            let is_json_tag = info.eq_ignore_ascii_case("json");
            let mut body_lines = Vec::new();
            let mut j = i + 1;
            let mut closed = false;
            while j < lines.len() {
                if lines[j].trim_start().starts_with(marker)
                    && lines[j].trim_start()[marker.len()..].trim().is_empty()
                {
                    closed = true;
                    break;
                }
                body_lines.push(lines[j]);
                j += 1;
            }
            if closed {
                let candidate = body_lines.join("\n");
                if let Ok(val) = serde_json::from_str::<Value>(candidate.trim()) {
                    if is_json_tag {
                        json_tagged.push(val);
                    } else {
                        untagged.push(val);
                    }
                }
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    if json_tagged.len() == 1 {
        return Ok(json_tagged.pop().unwrap());
    }
    if json_tagged.len() > 1 {
        return Err("answer contains multiple JSON fenced blocks".to_string());
    }
    if untagged.len() == 1 {
        return Ok(untagged.pop().unwrap());
    }
    if untagged.len() > 1 {
        return Err("answer contains multiple JSON fenced blocks".to_string());
    }

    // 2. Scan for a single unambiguous outermost JSON object or array in prose.
    let mut candidates: Vec<Value> = Vec::new();
    let mut offset = 0;
    while offset < trimmed.len() {
        let ch = trimmed[offset..].chars().next().unwrap();
        if ch == '{' || ch == '[' {
            let mut de =
                serde_json::Deserializer::from_str(&trimmed[offset..]).into_iter::<Value>();
            if let Some(Ok(val)) = de.next()
                && matches!(val, Value::Object(_) | Value::Array(_))
            {
                let consumed = de.byte_offset().max(ch.len_utf8());
                candidates.push(val);
                offset += consumed;
                continue;
            }
        }
        offset += ch.len_utf8();
    }
    if candidates.len() == 1 {
        return Ok(candidates.pop().unwrap());
    }
    if candidates.len() > 1 {
        return Err("answer contains multiple JSON objects/arrays".to_string());
    }

    Err(format!("answer is not JSON: {direct_err}"))
}

/// Validates a final answer against an optional JSON Schema. Returns `Ok(())`
/// when there is no schema or the answer matches it.
pub fn check_answer(answer: &str, schema: Option<&Value>) -> Result<(), String> {
    let Some(schema) = schema else {
        return Ok(());
    };
    let instance = extract_answer_json(answer)?;
    let validator =
        jsonschema::validator_for(schema).map_err(|e| format!("invalid schema: {e}"))?;
    let errors: Vec<String> = validator
        .iter_errors(&instance)
        .map(|error| format!("{}: {error}", error.instance_path))
        .collect();
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("\n"))
    }
}

/// Parameters for one run.
pub struct RunConfig<'a> {
    pub bounds: Bounds,
    pub plan_enabled: bool,
    pub answer_schema: Option<&'a Value>,
    pub answer_repair_attempts: Option<u32>,
    pub max_identical_failures: Option<u32>,
}

/// The result of a run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Outcome {
    pub status: Status,
    pub answer: String,
    pub history: Vec<Message>,
    /// The state a later run resumes from. The agent encodes it as the session blob.
    pub session: SessionState,
}

/// The collaborators one run talks to. Bundled so the entry points stay small;
/// the loop borrows each for the whole run.
pub struct RunIo<'a> {
    pub model: &'a mut dyn ModelClient,
    pub tools: &'a mut dyn ToolHost,
    pub policy: &'a mut dyn PolicyGate,
    pub sink: &'a mut dyn EventSink,
    pub control: &'a mut dyn ControlSource,
}

/// Runs the loop to completion with no control source. Time is read through
/// `now_ms` so the deadline is deterministic under test.
pub fn run(
    input: &str,
    config: &RunConfig<'_>,
    model: &mut dyn ModelClient,
    tools: &mut dyn ToolHost,
    policy: &mut dyn PolicyGate,
    sink: &mut dyn EventSink,
    now_ms: &mut dyn FnMut() -> u64,
) -> Outcome {
    let mut control = NoControl;
    run_with_control(
        input,
        config,
        RunIo {
            model,
            tools,
            policy,
            sink,
            control: &mut control,
        },
        now_ms,
    )
}

/// Runs the loop, applying control messages from `io.control` before each model
/// call and after each tool result. An `ask` waits on the same source for its
/// approval, up to the deadline.
pub fn run_with_control(
    input: &str,
    config: &RunConfig<'_>,
    io: RunIo<'_>,
    now_ms: &mut dyn FnMut() -> u64,
) -> Outcome {
    run_resumed(input, SessionState::default(), config, io, now_ms)
}

/// Runs the loop from a stored session. The new `input` is appended as a user
/// message after the stored transcript; a default `stored` is a fresh run.
pub fn run_resumed(
    input: &str,
    stored: SessionState,
    config: &RunConfig<'_>,
    io: RunIo<'_>,
    now_ms: &mut dyn FnMut() -> u64,
) -> Outcome {
    let pinned = stored.pinned_mcp_instructions.clone();
    let pinned_skills_catalog = stored.pinned_skills_catalog.clone();
    let mut assignment = None;
    let mut outcome = run_resumed_inner(input, stored, config, io, now_ms, &mut assignment);
    outcome.session.pinned_mcp_instructions = pinned;
    outcome.session.pinned_skills_catalog = pinned_skills_catalog;
    outcome.session.assignment = assignment;
    outcome
}

fn run_resumed_inner(
    input: &str,
    stored: SessionState,
    config: &RunConfig<'_>,
    io: RunIo<'_>,
    now_ms: &mut dyn FnMut() -> u64,
    assignment_out: &mut Option<AssignmentState>,
) -> Outcome {
    let RunIo {
        model,
        tools,
        policy,
        sink,
        control,
    } = io;
    let start = now_ms();
    let mut compaction = Compaction::from_session(&stored);
    let initial_read_ledger = stored.read_ledger;
    let initial_seen_agents_md = stored.seen_agents_md;
    let pinned_mcp_instructions = stored.pinned_mcp_instructions;
    let pinned_skills_catalog = stored.pinned_skills_catalog;
    let initial_fold_passes = stored.fold_passes;
    tools.restore_session_state(&initial_read_ledger, &initial_seen_agents_md);
    tools.reset_skill_routing();
    let mut history = stored.history;
    history.push(Message::User(input.to_string()));
    if let Some(schema) = config.answer_schema {
        history.push(Message::Nudge(format!(
            "{}{schema}",
            crate::compaction::SCHEMA_NUDGE_PREFIX
        )));
    }
    let mut stuck = StuckTracker::with_failure_limit(config.max_identical_failures);
    let (mut plan, active_assignment) =
        AssignmentState::resolve_for_run(stored.plan, stored.assignment, input);
    *assignment_out = Some(active_assignment);
    let assignment = assignment_out
        .as_mut()
        .expect("assignment initialized at run start");
    let mut retries_left = config.answer_repair_attempts.unwrap_or(2);
    let mut canceled = false;
    let mut inbox: Vec<Control> = Vec::new();
    let mut steers: Vec<String> = Vec::new();
    let mut turns_used: u32 = 0;
    let mut msg_seq: u32 = 0;
    let mut in_repair = false;

    let session_extras =
        |tools: &dyn ToolHost, fold_passes: u32| -> (BTreeMap<String, u64>, Vec<String>) {
            (
                tools
                    .export_read_ledger()
                    .unwrap_or_else(|| initial_read_ledger.clone()),
                tools.export_seen_agents_md().unwrap_or_else(|| {
                    if fold_passes > initial_fold_passes {
                        Vec::new()
                    } else {
                        initial_seen_agents_md.clone()
                    }
                }),
            )
        };

    while turns_used < config.bounds.max_turns || in_repair {
        msg_seq += 1;
        if !in_repair {
            turns_used += 1;
        }
        // Each model message gets its own id, unique within the run, so a
        // message's deltas and its final text pair up (design §2.1).
        let msg = format!("{MODEL_MSG}-{msg_seq}");
        if past_deadline(now_ms(), start, config.bounds.deadline_ms) {
            let (read_ledger, seen_agents_md) = session_extras(tools, compaction.fold_passes);
            return finish_with_extras(
                Status::Deadline,
                String::new(),
                history,
                plan,
                &compaction,
                read_ledger,
                seen_agents_md,
            );
        }
        if let Some(status) = drain_control_with_steers(control, &mut inbox, &mut steers) {
            apply_steers(&mut steers, &mut history, assignment);
            let (read_ledger, seen_agents_md) = session_extras(tools, compaction.fold_passes);
            return finish_with_extras(
                status,
                String::new(),
                history,
                plan,
                &compaction,
                read_ledger,
                seen_agents_md,
            );
        }
        apply_steers(&mut steers, &mut history, assignment);
        // Run once per outer step, before budgeting context. Recovery retries
        // and schema repairs must not trigger additional routing requests.
        if !in_repair && let Some(name) = tools.suggest_skill(input, &history, turns_used) {
            let call = ToolCall {
                id: format!("auto_skill_{}_{}", history.len(), turns_used),
                name: "load_skill".into(),
                args_json: serde_json::json!({"name":name}).to_string(),
            };
            let mut active_skills = crate::skills::active_skills(&history);
            let mut gate = Gate {
                tools,
                active_skills: &mut active_skills,
                policy,
                sink,
                plan: &mut plan,
                assignment,
                control,
                inbox: &mut inbox,
                steers: &mut steers,
                canceled: &mut canceled,
            };
            poll_after_result(&mut gate);
            if !*gate.canceled
                && gate.steers.is_empty()
                && !past_deadline(now_ms(), start, config.bounds.deadline_ms)
            {
                let mut results = run_calls(
                    std::slice::from_ref(&call),
                    config.plan_enabled,
                    &mut gate,
                    &mut || !past_deadline(now_ms(), start, config.bounds.deadline_ms),
                );
                if let Some(Some(obs)) = results.pop() {
                    let call_id = call.id.clone();
                    history.push(Message::Assistant {
                        text: String::new(),
                        reasoning: None,
                        reasoning_blocks_json: None,
                        tool_calls: vec![call],
                    });
                    history.push(Message::Observation {
                        call_id,
                        output: obs.text,
                        blocks: obs.blocks,
                        is_error: obs.is_error,
                    });
                }
            }
            apply_steers(&mut steers, &mut history, assignment);
            if canceled {
                let (ledger, seen) = session_extras(tools, compaction.fold_passes);
                return finish_with_extras(
                    Status::Canceled,
                    String::new(),
                    history,
                    plan,
                    &compaction,
                    ledger,
                    seen,
                );
            }
        }
        ensure_plan_in_history(&mut history, plan.as_deref());
        if compaction.fold_passes > 0 {
            ensure_assignment_state_in_history(&mut history, Some(assignment));
        }
        let bounds = config.bounds;
        let offload_dir = tools.offload_dir().map(std::path::Path::to_path_buf);
        let folds_before = compaction.fold_passes;
        let mut fold_steers: Vec<String> = Vec::new();
        let stop_status = compact_if_needed(
            &mut history,
            bounds,
            model,
            tools,
            &mut compaction,
            offload_dir.as_deref(),
            &mut |history| {
                if past_deadline(now_ms(), start, config.bounds.deadline_ms) {
                    Some(Status::Deadline)
                } else {
                    let mut batch = Vec::new();
                    let status = drain_control_with_steers(control, &mut inbox, &mut batch);
                    history.extend(batch.iter().cloned().map(Message::User));
                    fold_steers.extend(batch);
                    status
                }
            },
        );
        for steer in fold_steers {
            assignment.record_redirect(&steer);
        }
        if let Some(status) = stop_status {
            let (read_ledger, seen_agents_md) = session_extras(tools, compaction.fold_passes);
            return finish_with_extras(
                status,
                String::new(),
                history,
                plan,
                &compaction,
                read_ledger,
                seen_agents_md,
            );
        }
        if compaction.fold_passes > folds_before {
            restore_after_compaction(
                &mut history,
                config.answer_schema,
                Some(assignment),
                plan.as_deref(),
                true,
            );
        } else {
            ensure_schema_in_history(&mut history, config.answer_schema);
            ensure_plan_in_history(&mut history, plan.as_deref());
            if compaction.fold_passes > 0 {
                ensure_assignment_state_in_history(&mut history, Some(assignment));
            }
        }
        if past_deadline(now_ms(), start, config.bounds.deadline_ms) {
            let (read_ledger, seen_agents_md) = session_extras(tools, compaction.fold_passes);
            return finish_with_extras(
                Status::Deadline,
                String::new(),
                history,
                plan,
                &compaction,
                read_ledger,
                seen_agents_md,
            );
        }
        if let Some(status) = drain_control_with_steers(control, &mut inbox, &mut steers) {
            apply_steers(&mut steers, &mut history, assignment);
            let (read_ledger, seen_agents_md) = session_extras(tools, compaction.fold_passes);
            return finish_with_extras(
                status,
                String::new(),
                history,
                plan,
                &compaction,
                read_ledger,
                seen_agents_md,
            );
        }
        apply_steers(&mut steers, &mut history, assignment);

        let mut image_budget = crate::compaction::DEFAULT_IMAGE_BUDGET;
        let mut image_chunk = crate::compaction::DEFAULT_IMAGE_EVICT_CHUNK;
        let mut recovery_attempt = 0u8;
        let mut text_block;
        let mut turn_steers: Vec<String> = Vec::new();
        let turn = loop {
            let mut coalescer = DeltaCoalescer::default();
            text_block = None;
            history = crate::compaction::evict_images_chunked(&history, image_budget, image_chunk);
            let res = {
                let mut on_piece = |piece: StreamPiece| {
                    let now = Instant::now();
                    if piece.kind == DeltaKind::Text {
                        text_block.get_or_insert(piece.block);
                    }
                    for delta in coalescer.check_timeouts(now) {
                        sink.delta(delta);
                    }
                    for delta in coalescer.push_at(&msg, piece.block, piece.kind, &piece.text, now)
                    {
                        sink.delta(delta);
                    }
                };
                model.respond(&history, plan.as_deref(), &mut on_piece)
            };
            if res.is_ok()
                && let Some(usage) = model.last_input_tokens()
            {
                compaction.last_usage = Some((usage, history.clone()));
            }
            for delta in coalescer.flush_all() {
                sink.delta(delta);
            }
            let cancel_status = drain_control_with_steers(control, &mut inbox, &mut turn_steers);
            if past_deadline(now_ms(), start, config.bounds.deadline_ms) {
                apply_steers(&mut turn_steers, &mut history, assignment);
                let (read_ledger, seen_agents_md) = session_extras(tools, compaction.fold_passes);
                return finish_with_extras(
                    Status::Deadline,
                    String::new(),
                    history,
                    plan,
                    &compaction,
                    read_ledger,
                    seen_agents_md,
                );
            }
            if let Some(status) = cancel_status {
                apply_steers(&mut turn_steers, &mut history, assignment);
                let (read_ledger, seen_agents_md) = session_extras(tools, compaction.fold_passes);
                return finish_with_extras(
                    status,
                    String::new(),
                    history,
                    plan,
                    &compaction,
                    read_ledger,
                    seen_agents_md,
                );
            }
            match res {
                Ok(turn) => break turn,
                Err(e) if recovery_attempt < 2 && e.is_overflow() => {
                    // Steers received during the failed call must enter history
                    // before the recovery retry runs.
                    apply_steers(&mut turn_steers, &mut history, assignment);
                    recovery_attempt += 1;
                    if recovery_attempt == 1 {
                        let cut = history.len().saturating_sub(2).max(1);
                        let compacted = crate::compaction::stub_before_index(
                            &history,
                            cut,
                            offload_dir.as_deref(),
                        );
                        let next = if compacted == history {
                            crate::compaction::stub_before_index(
                                &history,
                                history.len(),
                                offload_dir.as_deref(),
                            )
                        } else {
                            compacted
                        };
                        if next != history {
                            history = next;
                            compaction.stub_passes += 1;
                            history.push(Message::Nudge(progress_assessment_nudge(
                                Some(assignment),
                                plan.as_deref(),
                            )));
                        }
                        image_budget = 2;
                        image_chunk = 2;
                    } else {
                        let half_window = (bounds.context_window / 2).max(1_024);
                        // If the provider rejected context length even when our byte
                        // estimate is smaller than 30% of `half_window`, fold down to
                        // `MIN_RECENT_TURNS` (window = 0) while keeping the real
                        // `bounds.context_window` as the summarizer chunk budget.
                        let forced_window =
                            if crate::compaction::recent_start(&history, half_window)
                                > compaction.first_unsummarized(&history)
                            {
                                half_window
                            } else {
                                0
                            };
                        let folds_before = compaction.fold_passes;
                        let mut fold_steers: Vec<String> = Vec::new();
                        let stop_status = fold_history(
                            &mut history,
                            forced_window,
                            bounds.context_window,
                            model,
                            tools,
                            &mut compaction,
                            &mut |history| {
                                if past_deadline(now_ms(), start, config.bounds.deadline_ms) {
                                    Some(Status::Deadline)
                                } else {
                                    let mut batch = Vec::new();
                                    let status =
                                        drain_control_with_steers(control, &mut inbox, &mut batch);
                                    history.extend(batch.iter().cloned().map(Message::User));
                                    fold_steers.extend(batch);
                                    status
                                }
                            },
                        );
                        for steer in fold_steers {
                            assignment.record_redirect(&steer);
                        }
                        if let Some(status) = stop_status {
                            let (read_ledger, seen_agents_md) =
                                session_extras(tools, compaction.fold_passes);
                            return finish_with_extras(
                                status,
                                String::new(),
                                history,
                                plan,
                                &compaction,
                                read_ledger,
                                seen_agents_md,
                            );
                        }
                        restore_after_compaction(
                            &mut history,
                            config.answer_schema,
                            Some(assignment),
                            plan.as_deref(),
                            compaction.fold_passes > folds_before,
                        );
                        image_budget = 0;
                        image_chunk = 1;
                    }
                }
                Err(e) => {
                    apply_steers(&mut turn_steers, &mut history, assignment);
                    let (read_ledger, seen_agents_md) =
                        session_extras(tools, compaction.fold_passes);
                    return finish_with_extras(
                        Status::Failed,
                        format!("model error: {e}"),
                        history,
                        plan,
                        &compaction,
                        read_ledger,
                        seen_agents_md,
                    );
                }
            }
        };
        if let Some(reasoning) = &turn.reasoning
            && !reasoning.is_empty()
        {
            sink.reasoning(&msg, 0, reasoning);
        }
        if !turn.text.is_empty() {
            sink.text(&msg, text_block.unwrap_or(0), &turn.text);
        }

        if turn.tool_calls.is_empty() {
            // Any steer polled during this inference must be seen by a
            // subsequent inference (or `wrap_up` if `max_turns` is exhausted)
            // before returning a successful final answer.
            if !turn_steers.is_empty() {
                history.push(Message::Assistant {
                    text: turn.text,
                    reasoning: turn.reasoning,
                    reasoning_blocks_json: turn.reasoning_blocks_json,
                    tool_calls: Vec::new(),
                });
                apply_steers(&mut turn_steers, &mut history, assignment);
                in_repair = false;
                continue;
            }
            match check_answer(&turn.text, config.answer_schema) {
                Ok(()) => {
                    let (read_ledger, seen_agents_md) =
                        session_extras(tools, compaction.fold_passes);
                    return finish_with_extras(
                        Status::Completed,
                        turn.text,
                        history,
                        plan,
                        &compaction,
                        read_ledger,
                        seen_agents_md,
                    );
                }
                Err(error) if retries_left > 0 => {
                    retries_left -= 1;
                    in_repair = true;
                    history.push(Message::Assistant {
                        text: turn.text,
                        reasoning: turn.reasoning,
                        reasoning_blocks_json: turn.reasoning_blocks_json,
                        tool_calls: Vec::new(),
                    });
                    history.push(Message::Nudge(format!("{SCHEMA_RETRY}\n{error}")));
                    continue;
                }
                Err(e) => {
                    let (read_ledger, seen_agents_md) =
                        session_extras(tools, compaction.fold_passes);
                    return finish_with_extras(
                        Status::Failed,
                        e,
                        history,
                        plan,
                        &compaction,
                        read_ledger,
                        seen_agents_md,
                    );
                }
            }
        }
        steers.extend(turn_steers);
        if in_repair && turns_used >= config.bounds.max_turns {
            if retries_left > 0 {
                retries_left -= 1;
                apply_steers(&mut steers, &mut history, assignment);
                history.push(Message::Nudge(format!(
                    "{SCHEMA_RETRY}\nDo not call tools; reply directly with JSON matching the schema."
                )));
                continue;
            }
            break;
        }
        in_repair = false;

        history.push(Message::Assistant {
            text: turn.text.clone(),
            reasoning: turn.reasoning.clone(),
            reasoning_blocks_json: turn.reasoning_blocks_json.clone(),
            tool_calls: turn.tool_calls.clone(),
        });

        let mut active_skills = crate::skills::active_skills(&history);
        let observations = run_calls(
            &turn.tool_calls,
            config.plan_enabled,
            &mut Gate {
                tools,
                active_skills: &mut active_skills,
                policy,
                sink,
                plan: &mut plan,
                assignment,
                control,
                inbox: &mut inbox,
                steers: &mut steers,
                canceled: &mut canceled,
            },
            &mut || !past_deadline(now_ms(), start, config.bounds.deadline_ms),
        );
        let mut stop = false;
        let mut nudge = false;
        let mut pending: Vec<String> = Vec::new();
        for (call, observation) in turn.tool_calls.iter().zip(observations) {
            let Some(obs) = observation else {
                pending.push(call.id.clone());

                history.push(Message::Observation {
                    call_id: call.id.clone(),
                    output: NOT_RUN.to_string(),
                    blocks: Vec::new(),
                    is_error: true,
                });
                continue;
            };

            history.push(Message::Observation {
                call_id: call.id.clone(),
                output: obs.text,
                blocks: obs.blocks,
                is_error: obs.is_error,
            });
            match stuck.record(call, obs.is_error) {
                StuckAction::Stop => stop = true,
                StuckAction::Nudge => nudge = true,
                StuckAction::None => {}
            }
        }
        let elapsed_ms = now_ms().saturating_sub(start);
        if !canceled
            && !stop
            && pending.is_empty()
            && elapsed_ms < config.bounds.deadline_ms
            && let Some(meter) = format_turn_meter(
                elapsed_ms,
                config.bounds.deadline_ms,
                turns_used.saturating_add(1),
                config.bounds.max_turns,
            )
            && let Some(Message::Observation { output, .. }) = history.last_mut()
        {
            if output.is_empty() {
                output.push_str(&meter);
            } else {
                output.push_str("\n\n");
                output.push_str(&meter);
            }
        }
        apply_steers(&mut steers, &mut history, assignment);
        let (read_ledger, seen_agents_md) = session_extras(tools, compaction.fold_passes);
        sink.checkpoint(&SessionState {
            history: history.clone(),
            summary: compaction.summary.clone(),
            plan: plan.clone(),
            stub_passes: compaction.stub_passes,
            fold_passes: compaction.fold_passes,
            emergency_truncations: compaction.emergency_truncations,
            stub_cooldown_until_tokens: compaction.stub_cooldown_until_tokens,
            pending_call_ids: pending.clone(),
            read_ledger: read_ledger.clone(),
            seen_agents_md: seen_agents_md.clone(),
            pinned_mcp_instructions: pinned_mcp_instructions.clone(),
            pinned_skills_catalog: pinned_skills_catalog.clone(),
            assignment: Some(assignment.clone()),
        });
        if canceled {
            return finish_pending_with_extras(
                Status::Canceled,
                history,
                plan,
                &compaction,
                pending,
                read_ledger,
                seen_agents_md,
            );
        }
        if !pending.is_empty() {
            return finish_pending_with_extras(
                Status::Deadline,
                history,
                plan,
                &compaction,
                pending,
                read_ledger,
                seen_agents_md,
            );
        }
        if stop {
            return finish_with_extras(
                Status::Stuck,
                String::new(),
                history,
                plan,
                &compaction,
                read_ledger,
                seen_agents_md,
            );
        }
        if nudge {
            history.push(Message::Nudge(progress_assessment_nudge(
                Some(assignment),
                plan.as_deref(),
            )));
        }
    }

    apply_steers(&mut steers, &mut history, assignment);
    let answer = if !past_deadline(now_ms(), start, config.bounds.deadline_ms) {
        model.wrap_up(&history).unwrap_or_default()
    } else {
        String::new()
    };
    let (read_ledger, seen_agents_md) = session_extras(tools, compaction.fold_passes);
    finish_with_extras(
        Status::MaxTurns,
        answer,
        history,
        plan,
        &compaction,
        read_ledger,
        seen_agents_md,
    )
}

fn ensure_schema_in_history(history: &mut Vec<Message>, schema: Option<&Value>) {
    if let Some(schema) = schema {
        let note = format!("{}{schema}", crate::compaction::SCHEMA_NUDGE_PREFIX);
        let present = history
            .iter()
            .any(|message| matches!(message, Message::Nudge(text) if text == &note));
        if !present {
            let has_assistant = history
                .iter()
                .any(|message| matches!(message, Message::Assistant { .. }));
            if has_assistant {
                // Never insert before existing assistant turns: mutating an
                // earlier prefix invalidates provider-bound thinking signatures
                // and busts the cached prompt prefix.
                history.push(Message::Nudge(note));
            } else {
                let insert_at = usize::from(!history.is_empty());
                history.insert(insert_at, Message::Nudge(note));
            }
        }
    }
}

fn ensure_plan_in_history(history: &mut Vec<Message>, plan: Option<&str>) {
    if let Some(plan) = plan {
        let note = format!("Current plan:\n{plan}");
        let latest = history.iter().rev().find_map(|message| match message {
            Message::Nudge(text) if text.starts_with("Current plan:\n") => Some(text),
            _ => None,
        });
        if latest != Some(&note) {
            history.push(Message::Nudge(note));
        }
    }
}

fn ensure_assignment_state_in_history(
    history: &mut Vec<Message>,
    assignment: Option<&AssignmentState>,
) {
    if let Some(note) = assignment.and_then(AssignmentState::render) {
        let latest = history.iter().rev().find_map(|message| match message {
            Message::Nudge(text) if text.starts_with(ASSIGNMENT_STATE_PREFIX) => Some(text),
            _ => None,
        });
        if latest != Some(&note) {
            history.push(Message::Nudge(note));
        }
    }
}

fn restore_after_compaction(
    history: &mut Vec<Message>,
    schema: Option<&Value>,
    assignment: Option<&AssignmentState>,
    plan: Option<&str>,
    include_progress_nudge: bool,
) {
    ensure_schema_in_history(history, schema);
    ensure_assignment_state_in_history(history, assignment);
    ensure_plan_in_history(history, plan);
    if include_progress_nudge {
        history.push(Message::Nudge(progress_assessment_nudge(assignment, plan)));
    }
}

fn progress_assessment_nudge(assignment: Option<&AssignmentState>, plan: Option<&str>) -> String {
    let mut out = STUCK_NUDGE.to_string();
    if let Some(a) = assignment {
        if !a.objective.is_empty() {
            out.push_str("\nObjective: ");
            out.push_str(&truncate_chars(&a.objective, 512));
        }
        if !a.remaining.is_empty() {
            out.push_str("\nRemaining:");
            for item in &a.remaining {
                out.push_str("\n- ");
                out.push_str(item);
            }
        }
        if let Some(blocker) = &a.blocker {
            out.push_str("\nBlocker: ");
            out.push_str(blocker);
        }
    }
    if assignment.is_none_or(|a| a.remaining.is_empty())
        && let Some(plan) = plan
    {
        out.push_str("\nCurrent plan:\n");
        out.push_str(&truncate_chars(plan, 512));
    }
    out
}

fn past_deadline(now: u64, start: u64, deadline_ms: u64) -> bool {
    now.saturating_sub(start) >= deadline_ms
}

fn format_turn_meter(
    elapsed_ms: u64,
    deadline_ms: u64,
    turns_used: u32,
    max_turns: u32,
) -> Option<String> {
    if deadline_ms == 0 || deadline_ms == u64::MAX {
        return None;
    }
    let elapsed_s = elapsed_ms / 1_000;
    let deadline_s = deadline_ms / 1_000;
    if max_turns == u32::MAX {
        Some(format!("[elapsed: {elapsed_s}s / {deadline_s}s]"))
    } else {
        Some(format!(
            "[elapsed: {elapsed_s}s / {deadline_s}s | turn: {turns_used}/{max_turns}]"
        ))
    }
}

/// The compaction passes this conversation has run and the running summary they
/// built. A stored session carries these counts into the run that resumes it.
#[derive(Default)]
struct Compaction {
    stub_passes: u32,
    fold_passes: u32,
    emergency_truncations: u64,
    summary: String,
    last_usage: Option<(u64, Vec<Message>)>,
    /// Minimum estimated tokens before another `Pressure::Stub` pass may mutate
    /// the prefix when a prior pass could not bring usage below `STUB_AT`.
    stub_cooldown_until_tokens: u64,
}

impl Compaction {
    fn from_session(stored: &SessionState) -> Self {
        Self {
            stub_passes: stored.stub_passes,
            fold_passes: stored.fold_passes,
            emergency_truncations: stored.emergency_truncations,
            summary: crate::compaction::enforce_summary_bound(&stored.summary),
            last_usage: None,
            stub_cooldown_until_tokens: stored.stub_cooldown_until_tokens,
        }
    }

    /// The first history index the running summary does not cover. Index 0 is
    /// the task (plus index 1 when pinned to an `answer_schema` nudge); once a
    /// fold has run, its summary or omission note follows the pinned prefix.
    fn first_unsummarized(&self, history: &[Message]) -> usize {
        crate::compaction::pinned_prefix_len(history).max(1) + usize::from(self.fold_passes > 0)
    }
}

/// Transactional fold used by both `Pressure::Fold` and second
/// context-length overflow recovery.
///
/// Tries the cache-preserving [`ModelClient::compact_on_prefix`] fast path
/// first; if unsupported, errored, or invalid, falls back cleanly to the
/// chunked [`ModelClient::summarize`] loop. If both fail, truncate complete
/// batches from the oldest middle. Only cancellation or a deadline stops the turn.
fn fold_history(
    history: &mut Vec<Message>,
    fold_window: u32,
    budget_window: u32,
    model: &mut dyn ModelClient,
    tools: &mut dyn ToolHost,
    compaction: &mut Compaction,
    check_stop: &mut dyn FnMut(&mut Vec<Message>) -> Option<Status>,
) -> Option<Status> {
    use crate::compaction::{summary_budget, summary_chunks, validate_compaction_summary};

    let middle_start = compaction.first_unsummarized(history);
    let middle_end = crate::compaction::recent_start(history, fold_window);
    if middle_end <= middle_start {
        return None;
    }
    let original_len = history.len();
    if let Some(status) = check_stop(history) {
        return Some(status);
    }

    let prefix = model.compact_on_prefix(
        &history[..original_len],
        crate::compaction::ON_PREFIX_COMPACTION_PROMPT,
    );
    // The tool-free path is the retry. Clients without a prefix path get
    // one retry there instead, shared by the entire fold.
    let mut retry = prefix.is_none();
    let mut summary = prefix
        .and_then(Result::ok)
        .and_then(|raw| validate_compaction_summary(&raw).ok());
    let budget = summary_budget(budget_window, &compaction.summary);
    if summary.is_none() && budget > 0 {
        for chunk in summary_chunks(&history[middle_start..middle_end], budget) {
            let carried = summary.as_ref().unwrap_or(&compaction.summary);
            let mut request = vec![Message::Nudge(format!("Summary so far: {carried}"))];
            request.extend(chunk);
            loop {
                if let Some(status) = check_stop(history) {
                    return Some(status);
                }
                summary = model
                    .summarize(&request)
                    .and_then(|raw| validate_compaction_summary(&raw))
                    .ok();
                if summary.is_some() || !retry {
                    break;
                }
                retry = false;
            }
            if summary.is_none() {
                break;
            }
        }
    }
    if let Some(status) = check_stop(history) {
        return Some(status);
    }

    let (cut, window, mut note) = if let Some(summary) = summary {
        compaction.summary = summary;
        (middle_end, fold_window, compaction.summary.clone())
    } else {
        // Keep the last committed summary, never a partially folded chunk.
        let dropped = crate::compaction::emergency_drop_count(&history[middle_start..middle_end]);
        compaction.emergency_truncations += 1;
        // Zero skill-body budget keeps reload references without restoring dropped calls.
        (
            middle_start + dropped,
            0,
            format!(
                "{}\n[{dropped} older messages omitted after summary failure]",
                compaction.summary
            ),
        )
    };
    if let Some(jobs_note) = tools.active_jobs_note() {
        note.push_str(&format!("\n\n{jobs_note}"));
    }
    // Steers received during summarization are not covered by this fold.
    let mut folded = crate::compaction::fold_before(&history[..original_len], &note, window, cut);
    folded.extend(history.drain(original_len..));
    *history = folded;
    compaction.fold_passes += 1;
    compaction.stub_cooldown_until_tokens = 0;
    tools.reset_seen_agents_md();
    tools.reset_skill_routing();
    None
}

fn contains_ascii_word(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let nlen = needle.len();
    if nlen == 0 || bytes.len() < nlen {
        return false;
    }
    let mut pos = 0;
    while let Some(idx) = haystack[pos..].find(needle) {
        let start = pos + idx;
        let end = start + nlen;
        let left_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        pos = start + 1;
    }
    false
}

/// Heuristic fallback for untyped [`ModelErrorKind::Other`] errors.
///
/// Explicitly excludes HTTP 429 / rate-limit / TPM / `"please wait"` messages
/// so rate-limit errors mentioning `"too many tokens"` never trigger emergency
/// compaction.
fn is_context_length_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    if contains_ascii_word(&lower, "429")
        || contains_ascii_word(&lower, "tpm")
        || lower.contains("rate limit")
        || lower.contains("rate_limit")
        || lower.contains("ratelimit")
        || lower.contains("too many requests")
        || lower.contains("tokens per minute")
        || lower.contains("please wait")
        || lower.contains("retry after")
        || lower.contains("retry-after")
        || lower.contains("throttl")
        || lower.contains("quota exceeded")
    {
        return false;
    }
    lower.contains("prompt is too long")
        || lower.contains("prompt too long")
        || lower.contains("prompt 超长")
        || lower.contains("context_length_exceeded")
        || lower.contains("context length exceeded")
        || lower.contains("maximum context length")
        || lower.contains("context window exceeded")
        || lower.contains("exceeds the context window")
        || lower.contains("configured input limit")
        || lower.contains("input is too long")
        || lower.contains("context window")
        || lower.contains("too many tokens")
}

/// Compacts the history when its estimated size reaches a threshold: at the stub
/// threshold the bulky middle outputs are stubbed with hysteresis, and at the
/// fold threshold the middle is summarized by a tool-free model call.
fn compact_if_needed(
    history: &mut Vec<Message>,
    bounds: Bounds,
    model: &mut dyn ModelClient,
    tools: &mut dyn ToolHost,
    compaction: &mut Compaction,
    offload_dir: Option<&std::path::Path>,
    check_stop: &mut dyn FnMut(&mut Vec<Message>) -> Option<Status>,
) -> Option<Status> {
    let window = bounds.effective_compaction_window();
    let used = crate::compaction::estimate_context_tokens(
        history,
        compaction
            .last_usage
            .as_ref()
            .map(|(tokens, history)| (*tokens, history.as_slice())),
        bounds.fixed_overhead_tokens,
    );
    let reset_at = (f64::from(window) * crate::compaction::STUB_TARGET) as u64;
    match crate::compaction::pressure(used, u64::from(window)) {
        crate::compaction::Pressure::None => {
            // Only clear persisted stub cooldown when backed by authoritative
            // provider usage. On step 1 of a resumed turn `last_usage` is None
            // and the 4 B/tok heuristic can undercount JSON/code by ~2x, which
            // would otherwise erase the cooldown and force a mid-turn bust on
            // step 2 (observed live on TraceId=38999f8a1ac7500954573ae15ffbfe66).
            if used <= reset_at && compaction.last_usage.is_some() {
                compaction.stub_cooldown_until_tokens = 0;
            }
            None
        }
        crate::compaction::Pressure::Stub => {
            if used < compaction.stub_cooldown_until_tokens {
                return None;
            }
            let before_idx = crate::compaction::recent_turns_floor(history);
            let hysteresis =
                ((f64::from(window) * crate::compaction::STUB_HYSTERESIS) as u64).max(1);
            let min_shed_bytes = crate::compaction::MIN_STUB_SHED_BYTES;
            let before_obs_bytes = crate::compaction::observation_bytes(history);
            // Include retrieval handles in the estimate without writing files.
            let stub = |dry_run| {
                crate::compaction::stub_before_index_until(
                    history,
                    before_idx,
                    None,
                    window,
                    offload_dir,
                    dry_run,
                )
            };
            let candidate = stub(true);
            if candidate != *history {
                let candidate_shed = before_obs_bytes
                    .saturating_sub(crate::compaction::observation_bytes(&candidate));
                if candidate_shed < min_shed_bytes {
                    compaction.stub_cooldown_until_tokens = used.saturating_add(hysteresis);
                    return None;
                }
                *history = if offload_dir.is_some() {
                    stub(false)
                } else {
                    candidate
                };
                compaction.stub_passes += 1;
                let after = crate::compaction::estimate_context_tokens(
                    history,
                    compaction
                        .last_usage
                        .as_ref()
                        .map(|(tokens, history)| (*tokens, history.as_slice())),
                    bounds.fixed_overhead_tokens,
                );
                // Enforce hysteresis after every stub pass: if non-stubbable
                // history keeps context near or above `STUB_AT`, require at
                // least `STUB_HYSTERESIS` of additional window growth before
                // mutating the prefix again (killing rolling per-turn busts).
                compaction.stub_cooldown_until_tokens = after.saturating_add(hysteresis);
            }
            None
        }
        crate::compaction::Pressure::Fold => fold_history(
            history,
            window,
            bounds.context_window,
            model,
            tools,
            compaction,
            check_stop,
        ),
    }
}

/// Applies the control messages waiting now, returning steers separately so
/// callers can place them in chronological order relative to assistant turns.
fn drain_control_with_steers(
    control: &mut dyn ControlSource,
    inbox: &mut Vec<Control>,
    steers: &mut Vec<String>,
) -> Option<Status> {
    let mut canceled = false;
    for msg in control.poll() {
        match msg {
            Control::Steer(text) => steers.push(text),
            Control::Cancel(_) => canceled = true,
            approval @ Control::Approval { .. } => inbox.push(approval),
        }
    }
    canceled.then_some(Status::Canceled)
}

fn apply_steers(
    steers: &mut Vec<String>,
    history: &mut Vec<Message>,
    assignment: &mut AssignmentState,
) {
    for text in steers.drain(..) {
        assignment.record_redirect(&text);
        history.push(Message::User(text));
    }
}

/// Applies the control messages waiting now. A steer becomes a user message; a
/// cancel ends the run. An approval is kept in `inbox` until the `ask` it answers
/// asks for it: the embedder may decide before the loop reaches the call.
#[cfg(test)]
fn drain_control(
    control: &mut dyn ControlSource,
    history: &mut Vec<Message>,
    inbox: &mut Vec<Control>,
) -> Option<Status> {
    let mut steers = Vec::new();
    let status = drain_control_with_steers(control, inbox, &mut steers);
    history.extend(steers.into_iter().map(Message::User));
    status
}

fn finish_with_extras(
    status: Status,
    answer: String,
    history: Vec<Message>,
    plan: Option<String>,
    compaction: &Compaction,
    read_ledger: BTreeMap<String, u64>,
    seen_agents_md: Vec<String>,
) -> Outcome {
    let completed = status == Status::Completed;
    let mut outcome = finish_pending_with_extras(
        status,
        history.clone(),
        plan,
        compaction,
        Vec::new(),
        read_ledger,
        seen_agents_md,
    );
    if completed {
        outcome.session.history.push(Message::Assistant {
            text: answer.clone(),
            reasoning: None,
            reasoning_blocks_json: None,
            tool_calls: Vec::new(),
        });
    }
    if !answer.is_empty() || !matches!(outcome.status, Status::MaxTurns | Status::Deadline) {
        outcome.answer = answer;
    }
    outcome
}

/// Ends a run whose last turn left `pending` calls unanswered. They are named in
/// the session so a resumed run knows which calls never produced an observation.
#[cfg(test)]
fn finish_pending(
    status: Status,
    history: Vec<Message>,
    plan: Option<String>,
    compaction: &Compaction,
    pending: Vec<String>,
) -> Outcome {
    finish_pending_with_extras(
        status,
        history,
        plan,
        compaction,
        pending,
        BTreeMap::new(),
        Vec::new(),
    )
}

fn finish_pending_with_extras(
    status: Status,
    history: Vec<Message>,
    plan: Option<String>,
    compaction: &Compaction,
    pending: Vec<String>,
    read_ledger: BTreeMap<String, u64>,
    seen_agents_md: Vec<String>,
) -> Outcome {
    let answer = if matches!(status, Status::MaxTurns | Status::Deadline) {
        history
            .iter()
            .rev()
            .find_map(|message| match message {
                Message::Assistant { text, .. } if !text.is_empty() => Some(text.clone()),
                _ => None,
            })
            .unwrap_or_default()
    } else {
        String::new()
    };
    Outcome {
        status,
        answer,
        session: SessionState {
            history: history.clone(),
            summary: compaction.summary.clone(),
            plan,
            stub_passes: compaction.stub_passes,
            fold_passes: compaction.fold_passes,
            emergency_truncations: compaction.emergency_truncations,
            stub_cooldown_until_tokens: compaction.stub_cooldown_until_tokens,
            pending_call_ids: pending,
            read_ledger,
            seen_agents_md,
            pinned_mcp_instructions: BTreeMap::new(),
            pinned_skills_catalog: None,
            assignment: None,
        },
        history,
    }
}

/// How a call may be scheduled within a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BatchClass {
    /// May share a batch with other read-only calls and run in parallel.
    ReadOnly,
    /// May share a batch with other fan-out calls; the group runs through `invoke_group`.
    FanOut,
    /// Always a batch of its own, run in order.
    Serial,
}

/// Splits a turn's call indices into execution batches. A batch of up to
/// `MAX_PARALLEL_READ_ONLY` consecutive read-only calls, or of consecutive
/// fan-out calls, may run together; any other call forms a batch of its own so
/// that writes stay serial and in order.
fn plan_batches(calls: &[ToolCall], class_of: impl Fn(&str) -> BatchClass) -> Vec<Vec<usize>> {
    let mut batches: Vec<Vec<usize>> = Vec::new();
    let mut open: Option<BatchClass> = None;
    for (idx, call) in calls.iter().enumerate() {
        let class = class_of(&call.name);
        match batches.last_mut() {
            Some(batch)
                if class != BatchClass::Serial
                    && open == Some(class)
                    && (class == BatchClass::FanOut || batch.len() < MAX_PARALLEL_READ_ONLY) =>
            {
                batch.push(idx);
            }
            _ => {
                batches.push(vec![idx]);
                open = Some(class);
            }
        }
    }
    batches
}

/// Runs one turn's calls and returns one entry per call, in call order. An entry
/// is `None` when `can_run` refused the call, so the caller can tell a skipped
/// call from one that ran. Each batch from `plan_batches` runs in order; calls in
/// a read-only batch run against the same tool state. A fan-out batch is admitted
/// call by call, then its admitted calls run together through `invoke_group`.
fn run_calls(
    calls: &[ToolCall],
    plan_enabled: bool,
    gate: &mut Gate<'_>,
    can_run: &mut dyn FnMut() -> bool,
) -> Vec<Option<ToolResultData>> {
    let available = available_tools(gate.tools.specs(), plan_enabled);
    let mut results: Vec<Option<ToolResultData>> = vec![None; calls.len()];
    for batch in plan_batches(calls, |name| batch_class(gate.tools, name)) {
        if batch_class(gate.tools, &calls[batch[0]].name) != BatchClass::FanOut {
            for idx in batch {
                let call = &calls[idx];
                gate.sink.tool_call(call);
                if !*gate.canceled && can_run() {
                    results[idx] = Some(run_one(call, &available, gate, can_run));
                    poll_after_result(gate);
                }
                report_result(gate.sink, call, results[idx].as_ref());
            }
            continue;
        }
        let mut admitted = Vec::new();
        for &idx in &batch {
            gate.sink.tool_call(&calls[idx]);
            if *gate.canceled || !can_run() {
                continue;
            }
            match admit(&calls[idx], &available, gate, can_run) {
                Admission::Run => admitted.push(idx),
                Admission::Refused(observation) => results[idx] = Some(observation),
            }
            poll_after_result(gate);
        }
        if !admitted.is_empty() && !*gate.canceled && can_run() {
            let group: Vec<ToolCall> = admitted.iter().map(|&idx| calls[idx].clone()).collect();
            let offload_dir = gate.tools.offload_dir().map(std::path::Path::to_path_buf);
            let outputs = gate.tools.invoke_group(&group);
            for (&idx, (output, is_error)) in admitted.iter().zip(outputs) {
                emit_tool_output(gate.sink, &calls[idx], &output);
                results[idx] = Some(ToolResultData {
                    text: cap_tool_output(&calls[idx], output, is_error, offload_dir.as_deref()),
                    blocks: Vec::new(),
                    is_error,
                });
            }
            poll_after_result(gate);
        }
        for idx in batch {
            report_result(gate.sink, &calls[idx], results[idx].as_ref());
        }
    }
    results
}

fn report_result(sink: &mut dyn EventSink, call: &ToolCall, result: Option<&ToolResultData>) {
    match result {
        Some(obs) => sink.tool_result_blocks(&call.id, &obs.text, &obs.blocks, obs.is_error),
        None => sink.tool_result_blocks(&call.id, NOT_RUN, &[], true),
    }
}

fn batch_class(tools: &dyn ToolHost, name: &str) -> BatchClass {
    if tools.is_fan_out(name) {
        BatchClass::FanOut
    } else if tools.is_read_only(name) {
        BatchClass::ReadOnly
    } else {
        BatchClass::Serial
    }
}

/// Applies the control that arrives after a tool result (§2.3). A cancel sets
/// `canceled`; a steer is kept for the next step; an approval waits in the inbox.
fn poll_after_result(gate: &mut Gate<'_>) {
    for msg in gate.control.poll() {
        match msg {
            Control::Cancel(_) => *gate.canceled = true,
            Control::Steer(text) => gate.steers.push(text),
            approval @ Control::Approval { .. } => gate.inbox.push(approval),
        }
    }
}

/// The names a call may use this run. `update_plan` is present only when the
/// plan is enabled.
fn available_tools(mut specs: Vec<String>, plan_enabled: bool) -> Vec<String> {
    if plan_enabled {
        specs.push(tools::UPDATE_PLAN.to_string());
    }
    specs
}

/// The borrows one tool call needs, bundled so `run_one` takes the call, the
/// available names, the gate and the deadline check.
struct Gate<'a> {
    tools: &'a mut dyn ToolHost,
    active_skills: &'a mut std::collections::HashMap<String, Option<String>>,
    policy: &'a mut dyn PolicyGate,
    sink: &'a mut dyn EventSink,
    plan: &'a mut Option<String>,
    assignment: &'a mut AssignmentState,
    control: &'a mut dyn ControlSource,
    inbox: &'a mut Vec<Control>,
    steers: &'a mut Vec<String>,
    canceled: &'a mut bool,
}

fn run_one(
    call: &ToolCall,
    available: &[String],
    gate: &mut Gate<'_>,
    can_run: &mut dyn FnMut() -> bool,
) -> ToolResultData {
    if let Admission::Refused(observation) = admit(call, available, gate, can_run) {
        return observation;
    }
    if call.name == tools::UPDATE_PLAN {
        let text = plan_text(&call.args_json);
        gate.sink.plan(&text);
        *gate.plan = Some(text.clone());
        gate.assignment.sync_from_plan(&text);
        return ToolResultData {
            text: tools::cap_result(&text),
            blocks: Vec::new(),
            is_error: false,
        };
    }
    if call.name == "load_skill"
        && let Ok(args) = serde_json::from_str::<serde_json::Value>(&call.args_json)
        && let Some(name) = args["name"].as_str()
        && let Some(rev) = gate.active_skills.get(name)
    {
        let mut stub = serde_json::json!({
            "skill": name,
            "alreadyLoaded": true,
            "note": "Already loaded in this conversation; follow the instructions above without reloading."
        });
        if let Some(revision) = rev {
            stub["revision"] = serde_json::json!(revision);
        }
        let text = stub.to_string();
        emit_tool_output(gate.sink, call, &text);
        return ToolResultData {
            text,
            blocks: Vec::new(),
            is_error: false,
        };
    }
    let offload_dir = gate.tools.offload_dir().map(std::path::Path::to_path_buf);
    let mut res = gate.tools.invoke_rich(call);
    normalize_and_cap_tool_result(call, &mut res, offload_dir.as_deref());
    if call.name == "load_skill"
        && !res.is_error
        && let Ok(args) = serde_json::from_str::<serde_json::Value>(&call.args_json)
        && let Some(name) = args["name"].as_str()
        && let Ok(body) = serde_json::from_str::<serde_json::Value>(&res.text)
        && body["skillMd"].is_string()
    {
        let rev = body["revision"].as_str().map(str::to_owned);
        gate.active_skills.insert(name.to_owned(), rev);
    }
    emit_tool_output(gate.sink, call, &res.text);
    res
}

/// Normalizes and budgets ALL textual content across `res.text` and `res.blocks`
/// together so text is never duplicated or stored uncapped in conversation history.
///
/// - If `res.blocks` contains only `ContentBlock::Text` items (no images, audio,
///   or resource links), distinct text is collapsed into `res.text`, capped/offloaded
///   once, and `res.blocks` is cleared.
/// - If `res.blocks` is mixed (text + non-text blocks), redundant `Text` blocks
///   already contained in `res.text` are dropped; if total text across `res.text`
///   and remaining `Text` blocks exceeds `RESULT_CAP_CHARS`, all textual content is
///   collapsed into `res.text` and capped/offloaded once while non-text blocks stay
///   intact.
fn normalize_and_cap_tool_result(
    call: &ToolCall,
    res: &mut ToolResultData,
    offload: Option<&std::path::Path>,
) {
    let has_non_text = res
        .blocks
        .iter()
        .any(|b| !matches!(b, ContentBlock::Text(_)));

    if !has_non_text {
        for block in res.blocks.drain(..) {
            if let ContentBlock::Text(t) = block
                && !t.is_empty()
                && (res.text.is_empty() || !res.text.contains(t.as_str()))
            {
                if !res.text.is_empty() {
                    res.text.push('\n');
                }
                res.text.push_str(&t);
            }
        }
        let text = std::mem::take(&mut res.text);
        res.text = cap_tool_output(call, text, res.is_error, offload);
        return;
    }

    // Mixed result: drop redundant Text blocks already covered by `res.text`.
    let existing_text = res.text.clone();
    res.blocks.retain(|block| match block {
        ContentBlock::Text(t) => {
            !t.is_empty() && (existing_text.is_empty() || !existing_text.contains(t.as_str()))
        }
        _ => true,
    });

    let total_text_chars: usize = res.text.chars().count()
        + res
            .blocks
            .iter()
            .map(|b| match b {
                ContentBlock::Text(t) => t.chars().count(),
                _ => 0,
            })
            .sum::<usize>();

    if total_text_chars > tools::RESULT_CAP_CHARS {
        let mut non_text = Vec::with_capacity(res.blocks.len());
        for block in res.blocks.drain(..) {
            match block {
                ContentBlock::Text(t) => {
                    if !res.text.is_empty() {
                        res.text.push('\n');
                    }
                    res.text.push_str(&t);
                }
                other => non_text.push(other),
            }
        }
        res.blocks = non_text;
        let text = std::mem::take(&mut res.text);
        res.text = cap_tool_output(call, text, res.is_error, offload);
    }
}

fn cap_tool_output(
    call: &ToolCall,
    output: String,
    is_error: bool,
    offload: Option<&std::path::Path>,
) -> String {
    let paged = call.name == "read_file"
        && !is_error
        && serde_json::from_str::<Value>(&call.args_json)
            .ok()
            .and_then(|args| {
                args.as_object().map(|obj| {
                    obj.contains_key("offset")
                        || obj.contains_key("limit")
                        || obj.contains_key("column")
                })
            })
            .unwrap_or(false);
    if paged {
        if output.chars().count() > tools::RESULT_CAP_CHARS {
            format!(
                "{}\n[Read the remainder with read_file using offset and column.]",
                tools::cap_result(&output)
            )
        } else {
            output
        }
    } else {
        tools::cap_result_with_offload(&output, &call.id, offload)
    }
}

/// Whether a call may execute: it must name an available tool, and the policy
/// must allow it, after any `ask` is approved.
enum Admission {
    Run,
    Refused(ToolResultData),
}

impl Admission {
    fn refused(text: String) -> Self {
        Self::Refused(ToolResultData {
            text,
            blocks: Vec::new(),
            is_error: true,
        })
    }
}

fn admit(
    call: &ToolCall,
    available: &[String],
    gate: &mut Gate<'_>,
    can_run: &mut dyn FnMut() -> bool,
) -> Admission {
    if !available.iter().any(|name| name == &call.name) {
        return Admission::refused(tools::unknown_tool_observation(&call.name, available));
    }
    match gate.policy.check(call) {
        Verdict::Deny(reason) => return Admission::refused(tools::cap_result(&reason)),
        Verdict::Ask(id) => {
            match await_approval(&id, gate.control, gate.inbox, gate.steers, can_run) {
                Decision::Approved if !can_run() => {
                    return Admission::refused("approval timed out".to_string());
                }
                Decision::Approved => {}
                Decision::Denied => {
                    return Admission::refused("approval denied".to_string());
                }
                Decision::TimedOut => {
                    return Admission::refused("approval timed out".to_string());
                }
                Decision::Canceled => {
                    *gate.canceled = true;
                    return Admission::refused("run canceled while awaiting approval".to_string());
                }
            }
        }
        Verdict::Allow => {}
    }
    Admission::Run
}

/// How an `ask` was resolved. Only `Approved` lets the call run.
#[derive(Debug, PartialEq, Eq)]
enum Decision {
    Approved,
    Denied,
    TimedOut,
    Canceled,
}

/// Pause between polls while an approval is awaited. `poll` never blocks, so
/// without it the wait would spin for as long as a person takes to decide.
const APPROVAL_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(20);

/// Waits for the decision on `id`: first from `inbox`, where an early decision
/// may already wait, then by polling until one arrives, the run is canceled, or
/// `can_run` refuses. A cancel is reported, not discarded, so the run stops. A
/// steer that arrives meanwhile is kept for the next step.
fn await_approval(
    id: &str,
    control: &mut dyn ControlSource,
    inbox: &mut Vec<Control>,
    steers: &mut Vec<String>,
    can_run: &mut dyn FnMut() -> bool,
) -> Decision {
    loop {
        let mut canceled = false;
        for msg in control.poll() {
            match msg {
                Control::Cancel(_) => canceled = true,
                Control::Steer(text) => steers.push(text),
                approval @ Control::Approval { .. } => inbox.push(approval),
            }
        }
        if canceled {
            return Decision::Canceled;
        }
        if !can_run() {
            return Decision::TimedOut;
        }
        if let Some(decision) = take_decision(id, inbox) {
            return decision;
        }
        std::thread::sleep(APPROVAL_POLL_INTERVAL);
    }
}

/// Removes and returns the decision for `id` from `inbox`, if one is waiting.
fn take_decision(id: &str, inbox: &mut Vec<Control>) -> Option<Decision> {
    let at = inbox
        .iter()
        .position(|msg| matches!(msg, Control::Approval { id: got, .. } if got == id))?;
    match inbox.remove(at) {
        Control::Approval { approved: true, .. } => Some(Decision::Approved),
        Control::Approval {
            approved: false, ..
        } => Some(Decision::Denied),
        _ => None,
    }
}

/// Sends a call's output to the sink as one tool-output delta, keyed by the call
/// id so it stays apart from model text and other calls. Never enters history.
fn emit_tool_output(sink: &mut dyn EventSink, call: &ToolCall, text: &str) {
    if text.is_empty() {
        return;
    }
    sink.delta(Delta {
        msg: call.id.clone(),
        block: 0,
        kind: DeltaKind::ToolOutput,
        offset: 0,
        text: text.to_string(),
    });
}

fn plan_text(args_json: &str) -> String {
    serde_json::from_str::<Value>(args_json)
        .ok()
        .and_then(|v| v.get("plan").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_else(|| args_json.to_string())
}

#[cfg(test)]
mod tests {
    #[test]
    fn deadline_retains_last_assistant_text() {
        let history = vec![Message::Assistant {
            text: "work completed so far".into(),
            reasoning: None,
            reasoning_blocks_json: None,
            tool_calls: Vec::new(),
        }];
        let outcome = finish_pending(
            Status::Deadline,
            history,
            None,
            &Compaction::default(),
            Vec::new(),
        );
        assert_eq!(outcome.status, Status::Deadline);
        assert_eq!(outcome.answer, "work completed so far");
    }

    #[test]
    fn oversized_tool_error_keeps_exit_status_and_lossless_output() {
        let dir = tempfile::tempdir().unwrap();
        let call = call("bash", "{}");
        let original = format!("exit code 4\n{}\nfailed", "界".repeat(10_001));
        let mut result = ToolResultData {
            text: original.clone(),
            is_error: true,
            blocks: vec![],
        };
        normalize_and_cap_tool_result(&call, &mut result, Some(dir.path()));
        assert!(result.is_error);
        assert!(result.text.starts_with("exit code 4\n"));
        assert!(result.text.ends_with("failed"));
        assert!(result.text.chars().count() <= 10_000);
        assert_eq!(
            std::fs::read_to_string(dir.path().join("bash-__.txt")).unwrap(),
            original
        );
    }

    #[test]
    fn paginated_read_caps_oversized_lines_without_offloading() {
        let output = "x".repeat(crate::tools::RESULT_CAP_CHARS + 1);
        let paged = call("read_file", r#"{"path":"file","offset":1}"#);
        let capped = cap_tool_output(&paged, output.clone(), false, None);
        assert!(capped.contains("output truncated"));
        assert!(capped.contains("offset and column"));
        assert_ne!(cap_tool_output(&paged, output.clone(), true, None), output);
        let column_page = call("read_file", r#"{"path":"file","column":2}"#);
        assert!(
            cap_tool_output(&column_page, output.clone(), false, None)
                .contains("offset and column")
        );
        let unpaged = call("read_file", r#"{"path":"file"}"#);
        assert_ne!(
            cap_tool_output(&unpaged, output.clone(), false, None),
            output
        );
    }

    use super::*;

    fn call(name: &str, args: &str) -> ToolCall {
        ToolCall {
            id: format!("{name}-{args}"),
            name: name.to_string(),
            args_json: args.to_string(),
        }
    }

    #[test]
    fn test_fifth_identical_call_triggers_one_nudge() {
        let mut t = StuckTracker::new();
        let c = call("bash", r#"{"command":"ls"}"#);
        let mut actions = Vec::new();
        for _ in 0..6 {
            actions.push(t.record(&c, false));
        }
        assert_eq!(actions[3], StuckAction::None);
        assert_eq!(actions[4], StuckAction::Nudge);
        assert_eq!(actions[5], StuckAction::None, "nudge is one-time");
    }

    #[test]
    fn test_eighth_identical_failing_call_stops_run() {
        let mut t = StuckTracker::with_failure_limit(Some(8));
        let c = call("bash", r#"{"command":"false"}"#);
        let mut last = StuckAction::None;
        for i in 0..8 {
            last = t.record(&c, true);
            if i < 7 {
                assert_ne!(last, StuckAction::Stop, "stopped too early at {i}");
            }
        }
        assert_eq!(last, StuckAction::Stop);
    }

    #[test]
    fn repeated_failures_do_not_stop_without_a_limit() {
        let mut tracker = StuckTracker::new();
        let call = call("bash", "{}");
        for _ in 0..20 {
            assert_ne!(tracker.record(&call, true), StuckAction::Stop);
        }
    }

    #[test]
    fn test_a_success_resets_failure_count() {
        let mut t = StuckTracker::new();
        let c = call("bash", r#"{"command":"x"}"#);
        for _ in 0..7 {
            t.record(&c, true);
        }
        assert_eq!(t.record(&c, false), StuckAction::None);
        for _ in 0..7 {
            assert_ne!(t.record(&c, true), StuckAction::Stop);
        }
    }

    #[test]
    fn test_key_reordered_args_count_as_identical() {
        let mut t = StuckTracker::with_failure_limit(Some(8));
        let mut last = StuckAction::None;
        for i in 0..8 {
            let args = if i % 2 == 0 {
                r#"{"path":"a.txt","old":"x","new":"y"}"#
            } else {
                r#"{"new":"y","old":"x","path":"a.txt"}"#
            };
            last = t.record(&call("edit_file", args), true);
        }
        assert_eq!(last, StuckAction::Stop, "reordered keys are the same call");
    }

    #[test]
    fn test_whitespace_variant_args_count_as_identical() {
        let mut t = StuckTracker::new();
        let mut actions = Vec::new();
        for i in 0..6 {
            let args = if i % 2 == 0 {
                r#"{"command":"ls"}"#
            } else {
                r#"{ "command" : "ls" }"#
            };
            actions.push(t.record(&call("bash", args), false));
        }
        assert_eq!(
            actions[4],
            StuckAction::Nudge,
            "the fifth identical call nudges"
        );
    }

    #[test]
    fn test_canonical_args_sort_keys_and_drop_whitespace() {
        assert_eq!(
            canonical_args(r#"{ "b" : 1, "a" : { "y":2,"x":1 } }"#),
            r#"{"a":{"x":1,"y":2},"b":1}"#
        );
    }

    #[test]
    fn test_malformed_args_keep_their_raw_identity() {
        assert_eq!(canonical_args("{not json"), "{not json");
    }

    #[test]
    fn test_different_args_are_not_identical() {
        let mut t = StuckTracker::new();
        for i in 0..10 {
            let c = call("bash", &format!(r#"{{"command":"step {i}"}}"#));
            assert_eq!(t.record(&c, true), StuckAction::None);
        }
    }

    #[test]
    fn test_read_only_calls_batch_up_to_eight_and_writes_stand_alone() {
        let names = [
            "read_file",
            "read_file",
            "grep",
            "write_file",
            "glob",
            "glob",
        ];
        let calls: Vec<ToolCall> = names
            .iter()
            .enumerate()
            .map(|(i, n)| call(n, &format!("{i}")))
            .collect();
        let class_of = |name: &str| {
            if name == "write_file" {
                BatchClass::Serial
            } else {
                BatchClass::ReadOnly
            }
        };

        let batches = plan_batches(&calls, class_of);

        assert_eq!(batches, vec![vec![0, 1, 2], vec![3], vec![4, 5]]);
    }

    #[test]
    fn test_read_only_batch_is_capped_at_eight() {
        let calls: Vec<ToolCall> = (0..10)
            .map(|i| call("read_file", &format!("{i}")))
            .collect();
        let batches = plan_batches(&calls, |_| BatchClass::ReadOnly);
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].len(), MAX_PARALLEL_READ_ONLY);
        assert_eq!(batches[1].len(), 2);
    }

    #[test]
    fn test_fan_out_calls_batch_together_and_apart_from_reads() {
        let names = ["task", "task", "read_file", "task"];
        let calls: Vec<ToolCall> = names
            .iter()
            .enumerate()
            .map(|(i, n)| call(n, &format!("{i}")))
            .collect();
        let class_of = |name: &str| match name {
            "task" => BatchClass::FanOut,
            "read_file" => BatchClass::ReadOnly,
            _ => BatchClass::Serial,
        };

        let batches = plan_batches(&calls, class_of);

        assert_eq!(batches, vec![vec![0, 1], vec![2], vec![3]]);
    }

    #[test]
    fn test_fan_out_batch_is_not_capped_by_the_read_only_limit() {
        let calls: Vec<ToolCall> = (0..12).map(|i| call("task", &format!("{i}"))).collect();
        let batches = plan_batches(&calls, |_| BatchClass::FanOut);
        assert_eq!(
            batches,
            vec![(0..12).collect::<Vec<usize>>()],
            "the host's concurrency gate queues task calls, so the SDK must submit the whole fan-out"
        );
    }

    #[test]
    fn test_each_history_entry_maps_to_its_chat_role() {
        assert_eq!(Message::User("q".into()).role(), Role::User);
        assert_eq!(Message::Nudge("n".into()).role(), Role::User);
        assert_eq!(
            Message::Assistant {
                text: String::new(),
                reasoning: None,
                reasoning_blocks_json: None,
                tool_calls: Vec::new()
            }
            .role(),
            Role::Assistant,
        );
        assert_eq!(
            Message::Observation {
                call_id: "c".into(),
                output: String::new(),
                blocks: Vec::new(),
                is_error: false
            }
            .role(),
            Role::Tool,
        );
    }

    #[test]
    fn test_schema_absent_accepts_any_answer() {
        assert!(check_answer("not json at all", None).is_ok());
    }

    #[test]
    fn test_schema_rejects_mismatched_answer() {
        let schema = serde_json::json!({"type": "object", "required": ["ok"]});
        assert!(check_answer(r#"{"ok": true}"#, Some(&schema)).is_ok());
        assert!(check_answer(r#"{"nope": 1}"#, Some(&schema)).is_err());
        assert!(check_answer("plain text", Some(&schema)).is_err());
    }

    #[test]
    fn schema_accepts_one_fence_and_reports_instance_paths() {
        let schema = serde_json::json!({"properties": {"count": {"type": "integer"}}});
        assert!(check_answer("```json\n{\"count\":1}\n```", Some(&schema)).is_ok());
        let error = check_answer(r#"{"count":"bad"}"#, Some(&schema)).unwrap_err();
        assert!(error.contains("/count"), "{error}");
    }
}

#[cfg(test)]
mod loop_tests {
    use super::*;
    use std::collections::VecDeque;

    #[derive(Default)]
    struct Recorder {
        deltas: Vec<Delta>,
        plans: Vec<String>,
        texts: Vec<(String, u32, String)>,
        calls: Vec<String>,
        results: Vec<(String, String, bool)>,
    }

    impl EventSink for Recorder {
        fn delta(&mut self, delta: Delta) {
            self.deltas.push(delta);
        }
        fn plan(&mut self, plan: &str) {
            self.plans.push(plan.to_string());
        }
        fn text(&mut self, msg: &str, block: u32, text: &str) {
            self.texts.push((msg.to_string(), block, text.to_string()));
        }
        fn tool_call(&mut self, call: &ToolCall) {
            self.calls.push(call.id.clone());
        }
        fn tool_result(&mut self, id: &str, output: &str, is_error: bool) {
            self.results
                .push((id.to_string(), output.to_string(), is_error));
        }
    }

    struct ScriptedModel {
        turns: VecDeque<Turn>,
        seen: Vec<Vec<Message>>,
        seen_plans: Vec<Option<String>>,
    }

    impl ModelClient for ScriptedModel {
        fn respond(
            &mut self,
            history: &[Message],
            plan: Option<&str>,
            pieces: &mut dyn FnMut(StreamPiece),
        ) -> Result<Turn, ModelError> {
            self.seen.push(history.to_vec());
            self.seen_plans.push(plan.map(str::to_string));
            let turn = self
                .turns
                .pop_front()
                .ok_or_else(|| ModelError::other("script exhausted"))?;
            if !turn.text.is_empty() {
                pieces(StreamPiece {
                    block: 0,
                    kind: DeltaKind::Text,
                    text: turn.text.clone(),
                });
            }
            Ok(turn)
        }
    }

    struct Tools {
        known: Vec<&'static str>,
        fail_with: Option<String>,
    }

    impl ToolHost for Tools {
        fn specs(&self) -> Vec<String> {
            self.known.iter().map(|s| s.to_string()).collect()
        }
        fn is_read_only(&self, _name: &str) -> bool {
            true
        }
        fn invoke(&mut self, call: &ToolCall) -> Result<String, String> {
            match &self.fail_with {
                Some(e) => Err(e.clone()),
                None => Ok(format!("ran {}", call.name)),
            }
        }
    }

    struct Policy {
        deny: Option<&'static str>,
    }

    impl PolicyGate for Policy {
        fn check(&mut self, _call: &ToolCall) -> Verdict {
            match self.deny {
                Some(reason) => Verdict::Deny(reason.to_string()),
                None => Verdict::Allow,
            }
        }
    }

    fn turn_call(name: &str, args: &str) -> Turn {
        Turn {
            text: String::new(),
            reasoning: None,
            reasoning_blocks_json: None,
            tool_calls: vec![ToolCall {
                id: format!("id-{name}"),
                name: name.to_string(),
                args_json: args.to_string(),
            }],
        }
    }

    fn final_turn(text: &str) -> Turn {
        Turn {
            text: text.to_string(),
            reasoning: None,
            reasoning_blocks_json: None,
            tool_calls: Vec::new(),
        }
    }

    fn bounds(max_turns: u32) -> Bounds {
        Bounds {
            max_turns,
            deadline_ms: u64::MAX,
            context_window: u32::MAX,
            compaction_window: None,
            fixed_overhead_tokens: 0,
        }
    }

    fn run_with(
        model: &mut ScriptedModel,
        tools: &mut Tools,
        policy: &mut Policy,
        sink: &mut Recorder,
        config: &RunConfig<'_>,
    ) -> Outcome {
        let mut clock = 0u64;
        run("task", config, model, tools, policy, sink, &mut || {
            clock += 1;
            clock
        })
    }

    struct UsageModel {
        turns: VecDeque<Turn>,
        usage: VecDeque<Option<u64>>,
        last_usage: Option<u64>,
        requests: Vec<Vec<Message>>,
    }

    impl ModelClient for UsageModel {
        fn respond(
            &mut self,
            history: &[Message],
            _plan: Option<&str>,
            _pieces: &mut dyn FnMut(StreamPiece),
        ) -> Result<Turn, ModelError> {
            self.requests.push(history.to_vec());
            self.last_usage = self.usage.pop_front().unwrap_or(None);
            Ok(self.turns.pop_front().unwrap())
        }

        fn last_input_tokens(&self) -> Option<u64> {
            self.last_usage
        }
    }

    struct ImageTools;

    impl ToolHost for ImageTools {
        fn specs(&self) -> Vec<String> {
            vec!["image".into()]
        }

        fn is_read_only(&self, _: &str) -> bool {
            false
        }

        fn invoke(&mut self, _: &ToolCall) -> Result<String, String> {
            unreachable!()
        }

        fn invoke_rich(&mut self, call: &ToolCall) -> ToolResultData {
            let count = call.args_json.parse::<usize>().unwrap();
            ToolResultData {
                // One inline result can clear the byte floor without exceeding the character cap.
                text: "界".repeat(8_100),
                blocks: (0..count)
                    .map(|i| ContentBlock::ImageRef {
                        mime_type: "image/png".into(),
                        sha256: format!("{}-{i}", call.id),
                        bytes: 100,
                    })
                    .collect(),
                is_error: false,
            }
        }
    }

    #[test]
    fn soft_window_clamps_to_physical_context() {
        use crate::compaction::{Pressure, pressure};
        let mut limits = Bounds {
            context_window: 1_000_000,
            ..bounds(1)
        };
        let window = u64::from(limits.effective_compaction_window());
        assert_eq!(pressure(111_999, window), Pressure::None);
        assert_eq!(pressure(112_000, window), Pressure::Stub);
        assert_eq!(pressure(135_999, window), Pressure::Stub);
        assert_eq!(pressure(136_000, window), Pressure::Fold);
        limits.compaction_window = Some(200_000);
        assert_eq!(limits.effective_compaction_window(), 200_000);
        limits.context_window = 10_000;
        assert_eq!(limits.effective_compaction_window(), 10_000);
    }

    #[test]
    fn reported_usage_drives_pressure_across_loop_turns() {
        let mut model = UsageModel {
            turns: VecDeque::from([
                turn_call("image", "0"),
                turn_call("image", "0"),
                turn_call("image", "0"),
                final_turn("done"),
            ]),
            usage: VecDeque::from([Some(112_000), None, None, None]),
            last_usage: None,
            requests: Vec::new(),
        };
        let config = RunConfig {
            bounds: Bounds {
                context_window: 1_000_000,
                ..bounds(5)
            },
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let out = run(
            "task",
            &config,
            &mut model,
            &mut ImageTools,
            &mut Policy { deny: None },
            &mut Recorder::default(),
            &mut || 0,
        );
        assert_eq!(out.status, Status::Completed);
        assert!(
            out.session.stub_passes > 0,
            "reported usage remains the baseline when later responses omit usage"
        );
        assert!(
            matches!(&model.requests[3][2], Message::Observation { output, .. } if output == crate::compaction::STUB_TEXT)
        );
    }

    #[test]
    fn plan_and_evicted_images_remain_stable_through_stubbing() {
        let mut model = UsageModel {
            turns: VecDeque::from([
                turn_call("update_plan", r#"{"plan":"inspect"}"#),
                turn_call("image", "4"),
                turn_call("image", "10"),
                turn_call("image", "0"),
                turn_call("image", "0"),
                final_turn("done"),
            ]),
            usage: VecDeque::from([None, None, None, Some(70_000), Some(1), None]),
            last_usage: None,
            requests: Vec::new(),
        };
        let config = RunConfig {
            bounds: Bounds {
                context_window: 100_000,
                ..bounds(6)
            },
            plan_enabled: true,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let out = run(
            "task",
            &config,
            &mut model,
            &mut ImageTools,
            &mut Policy { deny: None },
            &mut Recorder::default(),
            &mut || 0,
        );
        assert_eq!(out.status, Status::Completed);
        assert!(model.requests[1].starts_with(&model.requests[0]));
        assert!(model.requests[2].starts_with(&model.requests[1]));
        let before = &model.requests[3];
        let after = &model.requests[4];
        assert!(model.requests[5].starts_with(after));
        let placeholder = |history: &[Message]| {
            history
                .iter()
                .find_map(|m| match m {
                    Message::Observation { blocks, .. } if blocks.len() == 10 => {
                        Some(blocks.clone())
                    }
                    _ => None,
                })
                .unwrap()
        };
        let before_blocks = placeholder(before);
        let after_blocks = placeholder(after);
        assert_eq!(
            before_blocks[0],
            ContentBlock::Text(crate::compaction::IMAGE_EVICTED_TEXT.into())
        );
        assert_eq!(
            before_blocks, after_blocks,
            "stub passes must not restore an evicted recent image"
        );
        assert!(out.session.stub_passes > 0);
    }

    #[test]
    fn test_unknown_tool_is_observed_and_run_continues() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([turn_call("run_tests", "{}"), final_turn("done")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["bash"],
            fail_with: Some("error: unknown tool `run_tests`. Available tools: bash".into()),
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_with(&mut model, &mut tools, &mut policy, &mut sink, &config);

        assert_eq!(out.status, Status::Completed);
        assert_eq!(out.answer, "done");
        let observed = out.history.iter().any(|m| matches!(m, Message::Observation { is_error: true, output, .. } if output.contains("unknown tool")));
        assert!(observed, "unknown tool must become an error observation");
    }

    #[test]
    fn test_policy_deny_becomes_the_observation() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([
                turn_call("bash", r#"{"command":"rm -rf /"}"#),
                final_turn("ok"),
            ]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["bash"],
            fail_with: None,
        };
        let mut policy = Policy {
            deny: Some("destructive command"),
        };
        let mut sink = Recorder::default();
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_with(&mut model, &mut tools, &mut policy, &mut sink, &config);

        let denied = out.history.iter().any(|m| matches!(m, Message::Observation { output, is_error: true, .. } if output == "destructive command"));
        assert!(denied, "a deny verdict must be the observation text");
        // The embedder sees the call and its refusal as final events, and the
        // answer's text under the second model message's id.
        assert_eq!(sink.calls, vec!["id-bash".to_string()]);
        assert_eq!(
            sink.results,
            vec![(
                "id-bash".to_string(),
                "destructive command".to_string(),
                true
            )]
        );
        assert_eq!(
            sink.texts,
            vec![("model-2".to_string(), 0, "ok".to_string())]
        );
    }

    #[test]
    fn test_turn_limit_stops_the_run() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([
                turn_call("bash", "{\"command\":\"a\"}"),
                turn_call("bash", "{\"command\":\"b\"}"),
            ]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["bash"],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let config = RunConfig {
            bounds: bounds(2),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_with(&mut model, &mut tools, &mut policy, &mut sink, &config);

        assert_eq!(out.status, Status::MaxTurns);
    }

    #[test]
    fn test_plan_is_appended_to_history() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([
                turn_call("update_plan", r#"{"plan":"1. read 2. edit"}"#),
                final_turn("done"),
            ]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["bash"],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: true,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_with(&mut model, &mut tools, &mut policy, &mut sink, &config);

        assert_eq!(sink.plans, vec!["1. read 2. edit".to_string()]);
        assert_eq!(model.seen_plans[0], None);
        assert_eq!(model.seen_plans[1].as_deref(), Some("1. read 2. edit"));
        assert!(
            out.history
                .iter()
                .any(|m| matches!(m, Message::Nudge(n) if n == "Current plan:\n1. read 2. edit"))
        );
    }

    #[test]
    fn test_fresh_large_plan_triggers_compaction() {
        let plan = "p".repeat(80_000);
        let args = serde_json::json!({ "plan": plan }).to_string();
        let mut model = ScriptedModel {
            turns: VecDeque::from([
                turn_call("image", "0"),
                turn_call("image", "0"),
                turn_call("update_plan", &args),
                final_turn("done"),
            ]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = ImageTools;
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let config = RunConfig {
            bounds: Bounds {
                context_window: 72_000,
                ..bounds(5)
            },
            plan_enabled: true,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let mut clock = 0u64;
        let out = run(
            "task",
            &config,
            &mut model,
            &mut tools,
            &mut policy,
            &mut sink,
            &mut || {
                clock += 1;
                clock
            },
        );

        assert_eq!(out.status, Status::Completed);
        assert_eq!(out.session.stub_passes, 1);
        assert_eq!(model.seen_plans[0], None);
        assert_eq!(model.seen_plans[3].as_deref(), Some(plan.as_str()));
        assert!(
            matches!(
                &out.history[2],
                Message::Observation { output, .. } if output == crate::compaction::STUB_TEXT
            ),
            "fresh large plan overhead must trigger stubbing of the turn before recent_turns_floor"
        );
        assert_eq!(config.bounds.fixed_overhead_tokens, 0);
    }

    #[test]
    fn test_model_text_reaches_sink_as_flushed_delta_and_not_history() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([final_turn("hello world")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec![],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_with(&mut model, &mut tools, &mut policy, &mut sink, &config);

        assert_eq!(out.status, Status::Completed);
        let text: String = sink.deltas.iter().map(|d| d.text.as_str()).collect();
        assert_eq!(text, "hello world");
        assert!(
            sink.deltas
                .iter()
                .all(|d| d.msg == "model-1" && d.kind == DeltaKind::Text)
        );
        assert_eq!(
            sink.texts,
            vec![("model-1".to_string(), 0, "hello world".to_string())],
            "the final text replaces the deltas under the same msg and block"
        );
        assert_eq!(sink.deltas[0].offset, 0);
        let assistant_texts: Vec<&str> = out
            .history
            .iter()
            .filter_map(|m| match m {
                Message::Assistant { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(out.answer, "hello world");
        assert!(
            assistant_texts.is_empty(),
            "a final turn is returned as the outcome, and its streamed deltas are not kept in history"
        );
    }

    /// A model that streams two pieces and records how many deltas the sink had
    /// received between them. The count is shared through a cell, because the
    /// model callback and the sink are both live during `respond`.
    struct MidStreamModel {
        delivered: std::rc::Rc<std::cell::Cell<usize>>,
        seen_before_second_piece: Option<usize>,
    }

    impl ModelClient for MidStreamModel {
        fn respond(
            &mut self,
            _history: &[Message],
            _plan: Option<&str>,
            pieces: &mut dyn FnMut(StreamPiece),
        ) -> Result<Turn, ModelError> {
            pieces(StreamPiece {
                block: 0,
                kind: DeltaKind::Text,
                text: "first".into(),
            });
            self.seen_before_second_piece = Some(self.delivered.get());
            pieces(StreamPiece {
                block: 0,
                kind: DeltaKind::Text,
                text: " second".into(),
            });
            Ok(final_turn("first second"))
        }
    }

    #[derive(Default)]
    struct CountingSink {
        delivered: std::rc::Rc<std::cell::Cell<usize>>,
    }

    impl EventSink for CountingSink {
        fn delta(&mut self, _delta: Delta) {
            self.delivered.set(self.delivered.get() + 1);
        }
        fn plan(&mut self, _plan: &str) {}
    }

    #[test]
    fn test_first_delta_reaches_sink_before_respond_returns() {
        let delivered = std::rc::Rc::new(std::cell::Cell::new(0usize));
        let mut model = MidStreamModel {
            delivered: delivered.clone(),
            seen_before_second_piece: None,
        };
        let mut tools = Tools {
            known: vec![],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = CountingSink { delivered };
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let mut clock = 0u64;
        run(
            "task",
            &config,
            &mut model,
            &mut tools,
            &mut policy,
            &mut sink,
            &mut || {
                clock += 1;
                clock
            },
        );
        assert_eq!(
            model.seen_before_second_piece,
            Some(1),
            "the first delta must be delivered at once, not held until respond returns"
        );
    }

    /// Block 0 buffers a piece, then the model stalls past the flush interval and
    /// pushes into block 1. Block 0 is then stale, so it must be flushed at that
    /// boundary. The count is read after block 1's push returns.
    struct StallingModel {
        delivered: std::rc::Rc<std::cell::Cell<usize>>,
        seen_after_next_block_piece: Option<usize>,
    }

    impl ModelClient for StallingModel {
        fn respond(
            &mut self,
            _history: &[Message],
            _plan: Option<&str>,
            pieces: &mut dyn FnMut(StreamPiece),
        ) -> Result<Turn, ModelError> {
            let text = |block: u32, s: &str| StreamPiece {
                block,
                kind: DeltaKind::Text,
                text: s.into(),
            };
            pieces(text(0, "one"));
            pieces(text(0, " two"));
            std::thread::sleep(std::time::Duration::from_millis(80));
            pieces(text(1, "next"));
            self.seen_after_next_block_piece = Some(self.delivered.get());
            Ok(final_turn("one two next"))
        }
    }

    #[test]
    fn test_stalled_block_is_flushed_at_next_piece_boundary() {
        let delivered = std::rc::Rc::new(std::cell::Cell::new(0usize));
        let mut model = StallingModel {
            delivered: delivered.clone(),
            seen_after_next_block_piece: None,
        };
        let mut tools = Tools {
            known: vec![],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = CountingSink { delivered };
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let mut clock = 0u64;
        run(
            "task",
            &config,
            &mut model,
            &mut tools,
            &mut policy,
            &mut sink,
            &mut || {
                clock += 1;
                clock
            },
        );
        assert_eq!(
            model.seen_after_next_block_piece,
            Some(3),
            "block 0's stale piece must flush at block 1's boundary: first, buffered, and block 1's first"
        );
    }

    #[test]
    fn test_tool_output_is_sent_as_tool_output_deltas() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([turn_call("bash", r#"{"command":"ls"}"#), final_turn("done")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["bash"],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        run_with(&mut model, &mut tools, &mut policy, &mut sink, &config);

        let output: Vec<&Delta> = sink
            .deltas
            .iter()
            .filter(|d| d.kind == DeltaKind::ToolOutput)
            .collect();
        assert_eq!(output.len(), 1, "one tool-output delta per call");
        assert_eq!(output[0].text, "ran bash");
        assert_eq!(output[0].offset, 0);
    }

    /// A model whose single turn takes `cost_ms` on the shared clock. The loop's
    /// pre-call deadline check runs at time 0, so it passes; only a check after
    /// `respond` can see that the turn overran the deadline.
    struct SlowModel {
        clock: std::rc::Rc<std::cell::Cell<u64>>,
        cost_ms: u64,
        turn: Option<Turn>,
    }

    impl ModelClient for SlowModel {
        fn respond(
            &mut self,
            _history: &[Message],
            _plan: Option<&str>,
            _pieces: &mut dyn FnMut(StreamPiece),
        ) -> Result<Turn, ModelError> {
            self.clock.set(self.clock.get() + self.cost_ms);
            self.turn
                .take()
                .ok_or_else(|| ModelError::other("script exhausted"))
        }
    }

    fn run_over_deadline(model: &mut SlowModel, tools: &mut Tools) -> Outcome {
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let config = RunConfig {
            bounds: Bounds {
                max_turns: 5,
                deadline_ms: 10,
                context_window: u32::MAX,
                compaction_window: None,
                fixed_overhead_tokens: 0,
            },
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let clock = model.clock.clone();
        run(
            "task",
            &config,
            model,
            tools,
            &mut policy,
            &mut sink,
            &mut || clock.get(),
        )
    }

    #[test]
    fn test_final_answer_after_deadline_is_not_completed() {
        let clock = std::rc::Rc::new(std::cell::Cell::new(0));
        let mut model = SlowModel {
            clock,
            cost_ms: 100,
            turn: Some(final_turn("late answer")),
        };
        let mut tools = Tools {
            known: vec![],
            fail_with: None,
        };
        let out = run_over_deadline(&mut model, &mut tools);
        assert_eq!(out.status, Status::Deadline);
    }

    #[test]
    fn test_tool_calls_after_deadline_do_not_execute() {
        let clock = std::rc::Rc::new(std::cell::Cell::new(0));
        let mut model = SlowModel {
            clock,
            cost_ms: 100,
            turn: Some(turn_call("bash", r#"{"command":"rm -rf x"}"#)),
        };
        let mut tools = Tools {
            known: vec!["bash"],
            fail_with: None,
        };
        let out = run_over_deadline(&mut model, &mut tools);
        assert_eq!(out.status, Status::Deadline);
        assert!(
            out.history
                .iter()
                .all(|m| !matches!(m, Message::Observation { .. })),
            "no tool may run once the deadline has passed"
        );
    }

    #[test]
    fn test_policy_deny_reason_is_capped_in_history() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([turn_call("bash", r#"{"command":"ls"}"#), final_turn("done")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["bash"],
            fail_with: None,
        };
        struct DenyAll(String);
        impl PolicyGate for DenyAll {
            fn check(&mut self, _call: &ToolCall) -> Verdict {
                Verdict::Deny(self.0.clone())
            }
        }
        let mut policy = DenyAll("x".repeat(tools::RESULT_CAP_CHARS + 500));
        let mut sink = Recorder::default();
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let mut clock = 0u64;
        let out = run(
            "task",
            &config,
            &mut model,
            &mut tools,
            &mut policy,
            &mut sink,
            &mut || {
                clock += 1;
                clock
            },
        );

        let observation = out
            .history
            .iter()
            .find_map(|m| match m {
                Message::Observation { output, .. } => Some(output.clone()),
                _ => None,
            })
            .expect("the denied call leaves an observation");
        assert!(
            observation.contains("output truncated"),
            "a deny reason longer than the cap must be cut"
        );
        assert!(observation.chars().count() <= tools::RESULT_CAP_CHARS + 100);
    }

    #[test]
    fn test_update_plan_text_is_capped_in_history() {
        let huge_plan = "p".repeat(tools::RESULT_CAP_CHARS + 500);
        let args = format!(r#"{{"plan":"{huge_plan}"}}"#);
        let mut model = ScriptedModel {
            turns: VecDeque::from([turn_call(tools::UPDATE_PLAN, &args), final_turn("done")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec![],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: true,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_with(&mut model, &mut tools, &mut policy, &mut sink, &config);

        let observation = out
            .history
            .iter()
            .find_map(|m| match m {
                Message::Observation { output, .. } => Some(output.clone()),
                _ => None,
            })
            .expect("update_plan leaves an observation");
        assert!(observation.contains("output truncated"));
        assert!(observation.chars().count() <= tools::RESULT_CAP_CHARS + 100);
    }

    #[test]
    fn test_model_error_fails_the_run_not_stuck() {
        let mut model = ScriptedModel {
            turns: VecDeque::new(),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec![],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_with(&mut model, &mut tools, &mut policy, &mut sink, &config);

        assert_eq!(out.status, Status::Failed);
        assert!(out.answer.contains("script exhausted"));
    }

    #[test]
    fn test_loop_builds_unknown_tool_listing_from_available_tools() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([turn_call("run_tests", "{}"), final_turn("done")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["bash", "read_file"],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_with(&mut model, &mut tools, &mut policy, &mut sink, &config);

        let observation = out.history.iter().find_map(|m| match m {
            Message::Observation {
                output,
                is_error: true,
                ..
            } => Some(output.clone()),
            _ => None,
        });
        assert_eq!(
            observation.as_deref(),
            Some("error: unknown tool `run_tests`. Available tools: bash, read_file"),
        );
    }

    #[test]
    fn test_update_plan_is_unknown_when_plan_is_disabled() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([
                turn_call("update_plan", r#"{"plan":"x"}"#),
                final_turn("done"),
            ]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["bash"],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_with(&mut model, &mut tools, &mut policy, &mut sink, &config);

        assert!(
            sink.plans.is_empty(),
            "a disabled plan tool must not emit plan events"
        );
        assert!(out.history.iter().any(|m| matches!(m, Message::Observation { output, is_error: true, .. } if output.contains("unknown tool `update_plan`"))));
    }

    #[test]
    fn test_policy_gates_update_plan_too() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([
                turn_call("update_plan", r#"{"plan":"x"}"#),
                final_turn("done"),
            ]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["bash"],
            fail_with: None,
        };
        let mut policy = Policy {
            deny: Some("plans locked"),
        };
        let mut sink = Recorder::default();
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: true,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_with(&mut model, &mut tools, &mut policy, &mut sink, &config);

        assert!(
            sink.plans.is_empty(),
            "a denied update_plan must not change the plan"
        );
        assert!(out.history.iter().any(|m| matches!(m, Message::Observation { output, is_error: true, .. } if output == "plans locked")));
    }

    #[test]
    fn test_deadline_stops_before_model_call() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([final_turn("never")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec![],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let config = RunConfig {
            bounds: Bounds {
                max_turns: 5,
                deadline_ms: 0,
                context_window: u32::MAX,
                compaction_window: None,
                fixed_overhead_tokens: 0,
            },
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_with(&mut model, &mut tools, &mut policy, &mut sink, &config);

        assert_eq!(out.status, Status::Deadline);
        assert!(model.seen.is_empty());
    }

    #[test]
    fn test_invalid_structured_answer_retries_once_then_fails() {
        let schema = serde_json::json!({"type": "object"});
        let mut model = ScriptedModel {
            turns: VecDeque::from([final_turn("not json"), final_turn("still not json")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec![],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: Some(&schema),
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_with(&mut model, &mut tools, &mut policy, &mut sink, &config);

        assert_eq!(out.status, Status::Failed);
        assert!(
            out.history
                .iter()
                .any(|m| matches!(m, Message::Nudge(n) if n.starts_with(SCHEMA_RETRY)))
        );
    }

    #[test]
    fn schema_repair_limit_and_validation_feedback_reach_model() {
        let schema = serde_json::json!({"properties": {"count": {"type": "integer"}}});
        let mut model = ScriptedModel {
            turns: VecDeque::from([
                final_turn(r#"{"count":"bad"}"#),
                final_turn(r#"{"count":1}"#),
            ]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec![],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: Some(&schema),
            answer_repair_attempts: Some(1),
            max_identical_failures: None,
        };
        let out = run_with(&mut model, &mut tools, &mut policy, &mut sink, &config);
        assert_eq!(out.status, Status::Completed);
        assert!(
            model.seen[0]
                .iter()
                .any(|m| matches!(m, Message::Nudge(text) if text.contains("\"count\"")))
        );
        assert!(
            model.seen[1]
                .iter()
                .any(|m| matches!(m, Message::Nudge(text) if text.contains("/count")))
        );
    }

    /// Hands out `batches` one per poll. Polling past the script fails the test,
    /// so a wait that never gets its decision ends in a clear failure, not a hang.
    struct Scripted {
        batches: VecDeque<Vec<Control>>,
        polls: u32,
    }

    impl ControlSource for Scripted {
        fn poll(&mut self) -> Vec<Control> {
            self.polls += 1;
            assert!(
                self.polls <= 1_000,
                "control was polled {} times with the script exhausted",
                self.polls
            );
            self.batches.pop_front().unwrap_or_default()
        }
    }

    #[test]
    fn cancel_does_not_discard_later_steers_in_a_polled_batch() {
        let batch = || {
            vec![
                Control::Cancel("stop".into()),
                Control::Steer("keep this".into()),
            ]
        };
        let mut source = Scripted {
            batches: VecDeque::from([batch()]),
            polls: 0,
        };
        let mut history = Vec::new();
        let mut inbox = Vec::new();
        assert_eq!(
            drain_control(&mut source, &mut history, &mut inbox),
            Some(Status::Canceled)
        );
        assert_eq!(history, vec![Message::User("keep this".into())]);

        let mut source = Scripted {
            batches: VecDeque::from([batch()]),
            polls: 0,
        };
        let mut steers = Vec::new();
        assert_eq!(
            await_approval("id", &mut source, &mut inbox, &mut steers, &mut || true),
            Decision::Canceled
        );
        assert_eq!(steers, vec!["keep this"]);
    }

    #[test]
    fn test_steer_is_a_user_message_before_the_next_model_call() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([turn_call("run_tests", "{}"), final_turn("done")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["run_tests"],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let mut control = Scripted {
            batches: VecDeque::from([
                vec![],
                vec![],
                vec![],
                vec![Control::Steer("use cargo".to_string())],
            ]),
            polls: 0,
        };
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_steered(
            &mut model,
            &mut tools,
            &mut policy,
            &mut sink,
            &mut control,
            &config,
        );

        assert_eq!(out.status, Status::Completed);
        let second_call = &model.seen[1];
        assert_eq!(
            second_call.last(),
            Some(&Message::User("use cargo".to_string()))
        );
    }

    #[test]
    fn test_cancel_stops_at_the_next_step_as_canceled() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([turn_call("run_tests", "{}"), final_turn("never")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["run_tests"],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let mut control = Scripted {
            batches: VecDeque::from([
                vec![],
                vec![],
                vec![],
                vec![Control::Cancel("enough".to_string())],
            ]),
            polls: 0,
        };
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_steered(
            &mut model,
            &mut tools,
            &mut policy,
            &mut sink,
            &mut control,
            &config,
        );

        assert_eq!(out.status, Status::Canceled);
        assert_eq!(model.seen.len(), 1, "no model call after cancel");
    }

    #[test]
    fn test_ask_waits_for_approval_then_runs_the_tool() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([turn_call("run_tests", "{}"), final_turn("done")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["run_tests"],
            fail_with: None,
        };
        let mut policy = AskPolicy {
            asks: 0,
            id: "id-run_tests".to_string(),
        };
        let mut sink = Recorder::default();
        let mut control = Scripted {
            batches: VecDeque::from([
                vec![],
                vec![Control::Approval {
                    id: "id-run_tests".to_string(),
                    approved: true,
                }],
            ]),
            polls: 0,
        };
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_steered(
            &mut model,
            &mut tools,
            &mut policy,
            &mut sink,
            &mut control,
            &config,
        );

        assert_eq!(out.status, Status::Completed);
        assert!(out.history.iter().any(|m| matches!(
            m,
            Message::Observation { output, is_error: false, .. } if output == "ran run_tests"
        )));
    }

    #[test]
    fn test_ask_denied_by_approval_returns_the_refusal_to_the_model() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([turn_call("run_tests", "{}"), final_turn("done")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["run_tests"],
            fail_with: None,
        };
        let mut policy = AskPolicy {
            asks: 0,
            id: "id-run_tests".to_string(),
        };
        let mut sink = Recorder::default();
        let mut control = Scripted {
            batches: VecDeque::from([
                vec![],
                vec![Control::Approval {
                    id: "id-run_tests".to_string(),
                    approved: false,
                }],
            ]),
            polls: 0,
        };
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_steered(
            &mut model,
            &mut tools,
            &mut policy,
            &mut sink,
            &mut control,
            &config,
        );

        assert_eq!(out.status, Status::Completed);
        assert!(out.history.iter().any(|m| matches!(
            m,
            Message::Observation { is_error: true, output, .. } if output == "approval denied"
        )));
    }

    #[test]
    fn test_approval_that_arrives_before_its_ask_still_resolves_it() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([turn_call("run_tests", "{}"), final_turn("done")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["run_tests"],
            fail_with: None,
        };
        let mut policy = AskPolicy {
            asks: 0,
            id: "id-run_tests".to_string(),
        };
        let mut sink = Recorder::default();
        let mut control = Scripted {
            batches: VecDeque::from([vec![Control::Approval {
                id: "id-run_tests".to_string(),
                approved: true,
            }]]),
            polls: 0,
        };
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_steered(
            &mut model,
            &mut tools,
            &mut policy,
            &mut sink,
            &mut control,
            &config,
        );

        assert_eq!(out.status, Status::Completed);
        assert!(out.history.iter().any(|m| matches!(
            m,
            Message::Observation { output, is_error: false, .. } if output == "ran run_tests"
        )));
    }

    #[test]
    fn test_cancel_during_an_approval_stops_the_rest_of_the_turn() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([
                Turn {
                    text: String::new(),
                    reasoning: None,
                    reasoning_blocks_json: None,
                    tool_calls: vec![
                        ToolCall {
                            id: "a".to_string(),
                            name: "run_tests".to_string(),
                            args_json: "{}".to_string(),
                        },
                        ToolCall {
                            id: "b".to_string(),
                            name: "run_tests".to_string(),
                            args_json: "{\"n\":2}".to_string(),
                        },
                    ],
                },
                final_turn("never"),
            ]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["run_tests"],
            fail_with: None,
        };
        let mut policy = AskPolicy {
            asks: 0,
            id: "id-run_tests".to_string(),
        };
        let mut sink = Recorder::default();
        let mut control = Scripted {
            batches: VecDeque::from([
                vec![],
                vec![],
                vec![],
                vec![],
                vec![Control::Cancel("stop now".to_string())],
            ]),
            polls: 0,
        };
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_steered(
            &mut model,
            &mut tools,
            &mut policy,
            &mut sink,
            &mut control,
            &config,
        );

        assert_eq!(out.status, Status::Canceled);
        assert_eq!(
            policy.asks, 1,
            "the second call of the turn must not even be asked about"
        );
    }

    #[test]
    fn test_cancel_between_tool_results_stops_the_next_call_of_the_turn() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([
                Turn {
                    text: String::new(),
                    reasoning: None,
                    reasoning_blocks_json: None,
                    tool_calls: vec![
                        ToolCall {
                            id: "a".to_string(),
                            name: "run_tests".to_string(),
                            args_json: "{}".to_string(),
                        },
                        ToolCall {
                            id: "b".to_string(),
                            name: "run_tests".to_string(),
                            args_json: "{\"n\":2}".to_string(),
                        },
                    ],
                },
                final_turn("never"),
            ]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["run_tests"],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let mut control = Scripted {
            batches: VecDeque::from([vec![], vec![Control::Cancel("stop now".to_string())]]),
            polls: 0,
        };
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_steered(
            &mut model,
            &mut tools,
            &mut policy,
            &mut sink,
            &mut control,
            &config,
        );

        assert_eq!(out.status, Status::Canceled);
        assert!(
            !out.history.iter().any(|m| matches!(
                m,
                Message::Observation { call_id, output, .. }
                    if call_id == "b" && output == "ran run_tests"
            )),
            "the second call must not run after a cancel between the two results"
        );
    }

    #[test]
    fn test_a_canceled_turn_records_its_unanswered_calls_as_pending() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([
                Turn {
                    text: String::new(),
                    reasoning: None,
                    reasoning_blocks_json: None,
                    tool_calls: vec![
                        ToolCall {
                            id: "a".to_string(),
                            name: "run_tests".to_string(),
                            args_json: "{}".to_string(),
                        },
                        ToolCall {
                            id: "b".to_string(),
                            name: "run_tests".to_string(),
                            args_json: "{\"n\":2}".to_string(),
                        },
                    ],
                },
                final_turn("never"),
            ]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["run_tests"],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let mut control = Scripted {
            batches: VecDeque::from([
                vec![],
                vec![],
                vec![],
                vec![Control::Cancel("stop now".to_string())],
            ]),
            polls: 0,
        };
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_steered(
            &mut model,
            &mut tools,
            &mut policy,
            &mut sink,
            &mut control,
            &config,
        );

        assert_eq!(out.session.pending_call_ids, vec!["b".to_string()]);
    }

    #[test]
    fn test_a_stopped_turn_keeps_every_call_paired_with_an_observation() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([
                Turn {
                    text: String::new(),
                    reasoning: None,
                    reasoning_blocks_json: None,
                    tool_calls: vec![
                        ToolCall {
                            id: "a".to_string(),
                            name: "run_tests".to_string(),
                            args_json: "{}".to_string(),
                        },
                        ToolCall {
                            id: "b".to_string(),
                            name: "run_tests".to_string(),
                            args_json: "{\"n\":2}".to_string(),
                        },
                    ],
                },
                final_turn("never"),
            ]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["run_tests"],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let mut control = Scripted {
            batches: VecDeque::from([vec![], vec![Control::Cancel("stop now".to_string())]]),
            polls: 0,
        };
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_steered(
            &mut model,
            &mut tools,
            &mut policy,
            &mut sink,
            &mut control,
            &config,
        );

        for call in out
            .history
            .iter()
            .filter_map(|m| match m {
                Message::Assistant { tool_calls, .. } => Some(tool_calls),
                _ => None,
            })
            .flatten()
        {
            assert!(
                out.history.iter().any(|m| matches!(
                    m,
                    Message::Observation { call_id, .. } if call_id == &call.id
                )),
                "call {} has no observation, so a resumed run would send it unpaired",
                call.id
            );
        }
    }

    fn run_steered(
        model: &mut ScriptedModel,
        tools: &mut Tools,
        policy: &mut dyn PolicyGate,
        sink: &mut Recorder,
        control: &mut Scripted,
        config: &RunConfig<'_>,
    ) -> Outcome {
        let mut clock = 0u64;
        run_with_control(
            "task",
            config,
            RunIo {
                model,
                tools,
                policy,
                sink,
                control,
            },
            &mut || {
                clock += 1;
                clock
            },
        )
    }

    /// A control source whose every poll advances a shared clock, so the deadline
    /// expires while an approval is still being waited for.
    struct TickingControl {
        now: std::rc::Rc<std::cell::Cell<u64>>,
        polls: u32,
    }

    impl ControlSource for TickingControl {
        fn poll(&mut self) -> Vec<Control> {
            self.polls += 1;
            assert!(
                self.polls < 1_000,
                "approval wait ignored the deadline after {} polls",
                self.polls
            );
            self.now.set(self.now.get() + 10);
            Vec::new()
        }
    }

    #[test]
    fn test_ask_with_no_decision_before_deadline_never_runs_the_tool() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([turn_call("run_tests", "{}"), final_turn("done")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["run_tests"],
            fail_with: None,
        };
        let mut policy = AskPolicy {
            asks: 0,
            id: "id-run_tests".to_string(),
        };
        let mut sink = Recorder::default();
        let now = std::rc::Rc::new(std::cell::Cell::new(0u64));
        let mut control = TickingControl {
            now: now.clone(),
            polls: 0,
        };
        let config = RunConfig {
            bounds: Bounds {
                max_turns: 5,
                deadline_ms: 100,
                context_window: u32::MAX,
                compaction_window: None,
                fixed_overhead_tokens: 0,
            },
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let clock = now.clone();

        let out = run_with_control(
            "task",
            &config,
            RunIo {
                model: &mut model,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || clock.get(),
        );

        assert_eq!(out.status, Status::Deadline);
        assert!(!out.history.iter().any(|m| matches!(
            m,
            Message::Observation { output, .. } if output == "ran run_tests"
        )));
        assert!(out.history.iter().any(|m| matches!(
            m,
            Message::Observation { output, is_error: true, .. } if output == "approval timed out"
        )));
    }

    /// Advances the clock by 10 ms per poll and delivers `approve` on the poll
    /// that carries the clock past the deadline, the way a decision that lands
    /// during the wait's final pause does.
    struct LateApprovalControl {
        now: std::rc::Rc<std::cell::Cell<u64>>,
        approve_at_ms: u64,
        id: String,
    }

    impl ControlSource for LateApprovalControl {
        fn poll(&mut self) -> Vec<Control> {
            self.now.set(self.now.get() + 10);
            if self.now.get() >= self.approve_at_ms {
                vec![Control::Approval {
                    id: self.id.clone(),
                    approved: true,
                }]
            } else {
                Vec::new()
            }
        }
    }

    #[test]
    fn test_an_approval_that_lands_after_the_deadline_never_runs_the_tool() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([turn_call("run_tests", "{}"), final_turn("done")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["run_tests"],
            fail_with: None,
        };
        let mut policy = AskPolicy {
            asks: 0,
            id: "id-run_tests".to_string(),
        };
        let mut sink = Recorder::default();
        let now = std::rc::Rc::new(std::cell::Cell::new(0u64));
        let mut control = LateApprovalControl {
            now: now.clone(),
            approve_at_ms: 100,
            id: "id-run_tests".to_string(),
        };
        let config = RunConfig {
            bounds: Bounds {
                max_turns: 5,
                deadline_ms: 100,
                context_window: u32::MAX,
                compaction_window: None,
                fixed_overhead_tokens: 0,
            },
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let clock = now.clone();

        let out = run_with_control(
            "task",
            &config,
            RunIo {
                model: &mut model,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || clock.get(),
        );

        assert_eq!(out.status, Status::Deadline);
        assert!(
            !out.history.iter().any(|m| matches!(
                m,
                Message::Observation { output, .. } if output == "ran run_tests"
            )),
            "an approval decided after the deadline must not run the tool"
        );
    }

    /// Hands out a cancel only once the model has answered, so a cancel that
    /// arrives during a model call is what the loop must act on.
    struct CancelAfterModel {
        model_done: std::rc::Rc<std::cell::Cell<bool>>,
    }

    impl ControlSource for CancelAfterModel {
        fn poll(&mut self) -> Vec<Control> {
            if self.model_done.get() {
                vec![Control::Cancel("stop now".to_string())]
            } else {
                Vec::new()
            }
        }
    }

    /// Answers with `turn` and marks that the call has returned.
    struct FlaggingModel {
        turn: Option<Turn>,
        model_done: std::rc::Rc<std::cell::Cell<bool>>,
    }

    impl ModelClient for FlaggingModel {
        fn respond(
            &mut self,
            _history: &[Message],
            _plan: Option<&str>,
            _pieces: &mut dyn FnMut(StreamPiece),
        ) -> Result<Turn, ModelError> {
            self.model_done.set(true);
            self.turn
                .take()
                .ok_or_else(|| ModelError::other("script exhausted"))
        }
    }

    #[test]
    fn test_cancel_queued_during_a_model_call_stops_before_its_tools_run() {
        let model_done = std::rc::Rc::new(std::cell::Cell::new(false));
        let mut model = FlaggingModel {
            turn: Some(turn_call("run_tests", "{}")),
            model_done: model_done.clone(),
        };
        let mut tools = Tools {
            known: vec!["run_tests"],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let mut control = CancelAfterModel { model_done };
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_with_control(
            "task",
            &config,
            RunIo {
                model: &mut model,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || 0,
        );

        assert_eq!(out.status, Status::Canceled);
        assert!(
            !out.history.iter().any(|m| matches!(
                m,
                Message::Observation { output, .. } if output == "ran run_tests"
            )),
            "a cancel that arrived during the model call must stop the turn before its tools run"
        );
    }

    /// Counts its polls and never answers, so an approval wait runs to its deadline.
    struct SilentControl {
        polls: std::rc::Rc<std::cell::Cell<u32>>,
    }

    impl ControlSource for SilentControl {
        fn poll(&mut self) -> Vec<Control> {
            self.polls.set(self.polls.get() + 1);
            Vec::new()
        }
    }

    #[test]
    fn test_an_approval_wait_pauses_between_polls() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([turn_call("run_tests", "{}"), final_turn("done")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["run_tests"],
            fail_with: None,
        };
        let mut policy = AskPolicy {
            asks: 0,
            id: "id-run_tests".to_string(),
        };
        let mut sink = Recorder::default();
        let polls = std::rc::Rc::new(std::cell::Cell::new(0u32));
        let mut control = SilentControl {
            polls: polls.clone(),
        };
        let config = RunConfig {
            bounds: Bounds {
                max_turns: 5,
                deadline_ms: 50,
                context_window: u32::MAX,
                compaction_window: None,
                fixed_overhead_tokens: 0,
            },
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let started = Instant::now();

        let out = run_with_control(
            "task",
            &config,
            RunIo {
                model: &mut model,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        );

        assert_eq!(out.status, Status::Deadline);
        assert!(
            polls.get() < 1_000,
            "a 50 ms approval wait polled {} times: it spins instead of pausing",
            polls.get()
        );
    }

    /// Answers tool calls with large outputs until its turns run out, and counts
    /// how often it was asked to summarize.
    struct BulkyModel {
        turns: VecDeque<Turn>,
        summaries: u32,
    }

    impl ModelClient for BulkyModel {
        fn respond(
            &mut self,
            _history: &[Message],
            _plan: Option<&str>,
            _pieces: &mut dyn FnMut(StreamPiece),
        ) -> Result<Turn, ModelError> {
            self.turns
                .pop_front()
                .ok_or_else(|| ModelError::other("script exhausted"))
        }

        fn summarize(&mut self, _history: &[Message]) -> Result<String, String> {
            self.summaries += 1;
            Ok("read the files".to_string())
        }
    }

    struct BulkyTools;

    impl ToolHost for BulkyTools {
        fn specs(&self) -> Vec<String> {
            vec!["read_file".to_string()]
        }
        fn is_read_only(&self, _name: &str) -> bool {
            true
        }
        fn invoke(&mut self, _call: &ToolCall) -> Result<String, String> {
            Ok("y".repeat(tools::RESULT_CAP_CHARS))
        }
    }

    #[test]
    fn skill_routing_starts_at_one_and_resumes_after_a_fold() {
        #[derive(Default)]
        struct Router {
            routing: crate::skills::Routing,
            catalog: crate::skills::Catalog,
            attempts: Vec<u32>,
            resets: Vec<u32>,
            step: u32,
        }
        impl ToolHost for Router {
            fn specs(&self) -> Vec<String> {
                BulkyTools.specs()
            }
            fn is_read_only(&self, _: &str) -> bool {
                true
            }
            fn invoke(&mut self, call: &ToolCall) -> Result<String, String> {
                BulkyTools.invoke(call)
            }
            fn reset_skill_routing(&mut self) {
                self.resets.push(self.step);
                self.routing = Default::default();
            }
            fn suggest_skill(
                &mut self,
                input: &str,
                history: &[Message],
                step: u32,
            ) -> Option<String> {
                self.step = step;
                self.routing.select(&self.catalog, input, history, |_, _| {
                    self.attempts.push(step);
                    None
                })
            }
        }
        let mut tools = Router::default();
        tools.catalog.extend_remote("mcp", &[serde_json::json!({
            "name":"debug","server":"team","description":"workflow","revision":"v1","uri":"skill://test"
        })]);
        let mut model = BulkyModel {
            turns: (0..12)
                .map(|_| turn_call("read_file", "{}"))
                .chain([final_turn("done")])
                .collect(),
            summaries: 0,
        };
        let config = RunConfig {
            bounds: Bounds {
                context_window: 11_000,
                ..bounds(20)
            },
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let out = run(
            "task",
            &config,
            &mut model,
            &mut tools,
            &mut Policy { deny: None },
            &mut Recorder::default(),
            &mut || 0,
        );
        assert_eq!(out.status, Status::Completed);
        assert!(out.session.fold_passes > 0);
        assert_eq!(tools.resets.len(), 1 + out.session.fold_passes as usize);
        assert_eq!(tools.resets[0], 0);
        assert_eq!(&tools.attempts[..3], &[1, 2, tools.resets[1] + 1]);
    }

    /// Every call returns `bytes` of output, so a test sets history size directly.
    struct SizedTools {
        bytes: usize,
    }

    impl ToolHost for SizedTools {
        fn specs(&self) -> Vec<String> {
            vec!["read_file".to_string()]
        }
        fn is_read_only(&self, _name: &str) -> bool {
            true
        }
        fn invoke(&mut self, _call: &ToolCall) -> Result<String, String> {
            Ok("y".repeat(self.bytes))
        }
    }

    /// Summarizes only requests that fit `limit_tokens`, and fails the rest the way
    /// a model does when a request exceeds its context window.
    struct RejectingSummaryModel {
        turns: VecDeque<Turn>,
        limit_tokens: u64,
        summary_requests: Vec<u64>,
    }

    impl ModelClient for RejectingSummaryModel {
        fn respond(
            &mut self,
            _history: &[Message],
            _plan: Option<&str>,
            _pieces: &mut dyn FnMut(StreamPiece),
        ) -> Result<Turn, ModelError> {
            self.turns
                .pop_front()
                .ok_or_else(|| ModelError::other("script exhausted"))
        }

        fn summarize(&mut self, history: &[Message]) -> Result<String, String> {
            let tokens = crate::compaction::estimate_tokens(history);
            self.summary_requests.push(tokens);
            if tokens > self.limit_tokens {
                return Err(format!(
                    "summary request of {tokens} tokens exceeds the window"
                ));
            }
            Ok("read three large files".to_string())
        }
    }

    #[test]
    fn test_a_fold_of_an_oversized_middle_never_sends_more_than_the_window() {
        let three_reads = Turn {
            text: String::new(),
            reasoning: None,
            reasoning_blocks_json: None,
            tool_calls: vec![
                ToolCall {
                    id: "a".to_string(),
                    name: "read_file".to_string(),
                    args_json: "{}".to_string(),
                },
                ToolCall {
                    id: "b".to_string(),
                    name: "read_file".to_string(),
                    args_json: "{}".to_string(),
                },
                ToolCall {
                    id: "c".to_string(),
                    name: "read_file".to_string(),
                    args_json: "{}".to_string(),
                },
            ],
        };
        let mut turns = VecDeque::from([three_reads]);
        turns.extend((0..3).map(|_| turn_call("read_file", "{}")));
        turns.push_back(final_turn("done"));
        let window = 12_000u32;
        let mut model = RejectingSummaryModel {
            turns,
            limit_tokens: u64::from(window),
            summary_requests: Vec::new(),
        };
        let mut tools = BulkyTools;
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let mut control = NoControl;
        let config = RunConfig {
            bounds: Bounds {
                max_turns: 40,
                deadline_ms: u64::MAX,
                context_window: window,
                compaction_window: None,
                fixed_overhead_tokens: 0,
            },
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let mut clock = 0u64;

        let out = run_with_control(
            "task",
            &config,
            RunIo {
                model: &mut model,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || {
                clock += 1;
                clock
            },
        );

        assert_ne!(
            out.status,
            Status::Failed,
            "a fold whose summary request would exceed the window must be bounded, not fail the run: {}",
            out.answer
        );
        assert!(model.summary_requests.len() > 1);
        assert!(
            model
                .summary_requests
                .iter()
                .all(|&t| t <= u64::from(window)),
            "every summary request must fit the window, got {:?}",
            model.summary_requests
        );
    }

    /// Summarizes cheaply but advances the shared clock by `cost_ms` per call, so a
    /// fold can carry the run past its deadline. Counts the completions it answers.
    struct ClockedSummaryModel {
        clock: std::rc::Rc<std::cell::Cell<u64>>,
        cost_ms: u64,
        turns: VecDeque<Turn>,
        responds: u32,
    }

    impl ModelClient for ClockedSummaryModel {
        fn respond(
            &mut self,
            _history: &[Message],
            _plan: Option<&str>,
            _pieces: &mut dyn FnMut(StreamPiece),
        ) -> Result<Turn, ModelError> {
            self.responds += 1;
            self.turns
                .pop_front()
                .ok_or_else(|| ModelError::other("script exhausted"))
        }

        fn summarize(&mut self, _history: &[Message]) -> Result<String, String> {
            self.clock.set(self.clock.get() + self.cost_ms);
            Ok("earlier work".to_string())
        }
    }

    #[test]
    fn test_summary_chunks_stop_on_deadline_without_partial_fold() {
        assert_summary_chunks_stop(false);
    }

    #[test]
    fn test_summary_chunks_stop_on_cancel_without_losing_steers() {
        assert_summary_chunks_stop(true);
    }

    fn assert_summary_chunks_stop(cancel: bool) {
        let clock = std::rc::Rc::new(std::cell::Cell::new(0));
        let mut model = ClockedSummaryModel {
            clock: clock.clone(),
            cost_ms: 1,
            turns: VecDeque::new(),
            responds: 0,
        };
        let mut history = vec![
            Message::User("task".to_string()),
            Message::User("x".repeat(100_000)),
        ];
        for _ in 0..4 {
            history.push(Message::Assistant {
                text: "recent".to_string(),
                reasoning: None,
                reasoning_blocks_json: None,
                tool_calls: Vec::new(),
            });
        }
        let mut tools = SizedTools { bytes: 0 };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        struct CancelAfterSummary(std::rc::Rc<std::cell::Cell<u64>>, bool);
        impl ControlSource for CancelAfterSummary {
            fn poll(&mut self) -> Vec<Control> {
                if self.1 && self.0.get() > 0 {
                    vec![
                        Control::Steer("keep this steer".to_string()),
                        Control::Cancel("stop".to_string()),
                    ]
                } else {
                    Vec::new()
                }
            }
        }
        let mut control = CancelAfterSummary(clock.clone(), cancel);
        let config = RunConfig {
            bounds: Bounds {
                max_turns: 2,
                deadline_ms: if cancel { u64::MAX } else { 1 },
                context_window: 20_000,
                compaction_window: None,
                fixed_overhead_tokens: 14_000,
            },
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let out = run_resumed(
            "new input",
            SessionState {
                history: history.clone(),
                ..SessionState::default()
            },
            &config,
            RunIo {
                model: &mut model,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || clock.get(),
        );
        assert_eq!(
            out.status,
            if cancel {
                Status::Canceled
            } else {
                Status::Deadline
            }
        );
        assert_eq!(
            clock.get(),
            1,
            "a stop must prevent the second summary call"
        );
        assert_eq!(out.session.fold_passes, 0);
        assert!(out.session.summary.is_empty());
        let mut expected = history;
        expected.push(Message::User("new input".to_string()));
        if cancel {
            expected.push(Message::User("keep this steer".to_string()));
        }
        assert_eq!(out.session.history, expected);
        assert_eq!(model.responds, 0);
    }

    #[test]
    fn test_a_deadline_crossed_during_a_fold_skips_the_next_completion() {
        let clock = std::rc::Rc::new(std::cell::Cell::new(0u64));
        let read = |id: &str| Turn {
            text: String::new(),
            reasoning: None,
            reasoning_blocks_json: None,
            tool_calls: vec![ToolCall {
                id: id.to_string(),
                name: "read_file".to_string(),
                args_json: format!("{{\"n\":\"{id}\"}}"),
            }],
        };
        let mut turns: VecDeque<Turn> = (0..4).map(|i| read(&format!("c{i}"))).collect();
        turns.push_back(final_turn("done"));
        let mut model = ClockedSummaryModel {
            clock: clock.clone(),
            cost_ms: 500,
            turns,
            responds: 0,
        };
        let mut tools = SizedTools { bytes: 10_000 };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let mut control = NoControl;
        let config = RunConfig {
            bounds: Bounds {
                max_turns: 40,
                deadline_ms: 1_000,
                context_window: 20_000,
                compaction_window: None,
                fixed_overhead_tokens: 14_000,
            },
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let read_clock = clock.clone();

        let out = run_with_control(
            "task",
            &config,
            RunIo {
                model: &mut model,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || read_clock.get(),
        );

        assert_eq!(out.status, Status::Deadline);
        assert!(
            model.responds < 5,
            "a deadline crossed while summarizing must not start another completion, got {} completions",
            model.responds
        );
    }

    #[test]
    fn test_fixed_request_overhead_counts_toward_the_fold_threshold() {
        let read = |id: &str| Turn {
            text: String::new(),
            reasoning: None,
            reasoning_blocks_json: None,
            tool_calls: vec![ToolCall {
                id: id.to_string(),
                name: "read_file".to_string(),
                args_json: format!("{{\"n\":\"{id}\"}}"),
            }],
        };
        let mut turns: VecDeque<Turn> = (0..5).map(|i| read(&format!("c{i}"))).collect();
        turns.push_back(final_turn("done"));
        let mut model = BulkyModel {
            turns,
            summaries: 0,
        };
        let mut tools = SizedTools { bytes: 10_000 };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let mut control = NoControl;
        let config = RunConfig {
            bounds: Bounds {
                max_turns: 40,
                deadline_ms: u64::MAX,
                context_window: 20_000,
                compaction_window: None,
                fixed_overhead_tokens: 2_000,
            },
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let mut clock = 0u64;

        let out = run_with_control(
            "task",
            &config,
            RunIo {
                model: &mut model,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || {
                clock += 1;
                clock
            },
        );

        assert_eq!(out.status, Status::Completed);
        assert!(
            out.session.stub_passes >= 1,
            "fixed overhead must count toward pressure, so the stub threshold is reached even though the history alone stays under it"
        );
    }

    #[test]
    fn test_a_run_folds_its_middle_at_the_fold_threshold() {
        let read = |id: &str| Turn {
            text: String::new(),
            reasoning: None,
            reasoning_blocks_json: None,
            tool_calls: vec![ToolCall {
                id: id.to_string(),
                name: "read_file".to_string(),
                args_json: format!("{{\"n\":\"{id}\"}}"),
            }],
        };
        let mut turns: VecDeque<Turn> = (0..12).map(|i| read(&format!("c{i}"))).collect();
        turns.push_back(final_turn("done"));
        let mut model = BulkyModel {
            turns,
            summaries: 0,
        };
        let mut tools = BulkyTools;
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let mut control = NoControl;
        let config = RunConfig {
            bounds: Bounds {
                max_turns: 40,
                deadline_ms: u64::MAX,
                context_window: 11_000,
                compaction_window: None,
                fixed_overhead_tokens: 0,
            },
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let mut clock = 0u64;

        let out = run_with_control(
            "task",
            &config,
            RunIo {
                model: &mut model,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || {
                clock += 1;
                clock
            },
        );

        assert_eq!(out.status, Status::Completed);
        assert!(
            out.session.fold_passes >= 2,
            "the context climbs back to the fold threshold after the first fold, so the middle folds again"
        );
        assert!(
            out.session.fold_passes < 12,
            "a fold runs at a threshold crossing, not on every turn"
        );
        assert_eq!(
            out.session.summary, "read the files",
            "the outcome carries the summary so the next run can resume from it"
        );
        assert!(out.history.iter().any(|m| matches!(
            m,
            Message::Nudge(n) if n.starts_with("Summary of earlier work:")
        )));
    }

    #[test]
    fn test_outputs_that_enter_the_middle_after_a_stub_pass_are_stubbed() {
        let read = |id: &str| Turn {
            text: String::new(),
            reasoning: None,
            reasoning_blocks_json: None,
            tool_calls: vec![ToolCall {
                id: id.to_string(),
                name: "read_file".to_string(),
                args_json: format!("{{\"n\":\"{id}\"}}"),
            }],
        };
        let mut turns: VecDeque<Turn> = (0..30).map(|i| read(&format!("c{i}"))).collect();
        turns.push_back(final_turn("done"));
        let mut model = BulkyModel {
            turns,
            summaries: 0,
        };
        let mut tools = BulkyTools;
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let mut control = NoControl;
        let config = RunConfig {
            bounds: Bounds {
                max_turns: 40,
                deadline_ms: u64::MAX,
                context_window: 50_000,
                compaction_window: None,
                fixed_overhead_tokens: 0,
            },
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let mut clock = 0u64;

        let out = run_with_control(
            "task",
            &config,
            RunIo {
                model: &mut model,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || {
                clock += 1;
                clock
            },
        );

        assert_eq!(out.status, Status::Completed);
        assert!(
            out.session.stub_passes >= 2,
            "each new crossing of the stub threshold runs a stub pass, not only the first: {} ran",
            out.session.stub_passes
        );
        assert_eq!(model.summaries, 0, "thirty outputs stay in the stub band");
        let observations: Vec<&str> = out
            .history
            .iter()
            .filter_map(|m| match m {
                Message::Observation { output, .. } => Some(output.as_str()),
                _ => None,
            })
            .collect();
        let stubbed = observations
            .iter()
            .filter(|o| **o == crate::compaction::STUB_TEXT)
            .count();
        let verbatim = observations.len() - stubbed;
        assert!(stubbed > 0, "the middle outputs are stubbed");
        assert!(
            (2..30).contains(&verbatim),
            "only the recent window stays verbatim, not every output: {verbatim} verbatim of 30"
        );
        assert_eq!(
            observations
                .iter()
                .rev()
                .take(verbatim)
                .filter(|o| o.starts_with('y'))
                .count(),
            verbatim,
            "the verbatim outputs are the newest ones, which is where the recent window sits"
        );
    }

    #[test]
    fn test_a_fold_with_no_middle_turns_makes_no_summary_call() {
        let mut model = BulkyModel {
            turns: VecDeque::new(),
            summaries: 0,
        };
        let mut history = vec![
            Message::User("task".to_string()),
            Message::Assistant {
                text: "x".repeat(44_000),
                reasoning: None,
                reasoning_blocks_json: None,
                tool_calls: Vec::new(),
            },
            Message::User("next".to_string()),
        ];
        let mut compaction = Compaction::default();
        let bounds = Bounds {
            max_turns: 1,
            deadline_ms: u64::MAX,
            context_window: 12_000,
            compaction_window: None,
            fixed_overhead_tokens: 0,
        };

        let mut noop_tools = Tools {
            known: vec![],
            fail_with: None,
        };
        let stop = compact_if_needed(
            &mut history,
            bounds,
            &mut model,
            &mut noop_tools,
            &mut compaction,
            None,
            &mut |_| None,
        );
        assert_eq!(stop, None);

        assert_eq!(
            model.summaries, 0,
            "a history whose recent window already holds every turn has no middle to summarize"
        );
        assert_eq!(
            compaction.fold_passes, 0,
            "a fold with nothing to fold must not count as a pass"
        );
        assert!(
            !history.iter().any(|m| matches!(
                m,
                Message::Nudge(n) if n.starts_with("Summary of earlier work:")
            )),
            "a fold with nothing to fold must not add a summary note"
        );
    }

    #[test]
    fn test_a_run_in_the_stub_band_stubs_without_summarizing() {
        let read = |id: &str| Turn {
            text: String::new(),
            reasoning: None,
            reasoning_blocks_json: None,
            tool_calls: vec![ToolCall {
                id: id.to_string(),
                name: "read_file".to_string(),
                args_json: format!("{{\"n\":\"{id}\"}}"),
            }],
        };
        let mut turns: VecDeque<Turn> = (0..8).map(|i| read(&format!("c{i}"))).collect();
        turns.push_back(final_turn("done"));
        let mut model = BulkyModel {
            turns,
            summaries: 0,
        };
        let mut tools = BulkyTools;
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let mut control = NoControl;
        let config = RunConfig {
            bounds: Bounds {
                max_turns: 20,
                deadline_ms: u64::MAX,
                context_window: 27_000,
                compaction_window: None,
                fixed_overhead_tokens: 0,
            },
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let mut clock = 0u64;

        let out = run_with_control(
            "task",
            &config,
            RunIo {
                model: &mut model,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || {
                clock += 1;
                clock
            },
        );

        assert_eq!(out.status, Status::Completed);
        assert_eq!(model.summaries, 0, "the stub band must not summarize");
        assert!(out.history.iter().any(|m| matches!(
            m,
            Message::Observation { output, .. } if output == crate::compaction::STUB_TEXT
        )));
    }

    #[test]
    fn test_cancel_during_an_approval_wait_is_not_lost() {
        let mut model = ScriptedModel {
            turns: VecDeque::from([turn_call("run_tests", "{}"), final_turn("never")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["run_tests"],
            fail_with: None,
        };
        let mut policy = AskPolicy {
            asks: 0,
            id: "id-run_tests".to_string(),
        };
        let mut sink = Recorder::default();
        let mut control = Scripted {
            batches: VecDeque::from([vec![], vec![Control::Cancel("stop now".to_string())]]),
            polls: 0,
        };
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        let out = run_steered(
            &mut model,
            &mut tools,
            &mut policy,
            &mut sink,
            &mut control,
            &config,
        );

        assert_eq!(out.status, Status::Canceled);
        assert!(!out.history.iter().any(|m| matches!(
            m,
            Message::Observation { output, .. } if output == "ran run_tests"
        )));
    }

    #[test]
    fn test_a_completed_answer_reaches_the_model_of_a_resumed_run() {
        let mut first = ScriptedModel {
            turns: VecDeque::from([final_turn("first done")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec![],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let mut control = NoControl;
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let first_out = run_with_control(
            "first task",
            &config,
            RunIo {
                model: &mut first,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || 0,
        );
        assert_eq!(first_out.status, Status::Completed);

        let stored =
            SessionState::decode(&first_out.session.encode()).expect("session round-trips");
        let mut second = ScriptedModel {
            turns: VecDeque::from([final_turn("second done")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec![],
            fail_with: None,
        };
        let mut sink = Recorder::default();
        let out = run_resumed(
            "second task",
            stored,
            &config,
            RunIo {
                model: &mut second,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || 0,
        );

        assert_eq!(out.status, Status::Completed);
        let resumed_sees_the_answer = second.seen[0].iter().any(|m| {
            matches!(
                m,
                Message::Assistant { text, .. } if text == "first done"
            )
        });
        assert!(
            resumed_sees_the_answer,
            "the answer a completed run gave must be in the session the resumed model reads"
        );
    }

    #[test]
    fn test_a_resumed_run_keeps_the_stored_transcript_and_adds_the_input_once() {
        let transcript = vec![
            Message::User("first task".to_string()),
            Message::Assistant {
                text: "did it".to_string(),
                reasoning: None,
                reasoning_blocks_json: None,
                tool_calls: Vec::new(),
            },
        ];
        let stored = SessionState {
            history: transcript.clone(),
            ..SessionState::default()
        };
        let mut model = ScriptedModel {
            turns: VecDeque::from([final_turn("second done")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec![],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let mut control = NoControl;
        let mut clock = 0u64;

        let out = run_resumed(
            "second task",
            stored,
            &config,
            RunIo {
                model: &mut model,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || {
                clock += 1;
                clock
            },
        );

        assert_eq!(out.status, Status::Completed);
        assert_eq!(&out.history[..2], transcript.as_slice());
        assert_eq!(out.history[2], Message::User("second task".to_string()));
        let seen_first_call = &model.seen[0];
        assert_eq!(
            seen_first_call.len(),
            3,
            "the model sees stored turns plus the new input"
        );
    }

    #[test]
    fn test_a_resumed_run_keeps_the_stored_summary_plan_and_counters() {
        let stored = SessionState {
            history: vec![Message::User("first task".to_string())],
            summary: "earlier: read the files".to_string(),
            plan: Some("1. finish".to_string()),
            stub_passes: 1,
            fold_passes: 1,
            pending_call_ids: Vec::new(),
            ..SessionState::default()
        };
        let mut model = ScriptedModel {
            turns: VecDeque::from([final_turn("second done")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec![],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: true,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let mut control = NoControl;
        let mut clock = 0u64;

        let out = run_resumed(
            "second task",
            stored,
            &config,
            RunIo {
                model: &mut model,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || {
                clock += 1;
                clock
            },
        );

        assert_eq!(
            model.seen_plans[0].as_deref(),
            Some("1. finish"),
            "the stored plan is injected into the resumed run"
        );
        assert_eq!(out.session.summary, "earlier: read the files");
        assert_eq!(out.session.plan.as_deref(), Some("1. finish"));
        assert_eq!(out.session.stub_passes, 1);
        assert_eq!(out.session.fold_passes, 1);
    }

    struct AskPolicy {
        asks: u32,
        id: String,
    }

    impl PolicyGate for AskPolicy {
        fn check(&mut self, _call: &ToolCall) -> Verdict {
            self.asks += 1;
            Verdict::Ask(self.id.clone())
        }
    }

    #[test]
    fn test_reactive_prompt_too_long_recovers_and_emits_checkpoints() {
        struct OverflowThenOk {
            calls: usize,
        }
        impl ModelClient for OverflowThenOk {
            fn respond(
                &mut self,
                history: &[Message],
                _plan: Option<&str>,
                _pieces: &mut dyn FnMut(StreamPiece),
            ) -> Result<Turn, ModelError> {
                self.calls += 1;
                match self.calls {
                    1 => Ok(Turn {
                        text: String::new(),
                        reasoning: Some("thinking step 1".to_string()),
                        reasoning_blocks_json: None,
                        tool_calls: vec![ToolCall {
                            id: "c1".to_string(),
                            name: "echo".to_string(),
                            args_json: "{}".to_string(),
                        }],
                    }),
                    2 => Err("400 Bad Request: prompt is too long: 210000 tokens".into()),
                    _ => {
                        assert!(history.iter().any(|m| matches!(
                            m,
                            Message::Observation { output, .. } if output == crate::compaction::STUB_TEXT
                        )), "recovery pass must compact history before retry");
                        Ok(Turn {
                            text: "recovered".to_string(),
                            reasoning: None,
                            reasoning_blocks_json: None,
                            tool_calls: Vec::new(),
                        })
                    }
                }
            }
        }
        struct BigTool;
        impl ToolHost for BigTool {
            fn specs(&self) -> Vec<String> {
                vec!["echo".to_string()]
            }
            fn is_read_only(&self, _: &str) -> bool {
                true
            }
            fn invoke(&mut self, _: &ToolCall) -> Result<String, String> {
                Ok("y".repeat(5_000))
            }
        }
        #[derive(Default)]
        struct RecordingSink {
            checkpoints: usize,
            reasonings: Vec<String>,
        }
        impl EventSink for RecordingSink {
            fn delta(&mut self, _: Delta) {}
            fn plan(&mut self, _: &str) {}
            fn reasoning(&mut self, _: &str, _: u32, text: &str) {
                self.reasonings.push(text.to_string());
            }
            fn checkpoint(&mut self, state: &SessionState) {
                assert!(!state.history.is_empty());
                self.checkpoints += 1;
            }
        }
        struct AllowAll;
        impl PolicyGate for AllowAll {
            fn check(&mut self, _: &ToolCall) -> Verdict {
                Verdict::Allow
            }
        }
        let mut model = OverflowThenOk { calls: 0 };
        let mut tools = BigTool;
        let mut policy = AllowAll;
        let mut sink = RecordingSink::default();
        let config = RunConfig {
            bounds: Bounds {
                max_turns: 5,
                deadline_ms: 60_000,
                context_window: 200_000,
                compaction_window: None,
                fixed_overhead_tokens: 0,
            },
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let out = run(
            "go",
            &config,
            &mut model,
            &mut tools,
            &mut policy,
            &mut sink,
            &mut || 0,
        );
        assert_eq!(out.status, Status::Completed);
        assert_eq!(out.answer, "recovered");
        assert_eq!(
            sink.checkpoints, 1,
            "mid-turn checkpoint must fire after tool batch"
        );
        assert_eq!(sink.reasonings, vec!["thinking step 1"]);
    }

    #[test]
    fn test_noop_stub_pass_does_not_increment_stub_passes() {
        struct NoSummarize;
        impl ModelClient for NoSummarize {
            fn respond(
                &mut self,
                _h: &[Message],
                _p: Option<&str>,
                _s: &mut dyn FnMut(StreamPiece),
            ) -> Result<Turn, ModelError> {
                unreachable!()
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let offload = dir.path().join("outputs");
        // Tight window where fixed overhead alone leaves only 16k tokens below STUB_AT (60k),
        // so pressure crosses Pressure::Stub even when only MIN_RECENT_TURNS exist or right
        // after a stub pass leaves nothing stubbable before recent_turns_floor.
        let bounds = Bounds {
            max_turns: 1,
            deadline_ms: u64::MAX,
            context_window: 100_000,
            compaction_window: None,
            fixed_overhead_tokens: 44_000,
        };
        let mut history = vec![Message::User("task".to_string())];
        let mut originals = std::collections::HashMap::new();
        let mut compaction = Compaction::default();
        let mut noop_under_pressure = 0usize;

        for t in 0..40 {
            let id = format!("c{t}");
            let body = format!("{id}:{}", "x".repeat(12_000 - id.len() - 1));
            originals.insert(id.clone(), body.clone());
            history.push(Message::Assistant {
                text: String::new(),
                reasoning: None,
                reasoning_blocks_json: None,
                tool_calls: vec![ToolCall {
                    id: id.clone(),
                    name: "read_file".to_string(),
                    args_json: "{}".to_string(),
                }],
            });
            history.push(Message::Observation {
                call_id: id,
                output: body,
                blocks: Vec::new(),
                is_error: false,
            });

            let used = crate::compaction::estimate_tokens(&history) + bounds.fixed_overhead_tokens;
            let pressure = crate::compaction::pressure(used, u64::from(bounds.context_window));
            let before = history.clone();
            let passes_before = compaction.stub_passes;
            let mut noop_tools = Tools {
                known: vec![],
                fail_with: None,
            };
            let stop = compact_if_needed(
                &mut history,
                bounds,
                &mut NoSummarize,
                &mut noop_tools,
                &mut compaction,
                Some(&offload),
                &mut |_| None,
            );
            assert_eq!(stop, None);

            let changed = history != before;
            assert_eq!(
                compaction.stub_passes,
                passes_before + u32::from(changed),
                "turn {t}: stub_passes must increment iff history changed"
            );
            if pressure == crate::compaction::Pressure::Stub && !changed {
                noop_under_pressure += 1;
            }
        }

        // Calling compact_if_needed again immediately at Pressure::Stub with nothing left to stub
        // must also be a no-op that does not increment stub_passes.
        let mut stub_at_floor = vec![Message::User("task".to_string())];
        for t in 0..crate::compaction::MIN_RECENT_TURNS {
            let id = format!("r{t}");
            stub_at_floor.push(Message::Assistant {
                text: String::new(),
                reasoning: None,
                reasoning_blocks_json: None,
                tool_calls: vec![ToolCall {
                    id: id.clone(),
                    name: "read_file".to_string(),
                    args_json: "{}".to_string(),
                }],
            });
            stub_at_floor.push(Message::Observation {
                call_id: id,
                output: "z".repeat(40_000),
                blocks: Vec::new(),
                is_error: false,
            });
        }
        let mut noop_compaction = Compaction::default();
        let mut noop_tools = Tools {
            known: vec![],
            fail_with: None,
        };
        let stop = compact_if_needed(
            &mut stub_at_floor,
            bounds,
            &mut NoSummarize,
            &mut noop_tools,
            &mut noop_compaction,
            Some(&offload),
            &mut |_| None,
        );
        assert_eq!(stop, None);
        assert_eq!(
            noop_compaction.stub_passes, 0,
            "Pressure::Stub with only MIN_RECENT_TURNS must not increment stub_passes"
        );
        assert!(
            compaction.stub_passes > 0 && compaction.stub_passes < 40,
            "floor stubbing must free enough room to avoid thrashing every turn, got {} passes (noop_under_pressure={noop_under_pressure})",
            compaction.stub_passes
        );

        for entry in std::fs::read_dir(&offload).unwrap().flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            let id = name.trim_start_matches("elided-").trim_end_matches(".txt");
            assert_eq!(
                std::fs::read_to_string(entry.path()).unwrap(),
                originals[id],
                "offloaded file for {id} must retain its original output"
            );
        }
    }

    #[test]
    fn test_pressure_stub_cadence_first_diff_and_offload_integrity() {
        struct RecordingLoopModel {
            reqs: Vec<Vec<Message>>,
            turns: usize,
            sent: usize,
        }
        impl ModelClient for RecordingLoopModel {
            fn respond(
                &mut self,
                history: &[Message],
                _plan: Option<&str>,
                _pieces: &mut dyn FnMut(StreamPiece),
            ) -> Result<Turn, ModelError> {
                self.reqs.push(history.to_vec());
                if self.sent >= self.turns {
                    return Ok(final_turn("done"));
                }
                self.sent += 1;
                Ok(Turn {
                    text: String::new(),
                    reasoning: None,
                    reasoning_blocks_json: None,
                    tool_calls: vec![ToolCall {
                        id: format!("call-{}", self.sent),
                        name: "read_file".to_string(),
                        args_json: format!("{{\"n\":{}}}", self.sent),
                    }],
                })
            }
        }
        struct OffloadSizedTools {
            seed: u64,
            offload: std::path::PathBuf,
            originals: std::collections::HashMap<String, String>,
        }
        impl ToolHost for OffloadSizedTools {
            fn specs(&self) -> Vec<String> {
                vec!["read_file".to_string()]
            }
            fn is_read_only(&self, _: &str) -> bool {
                true
            }
            fn invoke(&mut self, call: &ToolCall) -> Result<String, String> {
                self.seed = self
                    .seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let len = 2_000 + ((self.seed >> 33) % 22_000) as usize;
                let body = format!("{}:{}", call.id, "y".repeat(len - call.id.len() - 1));
                self.originals.insert(call.id.clone(), body.clone());
                Ok(body)
            }
            fn offload_dir(&self) -> Option<&std::path::Path> {
                Some(&self.offload)
            }
        }

        let first_diff = |a: &[Message], b: &[Message]| -> usize {
            let n = a.len().min(b.len());
            (0..n).find(|&i| a[i] != b[i]).unwrap_or(n)
        };

        // Compare the two regimes from the cache-break findings:
        //   400k window: old = 11 passes, avg uncached ~119.7k, 240/263 files destroyed;
        //                new = <= 6 passes, avg uncached < 12k, 0 files destroyed.
        //   200k window: old = 51 passes, avg uncached ~58.4k, 274/280 files destroyed;
        //                new = <= 16 passes, avg uncached < 12k, 0 files destroyed.
        for (window, max_passes) in [(400_000u32, 6u32), (200_000u32, 16u32)] {
            let overhead = 44_000u64;
            let dir = tempfile::tempdir().unwrap();
            let offload = dir.path().join("outputs");
            let mut model = RecordingLoopModel {
                reqs: Vec::new(),
                turns: 300,
                sent: 0,
            };
            let mut tools = OffloadSizedTools {
                seed: 7,
                offload: offload.clone(),
                originals: std::collections::HashMap::new(),
            };
            let mut policy = Policy { deny: None };
            let mut sink = Recorder::default();
            let mut control = NoControl;
            let config = RunConfig {
                bounds: Bounds {
                    max_turns: 10_000,
                    deadline_ms: u64::MAX,
                    context_window: window,
                    compaction_window: Some(window),
                    fixed_overhead_tokens: overhead,
                },
                plan_enabled: false,
                answer_schema: None,
                answer_repair_attempts: None,
                max_identical_failures: None,
            };
            let mut clock = 0u64;

            let out = run_with_control(
                "task",
                &config,
                RunIo {
                    model: &mut model,
                    tools: &mut tools,
                    policy: &mut policy,
                    sink: &mut sink,
                    control: &mut control,
                },
                &mut || {
                    clock += 1;
                    clock
                },
            );

            assert_eq!(out.status, Status::Completed);
            assert_eq!(out.session.fold_passes, 0);
            assert!(
                out.session.stub_passes >= 2 && out.session.stub_passes <= max_passes,
                "window={window}: expected 2..={max_passes} stub passes, got {}",
                out.session.stub_passes
            );

            let mut break_diffs = Vec::new();
            let mut break_uncached = Vec::new();
            for k in 1..model.reqs.len() {
                let prev = &model.reqs[k - 1];
                let curr = &model.reqs[k];
                let fd = first_diff(prev, curr);
                if fd < prev.len() {
                    // Never rewrite an already-stubbed observation on a later pass.
                    for (a, b) in prev.iter().zip(curr.iter()) {
                        if a != b
                            && let Message::Observation { output, .. } = a
                        {
                            assert!(
                                !output.starts_with("[output elided to save context"),
                                "window={window} req {k}: rewrote already-stubbed observation {output:?}"
                            );
                        }
                    }
                    let used = crate::compaction::estimate_tokens(curr) + overhead;
                    let cached = overhead + crate::compaction::estimate_tokens(&curr[..fd]);
                    break_diffs.push(fd);
                    break_uncached.push(used.saturating_sub(cached.min(used)));
                }
            }

            assert_eq!(
                break_diffs.len(),
                out.session.stub_passes as usize,
                "window={window}: each counted stub pass must correspond to one rewrite event"
            );
            assert_eq!(
                break_diffs[0], 2,
                "first pass stubs from the oldest observation"
            );
            for pair in break_diffs.windows(2) {
                assert!(
                    pair[1] > pair[0],
                    "window={window}: first_diff must strictly advance past already-stubbed prefix: {break_diffs:?}"
                );
            }
            let avg_uncached = break_uncached.iter().sum::<u64>() / break_uncached.len() as u64;
            assert!(
                avg_uncached < 12_000,
                "window={window}: expected small uncached re-read after floor stubbing, got avg {avg_uncached} (per break: {break_uncached:?})"
            );

            // Every offloaded file must retain its exact original output.
            let mut file_count = 0usize;
            for entry in std::fs::read_dir(&offload).unwrap().flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                // Ingest already saved oversized results. Their later elided
                // files contain the preview, which points to the original.
                let id = name.trim_start_matches("elided-").trim_end_matches(".txt");
                let saved = std::fs::read_to_string(entry.path()).unwrap();
                if name.starts_with("elided-")
                    && tools.originals[id].len() > tools::RESULT_CAP_CHARS
                {
                    assert!(saved.contains(&format!("{id}.txt")));
                    assert!(offload.join(format!("{id}.txt")).is_file());
                    continue;
                }
                assert_eq!(
                    saved, tools.originals[id],
                    "window={window}: elided-{id}.txt lost its original content"
                );
                file_count += 1;
            }
            assert!(
                file_count > 250,
                "window={window}: expected >250 offloaded observations across 300 turns, got {file_count}"
            );
        }
    }

    #[test]
    fn test_mcp_text_only_and_mixed_blocks_are_canonically_capped_without_duplication() {
        struct RichMcpTools {
            offload: std::path::PathBuf,
        }
        impl ToolHost for RichMcpTools {
            fn specs(&self) -> Vec<String> {
                vec!["big_text".into(), "mixed".into()]
            }
            fn is_read_only(&self, _: &str) -> bool {
                false
            }
            fn invoke(&mut self, _: &ToolCall) -> Result<String, String> {
                unreachable!()
            }
            fn invoke_rich(&mut self, call: &ToolCall) -> ToolResultData {
                if call.name == "big_text" {
                    let huge = "X".repeat(crate::tools::RESULT_CAP_CHARS * 4);
                    ToolResultData {
                        text: format!("<untrusted_tool_result>\n{huge}\n</untrusted_tool_result>"),
                        blocks: vec![ContentBlock::Text(huge)],
                        is_error: false,
                    }
                } else {
                    let huge = "Y".repeat(crate::tools::RESULT_CAP_CHARS * 3);
                    ToolResultData {
                        text: "summary".to_string(),
                        blocks: vec![
                            ContentBlock::Text(huge),
                            ContentBlock::ImageRef {
                                mime_type: "image/png".into(),
                                sha256: "a".repeat(64),
                                bytes: 123,
                            },
                        ],
                        is_error: false,
                    }
                }
            }
            fn offload_dir(&self) -> Option<&std::path::Path> {
                Some(&self.offload)
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let mut model = ScriptedModel {
            turns: VecDeque::from([
                turn_call("big_text", "{}"),
                turn_call("mixed", "{}"),
                final_turn("done"),
            ]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = RichMcpTools {
            offload: dir.path().join("outputs"),
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let config = RunConfig {
            bounds: bounds(6),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let out = run(
            "task",
            &config,
            &mut model,
            &mut tools,
            &mut policy,
            &mut sink,
            &mut || 0,
        );
        assert_eq!(out.status, Status::Completed);

        // 1. Text-only MCP blocks collapse into capped/offloaded `output` with empty `blocks`.
        let obs_text = out
            .history
            .iter()
            .find_map(|m| match m {
                Message::Observation { output, blocks, .. } if output.contains("XXX") => {
                    Some((output, blocks))
                }
                _ => None,
            })
            .expect("big_text observation");
        assert!(
            obs_text.1.is_empty(),
            "text-only blocks must collapse to avoid duplication"
        );
        assert!(
            obs_text.0.chars().count() <= crate::tools::RESULT_CAP_CHARS + 512,
            "capped text unexpectedly large: {}",
            obs_text.0.chars().count()
        );
        assert!(obs_text.0.contains("saved to"));

        // 2. Mixed blocks cap text while retaining the ImageRef.
        let obs_mixed = out
            .history
            .iter()
            .find_map(|m| match m {
                Message::Observation { output, blocks, .. }
                    if blocks
                        .iter()
                        .any(|b| matches!(b, ContentBlock::ImageRef { .. })) =>
                {
                    Some((output, blocks))
                }
                _ => None,
            })
            .expect("mixed observation");
        let total_text_chars: usize = obs_mixed.0.chars().count()
            + obs_mixed
                .1
                .iter()
                .filter_map(|b| match b {
                    ContentBlock::Text(t) => Some(t.chars().count()),
                    _ => None,
                })
                .sum::<usize>();
        assert!(
            total_text_chars <= crate::tools::RESULT_CAP_CHARS + 512,
            "mixed text exceeded cap: {total_text_chars}"
        );
    }

    #[test]
    fn test_compaction_hysteresis_zero_mutations_50_to_70_and_cooldown_above_70() {
        // (a) 10 consecutive turns between 55% and 68% context perform 0 prefix mutations.
        let mut model = UsageModel {
            turns: VecDeque::from(
                (0..10)
                    .map(|_| turn_call("image", "0"))
                    .chain(std::iter::once(final_turn("done")))
                    .collect::<Vec<_>>(),
            ),
            usage: VecDeque::from([
                Some(55_000),
                Some(57_000),
                Some(59_000),
                Some(61_000),
                Some(62_500),
                Some(64_000),
                Some(65_000),
                Some(66_000),
                Some(67_000),
                Some(68_000),
                None,
            ]),
            last_usage: None,
            requests: Vec::new(),
        };
        let config = RunConfig {
            bounds: Bounds {
                context_window: 112_000,
                ..bounds(20)
            },
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let out = run(
            "task",
            &config,
            &mut model,
            &mut ImageTools,
            &mut Policy { deny: None },
            &mut Recorder::default(),
            &mut || 0,
        );
        assert_eq!(out.status, Status::Completed);
        assert_eq!(out.session.stub_passes, 0);
        for pair in model.requests.windows(2) {
            assert!(
                pair[1].starts_with(&pair[0]),
                "prefix must not mutate between 55% and 68% context"
            );
        }

        // (b) Above 70% (non-stubbable prefix keeps context at 70%..77%), hysteresis cooldown
        //     fires ONE batch stub pass and then performs ZERO prefix mutations across the
        //     following turns until +10% growth is reached.
        let mut model = UsageModel {
            turns: VecDeque::from(
                (0..8)
                    .map(|_| turn_call("image", "0"))
                    .chain(std::iter::once(final_turn("done")))
                    .collect::<Vec<_>>(),
            ),
            usage: VecDeque::from([
                Some(72_000),
                Some(73_000),
                Some(74_000),
                Some(75_000),
                Some(76_000),
                Some(77_000),
                Some(78_000),
                Some(79_000),
                None,
            ]),
            last_usage: None,
            requests: Vec::new(),
        };
        let out = run(
            "task",
            &config,
            &mut model,
            &mut ImageTools,
            &mut Policy { deny: None },
            &mut Recorder::default(),
            &mut || 0,
        );
        assert_eq!(out.status, Status::Completed);
        assert_eq!(
            out.session.stub_passes, 1,
            "hysteresis cooldown must prevent rolling per-turn stubbing above 70%"
        );
    }

    #[test]
    fn test_second_context_overflow_folds_transactionally_and_preserves_summary() {
        struct OverflowModel {
            calls: usize,
            summary_inputs: Vec<String>,
            fail_summary: bool,
        }
        impl ModelClient for OverflowModel {
            fn respond(
                &mut self,
                _history: &[Message],
                _plan: Option<&str>,
                _pieces: &mut dyn FnMut(StreamPiece),
            ) -> Result<Turn, ModelError> {
                self.calls += 1;
                match self.calls {
                    1..=4 => Ok(turn_call("read", "{}")),
                    5 | 6 => Err("context_length_exceeded: prompt is too long".into()),
                    _ => Ok(final_turn("recovered")),
                }
            }
            fn summarize(&mut self, history: &[Message]) -> Result<String, String> {
                let text: String = history
                    .iter()
                    .map(|m| match m {
                        Message::User(s) | Message::Nudge(s) => s.clone(),
                        _ => String::new(),
                    })
                    .collect();
                self.summary_inputs.push(text);
                if self.fail_summary {
                    Err("summarizer unavailable".to_string())
                } else {
                    Ok("merged summary with prior facts".to_string())
                }
            }
        }
        struct BulkyTool;
        impl ToolHost for BulkyTool {
            fn specs(&self) -> Vec<String> {
                vec!["read".into()]
            }
            fn is_read_only(&self, _: &str) -> bool {
                false
            }
            fn invoke(&mut self, _: &ToolCall) -> Result<String, String> {
                Ok("z".repeat(4_000))
            }
        }

        let stored = SessionState {
            history: vec![
                Message::User("task".to_string()),
                Message::Nudge("Summary of earlier turns:\nprior-fact-123".to_string()),
            ],
            summary: "prior-fact-123".to_string(),
            fold_passes: 1,
            ..SessionState::default()
        };
        let config = RunConfig {
            bounds: Bounds {
                context_window: 60_000,
                ..bounds(10)
            },
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        // 1. Successful overflow #2 carries prior summary into `summarize()`.
        let mut model = OverflowModel {
            calls: 0,
            summary_inputs: Vec::new(),
            fail_summary: false,
        };
        let mut tools = BulkyTool;
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let mut control = NoControl;
        let mut clock = 0u64;
        let out = run_resumed(
            "continue",
            stored.clone(),
            &config,
            RunIo {
                model: &mut model,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || {
                clock += 1;
                clock
            },
        );
        assert_eq!(out.status, Status::Completed);
        assert_eq!(out.answer, "recovered");
        assert!(
            model
                .summary_inputs
                .iter()
                .any(|s| s.contains("prior-fact-123")),
            "second overflow fold must feed prior summary forward: {:?}",
            model.summary_inputs
        );

        // 2. A failing summarizer gets one retry before emergency truncation.
        let mut failing_model = OverflowModel {
            calls: 0,
            summary_inputs: Vec::new(),
            fail_summary: true,
        };
        let out_err = run_resumed(
            "continue",
            stored,
            &config,
            RunIo {
                model: &mut failing_model,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || {
                clock += 1;
                clock
            },
        );
        assert_eq!(out_err.status, Status::Completed);
        assert_eq!(out_err.answer, "recovered");
        assert_eq!(failing_model.summary_inputs.len(), 2);
        assert_eq!(out_err.session.summary, "prior-fact-123");
        assert_eq!(out_err.session.emergency_truncations, 1);
    }

    #[test]
    fn test_final_turn_schema_failure_gets_dedicated_repair_and_schema_pins_across_fold() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": { "ok": { "type": "boolean" } },
            "required": ["ok"]
        });

        // 1. max_turns = 1: final turn fails schema twice, repaired on attempt 2 (default 2 attempts).
        let mut model = ScriptedModel {
            turns: VecDeque::from([
                final_turn("not json"),
                final_turn(r#"{"ok":"wrong-type"}"#),
                final_turn("Here is the result:\n```json\n{\"ok\": true}\n```"),
            ]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec![],
            fail_with: None,
        };
        let config = RunConfig {
            bounds: bounds(1),
            plan_enabled: false,
            answer_schema: Some(&schema),
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let out = run(
            "task",
            &config,
            &mut model,
            &mut tools,
            &mut Policy { deny: None },
            &mut Recorder::default(),
            &mut || 0,
        );
        assert_eq!(out.status, Status::Completed);
        assert_eq!(model.seen.len(), 3);

        // 2. check_answer extracts fenced JSON and unambiguous outermost object, rejects ambiguous.
        assert!(check_answer("Summary:\n```json\n{\"ok\":true}\n```", Some(&schema)).is_ok());
        assert!(check_answer("Done! {\"ok\":true} all set.", Some(&schema)).is_ok());
        assert!(check_answer("{\"ok\":true} and {\"ok\":false}", Some(&schema)).is_err());
        assert!(check_answer("```json\n{\"ok\":123}\n```", Some(&schema)).is_err());

        // 3. Schema nudge at history[1] remains pinned across compaction folds.
        let mut history = vec![
            Message::User("task".into()),
            Message::Nudge(format!(
                "{}{schema}",
                crate::compaction::SCHEMA_NUDGE_PREFIX
            )),
        ];
        for i in 0..8 {
            history.push(Message::Assistant {
                text: String::new(),
                reasoning: None,
                reasoning_blocks_json: None,
                tool_calls: vec![ToolCall {
                    id: format!("c{i}"),
                    name: "read".into(),
                    args_json: "{}".into(),
                }],
            });
            history.push(Message::Observation {
                call_id: format!("c{i}"),
                output: "x".repeat(4_000),
                blocks: vec![],
                is_error: false,
            });
        }
        let folded = crate::compaction::fold_middle(&history, "summary text", 10_000);
        assert!(matches!(
            &folded[1],
            Message::Nudge(text) if text.starts_with(crate::compaction::SCHEMA_NUDGE_PREFIX)
        ));
        assert!(matches!(
            &folded[2],
            Message::Nudge(text) if text.contains("summary text")
        ));
    }

    #[test]
    fn test_session_state_persists_read_ledger_and_seen_agents_md_and_decodes_v1() {
        // V1 JSON without `read_ledger` or `seen_agents_md` decodes cleanly.
        let v1_json = br#"{"version":1,"state":{"history":[{"User":"hi"}],"summary":"","plan":null,"stub_passes":0,"fold_passes":0,"pending_call_ids":[]}}"#;
        let decoded = SessionState::decode(v1_json).expect("v1 decode");
        assert!(decoded.read_ledger.is_empty());
        assert!(decoded.seen_agents_md.is_empty());

        // Real Builtins-backed ToolHost persists read_ledger and seen_agents_md across `run_resumed`.
        struct BuiltinsHost(crate::tools::Builtins);
        impl ToolHost for BuiltinsHost {
            fn specs(&self) -> Vec<String> {
                crate::tools::TOOLS_ACTION_SPACE
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect()
            }
            fn is_read_only(&self, name: &str) -> bool {
                crate::tools::is_builtin_read_only(name)
            }
            fn invoke(&mut self, call: &ToolCall) -> Result<String, String> {
                self.0.invoke_as(&call.id, &call.name, &call.args_json)
            }
            fn restore_session_state(
                &mut self,
                read_ledger: &std::collections::BTreeMap<String, u64>,
                seen_agents_md: &[String],
            ) {
                self.0.restore_session_state(read_ledger, seen_agents_md);
            }
            fn export_read_ledger(&self) -> Option<std::collections::BTreeMap<String, u64>> {
                Some(self.0.export_read_ledger())
            }
            fn export_seen_agents_md(&self) -> Option<Vec<String>> {
                Some(self.0.export_seen_agents_md())
            }
        }
        struct NoHost;
        impl crate::bash::CommandHost for NoHost {
            fn commands(&self) -> Vec<String> {
                vec![]
            }
            fn spawn<'a>(
                &'a self,
                _: &'a str,
                _: Vec<String>,
                _: Vec<(String, String)>,
                _: String,
                _: Vec<u8>,
            ) -> std::pin::Pin<
                Box<
                    dyn std::future::Future<Output = Result<crate::bash::SpawnOutput, String>>
                        + Send
                        + 'a,
                >,
            > {
                Box::pin(async { Ok(crate::bash::SpawnOutput::default()) })
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("pkg");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("AGENTS.md"), "scoped rule").unwrap();
        std::fs::write(sub.join("f.txt"), "old text").unwrap();

        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        // Turn 1: reads pkg/f.txt (sees scoped AGENTS.md and populates read_ledger).
        let mut model1 = ScriptedModel {
            turns: VecDeque::from([
                turn_call("read_file", r#"{"path":"pkg/f.txt"}"#),
                final_turn("read done"),
            ]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut host1 = BuiltinsHost(crate::tools::Builtins::new(
            crate::tools::Workspace::new(dir.path()),
            std::sync::Arc::new(NoHost),
        ));
        let out1 = run(
            "read file",
            &config,
            &mut model1,
            &mut host1,
            &mut Policy { deny: None },
            &mut Recorder::default(),
            &mut || 0,
        );
        assert_eq!(out1.status, Status::Completed);
        assert!(!out1.session.read_ledger.is_empty());
        assert!(!out1.session.seen_agents_md.is_empty());
        let encoded = out1.session.encode();

        // Turn 2 (brand new Builtins instance): edits pkg/f.txt WITHOUT re-reading,
        // and re-reading pkg/f.txt does NOT re-inject AGENTS.md.
        let mut model2 = ScriptedModel {
            turns: VecDeque::from([
                turn_call(
                    "edit_file",
                    r#"{"path":"pkg/f.txt","old":"old text","new":"new text"}"#,
                ),
                turn_call("read_file", r#"{"path":"pkg/f.txt"}"#),
                final_turn("edited"),
            ]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut host2 = BuiltinsHost(crate::tools::Builtins::new(
            crate::tools::Workspace::new(dir.path()),
            std::sync::Arc::new(NoHost),
        ));
        let mut control = NoControl;
        let out2 = run_resumed(
            "edit file",
            SessionState::decode(&encoded).unwrap(),
            &config,
            RunIo {
                model: &mut model2,
                tools: &mut host2,
                policy: &mut Policy { deny: None },
                sink: &mut Recorder::default(),
                control: &mut control,
            },
            &mut || 0,
        );
        assert_eq!(out2.status, Status::Completed);
        assert_eq!(
            std::fs::read_to_string(sub.join("f.txt")).unwrap(),
            "new text"
        );
        let last_obs = out2
            .history
            .iter()
            .rev()
            .find_map(|m| match m {
                Message::Observation { output, .. } => Some(output.as_str()),
                _ => None,
            })
            .unwrap();
        assert_eq!(last_obs, "new text");
        assert!(
            !last_obs.contains("scoped rule"),
            "AGENTS.md should not be re-injected on resumed turn: {last_obs}"
        );
    }

    #[test]
    fn durable_turn_meter_appends_to_tool_observation_and_preserves_prefix() {
        struct RecordingModel {
            turns: VecDeque<Turn>,
            histories_seen: Vec<Vec<Message>>,
            ephemeral_meters_seen: Vec<Option<String>>,
        }
        impl ModelClient for RecordingModel {
            fn set_turn_meter(&mut self, meter: Option<&str>) {
                self.ephemeral_meters_seen.push(meter.map(str::to_owned));
            }
            fn respond(
                &mut self,
                history: &[Message],
                _plan: Option<&str>,
                _pieces: &mut dyn FnMut(StreamPiece),
            ) -> Result<Turn, ModelError> {
                self.histories_seen.push(history.to_vec());
                Ok(self.turns.pop_front().expect("turn"))
            }
        }

        let schema = serde_json::json!({
            "type": "object",
            "required": ["ok"],
            "properties": { "ok": { "type": "boolean" } }
        });
        let mut model = RecordingModel {
            turns: VecDeque::from([
                turn_call("bash", "{\"command\":\"true\"}"),
                turn_call("bash", "{\"command\":\"true\"}"),
                final_turn("not json"),
                final_turn("{\"ok\":true}"),
            ]),
            histories_seen: Vec::new(),
            ephemeral_meters_seen: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["bash"],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let mut control = NoControl;
        let mut config = RunConfig {
            bounds: Bounds {
                max_turns: 30,
                deadline_ms: 360_000,
                context_window: 100_000,
                compaction_window: None,
                fixed_overhead_tokens: 0,
            },
            plan_enabled: false,
            answer_schema: Some(&schema),
            answer_repair_attempts: Some(1),
            max_identical_failures: None,
        };

        let tick = std::cell::Cell::new(0u64);
        let out = run_resumed(
            "check status",
            SessionState::default(),
            &config,
            RunIo {
                model: &mut model,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || {
                let v = tick.get();
                tick.set(v + 5_000);
                v
            },
        );
        assert_eq!(out.status, Status::Completed);
        assert_eq!(model.histories_seen.len(), 4);
        assert!(
            model.ephemeral_meters_seen.is_empty(),
            "no ephemeral turn meter should ever be injected"
        );

        // Turn 2's trailing observation carries the durable meter inside tool output.
        let Some(Message::Observation { output: obs1, .. }) = model.histories_seen[1].last() else {
            panic!("expected tool observation before turn 2");
        };
        assert!(
            obs1.contains("[elapsed: ") && obs1.ends_with("/ 360s | turn: 2/30]"),
            "turn 2 observation missing durable meter: {obs1}"
        );

        // Turn 3's trailing observation carries an advancing meter, AND Turn 2's
        // entire prefix stays byte-for-byte identical so prefix-bound thinking
        // signatures remain valid across turns.
        assert_eq!(
            &model.histories_seen[2][..model.histories_seen[1].len()],
            &model.histories_seen[1][..],
            "prefix before turn 2 assistant message must remain immutable"
        );
        let Some(Message::Observation { output: obs2, .. }) = model.histories_seen[2].last() else {
            panic!("expected tool observation before turn 3");
        };
        assert!(
            obs2.contains("[elapsed: ") && obs2.ends_with("/ 360s | turn: 3/30]"),
            "turn 3 observation missing durable meter: {obs2}"
        );
        assert_ne!(obs1, obs2, "elapsed seconds advance between turns");

        // Schema repair turns never append a synthetic meter.
        let repair_tail = model.histories_seen[3].last().expect("repair tail");
        assert!(
            !format!("{repair_tail:?}").contains("[elapsed:"),
            "repair nudge must not include a meter: {repair_tail:?}"
        );

        // Unbounded deadline omits the meter cleanly.
        config.bounds.deadline_ms = u64::MAX;
        config.answer_schema = None;
        let mut unbounded = RecordingModel {
            turns: VecDeque::from([
                turn_call("bash", "{\"command\":\"true\"}"),
                final_turn("done"),
            ]),
            histories_seen: Vec::new(),
            ephemeral_meters_seen: Vec::new(),
        };
        let out2 = run_resumed(
            "check status",
            SessionState::default(),
            &config,
            RunIo {
                model: &mut unbounded,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || 0,
        );
        assert_eq!(out2.status, Status::Completed);
        for msg in &out2.history {
            assert!(!format!("{msg:?}").contains("[elapsed:"));
        }
    }

    #[test]
    fn test_typed_model_error_429_too_many_tokens_never_triggers_compaction_while_overflow_does() {
        // Direct classification checks on ModelError::is_overflow().
        assert!(
            !ModelError::new(
                ModelErrorKind::Throttled,
                "429 Too Many Requests: too many tokens per minute"
            )
            .is_overflow()
        );
        assert!(
            !ModelError::new(ModelErrorKind::Throttled, "prompt is too long").is_overflow(),
            "Throttled must never trigger overflow compaction regardless of body text"
        );
        assert!(!ModelError::new(ModelErrorKind::Network, "prompt is too long").is_overflow());
        assert!(
            !ModelError::new(ModelErrorKind::Truncated, "context window exceeded").is_overflow()
        );
        assert!(ModelError::new(ModelErrorKind::Overflow, "opaque provider 413").is_overflow());

        // Untyped ModelErrorKind::Other excludes 429 / rate-limit / TPM / please wait.
        for non_overflow in [
            "429 Too Many Requests: too many tokens",
            "rate limit exceeded: too many tokens, please wait 10s",
            "Rate_Limit: TPM exceeded (too many tokens)",
            "Quota exceeded: tokens per minute limit reached",
            "Request throttled, retry-after: 5",
        ] {
            assert!(
                !ModelError::other(non_overflow).is_overflow(),
                "must NOT classify rate limit as overflow: {non_overflow}"
            );
        }

        // Untyped ModelErrorKind::Other includes genuine overflow phrasings (including CJK & digits containing 429).
        for overflow in [
            "400 Bad Request: prompt too long",
            "400 Bad Request: prompt is too long: 210429 tokens",
            "错误: Prompt 超长 (250000 > 128000)",
            "request exceeds configured input limit",
            "context window exceeded for model",
        ] {
            assert!(
                ModelError::other(overflow).is_overflow(),
                "must classify genuine overflow: {overflow}"
            );
        }

        // End-to-end loop check: Throttled with "too many tokens" fails immediately without stubbing or folding.
        struct ThrottledModel {
            calls: usize,
            summaries: usize,
        }
        impl ModelClient for ThrottledModel {
            fn respond(
                &mut self,
                _history: &[Message],
                _plan: Option<&str>,
                _pieces: &mut dyn FnMut(StreamPiece),
            ) -> Result<Turn, ModelError> {
                self.calls += 1;
                match self.calls {
                    1 => Ok(turn_call("read", "{}")),
                    _ => Err(ModelError::new(
                        ModelErrorKind::Throttled,
                        "429 Too Many Requests: too many tokens",
                    )),
                }
            }
            fn summarize(&mut self, _history: &[Message]) -> Result<String, String> {
                self.summaries += 1;
                Ok("should never be called".to_string())
            }
        }
        let mut throttled = ThrottledModel {
            calls: 0,
            summaries: 0,
        };
        let mut tools = SizedTools { bytes: 4_000 };
        let config = RunConfig {
            bounds: Bounds {
                max_turns: 5,
                deadline_ms: 60_000,
                context_window: 200_000,
                compaction_window: None,
                fixed_overhead_tokens: 0,
            },
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let out = run(
            "go",
            &config,
            &mut throttled,
            &mut tools,
            &mut Policy { deny: None },
            &mut Recorder::default(),
            &mut || 0,
        );
        assert_eq!(out.status, Status::Failed);
        assert_eq!(throttled.calls, 2, "must not retry/compact on Throttled");
        assert_eq!(throttled.summaries, 0);
        assert_eq!(out.session.stub_passes, 0);
        assert_eq!(out.session.fold_passes, 0);

        // Contrast: typed ModelErrorKind::Overflow with opaque message DOES trigger recovery compaction.
        struct TypedOverflowModel {
            calls: usize,
        }
        impl ModelClient for TypedOverflowModel {
            fn respond(
                &mut self,
                history: &[Message],
                _plan: Option<&str>,
                _pieces: &mut dyn FnMut(StreamPiece),
            ) -> Result<Turn, ModelError> {
                self.calls += 1;
                match self.calls {
                    1 => Ok(turn_call("read_file", "{}")),
                    2 => Err(ModelError::new(
                        ModelErrorKind::Overflow,
                        "HTTP 413 Payload Too Large",
                    )),
                    _ => {
                        assert!(history.iter().any(|m| matches!(
                            m,
                            Message::Observation { output, .. } if output == crate::compaction::STUB_TEXT
                        )));
                        Ok(final_turn("recovered from typed overflow"))
                    }
                }
            }
        }
        let mut overflow_model = TypedOverflowModel { calls: 0 };
        let out2 = run(
            "go",
            &config,
            &mut overflow_model,
            &mut tools,
            &mut Policy { deny: None },
            &mut Recorder::default(),
            &mut || 0,
        );
        assert_eq!(out2.status, Status::Completed);
        assert_eq!(out2.answer, "recovered from typed overflow");
        assert_eq!(out2.session.stub_passes, 1);
    }

    #[test]
    fn test_on_prefix_compaction_fast_path_fallback_validation_and_active_jobs_note() {
        #[derive(Clone, Copy)]
        enum OnPrefixBehavior {
            Valid,
            OverflowErr,
            Empty,
            Refusal,
        }

        struct OnPrefixModel {
            behavior: OnPrefixBehavior,
            summarize_reply: Result<String, String>,
            on_prefix_calls: usize,
            on_prefix_histories: Vec<Vec<Message>>,
            on_prefix_prompts: Vec<String>,
            summarize_calls: usize,
        }
        impl ModelClient for OnPrefixModel {
            fn respond(
                &mut self,
                _history: &[Message],
                _plan: Option<&str>,
                _pieces: &mut dyn FnMut(StreamPiece),
            ) -> Result<Turn, ModelError> {
                unreachable!()
            }
            fn compact_on_prefix(
                &mut self,
                history: &[Message],
                prompt: &str,
            ) -> Option<Result<String, ModelError>> {
                self.on_prefix_calls += 1;
                self.on_prefix_histories.push(history.to_vec());
                self.on_prefix_prompts.push(prompt.to_string());
                Some(match self.behavior {
                    OnPrefixBehavior::Valid => Ok(
                        "Goal/Constraints: migrate cache\nProgress/Decisions: updated model wire\nFiles/Commands: src/model.rs\nCurrent State & Next Steps: run tests"
                            .to_string(),
                    ),
                    OnPrefixBehavior::OverflowErr => Err(ModelError::new(
                        ModelErrorKind::Overflow,
                        "413 prompt too long",
                    )),
                    OnPrefixBehavior::Empty => Ok("   \n  ".to_string()),
                    OnPrefixBehavior::Refusal => {
                        Ok("I cannot summarize this conversation.".to_string())
                    }
                })
            }
            fn summarize(&mut self, _history: &[Message]) -> Result<String, String> {
                self.summarize_calls += 1;
                self.summarize_reply.clone()
            }
        }

        struct JobTrackingTools {
            active_note: Option<String>,
            resets: usize,
        }
        impl ToolHost for JobTrackingTools {
            fn specs(&self) -> Vec<String> {
                vec![]
            }
            fn is_read_only(&self, _: &str) -> bool {
                false
            }
            fn invoke(&mut self, _: &ToolCall) -> Result<String, String> {
                unreachable!()
            }
            fn reset_seen_agents_md(&mut self) {
                self.resets += 1;
            }
            fn active_jobs_note(&self) -> Option<String> {
                self.active_note.clone()
            }
        }

        let make_history = || {
            let mut h = vec![Message::User("task".to_string())];
            for i in 0..8 {
                h.push(Message::Assistant {
                    text: String::new(),
                    reasoning: None,
                    reasoning_blocks_json: None,
                    tool_calls: vec![ToolCall {
                        id: format!("c{i}"),
                        name: "write_file".to_string(),
                        args_json: format!("{{\"content\":\"{}\"}}", "x".repeat(4_500)),
                    }],
                });
                h.push(Message::Observation {
                    call_id: format!("c{i}"),
                    output: "wrote".to_string(),
                    blocks: Vec::new(),
                    is_error: false,
                });
            }
            h
        };

        // 1. On-prefix fast path succeeds: uses full history prefix, skips `summarize()`,
        //    injects active background jobs note, and clears `seen_agents_md`.
        let mut h1 = make_history();
        let h1_before = h1.clone();
        let mut model1 = OnPrefixModel {
            behavior: OnPrefixBehavior::Valid,
            summarize_reply: Ok("fallback summary text".to_string()),
            on_prefix_calls: 0,
            on_prefix_histories: Vec::new(),
            on_prefix_prompts: Vec::new(),
            summarize_calls: 0,
        };
        let mut tools1 = JobTrackingTools {
            active_note: Some(
                "Active background jobs (still running; inspect via `jobs` tool):\n- id=job-42 kind=command state=running"
                    .to_string(),
            ),
            resets: 0,
        };
        let mut comp1 = Compaction::default();
        let stop = fold_history(
            &mut h1,
            10_000,
            10_000,
            &mut model1,
            &mut tools1,
            &mut comp1,
            &mut |_| None,
        );
        assert_eq!(stop, None);
        assert_eq!(model1.on_prefix_calls, 1);
        assert_eq!(model1.summarize_calls, 0);
        assert_eq!(model1.on_prefix_histories[0], h1_before);
        assert_eq!(
            model1.on_prefix_prompts[0],
            crate::compaction::ON_PREFIX_COMPACTION_PROMPT
        );
        assert_eq!(tools1.resets, 1);
        assert_eq!(comp1.fold_passes, 1);
        assert!(matches!(
            &h1[1],
            Message::Nudge(n) if n.contains("Goal/Constraints: migrate cache") && n.contains("id=job-42")
        ));

        // 2. On-prefix returns Overflow -> cleanly falls back to chunked `summarize()`.
        let mut h2 = make_history();
        let mut model2 = OnPrefixModel {
            behavior: OnPrefixBehavior::OverflowErr,
            summarize_reply: Ok("chunked fallback summary".to_string()),
            on_prefix_calls: 0,
            on_prefix_histories: Vec::new(),
            on_prefix_prompts: Vec::new(),
            summarize_calls: 0,
        };
        let mut tools2 = JobTrackingTools {
            active_note: None,
            resets: 0,
        };
        let mut comp2 = Compaction::default();
        let stop = fold_history(
            &mut h2,
            10_000,
            20_000,
            &mut model2,
            &mut tools2,
            &mut comp2,
            &mut |_| None,
        );
        assert_eq!(stop, None);
        assert_eq!(model2.on_prefix_calls, 1);
        assert!(model2.summarize_calls >= 1);
        assert_eq!(comp2.summary, "chunked fallback summary");
        assert_eq!(tools2.resets, 1);

        // A second invalid reply drops the oldest complete batch.
        for bad_behavior in [OnPrefixBehavior::Empty, OnPrefixBehavior::Refusal] {
            let mut h3 = make_history();
            h3.insert(
                1,
                Message::Nudge(crate::compaction::SCHEMA_NUDGE_PREFIX.into()),
            );
            let h3_before = h3.clone();
            let mut model3 = OnPrefixModel {
                behavior: bad_behavior,
                summarize_reply: Ok("   ".to_string()),
                on_prefix_calls: 0,
                on_prefix_histories: Vec::new(),
                on_prefix_prompts: Vec::new(),
                summarize_calls: 0,
            };
            let mut tools3 = JobTrackingTools {
                active_note: tools1.active_note.clone(),
                resets: 0,
            };
            let mut comp3 = Compaction::default();
            let stop = fold_history(
                &mut h3,
                10_000,
                20_000,
                &mut model3,
                &mut tools3,
                &mut comp3,
                &mut |_| None,
            );
            assert_eq!(stop, None);
            assert_eq!((model3.on_prefix_calls, model3.summarize_calls), (1, 1));
            assert_eq!(&h3[..2], &h3_before[..2]);
            assert!(matches!(&h3[2], Message::Nudge(n) if n.contains("id=job-42")));
            assert_eq!(&h3[3..], &h3_before[4..]);
            assert!(comp3.summary.is_empty());
            assert_eq!(tools3.resets, 1);
        }
    }

    #[test]
    fn test_compaction_fold_clears_seen_agents_md_so_scoped_rules_reinject() {
        struct BuiltinsHost(crate::tools::Builtins);
        impl ToolHost for BuiltinsHost {
            fn specs(&self) -> Vec<String> {
                crate::tools::TOOLS_ACTION_SPACE
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect()
            }
            fn is_read_only(&self, name: &str) -> bool {
                crate::tools::is_builtin_read_only(name)
            }
            fn invoke(&mut self, call: &ToolCall) -> Result<String, String> {
                self.0.invoke_as(&call.id, &call.name, &call.args_json)
            }
            fn restore_session_state(
                &mut self,
                read_ledger: &std::collections::BTreeMap<String, u64>,
                seen_agents_md: &[String],
            ) {
                self.0.restore_session_state(read_ledger, seen_agents_md);
            }
            fn export_read_ledger(&self) -> Option<std::collections::BTreeMap<String, u64>> {
                Some(self.0.export_read_ledger())
            }
            fn export_seen_agents_md(&self) -> Option<Vec<String>> {
                Some(self.0.export_seen_agents_md())
            }
            fn reset_seen_agents_md(&mut self) {
                self.0.reset_seen_agents_md();
            }
        }
        struct NoHost;
        impl crate::bash::CommandHost for NoHost {
            fn commands(&self) -> Vec<String> {
                vec![]
            }
            fn spawn<'a>(
                &'a self,
                _: &'a str,
                _: Vec<String>,
                _: Vec<(String, String)>,
                _: String,
                _: Vec<u8>,
            ) -> std::pin::Pin<
                Box<
                    dyn std::future::Future<Output = Result<crate::bash::SpawnOutput, String>>
                        + Send
                        + 'a,
                >,
            > {
                Box::pin(async { Ok(crate::bash::SpawnOutput::default()) })
            }
        }

        struct FoldingScriptedModel {
            turns: VecDeque<Turn>,
            observations_after_fold: Vec<String>,
            folded: bool,
        }
        impl ModelClient for FoldingScriptedModel {
            fn respond(
                &mut self,
                history: &[Message],
                _plan: Option<&str>,
                _pieces: &mut dyn FnMut(StreamPiece),
            ) -> Result<Turn, ModelError> {
                if self.folded
                    && let Some(Message::Observation { output, .. }) = history.last()
                {
                    self.observations_after_fold.push(output.clone());
                }
                self.turns
                    .pop_front()
                    .ok_or_else(|| ModelError::other("script exhausted"))
            }
            fn compact_on_prefix(
                &mut self,
                _history: &[Message],
                _prompt: &str,
            ) -> Option<Result<String, ModelError>> {
                self.folded = true;
                Some(Ok("compacted earlier writes and reads".to_string()))
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("pkg");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("AGENTS.md"), "pkg critical rule").unwrap();
        std::fs::write(sub.join("a.txt"), "file a").unwrap();
        std::fs::write(sub.join("b.txt"), "file b").unwrap();
        std::fs::write(sub.join("c.txt"), "file c").unwrap();

        let big_write = |i: usize| {
            let args = serde_json::json!({
                "path": format!("blob-{i}.txt"),
                "content": "z".repeat(4_500),
            })
            .to_string();
            turn_call("write_file", &args)
        };

        let mut turns = VecDeque::new();
        turns.push_back(turn_call("read_file", r#"{"path":"pkg/a.txt"}"#));
        turns.push_back(turn_call("read_file", r#"{"path":"pkg/b.txt"}"#));
        for i in 0..8 {
            turns.push_back(big_write(i));
        }
        turns.push_back(turn_call("read_file", r#"{"path":"pkg/c.txt"}"#));
        turns.push_back(final_turn("done"));

        let mut model = FoldingScriptedModel {
            turns,
            observations_after_fold: Vec::new(),
            folded: false,
        };
        let mut host = BuiltinsHost(crate::tools::Builtins::new(
            crate::tools::Workspace::new(dir.path()),
            std::sync::Arc::new(NoHost),
        ));
        let config = RunConfig {
            bounds: Bounds {
                max_turns: 20,
                deadline_ms: u64::MAX,
                context_window: 10_000,
                compaction_window: None,
                fixed_overhead_tokens: 0,
            },
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let out = run(
            "work in pkg",
            &config,
            &mut model,
            &mut host,
            &mut Policy { deny: None },
            &mut Recorder::default(),
            &mut || 0,
        );
        assert_eq!(out.status, Status::Completed);
        assert!(out.session.fold_passes >= 1);
        assert!(
            model
                .observations_after_fold
                .iter()
                .any(|o| o.contains("file c") && o.contains("pkg critical rule")),
            "scoped AGENTS.md must re-inject on post-fold read: {:?}",
            model.observations_after_fold
        );
    }

    #[test]
    fn duplicate_load_skill_returns_already_loaded_while_present_in_history() {
        struct SkillHost {
            invocations: usize,
            revision: String,
        }
        impl ToolHost for SkillHost {
            fn specs(&self) -> Vec<String> {
                vec!["load_skill".to_string()]
            }
            fn is_read_only(&self, _name: &str) -> bool {
                true
            }
            fn invoke(&mut self, call: &ToolCall) -> Result<String, String> {
                assert_eq!(call.name, "load_skill");
                self.invocations += 1;
                Ok(serde_json::json!({
                    "origin": "local",
                    "skill": "decisions",
                    "revision": self.revision,
                    "skillMd": "# Decisions\nFull skill body.",
                })
                .to_string())
            }
        }

        let rev = crate::skills::revision(b"# Decisions\nFull skill body.");
        // Turn 1: two duplicate load_skill calls in one batch.
        // Turn 2: another repeat load_skill call in a later turn.
        // Turn 3: final answer.
        let turn1 = Turn {
            text: String::new(),
            reasoning: None,
            reasoning_blocks_json: None,
            tool_calls: vec![
                ToolCall {
                    id: "c1".into(),
                    name: "load_skill".into(),
                    args_json: r#"{"name":"decisions"}"#.into(),
                },
                ToolCall {
                    id: "c2".into(),
                    name: "load_skill".into(),
                    args_json: r#"{"name":"decisions"}"#.into(),
                },
            ],
        };
        let turn2 = Turn {
            text: String::new(),
            reasoning: None,
            reasoning_blocks_json: None,
            tool_calls: vec![ToolCall {
                id: "c3".into(),
                name: "load_skill".into(),
                args_json: r#"{"name":"decisions"}"#.into(),
            }],
        };
        let mut model = ScriptedModel {
            turns: VecDeque::from([turn1, turn2, final_turn("ok")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut host = SkillHost {
            invocations: 0,
            revision: rev.clone(),
        };
        let mut recorder = Recorder::default();
        let out = run(
            "plan",
            &RunConfig {
                bounds: Bounds {
                    max_turns: 10,
                    deadline_ms: u64::MAX,
                    context_window: 100_000,
                    compaction_window: None,
                    fixed_overhead_tokens: 0,
                },
                plan_enabled: false,
                answer_schema: None,
                answer_repair_attempts: None,
                max_identical_failures: None,
            },
            &mut model,
            &mut host,
            &mut Policy { deny: None },
            &mut recorder,
            &mut || 0,
        );
        assert_eq!(out.status, Status::Completed);
        assert_eq!(host.invocations, 1, "host must only load skill body once");
        let obs: Vec<(&str, &str)> = out
            .session
            .history
            .iter()
            .filter_map(|m| match m {
                Message::Observation {
                    call_id, output, ..
                } => Some((call_id.as_str(), output.as_str())),
                _ => None,
            })
            .collect();
        assert_eq!(obs.len(), 3);
        assert!(obs[0].1.contains("Full skill body."));
        assert!(obs[1].1.contains(r#""alreadyLoaded":true"#));
        assert!(obs[2].1.contains(r#""alreadyLoaded":true"#));
        assert!(obs[2].1.contains(&rev));
    }

    #[test]
    fn test_stub_skips_thinking_only_clear_and_persists_cooldown_across_resume() {
        // Reproduces TraceId=38999f8a1ac7500954573ae15ffbfe66:
        // - `context_window = 272_000` (`STUB_AT` = 190_400 tokens).
        // - Dense JSON/code yields provider `input_tokens = 198_118` while the
        //   4 B/tok byte heuristic on step 1 of a resumed turn is < `STUB_TARGET`.
        // - Persisted `stub_cooldown_until_tokens` must survive step 1 and skip
        //   stubbing on step 2 across repeated resumed turns.
        struct UsageModel {
            usage: u64,
            turns: VecDeque<Turn>,
        }
        impl ModelClient for UsageModel {
            fn respond(
                &mut self,
                _history: &[Message],
                _plan: Option<&str>,
                _pieces: &mut dyn FnMut(StreamPiece),
            ) -> Result<Turn, ModelError> {
                Ok(self.turns.pop_front().unwrap_or_else(|| final_turn("done")))
            }
            fn last_input_tokens(&self) -> Option<u64> {
                Some(self.usage)
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let offload = dir.path().join("outputs");
        let signed_sig = r#"[{"type":"thinking","thinking":"t","signature":"sig-keep"}]"#;
        let mut history = vec![Message::User("task".to_string())];
        for i in 0..4 {
            let id = format!("bash-{i}");
            history.push(Message::Assistant {
                text: String::new(),
                reasoning: Some("t".to_string()),
                reasoning_blocks_json: Some(signed_sig.to_string()),
                tool_calls: vec![ToolCall {
                    id: id.clone(),
                    name: "bash".to_string(),
                    args_json: "{}".to_string(),
                }],
            });
            history.push(Message::Observation {
                call_id: id,
                output: "no_workspace".to_string(),
                blocks: Vec::new(),
                is_error: true,
            });
        }
        let original_history = history.clone();

        let config = RunConfig {
            bounds: Bounds {
                max_turns: 10,
                deadline_ms: u64::MAX,
                context_window: 272_000,
                compaction_window: Some(272_000),
                fixed_overhead_tokens: 10_000,
            },
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };

        // 1. Step 1 -> Step 2 with provider usage above STUB_AT (198_118 >= 190_400)
        //    and only signed thinking blocks (0 stubbable observation bytes) must
        //    NOT mutate history, strip signatures, write offload files, or increment
        //    stub_passes, and must arm persisted cooldown.
        let mut model = UsageModel {
            usage: 198_118,
            turns: VecDeque::from([turn_call("bash", "{}"), final_turn("no_workspace")]),
        };
        let mut tools = Tools {
            known: vec!["bash"],
            fail_with: Some("remote shell did not start".to_string()),
        };
        let mut policy = Policy { deny: None };
        let mut sink = Recorder::default();
        let mut control = NoControl;
        let out = run_resumed(
            "retry",
            SessionState {
                history: original_history.clone(),
                ..SessionState::default()
            },
            &config,
            RunIo {
                model: &mut model,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || 0,
        );
        assert_eq!(out.status, Status::Completed);
        assert_eq!(out.session.stub_passes, 0);
        assert!(
            out.session.stub_cooldown_until_tokens >= 198_118 + 27_200,
            "thinking-only stub pass must arm persisted cooldown (got {})",
            out.session.stub_cooldown_until_tokens
        );
        assert_eq!(
            &out.session.history[..original_history.len()],
            original_history.as_slice(),
            "signed thinking blocks must remain immutable when no observations can be stubbed"
        );
        assert!(
            !offload.exists(),
            "must not write offload files on skipped pass"
        );

        // Bare stubs would just meet the floor. The real retrieval handle
        // puts the savings below it, so even the offload directory stays absent.
        let mut small = original_history.clone();
        if let Message::Observation { output, .. } = &mut small[2] {
            *output = "x".repeat(
                crate::compaction::MIN_STUB_SHED_BYTES + crate::compaction::STUB_TEXT.len(),
            );
        }
        let before = small.clone();
        let mut state = Compaction {
            last_usage: Some((198_118, before.clone())),
            ..Compaction::default()
        };
        let stop = compact_if_needed(
            &mut small,
            config.bounds,
            &mut model,
            &mut tools,
            &mut state,
            Some(&offload),
            &mut |_| None,
        );
        assert_eq!(stop, None);
        assert_eq!(state.stub_passes, 0);
        assert_eq!(small, before);
        assert!(!offload.exists());

        // 2. Resuming with persisted cooldown when step 1 heuristic is far below
        //    STUB_TARGET must NOT clear cooldown before authoritative usage arrives.
        let mut compact_state = Compaction::from_session(&SessionState {
            stub_passes: 1,
            stub_cooldown_until_tokens: 225_318,
            ..SessionState::default()
        });
        let mut bulky = original_history.clone();
        bulky.insert(
            1,
            Message::Assistant {
                text: String::new(),
                reasoning: None,
                reasoning_blocks_json: None,
                tool_calls: vec![ToolCall {
                    id: "big-0".to_string(),
                    name: "read_file".to_string(),
                    args_json: "{}".to_string(),
                }],
            },
        );
        bulky.insert(
            2,
            Message::Observation {
                call_id: "big-0".to_string(),
                output: "x".repeat(40_000),
                blocks: Vec::new(),
                is_error: false,
            },
        );
        let bulky_before = bulky.clone();
        // Step 1: last_usage is None -> heuristic < STUB_TARGET must keep cooldown.
        let stop = compact_if_needed(
            &mut bulky,
            config.bounds,
            &mut model,
            &mut tools,
            &mut compact_state,
            Some(&offload),
            &mut |_| None,
        );
        assert_eq!(stop, None);
        assert_eq!(compact_state.stub_cooldown_until_tokens, 225_318);
        // Step 2: authoritative usage arrives below cooldown -> still skips stubbing.
        compact_state.last_usage = Some((198_118, bulky.clone()));
        let stop = compact_if_needed(
            &mut bulky,
            config.bounds,
            &mut model,
            &mut tools,
            &mut compact_state,
            Some(&offload),
            &mut |_| None,
        );
        assert_eq!(stop, None);
        assert_eq!(bulky, bulky_before);
        assert_eq!(compact_state.stub_passes, 1);
        // Authoritative usage below STUB_TARGET clears cooldown cleanly.
        compact_state.last_usage = Some((120_000, bulky.clone()));
        let stop = compact_if_needed(
            &mut bulky,
            config.bounds,
            &mut model,
            &mut tools,
            &mut compact_state,
            Some(&offload),
            &mut |_| None,
        );
        assert_eq!(stop, None);
        assert_eq!(compact_state.stub_cooldown_until_tokens, 0);
    }

    #[test]
    fn test_run_resumed_preserves_pinned_skills_catalog_in_checkpoint_and_outcome() {
        #[derive(Default)]
        struct CheckpointSink {
            checkpoints: Vec<SessionState>,
        }
        impl EventSink for CheckpointSink {
            fn delta(&mut self, _: Delta) {}
            fn plan(&mut self, _: &str) {}
            fn checkpoint(&mut self, state: &SessionState) {
                self.checkpoints.push(state.clone());
            }
        }
        let pinned = Some("Available skills:\n- team/alpha: Alpha".to_string());
        let stored = SessionState {
            history: vec![Message::User("first".to_string())],
            pinned_skills_catalog: pinned.clone(),
            ..SessionState::default()
        };
        let mut model = ScriptedModel {
            turns: VecDeque::from([turn_call("noop", "{}"), final_turn("done")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let mut tools = Tools {
            known: vec!["noop"],
            fail_with: None,
        };
        let mut policy = Policy { deny: None };
        let mut sink = CheckpointSink::default();
        let mut control = NoControl;
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let out = run_resumed(
            "second",
            stored,
            &config,
            RunIo {
                model: &mut model,
                tools: &mut tools,
                policy: &mut policy,
                sink: &mut sink,
                control: &mut control,
            },
            &mut || 0,
        );
        assert_eq!(out.status, Status::Completed);
        assert_eq!(out.session.pinned_skills_catalog, pinned);
        assert!(
            !sink.checkpoints.is_empty(),
            "expected at least one checkpoint"
        );
        assert!(
            sink.checkpoints
                .iter()
                .all(|cp| cp.pinned_skills_catalog == pinned),
            "every checkpoint must preserve pinned_skills_catalog"
        );
    }

    #[test]
    fn steer_during_final_tool_free_response_prevents_stale_completion_and_triggers_rerun() {
        struct SteerDuringFinalModel {
            queue: std::rc::Rc<std::cell::RefCell<Vec<Control>>>,
            turns: VecDeque<Turn>,
            seen: Vec<Vec<Message>>,
        }
        impl ModelClient for SteerDuringFinalModel {
            fn respond(
                &mut self,
                history: &[Message],
                _plan: Option<&str>,
                _pieces: &mut dyn FnMut(StreamPiece),
            ) -> Result<Turn, ModelError> {
                self.seen.push(history.to_vec());
                if self.seen.len() == 1 {
                    self.queue
                        .borrow_mut()
                        .push(Control::Steer("also verify edge case".to_string()));
                }
                self.turns
                    .pop_front()
                    .ok_or_else(|| ModelError::other("script exhausted"))
            }
        }
        struct QueueControl(std::rc::Rc<std::cell::RefCell<Vec<Control>>>);
        impl ControlSource for QueueControl {
            fn poll(&mut self) -> Vec<Control> {
                std::mem::take(&mut *self.0.borrow_mut())
            }
        }

        let queue = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let mut model = SteerDuringFinalModel {
            queue: std::rc::Rc::clone(&queue),
            turns: VecDeque::from([
                final_turn("stale initial answer"),
                final_turn("updated answer after steer"),
            ]),
            seen: Vec::new(),
        };
        let mut control = QueueControl(queue);
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: false,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let mut clock = 0u64;
        let out = run_with_control(
            "initial task",
            &config,
            RunIo {
                model: &mut model,
                tools: &mut Tools {
                    known: vec![],
                    fail_with: None,
                },
                policy: &mut Policy { deny: None },
                sink: &mut Recorder::default(),
                control: &mut control,
            },
            &mut || {
                clock += 1;
                clock
            },
        );

        assert_eq!(out.status, Status::Completed);
        assert_eq!(out.answer, "updated answer after steer");
        assert_eq!(
            model.seen.len(),
            2,
            "steer must trigger a follow-up inference"
        );
        let second = &model.seen[1];
        assert_eq!(
            &second[second.len() - 2..],
            &[
                Message::Assistant {
                    text: "stale initial answer".to_string(),
                    reasoning: None,
                    reasoning_blocks_json: None,
                    tool_calls: Vec::new(),
                },
                Message::User("also verify edge case".to_string()),
            ],
            "stale response must precede the redirected steer chronologically"
        );
        assert_eq!(
            out.session
                .assignment
                .as_ref()
                .map(|a| a.redirects.as_slice()),
            Some(&["also verify edge case".to_string()][..])
        );
    }

    #[test]
    fn steer_during_final_tool_free_response_respects_max_turns_and_cancel() {
        struct SteerModel {
            queue: std::rc::Rc<std::cell::RefCell<Vec<Control>>>,
            emit: Vec<Control>,
            wrap_up_seen: Vec<Message>,
        }
        impl ModelClient for SteerModel {
            fn respond(
                &mut self,
                _history: &[Message],
                _plan: Option<&str>,
                _pieces: &mut dyn FnMut(StreamPiece),
            ) -> Result<Turn, ModelError> {
                self.queue.borrow_mut().append(&mut self.emit);
                Ok(final_turn("stale"))
            }
            fn wrap_up(&mut self, history: &[Message]) -> Result<String, String> {
                self.wrap_up_seen = history.to_vec();
                Ok("wrapped with steer".to_string())
            }
        }
        struct QueueControl(std::rc::Rc<std::cell::RefCell<Vec<Control>>>);
        impl ControlSource for QueueControl {
            fn poll(&mut self) -> Vec<Control> {
                std::mem::take(&mut *self.0.borrow_mut())
            }
        }

        // 1. max_turns = 1: steer prevents stale Completed, stops at MaxTurns, wrap_up sees steer.
        let q1 = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let mut m1 = SteerModel {
            queue: std::rc::Rc::clone(&q1),
            emit: vec![Control::Steer("last second redirect".to_string())],
            wrap_up_seen: Vec::new(),
        };
        let out1 = run_with_control(
            "task",
            &RunConfig {
                bounds: bounds(1),
                plan_enabled: false,
                answer_schema: None,
                answer_repair_attempts: None,
                max_identical_failures: None,
            },
            RunIo {
                model: &mut m1,
                tools: &mut Tools {
                    known: vec![],
                    fail_with: None,
                },
                policy: &mut Policy { deny: None },
                sink: &mut Recorder::default(),
                control: &mut QueueControl(q1),
            },
            &mut || 0,
        );
        assert_eq!(out1.status, Status::MaxTurns);
        assert_eq!(out1.answer, "wrapped with steer");
        assert_eq!(
            m1.wrap_up_seen.last(),
            Some(&Message::User("last second redirect".to_string()))
        );

        // 2. Cancel + Steer together: Cancel keeps priority while steer is preserved in history.
        let q2 = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let mut m2 = SteerModel {
            queue: std::rc::Rc::clone(&q2),
            emit: vec![
                Control::Steer("keep me".to_string()),
                Control::Cancel("abort".to_string()),
            ],
            wrap_up_seen: Vec::new(),
        };
        let out2 = run_with_control(
            "task",
            &RunConfig {
                bounds: bounds(5),
                plan_enabled: false,
                answer_schema: None,
                answer_repair_attempts: None,
                max_identical_failures: None,
            },
            RunIo {
                model: &mut m2,
                tools: &mut Tools {
                    known: vec![],
                    fail_with: None,
                },
                policy: &mut Policy { deny: None },
                sink: &mut Recorder::default(),
                control: &mut QueueControl(q2),
            },
            &mut || 0,
        );
        assert_eq!(out2.status, Status::Canceled);
        assert_eq!(
            out2.history.last(),
            Some(&Message::User("keep me".to_string()))
        );
    }

    #[test]
    fn progress_assessment_nudge_replaces_repetition_nudge_with_objective_and_plan() {
        let plan =
            "- [x] inspected file\n- [ ] change approach\nBlocked: tool keeps returning empty";
        let mut turns = VecDeque::from([turn_call(
            "update_plan",
            &serde_json::json!({"plan": plan}).to_string(),
        )]);
        for _ in 0..NUDGE_AFTER_IDENTICAL_CALLS {
            turns.push_back(turn_call("read_file", r#"{"path":"a"}"#));
        }
        turns.push_back(final_turn("done"));

        let mut model = ScriptedModel {
            turns,
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let config = RunConfig {
            bounds: bounds(12),
            plan_enabled: true,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let out = run(
            "fix the flaky test",
            &config,
            &mut model,
            &mut Tools {
                known: vec!["read_file"],
                fail_with: None,
            },
            &mut Policy { deny: None },
            &mut Recorder::default(),
            &mut || 0,
        );

        assert_eq!(out.status, Status::Completed);
        let nudge = out
            .history
            .iter()
            .find_map(|m| match m {
                Message::Nudge(text) if text.starts_with(STUCK_NUDGE) => Some(text.as_str()),
                _ => None,
            })
            .expect("expected progress-assessment nudge after repeated calls");
        assert!(nudge.contains("Identify the last verified change or new evidence."));
        assert!(nudge.contains("If waiting, identify the live job and use its wait mechanism."));
        assert!(nudge.contains("Do not repeat completed work."));
        assert!(nudge.contains("Objective: fix the flaky test"));
        assert!(nudge.contains("Remaining:\n- change approach"));
        assert!(nudge.contains("Blocker: tool keeps returning empty"));
    }

    #[test]
    fn assignment_state_and_plan_survive_normal_fold_and_forced_overflow_recovery() {
        let plan = "- [x] verified baseline\n- [ ] finish patch\nBlocked: awaiting overflow retry";
        let schema = serde_json::json!({
            "type": "object",
            "properties": { "ok": { "type": "boolean" } },
            "required": ["ok"]
        });

        // 1. Normal Pressure::Fold restores assignment state, redirects, plan, and progress nudge.
        let queue = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        struct FoldModel {
            calls: usize,
            seen: Vec<Vec<Message>>,
            queue: std::rc::Rc<std::cell::RefCell<Vec<Control>>>,
            plan: String,
        }
        impl ModelClient for FoldModel {
            fn respond(
                &mut self,
                history: &[Message],
                _plan: Option<&str>,
                _pieces: &mut dyn FnMut(StreamPiece),
            ) -> Result<Turn, ModelError> {
                self.seen.push(history.to_vec());
                self.calls += 1;
                match self.calls {
                    1 => Ok(turn_call(
                        "update_plan",
                        &serde_json::json!({"plan": self.plan}).to_string(),
                    )),
                    2 => {
                        self.queue
                            .borrow_mut()
                            .push(Control::Steer("preserve redirect requirement".into()));
                        Ok(turn_call("read_file", r#"{"i":2}"#))
                    }
                    3..=8 => Ok(turn_call("read_file", &format!("{{\"i\":{}}}", self.calls))),
                    _ => Ok(final_turn(r#"{"ok":true}"#)),
                }
            }
            fn summarize(&mut self, _history: &[Message]) -> Result<String, String> {
                Ok("summarized earlier turns".to_string())
            }
        }
        struct QueueControl(std::rc::Rc<std::cell::RefCell<Vec<Control>>>);
        impl ControlSource for QueueControl {
            fn poll(&mut self) -> Vec<Control> {
                std::mem::take(&mut *self.0.borrow_mut())
            }
        }
        let mut fold_model = FoldModel {
            calls: 0,
            seen: Vec::new(),
            queue: std::rc::Rc::clone(&queue),
            plan: plan.to_string(),
        };
        let mut clock = 0u64;
        let fold_out = run_with_control(
            "ship durable objective",
            &RunConfig {
                bounds: Bounds {
                    context_window: 11_000,
                    ..bounds(20)
                },
                plan_enabled: true,
                answer_schema: Some(&schema),
                answer_repair_attempts: None,
                max_identical_failures: None,
            },
            RunIo {
                model: &mut fold_model,
                tools: &mut BulkyTools,
                policy: &mut Policy { deny: None },
                sink: &mut Recorder::default(),
                control: &mut QueueControl(queue),
            },
            &mut || {
                clock += 1;
                clock
            },
        );
        assert_eq!(fold_out.status, Status::Completed);
        assert!(fold_out.session.fold_passes >= 1);
        let after_fold = fold_model.seen.last().unwrap();
        assert!(after_fold.iter().any(|m| matches!(
            m,
            Message::Nudge(n)
                if n.starts_with(ASSIGNMENT_STATE_PREFIX)
                    && n.contains("Objective: ship durable objective")
                    && n.contains("- preserve redirect requirement")
                    && n.contains("- verified baseline")
                    && n.contains("- finish patch")
                    && n.contains("Blocker: awaiting overflow retry")
        )));
        assert!(after_fold.iter().any(|m| matches!(
            m,
            Message::Nudge(n) if n == &format!("Current plan:\n{plan}")
        )));
        assert!(after_fold.iter().any(|m| matches!(
            m,
            Message::Nudge(n)
                if n.starts_with(STUCK_NUDGE) && n.contains("Objective: ship durable objective")
        )));

        // 2. Forced-overflow recovery (recovery_attempt == 2) restores assignment state + plan + schema
        //    both when summarization succeeds and when it falls back to emergency truncation.
        struct ForcedOverflowModel {
            calls: usize,
            seen_after_fold: Option<Vec<Message>>,
            plan: String,
            fail_summary: bool,
        }
        impl ModelClient for ForcedOverflowModel {
            fn respond(
                &mut self,
                history: &[Message],
                _plan: Option<&str>,
                _pieces: &mut dyn FnMut(StreamPiece),
            ) -> Result<Turn, ModelError> {
                self.calls += 1;
                match self.calls {
                    1 => Ok(turn_call(
                        "update_plan",
                        &serde_json::json!({"plan": self.plan}).to_string(),
                    )),
                    2..=4 => Ok(turn_call("read", &format!("{{\"step\":{}}}", self.calls))),
                    5 | 6 => Err(ModelError::new(
                        ModelErrorKind::Overflow,
                        "context_length_exceeded",
                    )),
                    _ => {
                        self.seen_after_fold = Some(history.to_vec());
                        Ok(final_turn(r#"{"ok":true}"#))
                    }
                }
            }
            fn summarize(&mut self, _history: &[Message]) -> Result<String, String> {
                if self.fail_summary {
                    Err("summarizer unavailable".to_string())
                } else {
                    Ok("overflow summary".to_string())
                }
            }
        }
        struct FourKbTool;
        impl ToolHost for FourKbTool {
            fn specs(&self) -> Vec<String> {
                vec!["read".into()]
            }
            fn is_read_only(&self, _: &str) -> bool {
                false
            }
            fn invoke(&mut self, _: &ToolCall) -> Result<String, String> {
                Ok("z".repeat(4_000))
            }
        }
        for fail_summary in [false, true] {
            let mut overflow_model = ForcedOverflowModel {
                calls: 0,
                seen_after_fold: None,
                plan: plan.to_string(),
                fail_summary,
            };
            let overflow_out = run(
                "recover from forced overflow",
                &RunConfig {
                    bounds: Bounds {
                        context_window: 60_000,
                        ..bounds(10)
                    },
                    plan_enabled: true,
                    answer_schema: Some(&schema),
                    answer_repair_attempts: None,
                    max_identical_failures: None,
                },
                &mut overflow_model,
                &mut FourKbTool,
                &mut Policy { deny: None },
                &mut Recorder::default(),
                &mut || 0,
            );
            assert_eq!(overflow_out.status, Status::Completed);
            assert!(overflow_out.session.fold_passes >= 1);
            assert_eq!(
                overflow_out.session.emergency_truncations,
                u64::from(fail_summary)
            );
            let retry_history = overflow_model.seen_after_fold.unwrap();
            assert!(retry_history.iter().any(|m| matches!(
                m,
                Message::Nudge(n) if n.starts_with(crate::compaction::SCHEMA_NUDGE_PREFIX)
            )));
            assert!(retry_history.iter().any(|m| matches!(
                m,
                Message::Nudge(n)
                    if n.starts_with(ASSIGNMENT_STATE_PREFIX)
                        && n.contains("Objective: recover from forced overflow")
                        && n.contains("- verified baseline")
                        && n.contains("- finish patch")
                        && n.contains("Blocker: awaiting overflow retry")
            )));
            assert!(retry_history.iter().any(|m| matches!(
                m,
                Message::Nudge(n) if n == &format!("Current plan:\n{plan}")
            )));
            assert!(retry_history.iter().any(|m| matches!(
                m,
                Message::Nudge(n)
                    if n.starts_with(STUCK_NUDGE)
                        && n.contains("Objective: recover from forced overflow")
            )));
        }
    }

    #[test]
    fn new_assignment_on_resumed_session_clears_stale_plan_and_progress() {
        let mut model1 = ScriptedModel {
            turns: VecDeque::from([
                turn_call(
                    "update_plan",
                    &serde_json::json!({
                        "plan": "- [x] old step done\n- [ ] old step left\nBlocked: old blocker"
                    })
                    .to_string(),
                ),
                final_turn("first finished"),
            ]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let config = RunConfig {
            bounds: bounds(5),
            plan_enabled: true,
            answer_schema: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let first = run(
            "first assignment",
            &config,
            &mut model1,
            &mut Tools {
                known: vec![],
                fail_with: None,
            },
            &mut Policy { deny: None },
            &mut Recorder::default(),
            &mut || 0,
        );
        assert_eq!(first.status, Status::Completed);
        assert!(first.session.plan.is_some());
        assert_eq!(
            first
                .session
                .assignment
                .as_ref()
                .map(|a| a.verified_progress.as_slice()),
            Some(&["old step done".to_string()][..])
        );

        let mut model2 = ScriptedModel {
            turns: VecDeque::from([final_turn("second finished")]),
            seen: Vec::new(),
            seen_plans: Vec::new(),
        };
        let second = run_resumed(
            "second assignment",
            first.session,
            &config,
            RunIo {
                model: &mut model2,
                tools: &mut Tools {
                    known: vec![],
                    fail_with: None,
                },
                policy: &mut Policy { deny: None },
                sink: &mut Recorder::default(),
                control: &mut NoControl,
            },
            &mut || 0,
        );
        assert_eq!(second.status, Status::Completed);
        assert_eq!(model2.seen_plans[0], None, "stale plan must not leak");
        assert_eq!(second.session.plan, None);
        assert_eq!(
            second.session.assignment,
            Some(AssignmentState::new("second assignment"))
        );
    }
}
