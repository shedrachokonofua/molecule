//! Interactive controls modeled after `mini-swe-agent` for `molecule run` and
//! `molecule chat`:
//!
//! - **Execution modes**: `confirm` (`/c`), `yolo` (`/y`), and `human` (`/u`)
//!   with on-the-fly mode switching and regex `auto_approve` allowlists.
//! - **Human mode (`/u` or `!cmd`)**: runs commands directly inside Molecule's
//!   sandboxed `bash.wasm` over `/work` (sharing mounts, HTTP egress, and MCP
//!   capabilities without touching the raw host shell).
//! - **Cost & usage tracker**: accumulates token usage and cancels the run when
//!   `--cost-limit` / `[limits] cost_limit_usd` is reached.
//! - **Interactive MCP MRTR elicitation prompts**: collects form/URL answers
//!   when an MCP tool pauses for human input.

use std::collections::{HashMap, VecDeque};
use std::io::{IsTerminal as _, Write as _};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use molecule_host::hooks::{
    CommandCapabilities, Control, ControlSource, DefaultPolicyHook, EmptyControlSource, GitRemote,
    PolicyHook, PolicyVerdict, ToolCall, ToolProvider,
};
use molecule_host::http::HttpHandler;
use molecule_host::limits::Limits;
use molecule_host::process::{
    CommandHostContext, CommandSpec, OUTPUT_CAP_BYTES, run_command_with_context,
};
use molecule_host::registry::Registry;
use molecule_host::workspace::{ExtraMount, Workspace, WorkspaceMode};
use molecule_mcp::PendingMrtr;
use regex::Regex;
use serde::Serialize;
use serde_json::{Map, Value, json};
use tokio::sync::oneshot;

use crate::config::RunMode;

/// Read-only built-in / discovery tools that never modify workspace state and
/// are auto-approved even in `confirm` mode.
const READ_ONLY_TOOLS: &[&str] = &[
    "read_file",
    "glob",
    "grep",
    "update_plan",
    "mcp__molecule__search_tools",
];

/// Thread-safe runtime execution mode (`confirm` or `yolo`), switchable on the
/// fly with `/c` and `/y`.
pub struct ModeState {
    raw: AtomicU8,
}

impl ModeState {
    pub fn new(mode: RunMode) -> Self {
        Self {
            raw: AtomicU8::new(Self::encode(mode)),
        }
    }

    fn encode(mode: RunMode) -> u8 {
        match mode {
            RunMode::Confirm => 0,
            RunMode::Yolo => 1,
        }
    }

    pub fn get(&self) -> RunMode {
        match self.raw.load(Ordering::SeqCst) {
            0 => RunMode::Confirm,
            _ => RunMode::Yolo,
        }
    }

    pub fn set(&self, mode: RunMode) {
        self.raw.store(Self::encode(mode), Ordering::SeqCst);
    }

    pub fn is_yolo(&self) -> bool {
        self.get() == RunMode::Yolo
    }
}

/// Snapshot of cumulative token usage and estimated USD cost.
#[derive(Debug, Clone, Default, Serialize)]
pub struct UsageSnapshot {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cached_input_tokens: Option<u64>,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub turns: u32,
    pub cost_usd: Option<f64>,
    pub cache_write_tokens: u64,
    pub missing_usage_requests: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost_limit_usd: Option<f64>,
}

/// Tracks token usage and enforces an optional `--cost-limit` USD ceiling.
pub struct CostTracker {
    totals: Mutex<UsageSnapshot>,
    rates: Option<crate::config::Rates>,
    exceeded_reason: Mutex<Option<String>>,
    exceeded_delivered: AtomicBool,
}

impl CostTracker {
    pub fn with_rates(rates: Option<crate::config::Rates>, limit: Option<f64>) -> Self {
        Self {
            rates,
            totals: Mutex::new(UsageSnapshot {
                cost_limit_usd: limit,
                cost_usd: rates.map(|_| 0.),
                ..Default::default()
            }),
            exceeded_reason: Mutex::new(None),
            exceeded_delivered: AtomicBool::new(false),
        }
    }

    pub fn new(input: f64, output: f64, limit: Option<f64>) -> Self {
        Self::with_rates(
            Some(crate::config::Rates {
                input,
                output,
                cached: input,
                write: input,
            }),
            limit,
        )
    }

    pub fn record(&self, input_tokens: u64, output_tokens: u64) -> Option<String> {
        self.record_usage(
            molecule_host::hooks::Usage {
                input_tokens,
                output_tokens,
                cached_input_tokens: None,
            },
            0,
        )
    }

    pub(crate) fn missing_usage(&self) {
        let mut t = self
            .totals
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        t.missing_usage_requests = t.missing_usage_requests.saturating_add(1);
        t.turns = t.turns.saturating_add(1);
        t.cost_usd = None;
    }

    pub fn cost_usd(&self) -> Option<f64> {
        self.snapshot().cost_usd
    }

    pub(crate) fn estimate_cost(
        &self,
        usage: molecule_host::hooks::Usage,
        writes: u64,
    ) -> Option<f64> {
        let reads = usage
            .cached_input_tokens
            .unwrap_or_default()
            .min(usage.input_tokens);
        let writes = writes.min(usage.input_tokens - reads);
        Some(
            self.rates?
                .cost(usage.input_tokens, usage.output_tokens, reads, writes),
        )
    }

    pub(crate) fn record_usage(
        &self,
        usage: molecule_host::hooks::Usage,
        writes: u64,
    ) -> Option<String> {
        // Serialize the whole update. Readers cannot see a partial child turn.
        let mut t = self
            .totals
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        t.input_tokens = t.input_tokens.saturating_add(usage.input_tokens);
        t.output_tokens = t.output_tokens.saturating_add(usage.output_tokens);
        t.turns = t.turns.saturating_add(1);
        let reads = usage
            .cached_input_tokens
            .unwrap_or_default()
            .min(usage.input_tokens);
        let writes = writes.min(usage.input_tokens - reads);
        if usage.cached_input_tokens.is_some() {
            t.cached_input_tokens = Some(
                t.cached_input_tokens
                    .unwrap_or_default()
                    .saturating_add(reads),
            );
        }
        t.cache_write_tokens = t.cache_write_tokens.saturating_add(writes);
        let r = self.rates?;
        let cached = t.cached_input_tokens.unwrap_or_default();
        let cost = r.cost(
            t.input_tokens,
            t.output_tokens,
            cached,
            t.cache_write_tokens,
        );
        t.cost_usd = (t.missing_usage_requests == 0).then_some(cost);
        if let Some(limit) = t.cost_limit_usd
            && cost >= limit
        {
            let mut reason = self
                .exceeded_reason
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if reason.is_none() {
                let line = format!(
                    "cost limit ${limit:.4} reached (estimated spend ${cost:.4}, {} in / {} out)",
                    t.input_tokens, t.output_tokens
                );
                *reason = Some(line.clone());
                return Some(line);
            }
        }
        None
    }
    pub fn snapshot(&self) -> UsageSnapshot {
        self.totals
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Delivers the cost-limit cancel reason at most once into the agent control
    /// loop.
    pub fn take_exceeded_cancel(&self) -> Option<String> {
        let reason = self
            .exceeded_reason
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()?;
        if !self.exceeded_delivered.swap(true, Ordering::SeqCst) {
            Some(reason)
        } else {
            None
        }
    }

    /// Resets per-turn delivery flag (keeps cumulative session totals).
    pub fn reset_delivery(&self) {
        self.exceeded_delivered.store(false, Ordering::SeqCst);
    }
}

/// Shared cancel/interrupt state triggered by Ctrl-C, `/q` at a prompt, or
/// cost-limit exhaustion.
#[derive(Default)]
pub struct Interrupt {
    presses: AtomicU32,
    cancel_reason: Mutex<Option<String>>,
    cancel_delivered: AtomicBool,
}

impl Interrupt {
    /// Spawns the Ctrl-C signal handler: first press requests a graceful cancel,
    /// second press kills the process with exit code 130.
    pub async fn listen(self: Arc<Self>) {
        while tokio::signal::ctrl_c().await.is_ok() {
            let n = self.presses.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                self.request_cancel("interrupted by user");
                eprintln!("\ninterrupted: canceling turn (press Ctrl-C again to exit)");
            } else {
                eprintln!("\nkilled");
                std::process::exit(130);
            }
        }
    }

    pub fn request_cancel(&self, reason: impl Into<String>) {
        let mut guard = self
            .cancel_reason
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_none() {
            *guard = Some(reason.into());
        }
    }

    pub fn take_cancel(&self) -> Option<String> {
        let reason = self
            .cancel_reason
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()?;
        if !self.cancel_delivered.swap(true, Ordering::SeqCst) {
            Some(reason)
        } else {
            None
        }
    }

    /// Resets interrupt state before starting the next turn in `molecule chat`.
    pub fn reset_for_turn(&self) {
        self.presses.store(0, Ordering::SeqCst);
        *self
            .cancel_reason
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.cancel_delivered.store(false, Ordering::SeqCst);
    }
}

struct StdinState {
    /// Active interactive prompt awaiting the next stdin line.
    waiter: Option<oneshot::Sender<Option<String>>>,
    /// Buffered lines read while between REPL turns (so piped scripts never
    /// lose lines).
    queued_lines: VecDeque<String>,
    /// Lines typed while an agent turn is running (delivered as `Control::Steer`).
    steers: Vec<String>,
    /// Whether incoming unprompted lines should be routed as agent steers
    /// (`true` during an active turn) or queued for the next prompt (`false`
    /// while idle in REPL).
    route_to_steers: bool,
    /// True once stdin has reached EOF.
    closed: bool,
}

/// Single-owner stdin router supporting interactive prompts (`confirm`, `/u`,
/// MRTR elicitation, `molecule chat` REPL) AND mid-run steering + live `/y` /
/// `/c` mode switching.
pub struct StdinRouter {
    mode: Arc<ModeState>,
    state: Mutex<StdinState>,
}

impl StdinRouter {
    pub fn new(mode: Arc<ModeState>, route_to_steers: bool) -> Arc<Self> {
        Arc::new(Self {
            mode,
            state: Mutex::new(StdinState {
                waiter: None,
                queued_lines: VecDeque::new(),
                steers: Vec::new(),
                route_to_steers,
                closed: false,
            }),
        })
    }

    /// Spawns a detached thread reading lines from real stdin. Detached so
    /// runtime shutdown never blocks waiting on an open terminal.
    pub fn spawn_stdin_reader(self: &Arc<Self>) {
        let router = Arc::clone(self);
        std::thread::spawn(move || {
            use std::io::BufRead as _;
            let stdin = std::io::stdin();
            for line in stdin.lock().lines() {
                match line {
                    Ok(text) => router.feed_line(text),
                    Err(_) => break,
                }
            }
            router.mark_closed();
        });
    }

    /// Test helper: creates a router pre-loaded with deterministic lines.
    pub fn from_lines(mode: Arc<ModeState>, lines: Vec<String>) -> Arc<Self> {
        let router = Self::new(mode, false);
        {
            let mut st = router
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.queued_lines.extend(lines);
            st.closed = true;
        }
        router
    }

    pub fn set_route_to_steers(&self, route: bool) {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .route_to_steers = route;
    }

    fn feed_line(&self, line: String) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(tx) = st.waiter.take() {
            let _ = tx.send(Some(line));
            return;
        }
        if st.route_to_steers {
            let trimmed = line.trim();
            match trimmed {
                "" => {}
                "/y" | "/yolo" => {
                    self.mode.set(RunMode::Yolo);
                    eprintln!("[mode] switched to yolo");
                }
                "/c" | "/confirm" => {
                    self.mode.set(RunMode::Confirm);
                    eprintln!("[mode] switched to confirm");
                }
                _ => st.steers.push(trimmed.to_owned()),
            }
        } else {
            st.queued_lines.push_back(line);
        }
    }

    fn mark_closed(&self) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.closed = true;
        if let Some(tx) = st.waiter.take() {
            let _ = tx.send(None);
        }
    }

    /// Reads the next line for an interactive prompt. Returns `None` on EOF.
    pub async fn read_line(&self) -> Option<String> {
        let rx = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(line) = st.queued_lines.pop_front() {
                return Some(line);
            }
            if st.closed {
                return None;
            }
            let (tx, rx) = oneshot::channel();
            st.waiter = Some(tx);
            rx
        };
        rx.await.ok().flatten()
    }

    /// Drains queued mid-run steers into `Control::Steer` messages.
    pub fn drain_steers(&self) -> Vec<Control> {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::take(&mut st.steers)
            .into_iter()
            .map(Control::Steer)
            .collect()
    }
}

/// Control source combining stdin steers, user interrupts, and cost-limit
/// cancellation.
pub struct CliControls {
    pub stdin: Arc<StdinRouter>,
    pub interrupt: Arc<Interrupt>,
    pub cost: Arc<CostTracker>,
}

#[async_trait::async_trait]
impl ControlSource for CliControls {
    async fn poll(&self) -> Vec<Control> {
        let mut out = self.stdin.drain_steers();
        if let Some(reason) = self.cost.take_exceeded_cancel() {
            out.push(Control::Cancel(reason));
        } else if let Some(reason) = self.interrupt.take_cancel() {
            out.push(Control::Cancel(reason));
        }
        out
    }
}

/// Executes human-mode (`/u` or `!cmd`) shell commands inside the exact same
/// Wasm sandbox (`bash.wasm` over `/work`) that the agent uses.
pub struct HumanSandbox {
    pub registry: Registry,
    pub work_dir: PathBuf,
    pub extra_mounts: Vec<ExtraMount>,
    pub skills_dir: Option<PathBuf>,
    pub limits: Limits,
    pub git_remote: Arc<dyn GitRemote>,
    pub http_handler: Arc<dyn HttpHandler>,
    pub tool_provider: Option<Arc<dyn ToolProvider>>,
    pub command_capabilities: HashMap<String, CommandCapabilities>,
}

impl HumanSandbox {
    /// Runs `script` inside `bash.wasm` mounted at `/work`.
    pub async fn run_bash(&self, script: &str) -> anyhow::Result<(i32, String, String)> {
        let mut workspace = Workspace::new(self.work_dir.clone(), WorkspaceMode::ReadWrite)
            .with_skills_dir(self.skills_dir.clone());
        for mount in &self.extra_mounts {
            workspace = workspace.with_mount(mount.clone());
        }
        let spec = CommandSpec {
            name: "bash".to_owned(),
            args: vec!["-c".to_owned(), script.to_owned()],
            cwd: "/work".to_owned(),
            env: vec![
                ("HOME".to_owned(), "/work".to_owned()),
                ("PWD".to_owned(), "/work".to_owned()),
            ],
            stdin: Vec::new(),
        };
        let ctx = CommandHostContext {
            git_remote: self.git_remote.clone(),
            http_handler: self.http_handler.clone(),
            tool_provider: self.tool_provider.clone(),
            policy_hook: Arc::new(DefaultPolicyHook),
            control_source: Arc::new(EmptyControlSource),
            job_identity: None,
            command_capabilities: self.command_capabilities.clone(),
            ..CommandHostContext::default()
        };
        let out = run_command_with_context(
            &self.registry,
            &workspace,
            &spec,
            &self.limits,
            self.skills_dir.as_deref(),
            OUTPUT_CAP_BYTES,
            ctx,
        )
        .await?;
        Ok((
            out.code,
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ))
    }

    /// Runs an interactive human-mode sandbox shell loop until `/c`, `/y`,
    /// `/done`, `/exit`, or EOF. Returns `Some(new_mode)` if the user explicitly
    /// switched mode with `/c` or `/y`.
    pub async fn interactive_loop(&self, stdin: &StdinRouter) -> Option<RunMode> {
        eprintln!(
            "[human] Sandbox shell over /work (type commands, or /c confirm, /y yolo, /done to return)"
        );
        loop {
            eprint!("sandbox$ ");
            let _ = std::io::stderr().flush();
            let line = stdin.read_line().await?;
            let trimmed = line.trim();
            match trimmed {
                "" => continue,
                "/c" | "/confirm" => return Some(RunMode::Confirm),
                "/y" | "/yolo" => return Some(RunMode::Yolo),
                "/done" | "/back" | "/exit" | "exit" => return None,
                cmd => match self.run_bash(cmd).await {
                    Ok((code, stdout, stderr)) => {
                        if !stdout.is_empty() {
                            eprint!("{stdout}");
                            if !stdout.ends_with('\n') {
                                eprintln!();
                            }
                        }
                        if !stderr.is_empty() {
                            eprint!("{stderr}");
                            if !stderr.ends_with('\n') {
                                eprintln!();
                            }
                        }
                        if code != 0 {
                            eprintln!("[exit {code}]");
                        }
                    }
                    Err(err) => eprintln!("[sandbox error] {err:#}"),
                },
            }
        }
    }
}

/// Interactive confirmation policy hook (`mini-swe-agent` `confirm`/`yolo`/`human`).
pub struct InteractivePolicy {
    mode: Arc<ModeState>,
    auto_approve: Vec<Regex>,
    stdin: Arc<StdinRouter>,
    interrupt: Arc<Interrupt>,
    human: Option<Arc<HumanSandbox>>,
    prompt_lock: tokio::sync::Mutex<()>,
}

impl InteractivePolicy {
    pub fn new(
        mode: Arc<ModeState>,
        auto_approve_patterns: &[String],
        stdin: Arc<StdinRouter>,
        interrupt: Arc<Interrupt>,
        human: Option<Arc<HumanSandbox>>,
    ) -> anyhow::Result<Self> {
        let mut auto_approve = Vec::with_capacity(auto_approve_patterns.len());
        for pat in auto_approve_patterns {
            auto_approve.push(
                Regex::new(pat)
                    .map_err(|e| anyhow::anyhow!("invalid auto_approve regex {pat:?}: {e}"))?,
            );
        }
        Ok(Self {
            mode,
            auto_approve,
            stdin,
            interrupt,
            human,
            prompt_lock: tokio::sync::Mutex::new(()),
        })
    }

    fn extract_preview(call: &ToolCall) -> (String, String) {
        if call.name == "bash"
            && let Ok(val) = serde_json::from_str::<Value>(&call.args_json)
            && let Some(cmd) = val.get("command").and_then(Value::as_str)
        {
            return (cmd.to_owned(), format!("bash: {cmd}"));
        }
        let compact = if call.args_json.len() > 240 {
            format!(
                "{}...",
                &call.args_json[..call.args_json.floor_char_boundary(240)]
            )
        } else {
            call.args_json.clone()
        };
        (call.name.clone(), format!("{} {}", call.name, compact))
    }

    fn is_auto_approved(&self, call: &ToolCall, match_target: &str) -> bool {
        if READ_ONLY_TOOLS.contains(&call.name.as_str()) {
            return true;
        }
        self.auto_approve
            .iter()
            .any(|re| re.is_match(match_target) || re.is_match(&call.name))
    }
}

#[async_trait::async_trait]
impl PolicyHook for InteractivePolicy {
    async fn check(&self, call: &ToolCall) -> anyhow::Result<PolicyVerdict> {
        if self.mode.is_yolo() {
            return Ok(PolicyVerdict::Allow);
        }
        let (match_target, preview) = Self::extract_preview(call);
        if self.is_auto_approved(call, &match_target) {
            return Ok(PolicyVerdict::Allow);
        }

        let _guard = self.prompt_lock.lock().await;
        // Re-check mode in case another queued call switched to yolo.
        if self.mode.is_yolo() {
            return Ok(PolicyVerdict::Allow);
        }

        let use_color = std::io::stderr().is_terminal();
        loop {
            if use_color {
                eprintln!("\n\x1b[1;33m[confirm]\x1b[0m {preview}");
                eprint!(
                    "\x1b[2mEnter/y approve | /y yolo | /u human shell | /q cancel | text = reject with feedback:\x1b[0m "
                );
            } else {
                eprintln!("\n[confirm] {preview}");
                eprint!(
                    "Enter/y approve | /y yolo | /u human shell | /q cancel | text = reject with feedback: "
                );
            }
            let _ = std::io::stderr().flush();

            let Some(line) = self.stdin.read_line().await else {
                return Ok(PolicyVerdict::Deny(
                    "confirmation denied: stdin closed (use --yolo / -y for non-interactive runs)"
                        .to_owned(),
                ));
            };
            let trimmed = line.trim();
            match trimmed {
                "" | "y" | "Y" | "yes" | "YES" => return Ok(PolicyVerdict::Allow),
                "/y" | "/yolo" => {
                    self.mode.set(RunMode::Yolo);
                    eprintln!("[mode] switched to yolo");
                    return Ok(PolicyVerdict::Allow);
                }
                "/c" | "/confirm" => {
                    self.mode.set(RunMode::Confirm);
                    eprintln!("[mode] confirm mode active");
                }
                "/u" | "/human" => {
                    if let Some(sandbox) = &self.human {
                        if let Some(new_mode) = sandbox.interactive_loop(&self.stdin).await {
                            self.mode.set(new_mode);
                            if new_mode == RunMode::Yolo {
                                eprintln!("[mode] switched to yolo");
                                return Ok(PolicyVerdict::Allow);
                            }
                        }
                    } else {
                        eprintln!("[human] bash component not available in this registry");
                    }
                }
                "/q" | "/cancel" => {
                    self.interrupt
                        .request_cancel("canceled by user at confirmation prompt");
                    return Ok(PolicyVerdict::Deny("canceled by user".to_owned()));
                }
                feedback => {
                    return Ok(PolicyVerdict::Deny(format!(
                        "User rejected this action with feedback: {feedback}"
                    )));
                }
            }
        }
    }
}

/// Prompts the user interactively for a paused MCP MRTR elicitation and builds
/// the JSON answer payload for `McpToolProvider::resume_pending_mrtr`.
pub async fn prompt_mrtr_elicitation(pending: &PendingMrtr, stdin: &StdinRouter) -> Option<Value> {
    eprintln!(
        "\n[mcp elicitation] {}/{} requires your input:",
        pending.server, pending.tool
    );
    if pending.elicitations.len() == 1 {
        let el = &pending.elicitations[0];
        eprintln!("  {}", el.message);
        if let Some(url) = &el.url {
            eprintln!("  URL: {url}");
        }
        if let Some(props) = el
            .requested_schema
            .as_ref()
            .and_then(|s| s.get("properties"))
            .and_then(Value::as_object)
            && !props.is_empty()
        {
            let mut obj = Map::new();
            for (field, schema) in props {
                let desc = schema
                    .get("description")
                    .and_then(Value::as_str)
                    .map(|d| format!(" ({d})"))
                    .unwrap_or_default();
                eprint!("  {field}{desc} (/cancel to decline): ");
                let _ = std::io::stderr().flush();
                let line = stdin.read_line().await?;
                let trimmed = line.trim();
                if matches!(trimmed, "/cancel" | "/q") {
                    return None;
                }
                let val = match schema.get("type").and_then(Value::as_str) {
                    Some("integer") => trimmed
                        .parse::<i64>()
                        .map(|n| Value::Number(n.into()))
                        .unwrap_or_else(|_| Value::String(trimmed.to_owned())),
                    Some("number") => trimmed
                        .parse::<f64>()
                        .ok()
                        .and_then(serde_json::Number::from_f64)
                        .map(Value::Number)
                        .unwrap_or_else(|| Value::String(trimmed.to_owned())),
                    Some("boolean") => Value::Bool(matches!(
                        trimmed.to_ascii_lowercase().as_str(),
                        "true" | "y" | "yes" | "1"
                    )),
                    _ => Value::String(trimmed.to_owned()),
                };
                obj.insert(field.clone(), val);
            }
            return Some(Value::Object(obj));
        }
    } else {
        for el in &pending.elicitations {
            eprintln!("  - {}", el.message);
            if let Some(url) = &el.url {
                eprintln!("    URL: {url}");
            }
        }
    }

    eprint!("  Reply (or /cancel to decline): ");
    let _ = std::io::stderr().flush();
    let line = stdin.read_line().await?;
    let trimmed = line.trim();
    if matches!(trimmed, "/cancel" | "/q") {
        return None;
    }
    Some(json!({ "prompt": trimmed }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bash_call(cmd: &str) -> ToolCall {
        ToolCall {
            id: "c1".to_owned(),
            name: "bash".to_owned(),
            args_json: json!({ "command": cmd }).to_string(),
        }
    }

    #[tokio::test]
    async fn confirm_mode_approves_rejects_with_feedback_and_switches_to_yolo() {
        let mode = Arc::new(ModeState::new(RunMode::Confirm));
        let stdin = StdinRouter::from_lines(
            mode.clone(),
            vec![
                "".to_owned(),
                "do not delete that".to_owned(),
                "/y".to_owned(),
            ],
        );
        let interrupt = Arc::new(Interrupt::default());
        let policy = InteractivePolicy::new(
            mode.clone(),
            &["^git status$".to_owned()],
            stdin,
            interrupt,
            None,
        )
        .unwrap();

        assert_eq!(
            policy.check(&bash_call("git status")).await.unwrap(),
            PolicyVerdict::Allow
        );

        assert_eq!(
            policy
                .check(&ToolCall {
                    id: "c0".to_owned(),
                    name: "read_file".to_owned(),
                    args_json: "{}".to_owned(),
                })
                .await
                .unwrap(),
            PolicyVerdict::Allow
        );

        assert_eq!(
            policy.check(&bash_call("echo hi")).await.unwrap(),
            PolicyVerdict::Allow
        );

        match policy.check(&bash_call("rm -rf foo")).await.unwrap() {
            PolicyVerdict::Deny(msg) => assert!(msg.contains("do not delete that"), "{msg}"),
            other => panic!("expected Deny, got {other:?}"),
        }

        assert_eq!(
            policy.check(&bash_call("touch a")).await.unwrap(),
            PolicyVerdict::Allow
        );
        assert!(mode.is_yolo());
        assert_eq!(
            policy.check(&bash_call("touch b")).await.unwrap(),
            PolicyVerdict::Allow
        );
    }

    #[test]
    fn cache_reads_and_writes_are_subsets_of_input() {
        let rates = crate::config::Rates {
            input: 3.,
            output: 15.,
            cached: 0.3,
            write: 3.75,
        };
        let tracker = CostTracker::with_rates(Some(rates), None);
        tracker.record_usage(
            molecule_host::hooks::Usage {
                input_tokens: 1000,
                output_tokens: 100,
                cached_input_tokens: Some(600),
            },
            200,
        );
        let snap = tracker.snapshot();
        assert_eq!(snap.cache_write_tokens, 200);
        assert!((snap.cost_usd.unwrap() - 0.00303).abs() < 1e-10);
        assert!(
            CostTracker::with_rates(None, None)
                .snapshot()
                .cost_usd
                .is_none()
        );
    }

    #[test]
    fn missing_usage_keeps_the_estimate_incomplete_without_disabling_the_budget() {
        let tracker = CostTracker::new(3., 15., Some(1.));
        tracker.missing_usage();
        assert!(tracker.record(1_000_000, 0).is_some());
        let result = tracker.snapshot();
        assert_eq!(result.missing_usage_requests, 1);
        assert_eq!(result.turns, 2);
        assert!(result.cost_usd.is_none());
    }

    #[test]
    fn cost_tracker_enforces_budget_limit_once() {
        let tracker = CostTracker::new(3.0, 15.0, Some(0.10));
        assert!(tracker.record(10_000, 1_000).is_none());
        assert!(tracker.take_exceeded_cancel().is_none());

        let reason = tracker.record(10_000, 3_000);
        assert!(reason.as_deref().unwrap().contains("cost limit"));
        assert!(tracker.take_exceeded_cancel().is_some());
        assert!(tracker.take_exceeded_cancel().is_none());
        let snap = tracker.snapshot();
        assert_eq!(snap.input_tokens, 20_000);
        assert_eq!(snap.output_tokens, 4_000);
        assert_eq!(snap.turns, 2);
        assert!((snap.cost_usd.unwrap() - 0.12).abs() < 1e-6);
    }
}
