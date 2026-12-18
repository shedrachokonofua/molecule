//! Structured JSON trajectory recording (`--output` / `-o`) and terminal/NDJSON
//! event rendering for `molecule run` and `molecule chat`.

use std::io::{IsTerminal as _, Write as _};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime};

use molecule_host::hooks::{DeltaKind, Event, EventSink, Status};
use serde::Serialize;
use serde_json::{Value, json};

use crate::interactive::{CostTracker, UsageSnapshot};

/// How events are rendered to stderr during a run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OutputFormat {
    /// Human-readable output (ANSI-colored when stderr is a TTY, plain when piped).
    #[default]
    Pretty,
    /// Structured NDJSON events on stderr + JSON summary on stdout.
    Json,
    /// Suppress stderr event trace (only final answer printed to stdout).
    Quiet,
}

/// One recorded step in a trajectory JSON file.
#[derive(Debug, Clone, Serialize)]
pub struct TrajectoryEntry {
    pub elapsed_ms: u64,
    pub path: String,
    pub kind: String,
    pub data: Value,
}

/// Metadata supplied when writing a trajectory file after a run finishes.
#[derive(Debug, Clone)]
pub struct TrajectoryMeta {
    pub workspace: String,
    pub model: Option<String>,
    pub action_space: String,
    pub mode: String,
    pub task: String,
    pub status: Status,
    pub answer: String,
    pub session_id: Option<String>,
}

/// Full serialized trajectory JSON document (`-o FILE` or auto-saved).
#[derive(Debug, Clone, Serialize)]
pub struct TrajectoryFile {
    pub schema_version: u32,
    pub molecule_version: &'static str,
    pub started_at: String,
    pub finished_at: String,
    pub duration_ms: u64,
    pub workspace: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub action_space: String,
    pub mode: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub task: String,
    pub status: String,
    pub answer: String,
    pub usage: UsageSnapshot,
    pub events: Vec<TrajectoryEntry>,
}

/// Event sink that simultaneously renders to stderr (`Pretty`, `Json`, or
/// `Quiet`), feeds [`CostTracker`], and records a structured trajectory.
pub struct CliEventSink {
    format: OutputFormat,
    use_color: bool,
    open_block: AtomicI64,
    streamed_text: AtomicBool,
    streamed_reasoning: AtomicBool,
    started_instant: Instant,
    started_at: String,
    cost: Arc<CostTracker>,
    entries: Mutex<Vec<TrajectoryEntry>>,
    retain_events: bool,
}

impl CliEventSink {
    pub fn new(format: OutputFormat, cost: Arc<CostTracker>) -> Self {
        Self {
            format,
            use_color: format == OutputFormat::Pretty && std::io::stderr().is_terminal(),
            open_block: AtomicI64::new(-1),
            streamed_text: AtomicBool::new(false),
            streamed_reasoning: AtomicBool::new(false),
            started_instant: Instant::now(),
            started_at: crate::sessions::utc_stamp(SystemTime::now()),
            cost,
            entries: Mutex::new(Vec::new()),
            retain_events: true,
        }
    }

    pub(crate) fn retain_events(mut self, enabled: bool) -> Self {
        self.retain_events = enabled;
        self
    }

    fn write_stderr(&self, text: &str) {
        let mut stderr = std::io::stderr().lock();
        let _ = stderr.write_all(text.as_bytes());
        let _ = stderr.flush();
    }

    fn break_line(&self) {
        if self.open_block.swap(-1, Ordering::Relaxed) != -1 {
            self.write_stderr("\n");
        }
    }

    fn record_entry(&self, path: &str, kind: &str, data: Value) {
        let entry = TrajectoryEntry {
            elapsed_ms: self.started_instant.elapsed().as_millis() as u64,
            path: path.to_owned(),
            kind: kind.to_owned(),
            data,
        };
        if self.format == OutputFormat::Json
            && let Ok(line) = serde_json::to_string(&entry)
        {
            self.write_stderr(&format!("{line}\n"));
        }
        if !self.retain_events {
            return;
        }
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(entry);
    }

    fn record_model_usage(&self, path: &str, usage: molecule_host::hooks::Usage) {
        let input_tokens = usage.input_tokens;
        let output_tokens = usage.output_tokens;
        let exceeded = self.cost.record_usage(usage);
        let snap = self.cost.snapshot();
        self.record_entry(
            path,
            "usage",
            json!({
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cached_input_tokens":usage.cached_input_tokens,
                "total_cost_usd": snap.cost_usd,
            }),
        );
        if self.format == OutputFormat::Pretty {
            self.break_line();
            let cost_part = if snap.cost_usd > 0.0 {
                format!(" (${:.4} total)", snap.cost_usd)
            } else {
                String::new()
            };
            if self.use_color {
                self.write_stderr(&format!(
                    "\x1b[2musage: {input_tokens} in, {output_tokens} out{cost_part}\x1b[0m\n"
                ));
            } else {
                self.write_stderr(&format!(
                    "usage: {input_tokens} in, {output_tokens} out{cost_part}\n"
                ));
            }
            if let Some(reason) = exceeded {
                self.write_stderr(&format!("[limit] {reason}\n"));
            }
        }
    }

    /// Builds the final [`TrajectoryFile`] snapshot.
    pub fn build_trajectory(&self, meta: TrajectoryMeta) -> TrajectoryFile {
        let events = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        TrajectoryFile {
            schema_version: 1,
            molecule_version: env!("CARGO_PKG_VERSION"),
            started_at: self.started_at.clone(),
            finished_at: crate::sessions::utc_stamp(SystemTime::now()),
            duration_ms: self.started_instant.elapsed().as_millis() as u64,
            workspace: meta.workspace,
            model: meta.model,
            action_space: meta.action_space,
            mode: meta.mode,
            session_id: meta.session_id,
            task: meta.task,
            status: status_label(&meta.status).to_owned(),
            answer: meta.answer,
            usage: self.cost.snapshot(),
            events,
        }
    }

    /// Atomically writes the recorded trajectory JSON to `path`, creating
    /// parent directories when absent.
    pub fn save_trajectory(
        &self,
        path: &Path,
        meta: TrajectoryMeta,
    ) -> anyhow::Result<TrajectoryFile> {
        let traj = self.build_trajectory(meta);
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let bytes = serde_json::to_vec_pretty(&traj)?;
        crate::cli::atomic_write(path, &bytes)?;
        Ok(traj)
    }
}

fn status_label(status: &Status) -> &'static str {
    match status {
        Status::Completed => "completed",
        Status::Canceled => "canceled",
        Status::Failed => "failed",
        Status::Stuck => "stuck",
        Status::MaxTurns => "max-turns",
        Status::Deadline => "deadline",
    }
}

#[async_trait::async_trait]
impl EventSink for CliEventSink {
    fn model_usage(&self, path: &str, usage: molecule_host::hooks::Usage) {
        self.record_model_usage(path, usage);
    }

    async fn emit(&self, path: &str, event: Event) {
        match event {
            Event::Delta(d) => {
                if self.format == OutputFormat::Pretty {
                    match d.kind {
                        DeltaKind::Text => {
                            let block = i64::from(d.block);
                            if self.open_block.swap(block, Ordering::Relaxed) != block
                                && block != -1
                            {
                                self.write_stderr("\n");
                            }
                            self.streamed_text.store(true, Ordering::Relaxed);
                            self.write_stderr(&d.text);
                        }
                        DeltaKind::Reasoning => {
                            let block = i64::from(d.block);
                            if self.open_block.swap(block, Ordering::Relaxed) != block
                                && block != -1
                            {
                                self.write_stderr("\n");
                            }
                            self.streamed_reasoning.store(true, Ordering::Relaxed);
                            if self.use_color {
                                self.write_stderr(&format!("\x1b[2m{}\x1b[0m", d.text));
                            } else {
                                self.write_stderr(&d.text);
                            }
                        }
                        DeltaKind::ToolArgs | DeltaKind::ToolOutput => {}
                    }
                }
            }
            Event::Text(t) => {
                self.record_entry(path, "text", json!({ "text": t.text }));
                if self.format == OutputFormat::Pretty {
                    let already = self.streamed_text.swap(false, Ordering::Relaxed);
                    self.break_line();
                    if !already {
                        self.write_stderr(&format!("{}\n", t.text));
                    }
                }
            }
            Event::Reasoning(t) => {
                self.record_entry(path, "reasoning", json!({ "text": t.text }));
                if self.format == OutputFormat::Pretty {
                    let already = self.streamed_reasoning.swap(false, Ordering::Relaxed);
                    self.break_line();
                    if !already {
                        if self.use_color {
                            self.write_stderr(&format!("\x1b[2mreasoning: {}\x1b[0m\n", t.text));
                        } else {
                            self.write_stderr(&format!("reasoning: {}\n", t.text));
                        }
                    }
                }
            }
            Event::ToolCall(c) => {
                self.record_entry(
                    path,
                    "tool_call",
                    json!({ "id": c.id, "name": c.name, "args": c.args_json }),
                );
                if self.format == OutputFormat::Pretty {
                    self.break_line();
                    if self.use_color {
                        self.write_stderr(&format!(
                            "\x1b[36mtool call\x1b[0m \x1b[1m{}\x1b[0m {}\n",
                            c.name, c.args_json
                        ));
                    } else {
                        self.write_stderr(&format!("tool call {} {}\n", c.name, c.args_json));
                    }
                }
            }
            Event::ToolResult(r) => {
                self.record_entry(
                    path,
                    "tool_result",
                    json!({ "id": r.id, "is_error": r.is_error, "output": r.output }),
                );
                if self.format == OutputFormat::Pretty {
                    self.break_line();
                    if self.use_color {
                        if r.is_error {
                            self.write_stderr(&format!(
                                "\x1b[31mtool result (error)\x1b[0m {}\n",
                                r.output
                            ));
                        } else {
                            self.write_stderr(&format!("\x1b[2mtool result\x1b[0m {}\n", r.output));
                        }
                    } else {
                        self.write_stderr(&format!(
                            "tool result{} {}\n",
                            if r.is_error { " (error)" } else { "" },
                            r.output
                        ));
                    }
                }
            }
            Event::Plan(plan) => {
                self.record_entry(path, "plan", json!({ "plan": plan }));
                if self.format == OutputFormat::Pretty {
                    self.break_line();
                    self.write_stderr(&format!("plan:\n{plan}\n"));
                }
            }
            // Guest reports are informational. Host attempts own the meter.
            Event::Usage(_) => {}
            Event::Checkpoint(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use molecule_host::hooks::{ToolCall, ToolResult, Usage};

    #[tokio::test]
    async fn trajectory_records_events_usage_and_writes_json_atomically() {
        let cost = Arc::new(CostTracker::new(3.0, 15.0, None));
        let sink = CliEventSink::new(OutputFormat::Quiet, cost);
        sink.emit(
            "root",
            Event::ToolCall(ToolCall {
                id: "1".to_owned(),
                name: "bash".to_owned(),
                args_json: r#"{"command":"ls"}"#.to_owned(),
            }),
        )
        .await;
        sink.emit(
            "root",
            Event::ToolResult(ToolResult {
                id: "1".to_owned(),
                output: "file.txt".to_owned(),
                blocks: Vec::new(),
                is_error: false,
            }),
        )
        .await;
        sink.emit(
            "root",
            Event::Usage(Usage {
                input_tokens: 1_000,
                output_tokens: 500,
                cached_input_tokens: None,
            }),
        )
        .await;

        sink.model_usage(
            "root/child-0",
            Usage {
                input_tokens: 1000,
                output_tokens: 500,
                cached_input_tokens: Some(42),
            },
        );
        let dir = tempfile::tempdir().unwrap();
        let out_path = dir.path().join("nested/run.traj.json");
        let saved = sink
            .save_trajectory(
                &out_path,
                TrajectoryMeta {
                    workspace: "/work".to_owned(),
                    model: Some("claude-sonnet-4-5".to_owned()),
                    action_space: "bash".to_owned(),
                    mode: "yolo".to_owned(),
                    task: "list files".to_owned(),
                    status: Status::Completed,
                    answer: "file.txt".to_owned(),
                    session_id: Some("s1".to_owned()),
                },
            )
            .unwrap();
        assert_eq!(saved.events.len(), 3);
        assert_eq!(saved.events[2].path, "root/child-0");
        assert_eq!(saved.events[2].data["cached_input_tokens"], 42);
        assert_eq!(saved.usage.input_tokens, 1_000);
        assert_eq!(saved.usage.output_tokens, 500);
        assert_eq!(saved.usage.cached_input_tokens, Some(42));
        let parsed: Value =
            serde_json::from_str(&std::fs::read_to_string(&out_path).unwrap()).unwrap();
        assert_eq!(parsed["status"], "completed");
        assert_eq!(parsed["answer"], "file.txt");
        assert_eq!(parsed["events"].as_array().unwrap().len(), 3);
    }
}
