//! Structured JSON trajectory recording (`--output` / `-o`) and terminal/NDJSON
//! event rendering for `molecule run` and `molecule chat`.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, BufWriter, IsTerminal as _, Seek, Write as _};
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

/// Keep a unique, private JSONL file until the complete transcript is
/// atomically installed. A failed run can never overwrite a previous journal.
struct Journal {
    file: std::fs::File,
    path: std::path::PathBuf,
    failed: bool,
}

#[derive(Default)]
struct Recording {
    tail: VecDeque<(usize, TrajectoryEntry)>,
    bytes: usize,
    dropped: u64,
    journal: Option<Journal>,
}

fn parent_dir(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

impl Recording {
    fn append(&mut self, entry: TrajectoryEntry) {
        let mut line = serde_json::to_vec(&entry).expect("serializable event");
        line.push(b'\n');
        if let Some(j) = self.journal.as_mut() {
            if !j.failed
                && let Err(e) = j.file.write_all(&line)
            {
                j.failed = true;
                eprintln!("trajectory journal write failed ({})", e.kind());
            }
            return;
        }
        self.bytes += line.len();
        self.tail.push_back((line.len(), entry));
        while self.bytes > 8 * 1024 * 1024 || self.tail.len() > 4096 {
            let Some((len, _)) = self.tail.pop_front() else {
                break;
            };
            self.bytes -= len;
            self.dropped += 1;
        }
    }
}

struct JournalEvents<'a>(&'a std::fs::File);
impl Serialize for JournalEvents<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{Error, SerializeSeq};
        let mut seq = serializer.serialize_seq(None)?;
        let mut file = self.0;
        file.rewind().map_err(S::Error::custom)?;
        for line in BufReader::new(file).lines() {
            let row: Value =
                serde_json::from_str(&line.map_err(S::Error::custom)?).map_err(S::Error::custom)?;
            seq.serialize_element(&row)?;
        }
        seq.end()
    }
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
    entries: Mutex<Recording>,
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
            entries: Mutex::new(Recording::default()),
            retain_events: true,
        }
    }

    pub(crate) fn retain_events(mut self, enabled: bool) -> Self {
        self.retain_events = enabled;
        self
    }

    pub(crate) fn with_journal(mut self, path: Option<&Path>) -> anyhow::Result<Self> {
        if let Some(path) = path {
            let parent = parent_dir(path);
            std::fs::create_dir_all(parent)?;
            let prefix = format!(
                "{}.",
                path.file_name().unwrap_or_default().to_string_lossy()
            );
            let (file, path) = tempfile::Builder::new()
                .prefix(&prefix)
                .suffix(".partial.jsonl")
                .tempfile_in(parent)?
                .keep()?;
            self.entries
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .journal = Some(Journal {
                file,
                path,
                failed: false,
            });
        }
        Ok(self)
    }

    /// Serialize the journal one event at a time. Interactive /save leaves
    /// the journal open so later turns can append to it.
    pub(crate) fn persist(
        &self,
        path: &Path,
        meta: TrajectoryMeta,
        finish: bool,
    ) -> anyhow::Result<()> {
        let mut recording = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(j) = recording.journal.as_mut() else {
            drop(recording);
            self.save_trajectory(path, meta)?;
            return Ok(());
        };
        anyhow::ensure!(!j.failed, "trajectory incomplete, see {}", j.path.display());
        j.file.sync_data()?;
        let mut header = serde_json::to_value(self.snapshot(meta, Vec::new()))?;
        header.as_object_mut().unwrap().remove("events");
        #[derive(Serialize)]
        struct Document<'a> {
            #[serde(flatten)]
            header: Value,
            events: JournalEvents<'a>,
        }
        let parent = parent_dir(path);
        std::fs::create_dir_all(parent)?;
        let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
        {
            let mut writer = BufWriter::new(tmp.as_file_mut());
            let result = serde_json::to_writer(
                &mut writer,
                &Document {
                    header,
                    events: JournalEvents(&j.file),
                },
            );
            j.file.seek(std::io::SeekFrom::End(0))?;
            result?;
            writer.flush()?;
        }
        tmp.as_file().sync_all()?;
        tmp.persist(path)?;
        if finish {
            let journal = recording.journal.take().unwrap();
            drop(journal.file);
            std::fs::remove_file(journal.path)?;
        }
        Ok(())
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
            .append(entry);
    }

    fn record_model_usage(
        &self,
        path: &str,
        usage: molecule_host::hooks::Usage,
        writes: Option<u64>,
    ) {
        let input_tokens = usage.input_tokens;
        let output_tokens = usage.output_tokens;
        let exceeded = self.cost.record_usage(usage, writes.unwrap_or_default());
        let snap = self.cost.snapshot();
        self.record_entry(
            path,
            "usage",
            json!({
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cached_input_tokens":usage.cached_input_tokens,
                "cache_write_tokens":writes,
                "estimated_cost_usd":self.estimate_cost(usage,writes),
                "total_cost_usd": snap.cost_usd,
            }),
        );
        if self.format == OutputFormat::Pretty {
            self.break_line();
            let cost_part = match snap.cost_usd {
                Some(cost) => format!(" (${cost:.4} total)"),
                None => " (cost unavailable)".to_owned(),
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
        let recording = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut events = Vec::new();
        if recording.dropped > 0 {
            events.push(TrajectoryEntry {
                elapsed_ms: 0,
                path: "root".into(),
                kind: "truncated".into(),
                data: json!({"events_dropped":recording.dropped}),
            });
        }
        events.extend(recording.tail.iter().map(|(_, event)| event.clone()));
        self.snapshot(meta, events)
    }

    fn snapshot(&self, meta: TrajectoryMeta, events: Vec<TrajectoryEntry>) -> TrajectoryFile {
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

fn block_json(block: &molecule_host::hooks::ContentBlock) -> Value {
    use molecule_host::hooks::ContentBlock::*;
    match block {
        Text(text) => json!({"type":"text","text":text}),
        Image(v) => json!({"type":"image","mime_type":v.mime_type,"data_base64":v.data_base64}),
        ImageRef(v) => {
            json!({"type":"image_ref","mime_type":v.mime_type,"bytes":v.bytes,"sha256":v.sha256})
        }
        Audio(v) => json!({"type":"audio","mime_type":v.mime_type,"data_base64":v.data_base64}),
        ResourceLink(v) => {
            json!({"type":"resource_link","uri":v.uri,"name":v.name,"description":v.description,"mime_type":v.mime_type})
        }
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
    fn model_usage_missing(&self, path: &str) {
        self.cost.missing_usage();
        self.record_entry(path, "usage_missing", json!({}));
    }

    fn estimate_cost(
        &self,
        usage: molecule_host::hooks::Usage,
        writes: Option<u64>,
    ) -> Option<f64> {
        self.cost.estimate_cost(usage, writes.unwrap_or_default())
    }

    fn model_usage(&self, path: &str, usage: molecule_host::hooks::Usage) {
        self.record_model_usage(path, usage, None);
    }

    fn model_usage_with_cache(
        &self,
        path: &str,
        usage: molecule_host::hooks::Usage,
        writes: Option<u64>,
    ) {
        self.record_model_usage(path, usage, writes);
    }
    async fn emit(&self, path: &str, event: Event) {
        match event {
            Event::Delta(d) => {
                if self.retain_events || self.format == OutputFormat::Json {
                    self.record_entry(
                        path,
                        "delta",
                        json!({
                            "msg":d.msg, "block":d.block, "offset":d.offset,
                            "kind":format!("{:?}",d.kind), "text":d.text
                        }),
                    );
                }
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
                self.record_entry(
                    path,
                    "text",
                    json!({ "msg":t.msg,"block":t.block,"text": t.text }),
                );
                if self.format == OutputFormat::Pretty {
                    let already = self.streamed_text.swap(false, Ordering::Relaxed);
                    self.break_line();
                    if !already {
                        self.write_stderr(&format!("{}\n", t.text));
                    }
                }
            }
            Event::Reasoning(t) => {
                self.record_entry(
                    path,
                    "reasoning",
                    json!({ "msg":t.msg,"block":t.block,"text": t.text }),
                );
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
                    json!({ "id": r.id, "is_error": r.is_error, "output": r.output,"blocks":r.blocks.iter().map(block_json).collect::<Vec<_>>() }),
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

    #[test]
    fn journal_survives_a_dropped_run_and_finalizes_only_after_persist() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("run.json");
        let make = || {
            CliEventSink::new(
                OutputFormat::Quiet,
                Arc::new(CostTracker::new(3., 15., None)),
            )
            .with_journal(Some(&path))
            .unwrap()
        };
        let meta = TrajectoryMeta {
            workspace: ".".into(),
            model: None,
            action_space: "tools".into(),
            mode: "test".into(),
            session_id: None,
            task: "task".into(),
            status: Status::Completed,
            answer: "ok".into(),
        };
        let first = make();
        first.record_entry("root", "plan", json!("first"));
        drop(first);
        let partial = std::fs::read_dir(dir.path())
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        assert!(std::fs::read_to_string(&partial).unwrap().contains("first"));
        let second = make();
        second.record_entry("root", "plan", json!("second"));
        second.persist(&path, meta.clone(), false).unwrap();
        second.record_entry("root", "text", json!("last"));
        second.persist(&path, meta, true).unwrap();
        let result: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(result["events"].as_array().unwrap().len(), 2);
        assert_eq!(result["events"][0]["data"], "second");
        assert!(partial.exists());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
    }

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
