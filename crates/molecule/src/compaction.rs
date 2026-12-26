//! Context compaction. Two thresholds of the compaction window drive it:
//!
//! - at [`STUB_AT`] the bulky tool outputs in the middle of the history are
//!   replaced by stubs;
//! - at [`FOLD_AT`] the oldest middle turns are folded into a running summary.
//!
//! The system prompt, the task and a recent window stay verbatim. The recent
//! window is [`RECENT_FRACTION`] of the window and always holds at least the last
//! [`MIN_RECENT_TURNS`] turns.

use std::path::Path;

use crate::react::{ContentBlock, Message};

/// Default maximum images retained verbatim in the model request view.
pub const DEFAULT_IMAGE_BUDGET: usize = 10;
/// Number of oldest images evicted per roll to keep prompt-cache prefixes stable.
pub const DEFAULT_IMAGE_EVICT_CHUNK: usize = 5;
/// Marker replacing an evicted image block in the model request view.
pub const IMAGE_EVICTED_TEXT: &str = "[image evicted to preserve context budget]";

/// Default soft window for proactive compaction, capped by the physical window.
pub const DEFAULT_COMPACTION_WINDOW: u32 = 160_000;

/// Maximum tokens allowed in a running summary.
pub const MAX_SUMMARY_TOKENS: u64 = 4_096;
/// Maximum bytes allowed in a running summary (approx 4 bytes per token).
pub const MAX_SUMMARY_BYTES: usize = (MAX_SUMMARY_TOKENS * 4) as usize;
/// Includes reasoning tokens, which do not enter the stored summary.
pub const SUMMARY_REQUEST_MAX_TOKENS: u32 = 16_384;

/// Leave at least half of small physical windows for the summary input.
pub fn summary_request_max_tokens(window: u32) -> u32 {
    SUMMARY_REQUEST_MAX_TOKENS.min(window / 2)
}

/// Estimated token overhead reserved for the summarizer prompt and instructions.
pub const SUMMARY_PROMPT_OVERHEAD_TOKENS: u64 = 256;
/// Trailing user prompt appended to the unchanged conversation prefix during
/// cache-preserving on-prefix compaction.
pub const ON_PREFIX_COMPACTION_PROMPT: &str = "\
Context compaction is required. Summarize the conversation so far so work can continue seamlessly without losing important state. Do not call tools; reply in plain text only.\n\
Use these concise sections:\n\
- Goal/Constraints: what the user asked for, requirements, and constraints.\n\
- Progress/Decisions: completed work, key findings, choices made and their rationale.\n\
- Files/Commands: exact file paths read or edited, important commands run, and any offloaded output paths.\n\
- Current State & Next Steps: unresolved errors/blockers, in-progress state, and concrete next actions.\n\
Preserve relevant loaded skill names and revisions for reloading with load_skill. Preserve specific identifiers, file paths, and error messages; do not invent details. Do not duplicate instructions from AGENTS.md files (they will be re-loaded automatically when those directories are accessed again).";

/// Minimum number of alphanumeric characters required for a compaction summary
/// to be considered meaningful (rejects empty/trivial replies like `"ok"` or `"N/A"`).
const MIN_SUMMARY_ALNUM_CHARS: usize = 10;

/// Prefixes indicating a short bare refusal or error rather than a real summary.
const REFUSAL_OR_ERROR_PREFIXES: &[&str] = &[
    "i cannot ",
    "i can't ",
    "i am unable to ",
    "i'm unable to ",
    "i am sorry, i cannot",
    "i'm sorry, i cannot",
    "sorry, i cannot",
    "sorry, i can't",
    "as an ai",
    "error:",
    "model error:",
    "internal server error",
    "rate limit",
    "context_length_exceeded",
    "prompt is too long",
    "unable to summarize",
    "cannot summarize",
    "no conversation to summarize",
];

/// Validates that a compaction summary returned by a model is non-empty,
/// carries meaningful content, and is not a bare refusal or error string,
/// then enforces [`MAX_SUMMARY_BYTES`].
pub fn validate_compaction_summary(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("compaction summary was empty".to_string());
    }
    let alnum_count = trimmed.chars().filter(|c| c.is_alphanumeric()).count();
    if alnum_count < MIN_SUMMARY_ALNUM_CHARS {
        return Err(format!(
            "compaction summary was too short ({alnum_count} alphanumeric chars)"
        ));
    }
    let lower = trimmed.to_ascii_lowercase();
    let single_paragraph = !trimmed.contains('\n');
    if trimmed.len() < 300
        && single_paragraph
        && REFUSAL_OR_ERROR_PREFIXES
            .iter()
            .any(|prefix| lower.starts_with(prefix))
    {
        return Err(format!(
            "compaction summary looked like a refusal or error: {trimmed}"
        ));
    }
    Ok(enforce_summary_bound(trimmed))
}

/// Formats a brief deterministic note of currently active (`Running` or
/// `Stopping`) background jobs, sorted by `native_id`, for injection into a
/// compaction fold so running job IDs are never lost across compaction.
pub fn format_active_jobs_note(jobs: &[crate::bash::JobSnapshot]) -> Option<String> {
    let mut active: Vec<&crate::bash::JobSnapshot> = jobs
        .iter()
        .filter(|j| {
            matches!(
                j.state,
                crate::bash::JobState::Running | crate::bash::JobState::Stopping
            )
        })
        .collect();
    if active.is_empty() {
        return None;
    }
    active.sort_by(|a, b| a.native_id.cmp(&b.native_id));
    let mut lines = Vec::with_capacity(active.len() + 1);
    lines.push("Active background jobs (still running; inspect via `jobs` tool):".to_string());
    for job in active {
        let mut line = format!(
            "- id={} kind={} state={}",
            job.native_id,
            job.kind.as_str(),
            job.state.as_str()
        );
        if job.mode == crate::bash::JobMode::Service {
            line.push_str(&format!(" service={:?} ready={}", job.name, job.ready));
        }
        if !job.label.is_empty() {
            line.push_str(&format!(" label={:?}", job.label));
        }
        lines.push(line);
    }
    Some(lines.join("\n"))
}

/// Prefix of a pinned structured-output schema nudge kept verbatim across folds.
pub const SCHEMA_NUDGE_PREFIX: &str = "Answer using JSON matching this schema:\n";

/// Returns how many leading messages stay pinned verbatim across compaction folds
/// (index 0 is the task; index 1 is also pinned when it holds the schema nudge).
pub fn pinned_prefix_len(history: &[Message]) -> usize {
    if history.is_empty() {
        return 0;
    }
    if matches!(
        history.get(1),
        Some(Message::Nudge(text)) if text.starts_with(SCHEMA_NUDGE_PREFIX)
    ) {
        2
    } else {
        1
    }
}

/// Enforces the upper bound on summary length, truncating cleanly at a line
/// boundary within [`MAX_SUMMARY_BYTES`] (falling back to a UTF-8 char boundary
/// if no newline exists within the cap).
pub fn enforce_summary_bound(summary: &str) -> String {
    if summary.len() <= MAX_SUMMARY_BYTES {
        return summary.to_string();
    }
    let mut end = MAX_SUMMARY_BYTES;
    while !summary.is_char_boundary(end) {
        end -= 1;
    }
    let prefix = &summary[..end];
    if let Some(nl) = prefix.rfind('\n')
        && nl > 0
    {
        return summary[..nl].to_string();
    }
    prefix.to_string()
}

/// Prefix shared by [`STUB_TEXT`] and offload elision notes, used to recognize
/// observations that have already been elided so later stub passes skip them.
const ELIDED_PREFIX: &str = "[output elided to save context";

/// Text that replaces a stubbed tool output. It keeps the observation's place in
/// the transcript, so the call and its result stay paired.
pub const STUB_TEXT: &str = "[output elided to save context]";

/// Index of the first message in the recent window: the newest messages that fit
/// in [`RECENT_FRACTION`] of the window, and at least the last `MIN_RECENT_TURNS`
/// turns. The window starts on an assistant call, never on an observation, so a
/// result is never separated from its call. The task (index 0) is never part of
/// the middle.
pub fn recent_start(history: &[Message], window: u32) -> usize {
    let budget = (f64::from(window) * RECENT_FRACTION * BYTES_PER_TOKEN) as usize;
    let pinned = pinned_prefix_len(history).max(1);
    let floor = recent_turns_floor(history).max(pinned);
    let mut start = history.len();
    let mut used = 0usize;
    while start > pinned {
        let bytes = message_bytes(&history[start - 1]);
        if start - 1 < floor && used + bytes > budget {
            break;
        }
        used += bytes;
        start -= 1;
    }
    while start > pinned && matches!(history[start], Message::Observation { .. }) {
        start -= 1;
    }
    start
}

/// Index of the assistant message that opens the last [`MIN_RECENT_TURNS`] turns.
/// Turns are counted by assistant messages because one turn may hold several
/// calls and their observations.
pub(crate) fn recent_turns_floor(history: &[Message]) -> usize {
    history
        .iter()
        .enumerate()
        .rev()
        .filter(|(_, m)| matches!(m, Message::Assistant { .. }))
        .nth(MIN_RECENT_TURNS - 1)
        .map_or(1, |(i, _)| i.max(1))
}

/// Replaces each bulky observation in the middle with [`STUB_TEXT`]. An output no
/// longer than the stub is kept, since the stub would make the history larger.
/// The task and the recent window are left verbatim.
pub fn stub_middle(history: &[Message], window: u32) -> Vec<Message> {
    stub_middle_with_offload(history, window, None)
}

/// Like [`stub_middle`], but when `offload_dir` is `Some`, persists each elided
/// observation to `<offload_dir>/elided-<call_id>.txt` and leaves a retrieval
/// handle instead of destroying the content.
pub fn stub_middle_with_offload(
    history: &[Message],
    window: u32,
    offload_dir: Option<&Path>,
) -> Vec<Message> {
    let start = recent_start(history, window);
    stub_before_index_until(history, start, None, window, offload_dir, false)
}

/// Stubs/offloads bulky observations before `before_idx`.
pub(crate) fn stub_before_index(
    history: &[Message],
    before_idx: usize,
    offload_dir: Option<&Path>,
) -> Vec<Message> {
    stub_before_index_until(history, before_idx, None, 0, offload_dir, false)
}

/// Hysteresis stubbing helper: stubs oldest bulky observations before
/// `recent_start(history, window)` until `current_used_tokens` drops to
/// `<= STUB_TARGET * window` (or no more eligible observations remain).
pub fn stub_to_target(
    history: &[Message],
    window: u32,
    current_used_tokens: u64,
    offload_dir: Option<&Path>,
) -> Vec<Message> {
    let before_idx = recent_start(history, window);
    let target_tokens = (f64::from(window) * STUB_TARGET) as u64;
    let tokens_to_shed = current_used_tokens.saturating_sub(target_tokens);
    if tokens_to_shed == 0 {
        return history.to_vec();
    }
    stub_before_index_until(
        history,
        before_idx,
        Some(tokens_to_shed),
        window,
        offload_dir,
        false,
    )
}

fn stub_one_observation(
    call_id: &str,
    output: &str,
    is_error: bool,
    offload_dir: Option<&Path>,
    dry_run: bool,
) -> Message {
    let replacement = if output.starts_with(ELIDED_PREFIX) {
        output.to_string()
    } else if let Some(dir) = offload_dir {
        let fname = format!("elided-{}.txt", crate::tools::sanitize_handle_id(call_id));
        let path = dir.join(fname);
        let saved = dry_run
            || std::fs::create_dir_all(dir)
                .and_then(|_| std::fs::write(&path, output))
                .is_ok();
        if saved {
            let note = format!(
                "{ELIDED_PREFIX}; full {} bytes saved to {}]",
                output.len(),
                path.display()
            );
            if note.len() < output.len() {
                note
            } else {
                STUB_TEXT.to_string()
            }
        } else {
            STUB_TEXT.to_string()
        }
    } else {
        STUB_TEXT.to_string()
    };
    Message::Observation {
        call_id: call_id.to_string(),
        output: replacement,
        blocks: Vec::new(),
        is_error,
    }
}

/// Clears `reasoning_blocks_json` on every `Message::Assistant` strictly after
/// `first_mutated_idx`. Provider-bound thinking signatures (e.g. Anthropic
/// Claude 5.5 `thinking-binding-controls`) bind cryptographically to the exact
/// preceding message prefix; mutating an earlier message invalidates every
/// subsequent signature and turns them into dead wire payload (or 400 errors).
fn invalidate_thinking_after(messages: &mut [Message], first_mutated_idx: usize) {
    for msg in messages
        .iter_mut()
        .skip(first_mutated_idx.saturating_add(1))
    {
        if let Message::Assistant {
            reasoning_blocks_json,
            ..
        } = msg
        {
            *reasoning_blocks_json = None;
        }
    }
}

pub(crate) fn stub_before_index_until(
    history: &[Message],
    before_idx: usize,
    tokens_to_shed: Option<u64>,
    window: u32,
    offload_dir: Option<&Path>,
    dry_run: bool,
) -> Vec<Message> {
    let skills = recent_skills(history, before_idx, window);
    let mut loads = std::collections::HashMap::new();
    let mut shed_bytes: usize = 0;
    let mut first_mutated: Option<usize> = None;
    let target_shed_bytes =
        tokens_to_shed.map(|t| usize::try_from(t.saturating_mul(4)).unwrap_or(usize::MAX));
    let mut out: Vec<Message> = history
        .iter()
        .enumerate()
        .map(|(i, message)| {
            if let Some(goal) = target_shed_bytes
                && shed_bytes >= goal
            {
                return message.clone();
            }
            match message {
                Message::Assistant {
                    text,
                    reasoning,
                    reasoning_blocks_json,
                    tool_calls,
                } => {
                    loads.clear();
                    for call in tool_calls.iter().filter(|c| c.name == "load_skill") {
                        loads.insert(&call.id, &call.args_json);
                    }
                    if i < before_idx && reasoning_blocks_json.is_some() {
                        first_mutated.get_or_insert(i);
                        shed_bytes = shed_bytes
                            .saturating_add(reasoning_blocks_json.as_deref().map_or(0, str::len));
                        Message::Assistant {
                            text: text.clone(),
                            reasoning: reasoning.clone(),
                            reasoning_blocks_json: None,
                            tool_calls: tool_calls.clone(),
                        }
                    } else {
                        message.clone()
                    }
                }
                Message::Observation {
                    call_id,
                    output,
                    blocks,
                    is_error,
                } if i < before_idx
                    && ((output.len() > STUB_TEXT.len() && !output.starts_with(ELIDED_PREFIX))
                        || !blocks.is_empty()) =>
                {
                    let old_bytes = message_bytes(message);
                    if skills
                        .iter()
                        .any(|s| s.pair.is_some_and(|(idx, _)| idx == i))
                    {
                        return message.clone();
                    }
                    let stubbed = if !*is_error
                        && let Some(args) = loads.remove(call_id)
                        && let Ok(args) = serde_json::from_str::<serde_json::Value>(args)
                        && let Some(name) = args["name"].as_str().filter(|n| n.len() <= 128)
                    {
                        let revision = serde_json::from_str::<serde_json::Value>(output)
                            .ok()
                            .and_then(|v| {
                                v["revision"]
                                    .as_str()
                                    .filter(|s| valid_revision(s))
                                    .map(str::to_owned)
                            });
                        let reference = SkillRef {
                            name: name.to_owned(),
                            revision,
                        };
                        let note = format!("{SKILL_STUB}{}", serde_json::json!(reference));
                        if note.len() >= output.len() {
                            return message.clone();
                        }
                        Message::Observation {
                            call_id: call_id.clone(),
                            output: note,
                            blocks: Vec::new(),
                            is_error: false,
                        }
                    } else {
                        stub_one_observation(call_id, output, *is_error, offload_dir, dry_run)
                    };
                    first_mutated.get_or_insert(i);
                    let new_bytes = message_bytes(&stubbed);
                    shed_bytes = shed_bytes.saturating_add(old_bytes.saturating_sub(new_bytes));
                    stubbed
                }
                other => other.clone(),
            }
        })
        .collect();
    if let Some(idx) = first_mutated {
        invalidate_thinking_after(&mut out, idx);
    }
    out
}

/// Cache-friendly chunked image eviction.
///
/// Returns a shallow view of `history` where at most `budget` image blocks remain
/// verbatim. When total images exceed `budget`, oldest images are evicted in
/// multiples of `chunk` so the evicted prefix stays identical for the next
/// `chunk` image turns (preserving provider prompt caching).
pub fn evict_images_chunked(history: &[Message], budget: usize, chunk: usize) -> Vec<Message> {
    let is_image = |b: &ContentBlock| {
        matches!(
            b,
            ContentBlock::Image { .. } | ContentBlock::ImageRef { .. }
        )
    };
    let total_images: usize = history
        .iter()
        .map(|m| match m {
            Message::Observation { blocks, .. } => blocks.iter().filter(|b| is_image(b)).count(),
            _ => 0,
        })
        .sum();
    if total_images <= budget {
        return history.to_vec();
    }
    let step = chunk.max(1);
    let excess = total_images - budget;
    let mut to_evict = (excess.div_ceil(step) * step).min(total_images);

    let mut first_mutated: Option<usize> = None;
    let mut out: Vec<Message> = history
        .iter()
        .enumerate()
        .map(|(i, m)| match m {
            Message::Observation {
                call_id,
                output,
                blocks,
                is_error,
            } if to_evict > 0 && blocks.iter().any(is_image) => {
                first_mutated.get_or_insert(i);
                let new_blocks = blocks
                    .iter()
                    .map(|b| match b {
                        ContentBlock::Image { .. } | ContentBlock::ImageRef { .. }
                            if to_evict > 0 =>
                        {
                            to_evict -= 1;
                            ContentBlock::Text(IMAGE_EVICTED_TEXT.to_string())
                        }
                        other => other.clone(),
                    })
                    .collect();
                Message::Observation {
                    call_id: call_id.clone(),
                    output: output.clone(),
                    blocks: new_blocks,
                    is_error: *is_error,
                }
            }
            other => other.clone(),
        })
        .collect();
    if let Some(idx) = first_mutated {
        invalidate_thinking_after(&mut out, idx);
    }
    out
}

/// Keep only real tool results, never instructions copied from a summary.
/// Evicted bodies retain a small reference for a fresh, policy-checked load.
const SKILL_RELOAD: &str = "Previously loaded skills (use load_skill if still relevant): ";
const SKILL_STUB: &str =
    "[output elided to save context] Reload with load_skill before relying on this skill: ";

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct SkillRef {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    revision: Option<String>,
}

struct SkillHistory<'a> {
    reference: SkillRef,
    pair: Option<(usize, &'a crate::react::ToolCall)>,
}

fn valid_revision(s: &str) -> bool {
    s.strip_prefix("sha256:")
        .is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn recent_skills(history: &[Message], before: usize, window: u32) -> Vec<SkillHistory<'_>> {
    let mut recent = Vec::<SkillHistory>::new();
    let mut calls = std::collections::HashMap::new();
    for (idx, message) in history.iter().enumerate() {
        match message {
            Message::Nudge(text) if text.starts_with("Summary of earlier work: ") => {
                if let Some(raw) = text
                    .lines()
                    .last()
                    .and_then(|s| s.strip_prefix(SKILL_RELOAD))
                    && let Ok(items) = serde_json::from_str::<Vec<serde_json::Value>>(raw)
                {
                    for item in items.into_iter().rev().take(8).rev() {
                        // Accept name-only hints from older sessions too.
                        let Some(name) = item
                            .as_str()
                            .or_else(|| item["name"].as_str())
                            .filter(|s| s.len() <= 128)
                        else {
                            continue;
                        };
                        let revision = item["revision"]
                            .as_str()
                            .filter(|s| valid_revision(s))
                            .map(str::to_owned);
                        recent.push(SkillHistory {
                            reference: SkillRef {
                                name: name.to_owned(),
                                revision,
                            },
                            pair: None,
                        });
                    }
                }
            }
            Message::Assistant { tool_calls, .. } => {
                calls.clear();
                for call in tool_calls.iter().filter(|c| c.name == "load_skill") {
                    calls.insert(&call.id, call);
                }
            }
            Message::Observation {
                call_id,
                output,
                is_error: false,
                ..
            } => {
                let Some(call) = calls.remove(call_id) else {
                    continue;
                };
                let Ok(args) = serde_json::from_str::<serde_json::Value>(&call.args_json) else {
                    continue;
                };
                let Some(name) = args["name"].as_str().filter(|n| n.len() <= 128) else {
                    continue;
                };
                let payload = serde_json::from_str::<serde_json::Value>(
                    output.strip_prefix(SKILL_STUB).unwrap_or(output),
                )
                .unwrap_or_default();
                if payload["alreadyLoaded"].as_bool() == Some(true) {
                    if let Some(pos) = recent.iter().position(|s| s.reference.name == name) {
                        let existing = recent.remove(pos);
                        recent.push(existing);
                    }
                    continue;
                }
                recent.retain(|s| s.reference.name != name);
                if idx >= before {
                    continue;
                }
                let revision = payload["revision"]
                    .as_str()
                    .filter(|s| valid_revision(s))
                    .map(str::to_owned);
                recent.push(SkillHistory {
                    reference: SkillRef {
                        name: name.to_owned(),
                        revision,
                    },
                    pair: payload["skillMd"].is_string().then_some((idx, call)),
                });
            }
            _ => {}
        }
    }
    recent.drain(..recent.len().saturating_sub(8));
    // At most 10% of estimated context bytes, with an absolute ceiling.
    let mut remaining = ((window as usize / 10) * 4).min(32768);
    for skill in recent.iter_mut().rev() {
        if let Some((idx, call)) = skill.pair {
            let size = message_bytes(&history[idx]) + call.args_json.len() + call.id.len() + 64;
            if size > remaining {
                skill.pair = None;
            } else {
                remaining -= size;
            }
        }
    }
    recent
}

/// Round the oldest fifth of a complete middle slice up through the last
/// assistant's entire batch of results. Never start the retained tail on a tool.
pub(crate) fn emergency_drop_count(middle: &[Message]) -> usize {
    let mut cut = middle.len().div_ceil(5);
    while matches!(middle.get(cut), Some(Message::Observation { .. })) {
        cut += 1;
    }
    cut
}

/// Replaces the middle of the history with one summary note. The task (and any
/// pinned schema nudge at index 1) plus the recent window stay verbatim.
pub fn fold_middle(history: &[Message], summary: &str, window: u32) -> Vec<Message> {
    if history.is_empty() {
        return Vec::new();
    }
    fold_before(history, summary, window, recent_start(history, window))
}

pub(crate) fn fold_before(
    history: &[Message],
    summary: &str,
    window: u32,
    start: usize,
) -> Vec<Message> {
    let pinned = pinned_prefix_len(history);
    let mut folded = Vec::with_capacity(history.len());
    folded.extend(history[..pinned].iter().cloned());
    if start > pinned {
        let skills = recent_skills(history, start, window);
        let references: Vec<_> = skills
            .iter()
            .filter(|s| s.pair.is_none())
            .map(|s| &s.reference)
            .collect();
        let mut note = format!("Summary of earlier work: {summary}");
        if !references.is_empty() {
            note.push_str(&format!(
                "\n{SKILL_RELOAD}{}",
                serde_json::json!(references)
            ));
        }
        folded.push(Message::Nudge(note));
        for (idx, call) in skills.into_iter().filter_map(|s| s.pair) {
            folded.push(Message::Assistant {
                text: String::new(),
                reasoning: None,
                reasoning_blocks_json: None,
                tool_calls: vec![call.clone()],
            });
            folded.push(history[idx].clone());
        }
    }
    let tail_start = folded.len();
    folded.extend(history[start..].iter().cloned());
    if start > pinned {
        for msg in &mut folded[tail_start..] {
            if let Message::Assistant {
                reasoning_blocks_json,
                ..
            } = msg
            {
                *reasoning_blocks_json = None;
            }
        }
    }
    folded
}

/// The token budget of one summary request, reserving the maximum carried summary,
/// prompt overhead, and summary output even when the initial summary is empty.
pub fn summary_budget(window: u32, _carried_summary: &str) -> u64 {
    let recent_share = (f64::from(window) * RECENT_FRACTION) as u64;
    let overhead = estimate_bytes_as_tokens(MAX_SUMMARY_BYTES)
        + SUMMARY_PROMPT_OVERHEAD_TOKENS
        + u64::from(summary_request_max_tokens(window));
    let available = u64::from(window).saturating_sub(overhead);
    recent_share.min(available)
}

/// Renders summary source as plain text, retaining role labels and tool call details.
pub fn render_summary_source(messages: &[Message]) -> String {
    let mut transcript = String::new();
    for message in messages {
        match message {
            Message::User(text) => transcript.push_str(&format!("User: {text}\n")),
            Message::Nudge(text) => transcript.push_str(&format!("System note: {text}\n")),
            Message::Assistant {
                text, tool_calls, ..
            } => {
                transcript.push_str(&format!("Assistant: {text}"));
                for call in tool_calls {
                    transcript.push_str(&format!(
                        "\nTool call {}: {} {}",
                        call.id, call.name, call.args_json
                    ));
                }
                transcript.push('\n');
            }
            Message::Observation {
                call_id,
                output,
                blocks,
                ..
            } => {
                transcript.push_str(&format!("Tool result {call_id}: {output}"));
                for b in blocks {
                    match b {
                        ContentBlock::Image { mime_type, .. }
                        | ContentBlock::ImageRef { mime_type, .. } => {
                            transcript.push_str(&format!(" [image: {mime_type}]"));
                        }
                        ContentBlock::Audio { mime_type, .. } => {
                            transcript.push_str(&format!(" [audio: {mime_type}]"));
                        }
                        ContentBlock::ResourceLink { uri, .. } => {
                            transcript.push_str(&format!(" [resource: {uri}]"));
                        }
                        ContentBlock::Text(_) => {}
                    }
                }
                transcript.push('\n');
            }
        }
    }
    transcript
}

/// Splits rendered source into bounded plain-text user fragments. Consumers must
/// use their text verbatim rather than render the fragments as role messages again.
pub fn summary_chunks(messages: &[Message], budget_tokens: u64) -> Vec<Vec<Message>> {
    let budget_bytes = usize::try_from(budget_tokens.max(1))
        .unwrap_or(usize::MAX)
        .saturating_mul(4);
    split_text(&render_summary_source(messages), budget_bytes)
        .into_iter()
        .map(|text| vec![Message::User(text)])
        .collect()
}

fn split_text(text: &str, max_bytes: usize) -> Vec<String> {
    let mut parts = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let mut end = (start + max_bytes).min(text.len());
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        if end == start {
            end = text[start..]
                .chars()
                .next()
                .map(|c| start + c.len_utf8())
                .unwrap_or(text.len());
        }
        parts.push(text[start..end].to_string());
        start = end;
    }
    parts
}

/// Share of the compaction window that triggers stubbing of bulky tool outputs.
pub const STUB_AT: f64 = 0.70;
/// Context share at or below which stub hysteresis cooldown resets cleanly.
pub const STUB_TARGET: f64 = 0.50;
/// Minimum additional window growth required after a stub pass before another
/// stub pass may mutate the prompt prefix (prevents rolling per-turn busts when
/// non-stubbable history already sits near or above [`STUB_AT`]).
pub const STUB_HYSTERESIS: f64 = 0.10;
/// Minimum raw observation bytes a `Pressure::Stub` pass must actually shed
/// (excluding assistant `reasoning_blocks_json`) before mutating the cached
/// prompt prefix and invalidating subsequent thinking signatures.
pub const MIN_STUB_SHED_BYTES: usize = 24_000;
/// Share of the compaction window that triggers folding the middle into a summary.
pub const FOLD_AT: f64 = 0.85;
/// Share of the compaction window the verbatim recent window may occupy.
pub const RECENT_FRACTION: f64 = 0.30;
/// The verbatim recent window always holds at least this many turns.
pub const MIN_RECENT_TURNS: usize = 2;

/// How much compaction the current context size calls for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pressure {
    None,
    Stub,
    Fold,
}

/// The pressure for `used` tokens against a window of `window` tokens.
pub fn pressure(used: u64, window: u64) -> Pressure {
    if window == 0 {
        return Pressure::None;
    }
    let share = used as f64 / window as f64;
    if share >= FOLD_AT {
        Pressure::Fold
    } else if share >= STUB_AT {
        Pressure::Stub
    } else {
        Pressure::None
    }
}

/// Bytes per token in the rough estimate used for every threshold.
const BYTES_PER_TOKEN: f64 = 4.0;

/// Rough token count of a history: about four bytes per token, rounded up.
pub fn estimate_tokens(history: &[Message]) -> u64 {
    estimate_bytes_as_tokens(history.iter().map(message_bytes).sum())
}

/// Total raw content bytes across `Message::Observation` entries (excluding
/// assistant `reasoning_blocks_json`, so dropping thinking signatures alone
/// never counts as context savings during `Pressure::Stub`).
pub(crate) fn observation_bytes(history: &[Message]) -> usize {
    history
        .iter()
        .map(|message| match message {
            Message::Observation { .. } => message_bytes(message),
            _ => 0,
        })
        .sum()
}

/// Estimates the current request from the last provider input count and the
/// change in history since that request. With no usage, includes fixed overhead
/// in the byte-based estimate instead.
pub fn estimate_context_tokens(
    history: &[Message],
    prior: Option<(u64, &[Message])>,
    fixed_overhead: u64,
) -> u64 {
    let Some((input_tokens, previous)) = prior else {
        return estimate_tokens(history).saturating_add(fixed_overhead);
    };
    let prefix = history
        .iter()
        .zip(previous)
        .take_while(|(current, old)| current == old)
        .count();
    let current = &history[prefix..];
    let old = &previous[prefix..];
    let suffix = current
        .iter()
        .rev()
        .zip(old.iter().rev())
        .take_while(|(current, old)| current == old)
        .count();
    input_tokens
        .saturating_sub(estimate_tokens(&old[..old.len() - suffix]))
        .saturating_add(estimate_tokens(&current[..current.len() - suffix]))
}

/// The token estimate for `bytes` of request text outside the history, such as
/// the system prompt and tool schemas. Uses the same rule as [`estimate_tokens`].
pub fn estimate_bytes_as_tokens(bytes: usize) -> u64 {
    bytes.div_ceil(4) as u64
}

fn message_bytes(message: &Message) -> usize {
    match message {
        Message::User(text) | Message::Nudge(text) => text.len(),
        Message::Assistant {
            text,
            reasoning,
            reasoning_blocks_json,
            tool_calls,
        } => {
            text.len()
                + reasoning_blocks_json
                    .as_deref()
                    .map_or_else(|| reasoning.as_deref().map_or(0, str::len), str::len)
                + tool_calls
                    .iter()
                    .map(|c| c.name.len() + c.args_json.len())
                    .sum::<usize>()
        }
        Message::Observation { output, blocks, .. } => {
            let block_bytes: usize = blocks
                .iter()
                .map(|b| match b {
                    ContentBlock::Text(t) => t.len(),
                    ContentBlock::Image { .. } | ContentBlock::ImageRef { .. } => 6_400,
                    ContentBlock::Audio { .. } => 4_000,
                    ContentBlock::ResourceLink {
                        uri, description, ..
                    } => uri.len() + description.as_deref().map_or(0, str::len),
                })
                .sum();
            output.len() + block_bytes
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observation(call_id: &str, output: &str) -> Message {
        Message::Observation {
            call_id: call_id.to_string(),
            output: output.to_string(),
            blocks: Vec::new(),
            is_error: false,
        }
    }

    fn assistant(call_id: &str) -> Message {
        assistant_calls(&[call_id])
    }

    fn assistant_calls(call_ids: &[&str]) -> Message {
        Message::Assistant {
            text: String::new(),
            reasoning: None,
            reasoning_blocks_json: None,
            tool_calls: call_ids
                .iter()
                .map(|id| crate::react::ToolCall {
                    id: id.to_string(),
                    name: "read_file".to_string(),
                    args_json: "{}".to_string(),
                })
                .collect(),
        }
    }

    #[test]
    fn emergency_truncation_rounds_up_through_parallel_results() {
        let mut middle = vec![
            assistant_calls(&["a", "b"]),
            observation("a", "ok"),
            observation("b", "ok"),
        ];
        for n in 0..20 {
            let id = n.to_string();
            middle.extend([assistant(&id), observation(&id, "ok")]);
            let cut = emergency_drop_count(&middle);
            let fifth = middle.len().div_ceil(5);
            assert!(cut >= fifth);
            assert!(
                middle[fifth..cut]
                    .iter()
                    .all(|m| matches!(m, Message::Observation { .. }))
            );
            assert!(matches!(middle[cut], Message::Assistant { .. }));
        }
    }

    #[test]
    fn context_estimate_uses_usage_and_tracks_history_changes() {
        let original = vec![
            Message::User("a".repeat(400)),
            observation("x", &"b".repeat(800)),
        ];
        assert_eq!(estimate_context_tokens(&original, None, 50), 350);
        let mut appended = original.clone();
        appended.push(Message::User("c".repeat(40)));
        assert_eq!(
            estimate_context_tokens(&appended, Some((900, &original)), 50),
            910
        );
        appended[1] = observation("x", &"b".repeat(80));
        assert_eq!(
            estimate_context_tokens(&appended, Some((900, &original)), 50),
            730
        );
    }

    #[test]
    fn test_summary_chunks_each_fit_the_budget_and_cover_the_middle_in_order() {
        let middle: Vec<Message> = (0..6)
            .map(|i| observation(&format!("c{i}"), &"x".repeat(4_000)))
            .collect();
        let chunks = summary_chunks(&middle, 2_500);

        assert!(
            chunks.len() > 1,
            "six 1,000-token messages cannot fit one 2,500-token chunk"
        );
        for chunk in &chunks {
            assert!(
                estimate_tokens(chunk) <= 2_500,
                "every chunk must fit the budget, got {} tokens",
                estimate_tokens(chunk)
            );
        }
        assert_eq!(chunk_text(&chunks), render_summary_source(&middle));
    }

    #[test]
    fn test_a_message_larger_than_the_budget_is_split_into_bounded_chunks() {
        let huge = observation("big", &"x".repeat(40_000));
        let small = observation("small", "tiny");
        let middle = vec![small.clone(), huge.clone(), small.clone()];
        let chunks = summary_chunks(&middle, 1_000);

        assert!(
            chunks.len() > 3,
            "huge message must be split so each chunk fits the budget"
        );
        for chunk in &chunks {
            assert!(
                estimate_tokens(chunk) <= 1_000,
                "every chunk must fit the budget, got {} tokens",
                estimate_tokens(chunk)
            );
        }
        assert_eq!(chunk_text(&chunks), render_summary_source(&middle));
    }

    fn chunk_text(chunks: &[Vec<Message>]) -> String {
        chunks
            .iter()
            .flatten()
            .map(|message| match message {
                Message::User(text) => text.as_str(),
                _ => panic!("summary chunks must contain plain text fragments"),
            })
            .collect()
    }

    #[test]
    fn test_summary_chunks_split_oversized_tool_arguments() {
        let middle = vec![Message::Assistant {
            reasoning: None,
            reasoning_blocks_json: None,
            text: "calling tool".to_string(),
            tool_calls: vec![crate::react::ToolCall {
                id: "call-id".to_string(),
                name: "tool-name".to_string(),
                args_json: "x".repeat(40_000),
            }],
        }];
        let chunks = summary_chunks(&middle, 100);
        assert!(chunks.len() > 100);
        assert!(chunks.iter().all(|chunk| estimate_tokens(chunk) <= 100));
        let rendered = chunk_text(&chunks);
        assert_eq!(rendered, render_summary_source(&middle));
        assert!(rendered.contains("Tool call call-id: tool-name "));
        assert!(rendered.ends_with(&format!("{}\n", "x".repeat(40_000))));
    }

    #[test]
    fn test_summary_chunks_budget_includes_labels_and_call_ids() {
        let middle = vec![
            assistant(&"id".repeat(100)),
            observation(&"id".repeat(100), "ok"),
        ];
        let chunks = summary_chunks(&middle, 4);
        assert!(chunks.len() > 20);
        assert!(chunks.iter().all(|chunk| estimate_tokens(chunk) <= 4));
        assert_eq!(chunk_text(&chunks), render_summary_source(&middle));
        assert!(chunk_text(&chunks).contains("Tool result "));
    }

    #[test]
    fn test_summary_budget_reserves_room_for_a_growing_summary() {
        let window = 12_000;
        let budget = summary_budget(window, "");
        assert_eq!(
            budget,
            summary_budget(window, &"x".repeat(MAX_SUMMARY_BYTES))
        );
        assert!(
            budget
                + estimate_bytes_as_tokens(MAX_SUMMARY_BYTES)
                + SUMMARY_PROMPT_OVERHEAD_TOKENS
                + u64::from(summary_request_max_tokens(window))
                <= u64::from(window)
        );
    }

    #[test]
    fn test_enforce_summary_bound_truncates_oversized_summary() {
        let short = "short summary";
        assert_eq!(enforce_summary_bound(short), short);

        let long = "y".repeat(MAX_SUMMARY_BYTES + 500);
        let bounded = enforce_summary_bound(&long);
        assert_eq!(bounded.len(), MAX_SUMMARY_BYTES);
    }

    /// A task, then `middle_turns` tool turns each with a `bulk`-byte output, then
    /// two verbatim tail turns.
    fn long_history(middle_turns: usize, bulk: usize) -> Vec<Message> {
        let mut history = vec![Message::User("the task".to_string())];
        for i in 0..middle_turns {
            history.push(assistant(&format!("c{i}")));
            history.push(observation(&format!("c{i}"), &"x".repeat(bulk)));
        }
        history.push(assistant("tail-a"));
        history.push(observation("tail-a", "recent output a"));
        history.push(assistant("tail-b"));
        history.push(observation("tail-b", "recent output b"));
        history
    }

    #[test]
    fn test_stubbing_replaces_bulky_middle_outputs_and_keeps_the_task_and_tail() {
        let history = long_history(4, 4_000);
        let stubbed = stub_middle(&history, 10_000);

        assert_eq!(stubbed[0], Message::User("the task".to_string()));
        assert!(stubbed.iter().any(|m| matches!(
            m,
            Message::Observation { output, .. } if output == STUB_TEXT
        )));
        assert!(stubbed.iter().any(|m| matches!(
            m,
            Message::Observation { output, .. } if output == "recent output b"
        )));
        assert!(estimate_tokens(&stubbed) < estimate_tokens(&history));
    }

    #[test]
    fn test_stubbing_leaves_a_middle_output_no_bulkier_than_its_stub() {
        let history = vec![
            Message::User("the task".to_string()),
            assistant("small"),
            observation("small", "ok"),
            assistant("big"),
            observation("big", &"x".repeat(4_000)),
            assistant("tail-a"),
            observation("tail-a", "recent output a"),
            assistant("tail-b"),
            observation("tail-b", "recent output b"),
        ];
        let stubbed = stub_middle(&history, 1_000);

        assert_eq!(
            stubbed[2],
            observation("small", "ok"),
            "a stub would add bytes to a short output, so only bulky outputs are stubbed"
        );
        assert_eq!(stubbed[4], observation("big", STUB_TEXT));
    }

    #[test]
    fn test_stubbing_keeps_the_call_ids_so_the_transcript_stays_paired() {
        let history = long_history(2, 4_000);
        let stubbed = stub_middle(&history, 10_000);
        let ids: Vec<&str> = stubbed
            .iter()
            .filter_map(|m| match m {
                Message::Observation { call_id, .. } => Some(call_id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(ids, vec!["c0", "c1", "tail-a", "tail-b"]);
    }

    #[test]
    fn skill_pairs_survive_stubs_and_repeated_folds_without_replaying_other_calls() {
        let revision = format!("sha256:{}", "a".repeat(64));
        let mut calls = assistant_calls(&["load", "other"]);
        if let Message::Assistant {
            tool_calls,
            reasoning,
            ..
        } = &mut calls
        {
            tool_calls[0].name = "load_skill".into();
            tool_calls[0].args_json = r#"{"name":"team/testing"}"#.into();
            *reasoning = Some("private reasoning".into());
        }
        let body = serde_json::json!({"revision":revision,"skillMd":"test the public contract"})
            .to_string();
        let mut history = vec![
            Message::User("task".into()),
            calls,
            observation("load", &body),
            observation("other", "unrelated output"),
        ];
        let tail = |history: &mut Vec<Message>| {
            for i in 0..MIN_RECENT_TURNS {
                let id = format!("tail-{i}");
                history.push(assistant(&id));
                history.push(observation(&id, &"x".repeat(2000)));
            }
        };
        tail(&mut history);
        let mut folded = stub_middle(&history, 2000);
        assert_eq!(folded[2], history[2]);
        for _ in 0..2 {
            folded = fold_middle(&folded, "summary", 2000);
            let Message::Assistant {
                tool_calls,
                reasoning,
                ..
            } = &folded[2]
            else {
                panic!("load call lost")
            };
            assert!(reasoning.is_none());
            assert_eq!(tool_calls.len(), 1);
            assert_eq!(tool_calls[0].id, "load");
            assert_eq!(folded[3], history[2]);
            assert_eq!(
                folded
                    .iter()
                    .filter(|m| matches!(m,Message::Observation{call_id,..} if call_id=="load"))
                    .count(),
                1
            );
            tail(&mut folded);
        }
        history[2] = observation(
            "load",
            &serde_json::json!({"revision":revision,"skillMd":"private".repeat(1000)}).to_string(),
        );
        let stub = stub_middle(&history, 2000);
        let Message::Observation { output, .. } = &stub[2] else {
            panic!()
        };
        assert!(output.contains(&revision) && !output.contains("private"));
        let folded = fold_middle(&stub, "summary", 2000);
        let Message::Nudge(note) = &folded[1] else {
            panic!()
        };
        assert!(
            note.contains(&revision) && note.contains("team/testing") && !note.contains("private")
        );
    }

    #[test]
    fn already_loaded_stub_preserves_earlier_skill_body_on_fold() {
        let revision = crate::skills::revision(b"body");
        let mut first_call = assistant("load-1");
        if let Message::Assistant { tool_calls, .. } = &mut first_call {
            tool_calls[0].name = "load_skill".into();
            tool_calls[0].args_json = r#"{"name":"decisions"}"#.into();
        }
        let mut repeat_call = assistant("load-2");
        if let Message::Assistant { tool_calls, .. } = &mut repeat_call {
            tool_calls[0].name = "load_skill".into();
            tool_calls[0].args_json = r#"{"name":"decisions"}"#.into();
        }
        let body = serde_json::json!({"revision": revision, "skillMd": "rules"}).to_string();
        let stub =
            serde_json::json!({"skill": "decisions", "revision": revision, "alreadyLoaded": true})
                .to_string();
        let mut history = vec![
            Message::User("task".into()),
            first_call,
            observation("load-1", &body),
        ];
        for i in 0..MIN_RECENT_TURNS {
            history.push(assistant(&format!("m{i}")));
            history.push(observation(&format!("m{i}"), "ok"));
        }
        history.push(repeat_call);
        history.push(observation("load-2", &stub));

        let folded = fold_middle(&history, "summary", 2000);
        assert!(
            folded
                .iter()
                .any(|m| matches!(m, Message::Observation { call_id, output, .. } if call_id == "load-1" && output.contains("rules"))),
            "earlier full skill body must survive folding even when a later alreadyLoaded stub sits in the recent tail"
        );
    }

    #[test]
    fn folded_skills_keep_reload_names_without_tool_text() {
        let mut call = assistant("s");
        if let Message::Assistant { tool_calls, .. } = &mut call {
            tool_calls[0].name = "load_skill".into();
            tool_calls[0].args_json = r#"{"name":"team/debug"}"#.into();
        }
        let mut history = vec![
            Message::User("task".into()),
            call,
            observation("s", "private instructions"),
        ];
        for _ in 0..MIN_RECENT_TURNS {
            history.push(assistant("later"));
        }
        let folded = fold_middle(&history, "summary", 1);
        let Message::Nudge(text) = &folded[1] else {
            panic!("missing summary")
        };
        assert!(text.contains("team/debug") && !text.contains("private instructions"));
    }

    #[test]
    fn test_fold_drops_the_oldest_middle_turns_into_the_summary() {
        let history = long_history(6, 4_000);
        let folded = fold_middle(&history, "earlier: read six files", 10_000);

        assert_eq!(folded[0], Message::User("the task".to_string()));
        assert_eq!(
            folded[1],
            Message::Nudge("Summary of earlier work: earlier: read six files".to_string())
        );
        assert!(folded.len() < history.len());
        assert_eq!(folded.last(), history.last());
    }

    #[test]
    fn test_fold_keeps_the_recent_window_verbatim() {
        let history = long_history(6, 4_000);
        let folded = fold_middle(&history, "summary", 10_000);
        let tail = &history[history.len() - 4..];
        assert!(folded.ends_with(tail));
    }

    #[test]
    fn test_recent_window_holds_thirty_percent_of_the_window() {
        // 30% of 12,000 tokens is 14,400 bytes: the 52-byte tail and three 4,000-byte
        // turns fit, a fourth does not.
        let history = long_history(10, 4_000);
        let stubbed = stub_middle(&history, 12_000);

        let verbatim_bulk = stubbed
            .iter()
            .filter(|m| matches!(m, Message::Observation { output, .. } if output.len() == 4_000))
            .count();
        assert_eq!(verbatim_bulk, 3);
    }

    #[test]
    fn test_recent_window_is_the_newest_turns_that_fit_and_starts_on_a_call() {
        let history = long_history(10, 4_000);
        let folded = fold_middle(&history, "summary", 12_000);

        assert_eq!(
            folded.len(),
            2 + (history.len() - 15),
            "the task, the summary, then the window from index 15"
        );
        assert!(
            matches!(folded[2], Message::Assistant { .. }),
            "the window begins on a call, so no result is orphaned"
        );
    }

    #[test]
    fn test_recent_window_keeps_the_last_two_turns_when_the_newest_turn_has_many_calls() {
        let history = vec![
            Message::User("the task".to_string()),
            assistant("first"),
            observation("first", "ok"),
            assistant("second"),
            observation("second", "ok"),
            assistant_calls(&["a", "b", "c"]),
            observation("a", "ok"),
            observation("b", "ok"),
            observation("c", "ok"),
        ];
        let folded = fold_middle(&history, "summary", 1);

        assert!(
            folded.ends_with(&history[3..]),
            "the window holds the last two turns, not only the newest one"
        );
    }

    #[test]
    fn test_recent_window_keeps_the_last_two_turns_when_each_turn_has_many_calls() {
        let mut history = vec![Message::User("the task".to_string())];
        for turn in 0..4 {
            let ids: Vec<String> = (0..4).map(|call| format!("t{turn}c{call}")).collect();
            let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
            history.push(assistant_calls(&refs));
            for id in &refs {
                history.push(observation(id, &"x".repeat(4_000)));
            }
        }
        let folded = fold_middle(&history, "summary", 12_000);

        assert!(
            folded.ends_with(&history[11..]),
            "the window holds the last two four-call turns verbatim, not only the newest"
        );
    }

    #[test]
    fn test_folding_an_empty_history_yields_nothing() {
        assert!(fold_middle(&[], "summary", 10_000).is_empty());
    }

    #[test]
    fn test_no_compaction_below_the_stub_threshold() {
        assert_eq!(pressure(69, 100), Pressure::None);
    }

    #[test]
    fn test_stubbing_starts_at_exactly_seventy_percent() {
        assert_eq!(pressure(70, 100), Pressure::Stub);
        assert_eq!(pressure(84, 100), Pressure::Stub);
    }

    #[test]
    fn test_folding_starts_at_exactly_eighty_five_percent() {
        assert_eq!(pressure(85, 100), Pressure::Fold);
        assert_eq!(pressure(100, 100), Pressure::Fold);
    }

    #[test]
    fn test_zero_window_never_compacts() {
        assert_eq!(pressure(1_000, 0), Pressure::None);
    }

    #[test]
    fn test_estimate_counts_text_and_tool_arguments() {
        let history = vec![
            Message::User("abcd".to_string()),
            Message::Observation {
                blocks: Vec::new(),
                call_id: "c".to_string(),
                output: "abcdefgh".to_string(),
                is_error: false,
            },
        ];
        assert_eq!(estimate_tokens(&history), 3);
    }

    #[test]
    fn test_chunked_image_eviction_keeps_prefix_stable_across_chunk() {
        let make_hist = |count: usize| -> Vec<Message> {
            let mut h = vec![Message::User("browse".to_string())];
            for i in 0..count {
                h.push(Message::Observation {
                    call_id: format!("c{i}"),
                    output: format!("shot {i}"),
                    blocks: vec![ContentBlock::Image {
                        mime_type: "image/png".to_string(),
                        data_base64: format!("img-{i}"),
                    }],
                    is_error: false,
                });
            }
            h
        };
        let remaining_ids = |msgs: &[Message]| -> Vec<String> {
            msgs.iter()
                .filter_map(|m| match m {
                    Message::Observation { blocks, .. } => blocks.iter().find_map(|b| match b {
                        ContentBlock::Image { data_base64, .. } => Some(data_base64.clone()),
                        _ => None,
                    }),
                    _ => None,
                })
                .collect()
        };

        // At budget (10), nothing evicted.
        assert_eq!(
            remaining_ids(&evict_images_chunked(&make_hist(10), 10, 5)).len(),
            10
        );

        // At 11..=15, exactly 5 oldest images are evicted so the prefix stays identical!
        let v11 = evict_images_chunked(&make_hist(11), 10, 5);
        let v15 = evict_images_chunked(&make_hist(15), 10, 5);
        assert_eq!(
            remaining_ids(&v11),
            vec!["img-5", "img-6", "img-7", "img-8", "img-9", "img-10"]
        );
        assert_eq!(
            &v11[..],
            &v15[..v11.len()],
            "prefix must stay cache-identical across turns 11..15"
        );

        // At 16, chunk rolls to 10 evicted.
        let v16 = evict_images_chunked(&make_hist(16), 10, 5);
        assert_eq!(
            remaining_ids(&v16),
            vec!["img-10", "img-11", "img-12", "img-13", "img-14", "img-15"]
        );
    }

    #[test]
    fn test_chunked_image_eviction_and_estimation_handle_image_refs() {
        let mut hist = vec![Message::User("inspect".to_string())];
        for i in 0..4 {
            hist.push(Message::Observation {
                call_id: format!("c{i}"),
                output: format!("pic {i}"),
                blocks: vec![ContentBlock::ImageRef {
                    mime_type: "image/webp".to_string(),
                    sha256: format!("{i:064x}"),
                    bytes: 40_000,
                }],
                is_error: false,
            });
        }
        assert!(estimate_tokens(&hist) >= 4 * (6_400 / 4));
        assert!(render_summary_source(&hist).contains("[image: image/webp]"));

        let evicted = evict_images_chunked(&hist, 2, 2);
        let remaining: Vec<String> = evicted
            .iter()
            .filter_map(|m| match m {
                Message::Observation { blocks, .. } => blocks.iter().find_map(|b| match b {
                    ContentBlock::ImageRef { sha256, .. } => Some(sha256.clone()),
                    _ => None,
                }),
                _ => None,
            })
            .collect();
        assert_eq!(
            remaining,
            vec![format!("{:064x}", 2), format!("{:064x}", 3)]
        );
    }

    #[test]
    fn test_stub_middle_with_offload_preserves_full_output_on_disk() {
        let dir = tempfile::tempdir().unwrap();
        let offload = dir.path().join("outputs");
        let big = "line of output\n".repeat(400);
        let history = vec![
            Message::User("task".to_string()),
            assistant("c1"),
            observation("c1", &big),
            assistant("c2"),
            observation("c2", "ok"),
            assistant("c3"),
            observation("c3", "done"),
        ];
        let compacted = stub_middle_with_offload(&history, 1_000, Some(&offload));
        match &compacted[2] {
            Message::Observation { output, .. } => {
                assert!(output.contains("elided-c1.txt"), "got {output}");
            }
            other => panic!("expected observation, got {other:?}"),
        }
        assert_eq!(
            std::fs::read_to_string(offload.join("elided-c1.txt")).unwrap(),
            big
        );
    }

    #[test]
    fn test_repeated_stub_passes_preserve_notes_and_offloaded_files() {
        assert!(STUB_TEXT.starts_with(ELIDED_PREFIX));

        for (bytes, window) in [(5_000usize, 40_000u32), (200usize, 4_000u32)] {
            let dir = tempfile::tempdir().unwrap();
            let offload = dir.path().join("outputs");
            let mut history = vec![Message::User("task".to_string())];
            let mut originals = Vec::new();
            for i in 0..40 {
                let id = format!("c{i}");
                let body = format!("{id}:{}", "x".repeat(bytes.saturating_sub(id.len() + 1)));
                originals.push((id.clone(), body.clone()));
                history.push(assistant(&id));
                history.push(observation(&id, &body));
            }

            let first_pass = stub_middle_with_offload(&history, window, Some(&offload));
            assert_ne!(first_pass, history, "pass 1 must stub older observations");

            let stubbed_ids: Vec<(usize, String, String)> = originals
                .iter()
                .enumerate()
                .filter_map(|(i, (id, orig))| {
                    let msg_idx = 2 + 2 * i;
                    match &first_pass[msg_idx] {
                        Message::Observation { output, .. } if output != orig => {
                            assert!(
                                output.starts_with(ELIDED_PREFIX),
                                "stubbed observation {id} must start with ELIDED_PREFIX, got {output:?}"
                            );
                            assert!(
                                output.contains(&format!("elided-{id}.txt")),
                                "stubbed observation {id} must point to its offload file, got {output:?}"
                            );
                            let saved = std::fs::read_to_string(
                                offload.join(format!("elided-{id}.txt")),
                            )
                            .unwrap();
                            assert_eq!(saved, *orig, "pass 1 must persist original for {id}");
                            Some((msg_idx, id.clone(), output.clone()))
                        }
                        _ => None,
                    }
                })
                .collect();
            assert!(!stubbed_ids.is_empty(), "expected stubbed observations");

            let mut current = first_pass;
            for pass in 2..=6 {
                let next = stub_middle_with_offload(&current, window, Some(&offload));
                assert_eq!(
                    next, current,
                    "pass {pass} must not rewrite already-stubbed observations (bytes={bytes}, window={window})"
                );
                current = next;
                for (msg_idx, id, note) in &stubbed_ids {
                    match &current[*msg_idx] {
                        Message::Observation { output, .. } => {
                            assert_eq!(output, note, "pass {pass} changed note for {id}");
                        }
                        other => panic!("expected observation, got {other:?}"),
                    }
                    let orig = &originals[(*msg_idx - 2) / 2].1;
                    let saved =
                        std::fs::read_to_string(offload.join(format!("elided-{id}.txt"))).unwrap();
                    assert_eq!(
                        saved, *orig,
                        "pass {pass} overwrote saved original for {id}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_stub_before_index_does_not_overwrite_offload_for_elided_observation_with_blocks() {
        let dir = tempfile::tempdir().unwrap();
        let offload = dir.path().join("outputs");
        std::fs::create_dir_all(&offload).unwrap();
        let path = offload.join("elided-c0.txt");
        let original = "original payload".repeat(50);
        std::fs::write(&path, &original).unwrap();
        let note = format!(
            "{ELIDED_PREFIX}; full {} bytes saved to {}]",
            original.len(),
            path.display()
        );
        let history = vec![
            Message::User("task".to_string()),
            assistant("c0"),
            Message::Observation {
                call_id: "c0".to_string(),
                output: note.clone(),
                blocks: vec![ContentBlock::Text("extra".to_string())],
                is_error: false,
            },
        ];

        let compacted = stub_before_index(&history, history.len(), Some(&offload));
        assert_eq!(
            compacted[2],
            Message::Observation {
                call_id: "c0".to_string(),
                output: note,
                blocks: Vec::new(),
                is_error: false,
            }
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
    }

    #[test]
    fn test_enforce_summary_bound_16k_truncates_on_line_boundary() {
        assert_eq!(MAX_SUMMARY_TOKENS, 4_096);
        assert_eq!(MAX_SUMMARY_BYTES, 16_384);
        assert_eq!(summary_request_max_tokens(160_000), 16_384);

        let line = "decision: keep exact identifier foo_bar_1234567890\n";
        let big = line.repeat((MAX_SUMMARY_BYTES / line.len()) + 5);
        assert!(big.len() > MAX_SUMMARY_BYTES);
        let bounded = enforce_summary_bound(&big);
        assert!(bounded.len() <= MAX_SUMMARY_BYTES);
        assert!(
            bounded.ends_with("foo_bar_1234567890"),
            "expected clean line-boundary truncation, got tail: {:?}",
            &bounded[bounded.len().saturating_sub(40)..]
        );
    }

    #[test]
    fn test_validate_compaction_summary_rejects_empty_tiny_and_refusals() {
        assert!(validate_compaction_summary("").is_err());
        assert!(validate_compaction_summary("   \n\t  ").is_err());
        assert!(validate_compaction_summary("ok").is_err());
        assert!(validate_compaction_summary("N/A").is_err());
        assert!(validate_compaction_summary("...").is_err());
        assert!(validate_compaction_summary("I cannot summarize this conversation.").is_err());
        assert!(validate_compaction_summary("Error: context_length_exceeded").is_err());
        assert!(validate_compaction_summary("Sorry, I can't help with that request.").is_err());

        assert_eq!(
            validate_compaction_summary("  earlier work  ").unwrap(),
            "earlier work"
        );
        let structured = "Goal/Constraints: fix auth timeout\n\
Progress/Decisions: switched to retry backoff\n\
Files/Commands: src/auth.rs\n\
Current State & Next Steps: Error: 401 on refresh token still pending";
        assert_eq!(validate_compaction_summary(structured).unwrap(), structured);
    }

    #[test]
    fn test_on_prefix_compaction_prompt_contains_required_sections_and_agents_md_rule() {
        for needle in [
            "Goal/Constraints",
            "Progress/Decisions",
            "Files/Commands",
            "Current State & Next Steps",
            "AGENTS.md",
            "Do not call tools",
        ] {
            assert!(
                ON_PREFIX_COMPACTION_PROMPT.contains(needle),
                "missing {needle:?} in ON_PREFIX_COMPACTION_PROMPT"
            );
        }
    }

    #[test]
    fn test_format_active_jobs_note_filters_running_and_sorts_deterministically() {
        use crate::bash::{JobKind, JobMode, JobSnapshot, JobState};

        let make = |id: &str, state: JobState, mode: JobMode, name: &str| JobSnapshot {
            native_id: id.to_string(),
            kind: JobKind::Command,
            state,
            label: format!("lbl-{id}"),
            parent_tool_call_id: String::new(),
            parent_native_id: None,
            command: None,
            cwd: None,
            exit_code: None,
            summary: None,
            result_json: None,
            output_cursor: 0,
            mode,
            name: name.to_string(),
            ready: mode == JobMode::Service,
        };

        assert_eq!(
            format_active_jobs_note(&[make("j-done", JobState::Succeeded, JobMode::Finite, "")]),
            None
        );

        let note = format_active_jobs_note(&[
            make("job-b", JobState::Running, JobMode::Service, "api"),
            make("job-done", JobState::Succeeded, JobMode::Finite, ""),
            make("job-a", JobState::Stopping, JobMode::Finite, ""),
        ])
        .expect("active jobs note");
        assert!(!note.contains("job-done"));
        let pos_a = note.find("id=job-a").expect("job-a");
        let pos_b = note.find("id=job-b").expect("job-b");
        assert!(pos_a < pos_b, "jobs must be sorted by native_id: {note}");
        assert!(note.contains("service=\"api\" ready=true"));
    }

    #[test]
    fn prefix_mutations_clear_subsequent_thinking_signatures_and_preserve_intact_ones() {
        let signed = |id: &str, sig: &str| Message::Assistant {
            text: String::new(),
            reasoning: Some("thought".to_string()),
            reasoning_blocks_json: Some(format!(
                r#"[{{"type":"thinking","thinking":"thought","signature":"{sig}"}}]"#
            )),
            tool_calls: vec![crate::react::ToolCall {
                id: id.to_string(),
                name: "read_file".to_string(),
                args_json: "{}".to_string(),
            }],
        };

        // 1. stub_before_index clears thinking on stubbed & subsequent turns.
        let history = vec![
            Message::User("task".to_string()),
            signed("c1", "sig1"),
            observation("c1", &"x".repeat(400)),
            signed("c2", "sig2"),
            observation("c2", "small"),
        ];
        let stubbed = stub_before_index(&history, 3, None);
        assert!(
            matches!(
                &stubbed[1],
                Message::Assistant {
                    reasoning_blocks_json: None,
                    ..
                }
            ),
            "stubbed turn should clear stale thinking blocks"
        );
        assert!(
            matches!(
                &stubbed[3],
                Message::Assistant {
                    reasoning_blocks_json: None,
                    ..
                }
            ),
            "subsequent turn after stub mutation must clear stale thinking blocks"
        );

        // 2. evict_images_chunked preserves signatures BEFORE the first evicted image
        //    and clears signatures AFTER the first evicted image.
        let img = || ContentBlock::Image {
            mime_type: "image/png".to_string(),
            data_base64: "AAAA".to_string(),
        };
        let img_history = vec![
            Message::User("inspect".to_string()),
            signed("i1", "sig_before"),
            Message::Observation {
                call_id: "i1".to_string(),
                output: "img1".to_string(),
                blocks: vec![img()],
                is_error: false,
            },
            signed("i2", "sig_after"),
            Message::Observation {
                call_id: "i2".to_string(),
                output: "img2".to_string(),
                blocks: vec![img()],
                is_error: false,
            },
        ];
        let evicted = evict_images_chunked(&img_history, 1, 1);
        assert!(
            matches!(
                &evicted[1],
                Message::Assistant {
                    reasoning_blocks_json: Some(_),
                    ..
                }
            ),
            "assistant turn before first evicted image has intact prefix"
        );
        assert!(
            matches!(
                &evicted[3],
                Message::Assistant {
                    reasoning_blocks_json: None,
                    ..
                }
            ),
            "assistant turn after evicted image must clear invalidated signature"
        );

        // 3. fold_middle clears signatures on the kept recent tail when a fold occurs.
        let mut fold_hist = vec![Message::User("task".to_string())];
        for n in 0..8 {
            fold_hist.push(signed(&format!("f{n}"), &format!("sig{n}")));
            fold_hist.push(observation(&format!("f{n}"), &"y".repeat(200)));
        }
        let folded = fold_middle(&fold_hist, "compact summary", 200);
        assert!(
            folded.iter().all(|m| !matches!(
                m,
                Message::Assistant {
                    reasoning_blocks_json: Some(_),
                    ..
                }
            )),
            "folded recent window must clear signatures bound to the pre-fold prefix"
        );
    }
}
