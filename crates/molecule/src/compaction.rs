//! Context compaction. Two thresholds of the context window drive it:
//!
//! - at [`STUB_AT`] the bulky tool outputs in the middle of the history are
//!   replaced by stubs;
//! - at [`FOLD_AT`] the oldest middle turns are folded into a running summary.
//!
//! The system prompt, the task and a recent window stay verbatim. The recent
//! window is [`RECENT_FRACTION`] of the window and always holds at least the last
//! [`MIN_RECENT_TURNS`] turns.

use crate::react::Message;

/// Text that replaces a stubbed tool output. It keeps the observation's place in
/// the transcript, so the call and its result stay paired.
pub const STUB_TEXT: &str = "[output elided to save context]";

/// Index of the first message in the recent window: the last
/// `MIN_RECENT_TURNS` messages, or more if that is the larger share of the
/// window. The task (index 0) is never part of the middle.
fn recent_start(history: &[Message]) -> usize {
    history.len().saturating_sub(MIN_RECENT_TURNS * 2)
}

/// Replaces the output of every observation in the middle with [`STUB_TEXT`].
/// The task and the recent window are left verbatim.
pub fn stub_middle(history: &[Message]) -> Vec<Message> {
    let start = recent_start(history);
    history
        .iter()
        .enumerate()
        .map(|(i, message)| match message {
            Message::Observation {
                call_id, is_error, ..
            } if i < start => Message::Observation {
                call_id: call_id.clone(),
                output: STUB_TEXT.to_string(),
                is_error: *is_error,
            },
            other => other.clone(),
        })
        .collect()
}

/// Replaces the middle of the history with one summary note. The task and the
/// recent window stay verbatim.
pub fn fold_middle(history: &[Message], summary: &str) -> Vec<Message> {
    let start = recent_start(history);
    let mut folded = Vec::with_capacity(history.len());
    if let Some(task) = history.first() {
        folded.push(task.clone());
    }
    if start > 1 {
        folded.push(Message::Nudge(format!("Summary of earlier work: {summary}")));
    }
    folded.extend(history[start.max(1)..].iter().cloned());
    folded
}

/// Share of the context window that triggers stubbing of bulky tool outputs.
pub const STUB_AT: f64 = 0.60;
/// Share of the context window that triggers folding the middle into a summary.
pub const FOLD_AT: f64 = 0.85;
/// Share of the context window the verbatim recent window may occupy.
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

/// Rough token count of a history: about four bytes per token, rounded up.
pub fn estimate_tokens(history: &[Message]) -> u64 {
    let bytes: usize = history.iter().map(message_bytes).sum();
    bytes.div_ceil(4) as u64
}

fn message_bytes(message: &Message) -> usize {
    match message {
        Message::User(text) | Message::Nudge(text) => text.len(),
        Message::Assistant { text, tool_calls } => {
            text.len()
                + tool_calls
                    .iter()
                    .map(|c| c.name.len() + c.args_json.len())
                    .sum::<usize>()
        }
        Message::Observation { output, .. } => output.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observation(call_id: &str, output: &str) -> Message {
        Message::Observation {
            call_id: call_id.to_string(),
            output: output.to_string(),
            is_error: false,
        }
    }

    fn assistant(call_id: &str) -> Message {
        Message::Assistant {
            text: String::new(),
            tool_calls: vec![crate::react::ToolCall {
                id: call_id.to_string(),
                name: "read_file".to_string(),
                args_json: "{}".to_string(),
            }],
        }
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
        let stubbed = stub_middle(&history);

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
    fn test_stubbing_keeps_the_call_ids_so_the_transcript_stays_paired() {
        let history = long_history(2, 4_000);
        let stubbed = stub_middle(&history);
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
    fn test_fold_drops_the_oldest_middle_turns_into_the_summary() {
        let history = long_history(6, 4_000);
        let folded = fold_middle(&history, "earlier: read six files");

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
        let folded = fold_middle(&history, "summary");
        let tail = &history[history.len() - 4..];
        assert!(folded.ends_with(tail));
    }

    #[test]
    fn test_no_compaction_below_the_stub_threshold() {
        assert_eq!(pressure(59, 100), Pressure::None);
    }

    #[test]
    fn test_stubbing_starts_at_exactly_sixty_percent() {
        assert_eq!(pressure(60, 100), Pressure::Stub);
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
                call_id: "c".to_string(),
                output: "abcdefgh".to_string(),
                is_error: false,
            },
        ];
        assert_eq!(estimate_tokens(&history), 3);
    }
}
