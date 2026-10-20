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
