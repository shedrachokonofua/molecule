//! Delta coalescing and streaming.
//!
//! Spec:
//! - Deltas {msg, block, kind, offset (in Unicode scalars), text}
//! - Each block's first delta is sent at once (time to first token).
//! - Subsequent deltas are coalesced per block every ~50 ms or ~1 KB (1024 bytes),
//!   and flushed before the block's final event or at stream end.
//! - Deltas never enter history.
//! - Command output is sent as tool-output deltas.

use std::collections::HashMap;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeltaKind {
    Text,
    Reasoning,
    ToolArgs,
    ToolOutput,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Delta {
    pub msg: String,
    pub block: u32,
    pub kind: DeltaKind,
    pub offset: u64,
    pub text: String,
}

struct BlockState {
    kind: DeltaKind,
    total_scalar_offset: u64,
    buffer: String,
    buffer_start_offset: u64,
    last_emit: Instant,
    first_emitted: bool,
}

pub struct DeltaCoalescer {
    flush_interval: Duration,
    flush_size_bytes: usize,
    blocks: HashMap<(String, u32), BlockState>,
}

impl Default for DeltaCoalescer {
    fn default() -> Self {
        Self::new(Duration::from_millis(50), 1024)
    }
}

impl DeltaCoalescer {
    pub fn new(flush_interval: Duration, flush_size_bytes: usize) -> Self {
        Self {
            flush_interval,
            flush_size_bytes,
            blocks: HashMap::new(),
        }
    }

    /// Push text into a block.
    /// Returns any deltas that should be emitted immediately as a result of this push.
    pub fn push(
        &mut self,
        msg: &str,
        block: u32,
        kind: DeltaKind,
        text: &str,
    ) -> Vec<Delta> {
        self.push_at(msg, block, kind, text, Instant::now())
    }

    /// Push text with an explicit timestamp (useful for deterministic tests).
    pub fn push_at(
        &mut self,
        msg: &str,
        block: u32,
        kind: DeltaKind,
        text: &str,
        now: Instant,
    ) -> Vec<Delta> {
        if text.is_empty() {
            return Vec::new();
        }

        let key = (msg.to_string(), block);
        let state = self.blocks.entry(key.clone()).or_insert_with(|| BlockState {
            kind,
            total_scalar_offset: 0,
            buffer: String::new(),
            buffer_start_offset: 0,
            last_emit: now,
            first_emitted: false,
        });

        // A kind change ends the current run: flush what is pending under the old kind.
        let mut emitted = Vec::new();
        if state.kind != kind {
            if !state.buffer.is_empty() {
                emitted.push(Delta {
                    msg: msg.to_string(),
                    block,
                    kind: state.kind,
                    offset: state.buffer_start_offset,
                    text: std::mem::take(&mut state.buffer),
                });
                state.last_emit = now;
            }
            state.buffer_start_offset = state.total_scalar_offset;
            state.kind = kind;
        }

        let scalar_count = text.chars().count() as u64;

        if !state.first_emitted {
            // First delta sent at once
            state.first_emitted = true;
            state.total_scalar_offset += scalar_count;
            state.last_emit = now;
            state.buffer_start_offset = state.total_scalar_offset;
            emitted.push(Delta {
                msg: msg.to_string(),
                block,
                kind,
                offset: 0,
                text: text.to_string(),
            });
            return emitted;
        }

        state.buffer.push_str(text);
        state.total_scalar_offset += scalar_count;

        let should_flush = state.buffer.len() >= self.flush_size_bytes
            || now.duration_since(state.last_emit) >= self.flush_interval;

        if should_flush {
            let chunk = std::mem::take(&mut state.buffer);
            let offset = state.buffer_start_offset;
            state.buffer_start_offset = state.total_scalar_offset;
            state.last_emit = now;
            emitted.push(Delta {
                msg: msg.to_string(),
                block,
                kind: state.kind,
                offset,
                text: chunk,
            });
        }

        emitted
    }

    /// Check for any pending deltas that have exceeded the time threshold and flush them.
    pub fn check_timeouts(&mut self, now: Instant) -> Vec<Delta> {
        let mut emitted = Vec::new();
        for ((msg, block), state) in self.blocks.iter_mut() {
            if !state.buffer.is_empty()
                && now.duration_since(state.last_emit) >= self.flush_interval
            {
                let chunk = std::mem::take(&mut state.buffer);
                let offset = state.buffer_start_offset;
                state.buffer_start_offset = state.total_scalar_offset;
                state.last_emit = now;
                emitted.push(Delta {
                    msg: msg.clone(),
                    block: *block,
                    kind: state.kind,
                    offset,
                    text: chunk,
                });
            }
        }
        emitted
    }

    /// Flush a specific block completely (e.g. before the block's final event).
    pub fn flush_block(&mut self, msg: &str, block: u32) -> Option<Delta> {
        let key = (msg.to_string(), block);
        if let Some(state) = self.blocks.get_mut(&key) {
            if !state.buffer.is_empty() {
                let chunk = std::mem::take(&mut state.buffer);
                let offset = state.buffer_start_offset;
                state.buffer_start_offset = state.total_scalar_offset;
                return Some(Delta {
                    msg: msg.to_string(),
                    block,
                    kind: state.kind,
                    offset,
                    text: chunk,
                });
            }
        }
        None
    }

    /// Flush all blocks completely.
    pub fn flush_all(&mut self) -> Vec<Delta> {
        let mut emitted = Vec::new();
        for ((msg, block), state) in self.blocks.iter_mut() {
            if !state.buffer.is_empty() {
                let chunk = std::mem::take(&mut state.buffer);
                let offset = state.buffer_start_offset;
                state.buffer_start_offset = state.total_scalar_offset;
                emitted.push(Delta {
                    msg: msg.clone(),
                    block: *block,
                    kind: state.kind,
                    offset,
                    text: chunk,
                });
            }
        }
        emitted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_first_delta_sent_immediately() {
        let mut coalescer = DeltaCoalescer::default();
        let deltas = coalescer.push("msg1", 0, DeltaKind::Text, "hello");
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].offset, 0);
        assert_eq!(deltas[0].text, "hello");

        // Second push within timeout and size limit should NOT emit immediately
        let deltas2 = coalescer.push("msg1", 0, DeltaKind::Text, " world");
        assert!(deltas2.is_empty());
    }

    #[test]
    fn test_coalescing_by_size() {
        let mut coalescer = DeltaCoalescer::new(Duration::from_secs(60), 10);
        let d1 = coalescer.push("m", 0, DeltaKind::Text, "1");
        assert_eq!(d1.len(), 1);
        assert_eq!(d1[0].offset, 0);
        assert_eq!(d1[0].text, "1");

        // Push 8 bytes -> total buffer 8 bytes < 10 -> no flush
        let d2 = coalescer.push("m", 0, DeltaKind::Text, "12345678");
        assert!(d2.is_empty());

        // Push 3 bytes -> total buffer 11 bytes >= 10 -> flush!
        let d3 = coalescer.push("m", 0, DeltaKind::Text, "abc");
        assert_eq!(d3.len(), 1);
        assert_eq!(d3[0].offset, 1); // Previous scalar offset was 1
        assert_eq!(d3[0].text, "12345678abc");
    }

    #[test]
    fn test_coalescing_by_time() {
        let mut coalescer = DeltaCoalescer::new(Duration::from_millis(50), 1024);
        let t0 = Instant::now();
        let d1 = coalescer.push_at("m", 0, DeltaKind::Text, "a", t0);
        assert_eq!(d1.len(), 1);

        let t1 = t0 + Duration::from_millis(20);
        let d2 = coalescer.push_at("m", 0, DeltaKind::Text, "b", t1);
        assert!(d2.is_empty());

        let t2 = t0 + Duration::from_millis(60);
        let d3 = coalescer.push_at("m", 0, DeltaKind::Text, "c", t2);
        assert_eq!(d3.len(), 1);
        assert_eq!(d3[0].offset, 1);
        assert_eq!(d3[0].text, "bc");
    }

    #[test]
    fn test_flush_block_before_final() {
        let mut coalescer = DeltaCoalescer::default();
        let _ = coalescer.push("m", 0, DeltaKind::Reasoning, "start thinking");
        let _ = coalescer.push("m", 0, DeltaKind::Reasoning, " ... more thoughts");

        let flushed = coalescer.flush_block("m", 0);
        assert!(flushed.is_some());
        let d = flushed.unwrap();
        assert_eq!(d.text, " ... more thoughts");
        assert_eq!(d.offset, "start thinking".chars().count() as u64);

        // Next flush should be None
        assert!(coalescer.flush_block("m", 0).is_none());
    }

    #[test]
    fn test_kind_change_with_empty_buffer_is_reflected_in_later_flushes() {
        let mut coalescer = DeltaCoalescer::new(Duration::from_secs(60), 1024);
        let _ = coalescer.push("m", 0, DeltaKind::Text, "first");
        let _ = coalescer.push("m", 0, DeltaKind::ToolOutput, "second");

        let flushed = coalescer.flush_block("m", 0).unwrap();
        assert_eq!(flushed.kind, DeltaKind::ToolOutput);
        assert_eq!(flushed.offset, 5);
        assert_eq!(flushed.text, "second");
    }

    #[test]
    fn test_unicode_scalar_offsets() {
        let mut coalescer = DeltaCoalescer::default();
        // Emoji "🦀" is 1 char / scalar, 4 utf8 bytes
        let d1 = coalescer.push("m", 0, DeltaKind::Text, "🦀");
        assert_eq!(d1.len(), 1);
        assert_eq!(d1[0].offset, 0);

        let _ = coalescer.push("m", 0, DeltaKind::Text, "🚀🎉"); // 2 scalars
        let flushed = coalescer.flush_block("m", 0).unwrap();
        assert_eq!(flushed.offset, 1);
        assert_eq!(flushed.text, "🚀🎉");

        let _ = coalescer.push("m", 0, DeltaKind::Text, "done"); // 4 scalars
        let flushed2 = coalescer.flush_block("m", 0).unwrap();
        assert_eq!(flushed2.offset, 3); // 1 + 2 = 3
        assert_eq!(flushed2.text, "done");
    }
}
