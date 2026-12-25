//! Deterministic circuit breaker for runaway tool-call loops inside Code Mode.
//!
//! Uses a rolling hash ring (inspired by OpenHands `StuckDetector`) over
//! canonicalized `(tool, args_hash, outcome_hash)` observations so loops
//! cannot evade detection by mutating JSON key order, timestamps, ULIDs, UUIDs,
//! hex literals, or numeric request IDs in error strings.
//!
//! Once tripped, [`CodeModeBreaker`] latches for the remainder of that Code
//! Mode execution so even `while (true) { try { await call(...) } catch {} }`
//! stops hitting downstream servers immediately.

use std::collections::{BTreeMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::Mutex;

use async_trait::async_trait;
use molecule_host::hooks::{
    JobIdentity, ServerInstructions, ToolInvocation, ToolOutput, ToolProvider, ToolSpec,
};
use serde_json::Value;

/// Rolling observation window scanned for repeat/ping-pong signatures.
pub const DEFAULT_STUCK_WINDOW: usize = 20;
/// Identical `(tool, canonical_args, normalized_error)` failures before tripping.
pub const DEFAULT_IDENTICAL_ERROR_LIMIT: usize = 3;
/// Identical `(tool, canonical_args, ok_output)` calls before tripping.
pub const DEFAULT_IDENTICAL_OK_LIMIT: usize = 4;
/// Same `(tool, normalized_error)` failures in the rolling window (even with
/// mutated pagination/time arguments) before tripping.
pub const DEFAULT_SAME_TOOL_ERROR_LIMIT: usize = 8;
/// Alternating `A, B, A, B` cycle count before tripping (6 cycles = 12 calls).
pub const DEFAULT_PING_PONG_CYCLES: usize = 6;
/// Hard ceiling on total tool calls issued by one Code Mode execution.
pub const DEFAULT_CODE_MODE_MAX_TOOL_CALLS: usize = 150;

/// Threshold configuration for [`CodeModeBreaker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BreakerConfig {
    /// Rolling observation window size.
    pub window: usize,
    /// Identical failing `(tool, args, error)` observations in `window`.
    pub identical_error_limit: usize,
    /// Consecutive identical succeeding `(tool, args, output)` observations.
    pub identical_ok_limit: usize,
    /// Repeated `(tool, error)` observations in `window` regardless of args.
    pub same_tool_error_limit: usize,
    /// Alternating `A -> B -> A -> B` cycles at the tail of `window`.
    pub ping_pong_cycles: usize,
    /// Total tool invocations allowed per execution before tripping.
    pub max_total_calls: usize,
}

impl Default for BreakerConfig {
    fn default() -> Self {
        Self {
            window: DEFAULT_STUCK_WINDOW,
            identical_error_limit: DEFAULT_IDENTICAL_ERROR_LIMIT,
            identical_ok_limit: DEFAULT_IDENTICAL_OK_LIMIT,
            same_tool_error_limit: DEFAULT_SAME_TOOL_ERROR_LIMIT,
            ping_pong_cycles: DEFAULT_PING_PONG_CYCLES,
            max_total_calls: DEFAULT_CODE_MODE_MAX_TOOL_CALLS,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CallSig {
    tool_hash: u64,
    args_hash: u64,
    outcome_hash: u64,
    is_error: bool,
}

/// Latching per-execution circuit breaker state.
#[derive(Debug)]
pub struct CodeModeBreaker {
    config: BreakerConfig,
    state: Mutex<BreakerState>,
}

#[derive(Debug, Default)]
struct BreakerState {
    ring: VecDeque<CallSig>,
    total_calls: usize,
    tripped: Option<String>,
}

impl Default for CodeModeBreaker {
    fn default() -> Self {
        Self::new(BreakerConfig::default())
    }
}

impl CodeModeBreaker {
    /// Creates a new breaker with explicit thresholds.
    pub fn new(config: BreakerConfig) -> Self {
        Self {
            config,
            state: Mutex::new(BreakerState::default()),
        }
    }

    /// Returns the trip reason if already latched, or checks/consumes one slot
    /// against `max_total_calls`.
    pub fn check_before_call(&self, tool: &str) -> Result<(), String> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(reason) = &guard.tripped {
            return Err(reason.clone());
        }
        guard.total_calls += 1;
        if guard.total_calls > self.config.max_total_calls {
            let reason = format!(
                "circuit breaker tripped on `{tool}`: exceeded {} tool calls in a single Code Mode run",
                self.config.max_total_calls
            );
            guard.tripped = Some(reason.clone());
            return Err(reason);
        }
        Ok(())
    }

    /// Records a completed tool call outcome and returns `Err(reason)` if the
    /// breaker trips on this observation (latching for all subsequent calls).
    pub fn record(
        &self,
        tool: &str,
        args_json: &str,
        outcome: &Result<ToolOutput, String>,
    ) -> Result<(), String> {
        let (is_error, normalized_outcome) = match outcome {
            Ok(out) if out.is_error => (true, normalize_error_sig(&out.text)),
            Ok(out) => (false, truncate_chars(&out.text, 512).to_owned()),
            Err(err) => (true, normalize_error_sig(err)),
        };
        let sig = CallSig {
            tool_hash: hash_str(tool),
            args_hash: hash_str(&canonicalize_args(args_json)),
            outcome_hash: hash_str(&normalized_outcome),
            is_error,
        };

        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(reason) = &guard.tripped {
            return Err(reason.clone());
        }
        if self.config.window > 0 && guard.ring.len() == self.config.window {
            guard.ring.pop_front();
        }
        if self.config.window > 0 {
            guard.ring.push_back(sig);
        }

        let same_exact = guard.ring.iter().filter(|&&s| s == sig).count();
        if is_error && same_exact >= self.config.identical_error_limit {
            let reason = format!(
                "circuit breaker tripped on `{tool}`: {same_exact} identical failing calls in last {} calls (error: {})",
                self.config.window,
                truncate_chars(&normalized_outcome, 160)
            );
            guard.tripped = Some(reason.clone());
            return Err(reason);
        }
        if !is_error {
            let consecutive_ok = guard.ring.iter().rev().take_while(|&&s| s == sig).count();
            if consecutive_ok >= self.config.identical_ok_limit {
                let reason = format!(
                    "circuit breaker tripped on `{tool}`: {consecutive_ok} consecutive identical calls with unchanged output"
                );
                guard.tripped = Some(reason.clone());
                return Err(reason);
            }
        }
        if is_error {
            let same_tool_err = guard
                .ring
                .iter()
                .filter(|s| {
                    s.is_error && s.tool_hash == sig.tool_hash && s.outcome_hash == sig.outcome_hash
                })
                .count();
            if same_tool_err >= self.config.same_tool_error_limit {
                let reason = format!(
                    "circuit breaker tripped on `{tool}`: {same_tool_err} repeated errors in last {} calls even with changing arguments (error: {})",
                    self.config.window,
                    truncate_chars(&normalized_outcome, 160)
                );
                guard.tripped = Some(reason.clone());
                return Err(reason);
            }
        }
        if has_ping_pong(&guard.ring, self.config.ping_pong_cycles) {
            let reason = format!(
                "circuit breaker tripped on `{tool}`: detected {} alternating A/B tool-call cycles without progress",
                self.config.ping_pong_cycles
            );
            guard.tripped = Some(reason.clone());
            return Err(reason);
        }
        Ok(())
    }
}

/// Wraps a Code Mode [`ToolProvider`] with a latching [`CodeModeBreaker`].
pub struct GuardedCodeModeTools {
    inner: std::sync::Arc<dyn ToolProvider>,
    breaker: CodeModeBreaker,
}

impl GuardedCodeModeTools {
    /// Wraps `inner` with default loop-detection thresholds.
    pub fn new(inner: std::sync::Arc<dyn ToolProvider>) -> Self {
        Self::with_config(inner, BreakerConfig::default())
    }

    /// Wraps `inner` with custom [`BreakerConfig`] thresholds.
    pub fn with_config(inner: std::sync::Arc<dyn ToolProvider>, config: BreakerConfig) -> Self {
        Self {
            inner,
            breaker: CodeModeBreaker::new(config),
        }
    }
}

#[async_trait]
impl ToolProvider for GuardedCodeModeTools {
    async fn list(&self) -> anyhow::Result<Vec<ToolSpec>> {
        self.inner.list().await
    }

    async fn server_instructions(&self) -> Vec<ServerInstructions> {
        self.inner.server_instructions().await
    }

    async fn invoke(&self, name: String, args_json: String) -> anyhow::Result<String> {
        let out = self.invoke_rich(name, args_json).await?;
        if out.is_error {
            anyhow::bail!(out.text);
        }
        Ok(out.text)
    }

    async fn invoke_rich(&self, name: String, args_json: String) -> anyhow::Result<ToolOutput> {
        self.invoke_rich_for_job(name, args_json, None).await
    }

    async fn invoke_rich_for_job(
        &self,
        name: String,
        args_json: String,
        job: Option<JobIdentity>,
    ) -> anyhow::Result<ToolOutput> {
        if let Err(reason) = self.breaker.check_before_call(&name) {
            anyhow::bail!(reason);
        }
        let result = self
            .inner
            .invoke_rich_for_job(name.clone(), args_json.clone(), job)
            .await
            .map_err(|e| format!("{e:#}"));
        if let Err(reason) = self.breaker.record(&name, &args_json, &result) {
            anyhow::bail!(reason);
        }
        result.map_err(anyhow::Error::msg)
    }

    async fn invoke_batch_for_job(
        &self,
        calls: Vec<ToolInvocation>,
        job: Option<JobIdentity>,
    ) -> Vec<Result<ToolOutput, String>> {
        let mut results: Vec<Option<Result<ToolOutput, String>>> = vec![None; calls.len()];
        let mut allowed = Vec::with_capacity(calls.len());
        let mut allowed_idx = Vec::with_capacity(calls.len());
        for (idx, call) in calls.iter().enumerate() {
            if let Err(reason) = self.breaker.check_before_call(&call.name) {
                results[idx] = Some(Err(reason));
            } else {
                allowed_idx.push(idx);
                allowed.push(call.clone());
            }
        }
        if !allowed.is_empty() {
            let batch = self.inner.invoke_batch_for_job(allowed.clone(), job).await;
            for ((idx, call), res) in allowed_idx
                .into_iter()
                .zip(allowed.into_iter())
                .zip(batch.into_iter())
            {
                if let Err(reason) = self.breaker.record(&call.name, &call.args_json, &res) {
                    results[idx] = Some(Err(reason));
                } else {
                    results[idx] = Some(res);
                }
            }
        }
        results
            .into_iter()
            .map(|r| r.unwrap_or_else(|| Err("missing batch result".to_owned())))
            .collect()
    }
}

fn has_ping_pong(ring: &VecDeque<CallSig>, cycles: usize) -> bool {
    let needed = cycles.saturating_mul(2);
    if cycles == 0 || ring.len() < needed {
        return false;
    }
    let start = ring.len() - needed;
    let a = ring[start];
    let b = ring[start + 1];
    if a == b {
        return false;
    }
    for offset in 0..needed {
        let expected = if offset % 2 == 0 { a } else { b };
        if ring[start + offset] != expected {
            return false;
        }
    }
    true
}

fn canonicalize_args(args_json: &str) -> String {
    let trimmed = args_json.trim();
    if trimmed.is_empty() {
        return "{}".to_owned();
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(val) => {
            let canon = sort_json(val);
            serde_json::to_string(&canon).unwrap_or_else(|_| trimmed.to_owned())
        }
        Err(_) => trimmed.to_owned(),
    }
}

fn sort_json(val: Value) -> Value {
    match val {
        Value::Object(map) => {
            let sorted: BTreeMap<String, Value> =
                map.into_iter().map(|(k, v)| (k, sort_json(v))).collect();
            Value::Object(sorted.into_iter().collect())
        }
        Value::Array(items) => Value::Array(items.into_iter().map(sort_json).collect()),
        other => other,
    }
}

/// Normalizes volatile tokens (digits, UUIDs, ULIDs, hex IDs, ISO timestamps)
/// so repeated failures from the same root cause hash identically.
pub fn normalize_error_sig(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(512));
    let mut prev_space = true;
    for token in raw.split_whitespace() {
        if out.len() >= 512 {
            break;
        }
        let cleaned = token.trim_matches(|c: char| {
            matches!(
                c,
                ',' | ';' | ':' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}'
            )
        });
        let replacement = if is_volatile_token(cleaned) {
            "<N>"
        } else {
            cleaned
        };
        if replacement.is_empty() {
            continue;
        }
        if !prev_space {
            out.push(' ');
        }
        out.push_str(&replacement.to_ascii_lowercase());
        prev_space = false;
    }
    out
}

fn is_volatile_token(tok: &str) -> bool {
    if tok.is_empty() {
        return false;
    }
    if tok.bytes().all(|b| {
        b.is_ascii_digit() || b == b'.' || b == b'-' || b == b':' || b == b'T' || b == b'Z'
    }) && tok.bytes().any(|b| b.is_ascii_digit())
    {
        return true;
    }
    // UUID / hex-like strings of length >= 8 (e.g. trace/span/request IDs).
    if tok.len() >= 8
        && tok.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-')
        && tok.bytes().any(|b| b.is_ascii_digit())
    {
        return true;
    }
    // ULID (26 Crockford base32 uppercase/lowercase chars containing digits).
    if tok.len() == 26
        && tok.bytes().all(|b| b.is_ascii_alphanumeric())
        && tok.bytes().any(|b| b.is_ascii_digit())
    {
        return true;
    }
    false
}

fn hash_str(s: &str) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

fn truncate_chars(s: &str, max: usize) -> &str {
    match s.char_indices().nth(max) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    struct StubProvider {
        calls: AtomicUsize,
        mode: Mutex<Box<dyn Fn(usize, &str, &str) -> Result<ToolOutput, String> + Send + Sync>>,
    }

    impl StubProvider {
        fn new(
            f: impl Fn(usize, &str, &str) -> Result<ToolOutput, String> + Send + Sync + 'static,
        ) -> Arc<Self> {
            Arc::new(Self {
                calls: AtomicUsize::new(0),
                mode: Mutex::new(Box::new(f)),
            })
        }
    }

    #[async_trait]
    impl ToolProvider for StubProvider {
        async fn list(&self) -> anyhow::Result<Vec<ToolSpec>> {
            Ok(Vec::new())
        }

        async fn invoke(&self, name: String, args_json: String) -> anyhow::Result<String> {
            Ok(self.invoke_rich(name, args_json).await?.text)
        }

        async fn invoke_rich(&self, name: String, args_json: String) -> anyhow::Result<ToolOutput> {
            let idx = self.calls.fetch_add(1, Ordering::SeqCst);
            let res = (self.mode.lock().unwrap())(idx, &name, &args_json);
            res.map_err(anyhow::Error::msg)
        }
    }

    fn err_out(msg: &str) -> Result<ToolOutput, String> {
        Ok(ToolOutput {
            text: msg.to_owned(),
            blocks: Vec::new(),
            structured_json: None,
            meta_json: None,
            is_error: true,
        })
    }

    fn ok_out(msg: &str) -> Result<ToolOutput, String> {
        Ok(ToolOutput {
            text: msg.to_owned(),
            blocks: Vec::new(),
            structured_json: None,
            meta_json: None,
            is_error: false,
        })
    }

    #[tokio::test]
    async fn identical_failures_trip_and_latch_without_calling_provider_again() {
        let stub = StubProvider::new(|_, _, _| err_out("the tool answered that it failed"));
        let guarded = GuardedCodeModeTools::new(stub.clone());

        assert!(
            guarded
                .invoke_rich("clickstack_table".into(), r#"{"b":2,"a":1}"#.into())
                .await
                .unwrap()
                .is_error
        );
        assert!(
            guarded
                .invoke_rich("clickstack_table".into(), r#"{"a":1,"b":2}"#.into())
                .await
                .unwrap()
                .is_error
        );
        let third = guarded
            .invoke_rich("clickstack_table".into(), r#"{"a": 1, "b": 2}"#.into())
            .await
            .unwrap_err();
        assert!(
            third.to_string().contains("circuit breaker tripped"),
            "{third}"
        );
        assert_eq!(stub.calls.load(Ordering::SeqCst), 3);

        // Even a completely different tool call fails fast once latched.
        let fourth = guarded
            .invoke_rich("other_tool".into(), "{}".into())
            .await
            .unwrap_err();
        assert!(
            fourth.to_string().contains("circuit breaker tripped"),
            "{fourth}"
        );
        assert_eq!(stub.calls.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn changing_args_same_normalized_error_trips() {
        let stub = StubProvider::new(|idx, _, _| {
            err_out(&format!(
                "query failed at 2026-12-24T06:56:{:02}Z req=01MAKDAN0GVKNDQXGNV1SN1QS2 trace=473a257d0e4ffa91dfd2a8b385799ca9",
                idx % 60
            ))
        });
        let guarded = GuardedCodeModeTools::new(stub.clone());

        for i in 0..7 {
            let out = guarded
                .invoke_rich("clickstack_table".into(), format!(r#"{{"offset":{i}}}"#))
                .await
                .unwrap();
            assert!(out.is_error);
        }
        let eighth = guarded
            .invoke_rich("clickstack_table".into(), r#"{"offset":7}"#.into())
            .await
            .unwrap_err();
        assert!(
            eighth.to_string().contains("even with changing arguments"),
            "{eighth}"
        );
        assert_eq!(stub.calls.load(Ordering::SeqCst), 8);
    }

    #[tokio::test]
    async fn identical_ok_calls_trip_after_four() {
        let stub = StubProvider::new(|_, _, _| ok_out(r#"{"rows":[]}"#));
        let guarded = GuardedCodeModeTools::new(stub.clone());
        for _ in 0..3 {
            assert!(
                !guarded
                    .invoke_rich("t".into(), "{}".into())
                    .await
                    .unwrap()
                    .is_error
            );
        }
        let err = guarded
            .invoke_rich("t".into(), "{}".into())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("unchanged output"), "{err}");
        assert_eq!(stub.calls.load(Ordering::SeqCst), 4);
    }

    #[tokio::test]
    async fn ping_pong_cycles_trip_after_six_cycles() {
        let stub = StubProvider::new(|_, name, _| ok_out(&format!("ok:{name}")));
        let guarded = GuardedCodeModeTools::new(stub.clone());
        for cycle in 0..6 {
            let a = guarded.invoke_rich("a".into(), "{}".into()).await;
            assert!(a.is_ok(), "cycle {cycle} A failed early: {a:?}");
            let b = guarded.invoke_rich("b".into(), "{}".into()).await;
            if cycle < 5 {
                assert!(b.is_ok(), "cycle {cycle} B failed early: {b:?}");
            } else {
                assert!(b.unwrap_err().to_string().contains("alternating A/B"));
            }
        }
        assert_eq!(stub.calls.load(Ordering::SeqCst), 12);
    }

    #[tokio::test]
    async fn hard_call_cap_trips_and_transient_errors_do_not() {
        let stub = StubProvider::new(|idx, _, _| {
            if idx < 2 {
                err_out("temporary timeout")
            } else {
                ok_out(&format!("row-{idx}"))
            }
        });
        let guarded = GuardedCodeModeTools::with_config(
            stub.clone(),
            BreakerConfig {
                max_total_calls: 5,
                ..BreakerConfig::default()
            },
        );
        for i in 0..5 {
            let res = guarded
                .invoke_rich("t".into(), format!(r#"{{"i":{i}}}"#))
                .await;
            assert!(res.is_ok(), "call {i} should pass: {res:?}");
        }
        let sixth = guarded
            .invoke_rich("t".into(), r#"{"i":5}"#.into())
            .await
            .unwrap_err();
        assert!(
            sixth.to_string().contains("exceeded 5 tool calls"),
            "{sixth}"
        );
        assert_eq!(stub.calls.load(Ordering::SeqCst), 5);
    }
}
