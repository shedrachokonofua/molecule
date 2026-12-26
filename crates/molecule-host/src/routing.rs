//! Optional host-side skill selection. Routing never grants tool permissions.
use crate::{bindings::molecule::agent::skill_routing as wit, linker::RunState};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{sync::Arc, time::Duration};
use tracing::Instrument;

pub use wit::Candidate;

pub struct Scores {
    /// One independent score for every candidate, in input order.
    pub probabilities: Vec<f64>,
    pub input_tokens: Option<u64>,
}

#[async_trait::async_trait]
pub trait DecisionProvider: Send + Sync {
    fn model(&self) -> &str;
    async fn score(&self, context: &str, candidates: &[Candidate]) -> Result<Scores>;
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Shadow,
    Activate,
}

/// Sanitized, low-cardinality classification for a routing failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteErrorKind {
    Timeout,
    Http4xx,
    Http5xx,
    Connect,
    Parse,
    InvalidIndex,
    Budget,
    Other,
}

impl RouteErrorKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Timeout => "timeout",
            Self::Http4xx => "http_4xx",
            Self::Http5xx => "http_5xx",
            Self::Connect => "connect",
            Self::Parse => "parse",
            Self::InvalidIndex => "invalid_index",
            Self::Budget => "budget",
            Self::Other => "other",
        }
    }
}

impl std::fmt::Display for RouteErrorKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Optional typed error a `DecisionProvider` may return inside `anyhow::Error`
/// to report a sanitized failure cause without exposing raw bodies or secrets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("decision route failed ({kind})")]
pub struct RouteError {
    pub kind: RouteErrorKind,
    pub http_status: Option<u16>,
}

impl RouteError {
    pub const fn new(kind: RouteErrorKind) -> Self {
        Self {
            kind,
            http_status: None,
        }
    }

    pub const fn http(status: u16) -> Self {
        let kind = match status {
            400..=499 => RouteErrorKind::Http4xx,
            500..=599 => RouteErrorKind::Http5xx,
            _ => RouteErrorKind::Other,
        };
        Self {
            kind,
            http_status: if matches!(status, 100..=599) {
                Some(status)
            } else {
                None
            },
        }
    }
}

fn classify_reqwest_error(error: &reqwest::Error) -> RouteError {
    if error.is_timeout() {
        RouteError::new(RouteErrorKind::Timeout)
    } else if let Some(status) = error.status() {
        RouteError::http(status.as_u16())
    } else if error.is_connect() {
        RouteError::new(RouteErrorKind::Connect)
    } else if error.is_decode() {
        RouteError::new(RouteErrorKind::Parse)
    } else {
        RouteError::new(RouteErrorKind::Other)
    }
}

/// Extract a sanitized error kind and optional HTTP status from an error chain.
/// Never reads error message text so secrets, URLs, prompts, and bodies cannot leak.
pub fn classify_error(error: &anyhow::Error) -> (RouteErrorKind, Option<u16>) {
    for cause in error.chain() {
        if let Some(route_err) = cause.downcast_ref::<RouteError>() {
            let status = route_err
                .http_status
                .filter(|code| (100..=599).contains(code));
            return (route_err.kind, status);
        }
        if let Some(req_err) = cause.downcast_ref::<reqwest::Error>() {
            let classified = classify_reqwest_error(req_err);
            return (classified.kind, classified.http_status);
        }
        if cause
            .downcast_ref::<tokio::time::error::Elapsed>()
            .is_some()
        {
            return (RouteErrorKind::Timeout, None);
        }
        if cause.downcast_ref::<serde_json::Error>().is_some() {
            return (RouteErrorKind::Parse, None);
        }
        if let Some(io_err) = cause.downcast_ref::<std::io::Error>() {
            match io_err.kind() {
                std::io::ErrorKind::TimedOut => return (RouteErrorKind::Timeout, None),
                std::io::ErrorKind::ConnectionRefused
                | std::io::ErrorKind::ConnectionReset
                | std::io::ErrorKind::ConnectionAborted
                | std::io::ErrorKind::NotConnected => return (RouteErrorKind::Connect, None),
                _ => {}
            }
        }
    }
    (RouteErrorKind::Other, None)
}

#[derive(Clone)]
pub struct SkillRouter {
    pub provider: Arc<dyn DecisionProvider>,
    pub mode: Mode,
    pub timeout: Duration,
    pub threshold: f64,
}

impl SkillRouter {
    pub fn new(provider: Arc<dyn DecisionProvider>, mode: Mode) -> Self {
        Self {
            provider,
            mode,
            timeout: Duration::from_millis(500),
            threshold: 0.8,
        }
    }

    async fn select(
        &self,
        context: &str,
        candidates: &[Candidate],
        budget: Duration,
        span: &tracing::Span,
    ) -> Option<u32> {
        let outcome = |reason: &'static str| {
            span.record("molecule.outcome", reason);
            None
        };
        if candidates.is_empty()
            || candidates.len() > 64
            || context.len() > 8192
            || candidates
                .iter()
                .any(|c| c.name.len() > 128 || c.description.len() > 1024)
            || !(0.0..=1.0).contains(&self.threshold)
        {
            return outcome("invalid");
        }
        let scores = match tokio::time::timeout(
            budget.min(self.timeout),
            self.provider.score(context, candidates),
        )
        .await
        {
            Err(_) => {
                span.record(
                    "molecule.skill.error_kind",
                    RouteErrorKind::Timeout.as_str(),
                );
                return outcome("timeout");
            }
            Ok(Err(error)) => {
                let (kind, status) = classify_error(&error);
                span.record("molecule.skill.error_kind", kind.as_str());
                if let Some(code) = status {
                    span.record("molecule.skill.http_status", u64::from(code));
                }
                return outcome(if kind == RouteErrorKind::Timeout {
                    "timeout"
                } else {
                    "error"
                });
            }
            Ok(Ok(scores)) => scores,
        };
        if let Some(tokens) = scores.input_tokens {
            span.record("gen_ai.usage.input_tokens", tokens);
        }
        let p = scores.probabilities;
        if p.len() != candidates.len() || p.iter().any(|v| !(0.0..=1.0).contains(v)) {
            span.record("molecule.skill.error_kind", RouteErrorKind::Parse.as_str());
            return outcome("invalid");
        }
        let (index, score) = p.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
        span.record("molecule.skill.confidence", *score);
        if *score < self.threshold || p.iter().filter(|v| *v == score).count() > 1 {
            return outcome("abstain");
        }
        span.record("molecule.skill.index", index as u64);
        let id = Sha256::digest(candidates[index].name.as_bytes());
        span.record("molecule.skill.id", format!("{id:x}"));
        if self.mode == Mode::Shadow {
            return outcome("shadow");
        }
        span.record("molecule.outcome", "selected");
        Some(index as u32)
    }
}

impl wit::Host for Arc<RunState> {
    async fn enabled(&mut self) -> bool {
        self.skill_router.is_some()
    }

    async fn select(
        &mut self,
        context: String,
        candidates: Vec<Candidate>,
        step: u32,
    ) -> Option<u32> {
        let router = self.skill_router.as_ref()?;
        let budget = self
            .deadline_at
            .checked_duration_since(std::time::Instant::now())?;
        if budget <= router.timeout {
            return None;
        }
        let span = tracing::info_span!("molecule.skill.route",
            molecule.agent.path=%self.event_path,
            gen_ai.request.model=router.provider.model(),
            molecule.skill.step=step,
            molecule.skill_count=candidates.len(),
            molecule.skill.index=tracing::field::Empty,
            molecule.skill.id=tracing::field::Empty,
            molecule.skill.confidence=tracing::field::Empty,
            gen_ai.usage.input_tokens=tracing::field::Empty,
            molecule.skill.error_kind=tracing::field::Empty,
            molecule.skill.http_status=tracing::field::Empty,
            molecule.outcome=tracing::field::Empty);
        router
            .select(&context, &candidates, budget, &span)
            .instrument(span.clone())
            .await
    }
}

/// LiteLLM's native decisions endpoint. Credentials stay on the host.
pub struct GeminiDecision {
    client: reqwest::Client,
    endpoint: url::Url,
    key: reqwest::header::HeaderValue,
}

impl GeminiDecision {
    pub fn new(endpoint: &str, key: &str) -> Result<Self> {
        let endpoint = url::Url::parse(endpoint)?;
        ensure!(
            endpoint.scheme() == "https"
                && endpoint.username().is_empty()
                && endpoint.password().is_none()
                && endpoint.query().is_none()
                && endpoint.fragment().is_none()
                && !key.trim().is_empty(),
            "expected an HTTPS decisions URL and a nonempty key"
        );
        let mut header = reqwest::header::HeaderValue::from_str(&format!("Bearer {key}"))
            .map_err(|_| anyhow::anyhow!("invalid decisions key"))?;
        header.set_sensitive(true);
        Ok(Self {
            client: reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .build()?,
            endpoint,
            key: header,
        })
    }
}

#[async_trait::async_trait]
impl DecisionProvider for GeminiDecision {
    fn model(&self) -> &str {
        "gemini/gemini-decision-2"
    }

    async fn score(&self, context: &str, candidates: &[Candidate]) -> Result<Scores> {
        let mut input = format!("Task: {context}\nSkills:\n");
        let questions: Vec<_> = candidates
            .iter()
            .enumerate()
            .map(|(i, skill)| {
                input.push_str(&format!("S{i} {}: {}\n", skill.name, skill.description));
                let instructions = format!(
                    "Would loading skill S{i} materially improve the next action for this task? \
                     Require a concrete use for its procedure, not just a topic match."
                );
                json!({"type":"predicate","name":format!("s{i}"),"instructions":instructions})
            })
            .collect();
        let payload = json!({"model":self.model(),"input":input,"questions":questions});
        let mut response = self
            .client
            .post(self.endpoint.clone())
            .header(reqwest::header::AUTHORIZATION, self.key.clone())
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(payload.to_string())
            .send()
            .await
            .map_err(|error| classify_reqwest_error(&error))?;
        let status = response.status();
        if !status.is_success() {
            return Err(RouteError::http(status.as_u16()).into());
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|error| classify_reqwest_error(&error))?
        {
            if bytes.len() + chunk.len() > 65536 {
                return Err(RouteError::new(RouteErrorKind::Parse).into());
            }
            bytes.extend_from_slice(&chunk);
        }
        let data: Value =
            serde_json::from_slice(&bytes).map_err(|_| RouteError::new(RouteErrorKind::Parse))?;
        parse_scores(data, candidates.len())
    }
}

fn parse_scores(data: Value, n: usize) -> Result<Scores> {
    let answers = data["answers"]
        .as_array()
        .ok_or_else(|| RouteError::new(RouteErrorKind::Parse))?;
    if answers.len() != n {
        return Err(RouteError::new(RouteErrorKind::Parse).into());
    }
    let mut probabilities = Vec::with_capacity(n);
    for i in 0..n {
        let name = format!("s{i}");
        let probability = answers
            .iter()
            .find(|a| a["name"] == name && a["type"] == "predicate")
            .and_then(|a| a["probability"].as_f64())
            .ok_or_else(|| RouteError::new(RouteErrorKind::Parse))?;
        probabilities.push(probability);
    }
    Ok(Scores {
        probabilities,
        input_tokens: data["usage"]["input_tokens"].as_u64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Mock(Vec<f64>);

    #[async_trait::async_trait]
    impl DecisionProvider for Mock {
        fn model(&self) -> &str {
            "fixture"
        }
        async fn score(&self, _: &str, _: &[Candidate]) -> Result<Scores> {
            if self.0.is_empty() {
                std::future::pending::<()>().await;
            }
            Ok(Scores {
                probabilities: self.0.clone(),
                input_tokens: Some(42),
            })
        }
    }

    #[tokio::test]
    async fn gate_handles_shadow_timeout_ambiguity_and_invalid_scores() {
        for (mode, scores, expected) in [
            (Mode::Activate, vec![0.2, 0.95], Some(1)),
            (Mode::Shadow, vec![0.2, 0.95], None),
            (Mode::Activate, vec![0.2, 0.4], None),
            (Mode::Activate, vec![0.9, 0.9], None),
            (Mode::Activate, vec![0.9, f64::NAN], None),
            (Mode::Activate, vec![0.99], None),
            (Mode::Activate, vec![], None),
        ] {
            let router = SkillRouter::new(Arc::new(Mock(scores)), mode);
            let candidates = ["a", "b"].map(|name| Candidate {
                name: name.into(),
                description: "fixture".into(),
            });
            let got = router
                .select(
                    "task",
                    &candidates,
                    Duration::from_millis(10),
                    &tracing::Span::none(),
                )
                .await;
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn parse_by_name_and_reject_duplicate_answers() {
        let a = json!({"type":"predicate","name":"s0","probability":0.1});
        let b = json!({"type":"predicate","name":"s1","probability":0.9});
        let result = parse_scores(json!({"answers":[b,a],"usage":{"input_tokens":23}}), 2).unwrap();
        assert_eq!(result.probabilities, vec![0.1, 0.9]);
        assert_eq!(result.input_tokens, Some(23));
        let err = parse_scores(json!({"answers":[a,a]}), 2).err().unwrap();
        assert_eq!(classify_error(&err), (RouteErrorKind::Parse, None));
    }

    #[test]
    fn classify_error_maps_sanitized_causes_without_reading_messages() {
        assert_eq!(
            classify_error(&RouteError::http(429).into()),
            (RouteErrorKind::Http4xx, Some(429))
        );
        assert_eq!(
            classify_error(&RouteError::http(503).into()),
            (RouteErrorKind::Http5xx, Some(503))
        );
        assert_eq!(
            classify_error(&RouteError::http(302).into()),
            (RouteErrorKind::Other, Some(302))
        );
        assert_eq!(
            classify_error(&RouteError::http(999).into()),
            (RouteErrorKind::Other, None)
        );
        assert_eq!(
            classify_error(&RouteError::new(RouteErrorKind::InvalidIndex).into()),
            (RouteErrorKind::InvalidIndex, None)
        );
        assert_eq!(
            classify_error(&RouteError::new(RouteErrorKind::Budget).into()),
            (RouteErrorKind::Budget, None)
        );
        let json_err: anyhow::Error = serde_json::from_str::<Value>("{bad").unwrap_err().into();
        assert_eq!(classify_error(&json_err), (RouteErrorKind::Parse, None));
        let timeout_io: anyhow::Error =
            std::io::Error::new(std::io::ErrorKind::TimedOut, "secret-token").into();
        assert_eq!(classify_error(&timeout_io), (RouteErrorKind::Timeout, None));
        let refused_io: anyhow::Error =
            std::io::Error::new(std::io::ErrorKind::ConnectionRefused, "secret-url").into();
        assert_eq!(classify_error(&refused_io), (RouteErrorKind::Connect, None));
        let wrapped = anyhow::Error::from(RouteError::http(502))
            .context("Bearer sk-secret raw-response-body");
        assert_eq!(
            classify_error(&wrapped),
            (RouteErrorKind::Http5xx, Some(502))
        );
        assert_eq!(
            classify_error(&anyhow::anyhow!("timeout 502 secret-body")),
            (RouteErrorKind::Other, None)
        );
    }

    #[tokio::test]
    async fn select_records_sanitized_error_fields_and_classifies_provider_timeouts() {
        use std::collections::BTreeMap;
        use std::sync::Mutex;
        use tracing::{
            Subscriber,
            field::{Field, Visit},
            span::{Attributes, Id, Record},
        };
        use tracing_subscriber::{
            Layer, layer::Context, layer::SubscriberExt, registry::LookupSpan,
        };

        #[derive(Clone, Default)]
        struct Capture(Arc<Mutex<BTreeMap<String, String>>>);

        struct Visitor<'a>(&'a mut BTreeMap<String, String>);
        impl Visit for Visitor<'_> {
            fn record_str(&mut self, field: &Field, value: &str) {
                self.0.insert(field.name().into(), value.into());
            }
            fn record_u64(&mut self, field: &Field, value: u64) {
                self.0.insert(field.name().into(), value.to_string());
            }
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                self.0.insert(field.name().into(), format!("{value:?}"));
            }
        }
        impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for Capture {
            fn on_new_span(&self, attrs: &Attributes<'_>, _: &Id, _: Context<'_, S>) {
                let mut map = self.0.lock().unwrap();
                attrs.record(&mut Visitor(&mut map));
            }
            fn on_record(&self, _: &Id, values: &Record<'_>, _: Context<'_, S>) {
                let mut map = self.0.lock().unwrap();
                values.record(&mut Visitor(&mut map));
            }
        }

        struct Failing(fn() -> anyhow::Error);
        #[async_trait::async_trait]
        impl DecisionProvider for Failing {
            fn model(&self) -> &str {
                "fixture"
            }
            async fn score(&self, _: &str, _: &[Candidate]) -> Result<Scores> {
                Err((self.0)())
            }
        }

        let candidates = [Candidate {
            name: "a".into(),
            description: "fixture".into(),
        }];
        for (make_err, expected_outcome, expected_kind, expected_status) in [
            (
                (|| anyhow::Error::from(RouteError::http(502)).context("Bearer secret-body"))
                    as fn() -> anyhow::Error,
                "error",
                "http_5xx",
                Some("502"),
            ),
            (
                (|| anyhow::Error::from(RouteError::http(429)).context("secret-prompt")),
                "error",
                "http_4xx",
                Some("429"),
            ),
            (
                (|| anyhow::Error::from(RouteError::new(RouteErrorKind::Timeout))),
                "timeout",
                "timeout",
                None,
            ),
            (
                (|| anyhow::Error::from(RouteError::new(RouteErrorKind::Connect))),
                "error",
                "connect",
                None,
            ),
            (
                (|| anyhow::Error::from(RouteError::new(RouteErrorKind::InvalidIndex))),
                "error",
                "invalid_index",
                None,
            ),
            (
                (|| anyhow::Error::from(RouteError::new(RouteErrorKind::Budget))),
                "error",
                "budget",
                None,
            ),
            (
                (|| anyhow::anyhow!("Bearer secret-token raw-body")),
                "error",
                "other",
                None,
            ),
        ] {
            let capture = Capture::default();
            let subscriber = tracing_subscriber::registry().with(capture.clone());
            let span = tracing::subscriber::with_default(subscriber, || {
                tracing::info_span!(
                    "molecule.skill.route",
                    molecule.skill.error_kind = tracing::field::Empty,
                    molecule.skill.http_status = tracing::field::Empty,
                    molecule.outcome = tracing::field::Empty,
                )
            });
            let router = SkillRouter::new(Arc::new(Failing(make_err)), Mode::Activate);
            let got = router
                .select("task", &candidates, Duration::from_secs(1), &span)
                .await;
            assert_eq!(got, None);
            let fields = capture.0.lock().unwrap();
            assert_eq!(
                fields.get("molecule.outcome").map(String::as_str),
                Some(expected_outcome)
            );
            assert_eq!(
                fields.get("molecule.skill.error_kind").map(String::as_str),
                Some(expected_kind)
            );
            assert_eq!(
                fields.get("molecule.skill.http_status").map(String::as_str),
                expected_status
            );
            let joined = format!("{fields:?}");
            assert!(!joined.contains("secret"));
            assert!(!joined.contains("Bearer"));
        }

        // Also cover outer timeout and malformed probability vector paths.
        for (scores, expected_outcome, expected_kind) in [
            (vec![], "timeout", "timeout"),
            (vec![0.9, f64::NAN], "invalid", "parse"),
        ] {
            let capture = Capture::default();
            let subscriber = tracing_subscriber::registry().with(capture.clone());
            let span = tracing::subscriber::with_default(subscriber, || {
                tracing::info_span!(
                    "molecule.skill.route",
                    molecule.skill.error_kind = tracing::field::Empty,
                    molecule.skill.http_status = tracing::field::Empty,
                    molecule.outcome = tracing::field::Empty,
                )
            });
            let router = SkillRouter::new(Arc::new(Mock(scores)), Mode::Activate);
            let got = router
                .select(
                    "task",
                    &[
                        Candidate {
                            name: "a".into(),
                            description: "fixture".into(),
                        },
                        Candidate {
                            name: "b".into(),
                            description: "fixture".into(),
                        },
                    ],
                    Duration::from_millis(10),
                    &span,
                )
                .await;
            assert_eq!(got, None);
            let fields = capture.0.lock().unwrap();
            assert_eq!(
                fields.get("molecule.outcome").map(String::as_str),
                Some(expected_outcome)
            );
            assert_eq!(
                fields.get("molecule.skill.error_kind").map(String::as_str),
                Some(expected_kind)
            );
            assert!(!fields.contains_key("molecule.skill.http_status"));
        }
    }
}
