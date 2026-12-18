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
            Err(_) => return outcome("timeout"),
            Ok(Err(_)) => return outcome("error"),
            Ok(Ok(scores)) => scores,
        };
        if let Some(tokens) = scores.input_tokens {
            span.record("gen_ai.usage.input_tokens", tokens);
        }
        let p = scores.probabilities;
        if p.len() != candidates.len() || p.iter().any(|v| !(0.0..=1.0).contains(v)) {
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
            .await?
            .error_for_status()?;
        let mut bytes = Vec::new();
        while let Some(chunk) = response.chunk().await? {
            ensure!(
                bytes.len() + chunk.len() <= 65536,
                "oversized decision response"
            );
            bytes.extend_from_slice(&chunk);
        }
        parse_scores(serde_json::from_slice(&bytes)?, candidates.len())
    }
}

fn parse_scores(data: Value, n: usize) -> Result<Scores> {
    let answers = data["answers"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("missing answers"))?;
    ensure!(answers.len() == n, "incorrect answer count");
    let mut probabilities = Vec::with_capacity(n);
    for i in 0..n {
        let name = format!("s{i}");
        let probability = answers
            .iter()
            .find(|a| a["name"] == name && a["type"] == "predicate")
            .and_then(|a| a["probability"].as_f64())
            .ok_or_else(|| anyhow::anyhow!("missing predicate"))?;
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
        assert!(parse_scores(json!({"answers":[a,a]}), 2).is_err());
    }
}
