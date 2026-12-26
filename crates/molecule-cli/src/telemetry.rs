//! Opt-in, local span recording. No event bodies, tool payloads or prompts.
use serde_json::{Map, Value, json};
use std::{fs::File, io::Write, sync::Mutex, time::Instant};
use tracing::{
    Subscriber,
    field::{Field, Visit},
    span::{Attributes, Id, Record},
};
use tracing_subscriber::{
    layer::{Context, Layer, SubscriberExt},
    registry::LookupSpan,
};

struct Recorder {
    start: Instant,
    file: Mutex<File>,
}

struct SpanData {
    start_us: u64,
    fields: Map<String, Value>,
}

impl SpanData {
    fn put(&mut self, field: &Field, value: Value) {
        if matches!(
            field.name(),
            "gen_ai.operation.name"
                | "gen_ai.tool.name"
                | "gen_ai.tool.call.id"
                | "gen_ai.request.model"
                | "gen_ai.usage.input_tokens"
                | "gen_ai.usage.output_tokens"
                | "gen_ai.usage.cache_read.input_tokens"
                | "gen_ai.usage.cache_creation.input_tokens"
                | "molecule.mcp.traceparent"
                | "molecule.estimated_cost_usd"
                | "molecule.outcome"
                | "molecule.first_delta_ms"
                | "molecule.message_count"
                | "molecule.tool_count"
                | "molecule.agent.path"
                | "molecule.skill.revision"
                | "molecule.skill.activation"
                | "molecule.skill.step"
                | "molecule.skill.confidence"
                | "molecule.skill.index"
                | "molecule.skill.id"
                | "molecule.skill.error_kind"
                | "molecule.skill.http_status"
                | "otel.status_code"
                | "decision"
                | "action"
                | "revision"
                | "background"
                | "molecule.input_bytes"
                | "molecule.schema_bytes"
                | "molecule.skill_count"
                | "molecule.checkpoint_bytes"
        ) {
            self.fields.insert(field.name().into(), value);
        }
    }
}
impl Visit for SpanData {
    fn record_debug(&mut self, f: &Field, v: &dyn std::fmt::Debug) {
        self.put(f, json!(format!("{v:?}")));
    }
    fn record_u64(&mut self, f: &Field, v: u64) {
        self.put(f, json!(v));
    }
    fn record_str(&mut self, f: &Field, v: &str) {
        self.put(f, json!(v));
    }
    fn record_f64(&mut self, f: &Field, v: f64) {
        self.put(f, json!(v));
    }
    fn record_bool(&mut self, f: &Field, v: bool) {
        self.put(f, json!(v));
    }
}

impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for Recorder {
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        if !matches!(
            attrs.metadata().target(),
            "molecule_host::linker"
                | "molecule_host::routing"
                | "molecule_host::run"
                | "molecule_host::spawn"
                | "molecule_mcp::client"
        ) {
            return;
        }
        let mut data = SpanData {
            start_us: self.start.elapsed().as_micros() as u64,
            fields: Map::new(),
        };
        attrs.record(&mut data);
        if let Some(span) = ctx.span(id) {
            span.extensions_mut().insert(data);
        }
    }
    fn on_record(&self, id: &Id, values: &Record<'_>, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(id)
            && let Some(data) = span.extensions_mut().get_mut::<SpanData>()
        {
            values.record(data);
        }
    }
    fn on_close(&self, id: Id, ctx: Context<'_, S>) {
        let Some(span) = ctx.span(&id) else { return };
        let Some(data) = span.extensions_mut().remove::<SpanData>() else {
            return;
        };
        let duration_us = (self.start.elapsed().as_micros() as u64).saturating_sub(data.start_us);
        let parent = span.parent().map(|p| p.id().into_u64().to_string());
        let row = json!({"version":1,"id":id.into_u64().to_string(),"parent":parent,"name":span.name(),"start_us":data.start_us,"duration_us":duration_us,"fields":data.fields});
        if let Ok(mut file) = self.file.lock()
            && let Err(error) = writeln!(file, "{row}")
        {
            eprintln!("Molecule trace write failed ({})", error.kind());
        }
    }
}
pub fn install(path: std::ffi::OsString) -> anyhow::Result<()> {
    let file = File::create_new(path)?;
    let subscriber = tracing_subscriber::registry().with(Recorder {
        file: Mutex::new(file),
        start: Instant::now(),
    });
    tracing::subscriber::set_global_default(subscriber)?;
    Ok(())
}

#[test]
fn trace_contains_only_allowlisted_fields() {
    let mut file = tempfile::tempfile().unwrap();
    let recorder = Recorder {
        start: Instant::now(),
        file: Mutex::new(file.try_clone().unwrap()),
    };
    tracing::subscriber::with_default(tracing_subscriber::registry().with(recorder), || {
        let span = tracing::info_span!(target:"molecule_host::linker","gen_ai.model",prompt="private-example",molecule.outcome=tracing::field::Empty);
        span.record("molecule.outcome", "success");
    });
    use std::io::Seek;
    file.rewind().unwrap();
    let row: Value = serde_json::from_reader(file).unwrap();
    assert_eq!(row["fields"]["molecule.outcome"], "success");
    assert!(!row.to_string().contains("private-example"));
}
