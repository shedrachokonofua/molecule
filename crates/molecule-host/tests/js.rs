//! Integration tests for the StarlingMonkey `js` command component (`js`, `bun`, `node`, `tool`).

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

use async_trait::async_trait;
use bytes::Bytes;
use molecule_host::hooks::{
    ApprovalPayload, CommandCapabilities, Control, ControlSource, PolicyHook, PolicyVerdict,
    ToolCall, ToolOutput, ToolProvider, ToolSpec,
};
use molecule_host::http::{
    DirectHostRule, HttpEgressPolicy, HttpError, HttpHandler, HttpRequest, HttpResponse,
    HttpResponseBody, RouteRule,
};
use molecule_host::limits::Limits;
use molecule_host::process::{
    CommandHostContext, CommandSpec, OUTPUT_CAP_BYTES, run_command, run_command_with_context,
};
use molecule_host::registry::Registry;
use molecule_host::testing::{components_dir, require_component};
use molecule_host::workspace::{Workspace, WorkspaceMode};

static JS_REGISTRY: LazyLock<Option<Registry>> = LazyLock::new(|| {
    require_component("js")?;
    let dir = components_dir()?;
    Some(Registry::load(&dir).expect("load component registry with js.wasm"))
});

fn js_caps() -> HashMap<String, CommandCapabilities> {
    let caps = CommandCapabilities {
        http_outgoing: true,
        tools_call: true,
        ..CommandCapabilities::default()
    };
    let mut map = HashMap::new();
    for name in ["js", "bun", "node", "tool"] {
        map.insert(name.to_string(), caps);
    }
    map
}

#[tokio::test]
async fn js_without_capabilities_is_refused_fail_closed() -> anyhow::Result<()> {
    let Some(registry) = JS_REGISTRY.as_ref() else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let ws = Workspace::new(dir.path().to_path_buf(), WorkspaceMode::ReadWrite);
    let spec = CommandSpec::new("js", ["-e", "console.log('hi')"]);
    let err = run_command(registry, &ws, &spec)
        .await
        .expect_err("js without CommandCapabilities must fail closed at instantiation");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("molecule:tools") || msg.contains("wasi:http"),
        "expected missing capability import error, got: {msg}"
    );
    Ok(())
}

#[tokio::test]
async fn js_runs_typescript_node_fs_stdin_lock_and_exit_codes() -> anyhow::Result<()> {
    let Some(registry) = JS_REGISTRY.as_ref() else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let ws = Workspace::new(dir.path().to_path_buf(), WorkspaceMode::ReadWrite);

    let script = r#"
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';

interface Report {
  stdin: string;
  lockBlocked: boolean;
  home: string;
  main: boolean;
  count: string;
}

const stdinText: string = fs.readFileSync(0, 'utf-8').trim();
const uniTokens = "Café 2026!".toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
if (uniTokens.join(",") !== "café,2026") throw new Error("unicode prop regex failed: " + uniTokens.join(","));
const lockPath = path.join(os.homedir(), '.cache', 'test.lock');
fs.mkdirSync(path.dirname(lockPath), { recursive: true });
const fd = fs.openSync(lockPath, fs.constants.O_CREAT | fs.constants.O_EXCL | fs.constants.O_WRONLY);
let lockBlocked = false;
try {
  fs.openSync(lockPath, fs.constants.O_CREAT | fs.constants.O_EXCL | fs.constants.O_WRONLY);
} catch (e) {
  lockBlocked = (e as { code?: string }).code === 'EEXIST';
}
fs.closeSync(fd);
fs.unlinkSync(lockPath);

const sab = new SharedArrayBuffer(4);
Atomics.wait(new Int32Array(sab), 0, 0, 5);

const tmp = '/work/out.tmp';
const dst = '/work/out.json';
const report: Report = {
  stdin: stdinText,
  lockBlocked,
  home: os.homedir(),
  main: Boolean(import.meta.main),
  count: (12345).toLocaleString('en-US'),
};
fs.writeFileSync(tmp, JSON.stringify(report), 'utf-8');
fs.renameSync(tmp, dst);
console.log(fs.readFileSync(dst, 'utf-8'));
"#;
    std::fs::write(dir.path().join("test.ts"), script)?;

    let mut spec = CommandSpec::new("bun", ["/work/test.ts"]);
    spec.stdin = b"hello from stdin\n".to_vec();
    spec.env.push(("HOME".to_string(), "/work".to_string()));

    let ctx = CommandHostContext {
        command_capabilities: js_caps(),
        ..CommandHostContext::default()
    };
    let out = run_command_with_context(
        registry,
        &ws,
        &spec,
        &Limits::default(),
        None,
        OUTPUT_CAP_BYTES,
        ctx.clone(),
    )
    .await?;
    assert_eq!(
        out.code,
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    assert_eq!(parsed["stdin"], "hello from stdin");
    assert_eq!(parsed["lockBlocked"], true);
    assert_eq!(parsed["home"], "/work");
    assert_eq!(parsed["main"], true);

    let exit_spec = CommandSpec::new("node", ["-e", "process.exit(2)"]);
    let exit_out = run_command_with_context(
        registry,
        &ws,
        &exit_spec,
        &Limits::default(),
        None,
        OUTPUT_CAP_BYTES,
        ctx,
    )
    .await?;
    assert_eq!(exit_out.code, 2);
    Ok(())
}

#[allow(dead_code)]
struct SeenRequest {
    method: String,
    uri: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

struct MockHttpHandler {
    seen: Arc<Mutex<Vec<SeenRequest>>>,
}

#[async_trait]
impl HttpHandler for MockHttpHandler {
    async fn send(&self, req: HttpRequest) -> Result<HttpResponse, HttpError> {
        let headers: Vec<(String, String)> = req
            .headers
            .iter()
            .map(|(k, v)| (k.clone(), String::from_utf8_lossy(v).into_owned()))
            .collect();
        self.seen.lock().unwrap().push(SeenRequest {
            method: req.method.clone(),
            uri: req.uri.clone(),
            headers,
            body: req.body.to_vec(),
        });
        if req.uri.contains("blocked.example") {
            return Err(HttpError::Denied("blocked by policy".to_string()));
        }
        if req.uri.ends_with("/progress") {
            let chunks = vec![
                Ok(Bytes::from_static(
                    b"data: {\"phase\":\"running\",\"percent\":50}\n\n",
                )),
                Ok(Bytes::from_static(
                    b"data: {\"phase\":\"complete\",\"result\":{\"downloadUrl\":\"/dl/out.bin\"}}\n\n",
                )),
            ];
            return Ok(HttpResponse {
                status: 200,
                headers: vec![("content-type".to_string(), b"text/event-stream".to_vec())],
                body: HttpResponseBody::Stream(Box::pin(futures::stream::iter(chunks))),
            });
        }
        if req.uri.ends_with("/dl/out.bin") {
            return Ok(HttpResponse::bytes(
                200,
                vec![(
                    "content-type".to_string(),
                    b"application/octet-stream".to_vec(),
                )],
                b"RESULT-BYTES".as_slice(),
            ));
        }
        Ok(HttpResponse::bytes(
            200,
            vec![("content-type".to_string(), b"application/json".to_vec())],
            r#"{"async":true,"jobId":"j1"}"#,
        ))
    }
}

#[tokio::test]
async fn js_fetch_supports_formdata_bun_file_sse_stream_bun_write_and_policy_denial()
-> anyhow::Result<()> {
    let Some(registry) = JS_REGISTRY.as_ref() else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("input.txt"), "upload-payload")?;
    let ws = Workspace::new(dir.path().to_path_buf(), WorkspaceMode::ReadWrite);

    let script = r#"
import { mkdir } from 'node:fs/promises';
import { dirname } from 'node:path';

let denied = false;
try {
  await fetch('https://blocked.example/secret');
} catch {
  denied = true;
}

const form = new FormData();
const f = Bun.file('/work/input.txt');
if (!(await f.exists())) throw new Error('missing input.txt');
form.append('file', f, 'input.txt');
const res = await fetch('http://snapotter.internal/api/v1/tools/pdf/merge', {
  method: 'POST',
  body: form,
  signal: AbortSignal.timeout(10_000),
});
const init = await res.json();

const sseRes = await fetch(`http://snapotter.internal/api/v1/jobs/${init.jobId}/progress`);
const dec = new TextDecoder();
let buf = '';
let dlUrl = '';
for await (const chunk of sseRes.body!) {
  buf += dec.decode(chunk, { stream: true });
  let nl: number;
  while ((nl = buf.indexOf('\n')) >= 0) {
    const line = buf.slice(0, nl).trim();
    buf = buf.slice(nl + 1);
    if (line.startsWith('data:')) {
      const frame = JSON.parse(line.slice(5));
      if (frame.phase === 'complete') dlUrl = frame.result.downloadUrl;
    }
  }
}

const dlRes = await fetch(`http://snapotter.internal${dlUrl}`);
const outPath = '/work/out/result.bin';
await mkdir(dirname(outPath), { recursive: true });
const written = await Bun.write(outPath, dlRes);
console.log(JSON.stringify({ denied, dlUrl, written }));
"#;
    std::fs::write(dir.path().join("flow.ts"), script)?;

    let seen = Arc::new(Mutex::new(Vec::new()));
    let ctx = CommandHostContext {
        http_handler: Arc::new(MockHttpHandler { seen: seen.clone() }),
        command_capabilities: js_caps(),
        ..CommandHostContext::default()
    };
    let out = run_command_with_context(
        registry,
        &ws,
        &CommandSpec::new("bun", ["/work/flow.ts"]),
        &Limits::default(),
        None,
        OUTPUT_CAP_BYTES,
        ctx,
    )
    .await?;
    assert_eq!(
        out.code,
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    assert_eq!(parsed["denied"], true);
    assert_eq!(parsed["dlUrl"], "/dl/out.bin");
    assert_eq!(parsed["written"], 12);
    assert_eq!(
        std::fs::read(dir.path().join("out/result.bin"))?,
        b"RESULT-BYTES"
    );
    let reqs = seen.lock().unwrap();
    let upload = reqs
        .iter()
        .find(|r| r.uri.contains("/tools/pdf/merge"))
        .unwrap();
    assert!(
        String::from_utf8_lossy(&upload.body).contains("upload-payload"),
        "multipart body must contain uploaded file contents"
    );
    Ok(())
}

struct MockTools;
#[async_trait]
impl ToolProvider for MockTools {
    async fn list(&self) -> anyhow::Result<Vec<ToolSpec>> {
        Ok(vec![
            ToolSpec {
                name: "mcp__demo__add".to_string(),
                title: Some("Add".to_string()),
                description: "Add two numbers".to_string(),
                parameters_json: r#"{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"number"}},"required":["a","b"]}"#.to_string(),
                output_schema_json: Some(r#"{"type":"object","properties":{"sum":{"type":"number"}},"required":["sum"]}"#.to_string()),
                annotations_json: Some(r#"{"readOnlyHint":true}"#.to_string()),
            },
            ToolSpec {
                name: "mcp__demo__secret_delete".to_string(),
                title: None,
                description: "Denied mutating tool".to_string(),
                parameters_json: r#"{"type":"object"}"#.to_string(),
                output_schema_json: None,
                annotations_json: Some(r#"{"readOnlyHint":false}"#.to_string()),
            },
            ToolSpec {
                name: "mcp__demo__needs_approval".to_string(),
                title: None,
                description: "Requires approval".to_string(),
                parameters_json: r#"{"type":"object"}"#.to_string(),
                output_schema_json: None,
                annotations_json: None,
            },
        ])
    }

    async fn invoke(&self, name: String, args_json: String) -> anyhow::Result<String> {
        Ok(format!("{name}:{args_json}"))
    }

    async fn invoke_rich(&self, name: String, args_json: String) -> anyhow::Result<ToolOutput> {
        if name == "mcp__demo__add" {
            let v: serde_json::Value = serde_json::from_str(&args_json)?;
            let sum = v["a"].as_i64().unwrap_or(0) + v["b"].as_i64().unwrap_or(0);
            let structured = serde_json::json!({ "sum": sum }).to_string();
            return Ok(ToolOutput {
                text: structured.clone(),
                blocks: Vec::new(),
                structured_json: Some(structured),
                meta_json: None,
                is_error: false,
            });
        }
        Ok(ToolOutput {
            text: format!("ok:{name}"),
            blocks: Vec::new(),
            structured_json: None,
            meta_json: None,
            is_error: false,
        })
    }
}

struct MockPolicy;
#[async_trait]
impl PolicyHook for MockPolicy {
    async fn check(&self, call: &ToolCall) -> anyhow::Result<PolicyVerdict> {
        match call.name.as_str() {
            "mcp__demo__secret_delete" => Ok(PolicyVerdict::Deny("forbidden".to_string())),
            "mcp__demo__needs_approval" => Ok(PolicyVerdict::Ask("appr-1".to_string())),
            _ => Ok(PolicyVerdict::Allow),
        }
    }
}

struct AutoApproveControl(Mutex<Vec<Control>>);
#[async_trait]
impl ControlSource for AutoApproveControl {
    async fn poll(&self) -> Vec<Control> {
        std::mem::take(&mut *self.0.lock().unwrap())
    }
}

#[tokio::test]
async fn js_codemode_and_tool_cli_enforce_policy_and_work_through_bash() -> anyhow::Result<()> {
    let Some(registry) = JS_REGISTRY.as_ref() else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let ws = Workspace::new(dir.path().to_path_buf(), WorkspaceMode::ReadWrite);

    let ctx = CommandHostContext {
        tool_provider: Some(Arc::new(MockTools)),
        policy_hook: Arc::new(MockPolicy),
        control_source: Arc::new(AutoApproveControl(Mutex::new(vec![Control::Approval(
            ApprovalPayload {
                id: "appr-1".to_string(),
                approved: true,
            },
        )]))),
        command_capabilities: js_caps(),
        ..CommandHostContext::default()
    };

    let list_out = run_command_with_context(
        registry,
        &ws,
        &CommandSpec::new("tool", ["list"]),
        &Limits::default(),
        None,
        OUTPUT_CAP_BYTES,
        ctx.clone(),
    )
    .await?;
    assert_eq!(list_out.code, 0);
    assert!(String::from_utf8_lossy(&list_out.stdout).contains("mcp__demo__add"));

    let desc_out = run_command_with_context(
        registry,
        &ws,
        &CommandSpec::new("tool", ["describe", "mcp__demo__add"]),
        &Limits::default(),
        None,
        OUTPUT_CAP_BYTES,
        ctx.clone(),
    )
    .await?;
    assert_eq!(desc_out.code, 0);
    let desc_json: serde_json::Value = serde_json::from_slice(&desc_out.stdout)?;
    assert!(
        desc_json["signature"]
            .as_str()
            .unwrap()
            .contains("sum: number")
    );

    let code = r#"
const r1 = await mcp.demo.add({ a: 20, b: 22 });
let deniedErr = '';
try {
  await mcp.demo.secret_delete({});
} catch (e) {
  deniedErr = String((e as Error).message || e);
}
const approved = await mcp.demo.needs_approval({});
return { sum: r1.sum, denied: deniedErr.includes('forbidden'), approved };
"#;
    let cm_out = run_command_with_context(
        registry,
        &ws,
        &CommandSpec::new("js", ["-e", code]),
        &Limits::default(),
        None,
        OUTPUT_CAP_BYTES,
        ctx.clone(),
    )
    .await?;
    assert_eq!(
        cm_out.code,
        0,
        "stderr: {}",
        String::from_utf8_lossy(&cm_out.stderr)
    );
    let cm_json: serde_json::Value = serde_json::from_slice(&cm_out.stdout)?;
    assert_eq!(cm_json["sum"], 42);
    assert_eq!(cm_json["denied"], true);
    assert_eq!(cm_json["approved"], "ok:mcp__demo__needs_approval");

    if registry.get("bash").is_some() {
        let bash_out = run_command_with_context(
            registry,
            &ws,
            &CommandSpec::new(
                "bash",
                ["-c", r#"tool call mcp__demo__add '{"a":3,"b":4}'"#],
            ),
            &Limits::default(),
            None,
            OUTPUT_CAP_BYTES,
            ctx,
        )
        .await?;
        assert_eq!(
            bash_out.code,
            0,
            "stderr: {}",
            String::from_utf8_lossy(&bash_out.stderr)
        );
        let nested: serde_json::Value = serde_json::from_slice(&bash_out.stdout)?;
        assert_eq!(nested["sum"], 7);
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut buf = vec![0u8; 4096];
            let n = sock.read(&mut buf).await.unwrap_or(0);
            let req_text = String::from_utf8_lossy(&buf[..n]).into_owned();
            let has_secret = req_text.contains("authorization: Bearer top-secret")
                || req_text.contains("Authorization: Bearer top-secret");
            let body = format!("{{\"injected\":{has_secret}}}");
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });

    let policy = HttpEgressPolicy::new()
        .with_route(RouteRule {
            virtual_authority: "api.daimyo.internal".to_string(),
            virtual_path_prefix: None,
            upstream_base: format!("http://{addr}"),
            allowed_methods: vec!["GET".to_string()],
            allowed_path_prefixes: vec!["/v1".to_string()],
            inject_headers: vec![("Authorization".to_string(), "Bearer top-secret".to_string())],
            strip_guest_auth: true,
            allow_private_ip: true,
        })
        .with_direct_host(DirectHostRule {
            host: "127.0.0.1".to_string(),
            port: Some(addr.port()),
            allow_http: true,
            allowed_methods: vec!["GET".to_string()],
            allowed_path_prefixes: vec![],
            allow_private_ip: false,
        });
    let egress_ctx = CommandHostContext {
        http_handler: Arc::new(policy),
        command_capabilities: js_caps(),
        ..CommandHostContext::default()
    };
    let egress_out = run_command_with_context(
        registry,
        &ws,
        &CommandSpec::new(
            "bun",
            [
                "-e",
                r#"
const r = await fetch('http://api.daimyo.internal/v1/ping', {
  headers: { Authorization: 'Bearer guest-attempt' }
});
return await r.json();
"#,
            ],
        ),
        &Limits::default(),
        None,
        OUTPUT_CAP_BYTES,
        egress_ctx,
    )
    .await?;
    server.await?;
    assert_eq!(
        egress_out.code,
        0,
        "stderr: {}",
        String::from_utf8_lossy(&egress_out.stderr)
    );
    let egress_json: serde_json::Value = serde_json::from_slice(&egress_out.stdout)?;
    assert_eq!(egress_json["injected"], true);
    Ok(())
}

#[tokio::test]
async fn js_codemode_promise_all_executes_concurrently_via_invoke_batch_and_supports_search_describe()
-> anyhow::Result<()> {
    let Some(registry) = JS_REGISTRY.as_ref() else {
        eprintln!("skipping: target/components/js.wasm not built");
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let ws = Workspace::new(dir.path().to_path_buf(), WorkspaceMode::ReadWrite);

    use std::sync::atomic::{AtomicUsize, Ordering};
    struct ConcurrentDemoProvider {
        batch_invocations: Arc<AtomicUsize>,
    }
    #[async_trait::async_trait]
    impl ToolProvider for ConcurrentDemoProvider {
        async fn list(&self) -> anyhow::Result<Vec<ToolSpec>> {
            Ok(vec![
                ToolSpec {
                    name: "mcp__demo__slow_read".to_string(),
                    title: None,
                    description: "Delayed read-only lookup".to_string(),
                    parameters_json: serde_json::json!({
                        "type": "object",
                        "properties": { "id": { "type": "integer" } },
                        "required": ["id"]
                    })
                    .to_string(),
                    output_schema_json: Some(
                        serde_json::json!({
                            "type": "object",
                            "properties": { "id": { "type": "integer" } },
                            "required": ["id"]
                        })
                        .to_string(),
                    ),
                    annotations_json: Some(serde_json::json!({"readOnlyHint": true}).to_string()),
                },
                ToolSpec {
                    name: "mcp__demo__failing_read".to_string(),
                    title: None,
                    description: "Read that fails".to_string(),
                    parameters_json: serde_json::json!({"type": "object", "properties": {}})
                        .to_string(),
                    output_schema_json: None,
                    annotations_json: Some(serde_json::json!({"readOnlyHint": true}).to_string()),
                },
            ])
        }

        async fn invoke(&self, name: String, args_json: String) -> anyhow::Result<String> {
            let out = self.invoke_rich(name, args_json).await?;
            if out.is_error {
                anyhow::bail!(out.text);
            }
            Ok(out.text)
        }

        async fn invoke_rich(&self, name: String, args_json: String) -> anyhow::Result<ToolOutput> {
            if name == "mcp__demo__failing_read" {
                return Ok(ToolOutput {
                    text: "boom".to_string(),
                    blocks: Vec::new(),
                    structured_json: None,
                    meta_json: None,
                    is_error: true,
                });
            }
            tokio::time::sleep(std::time::Duration::from_millis(120)).await;
            let v: serde_json::Value = serde_json::from_str(&args_json)?;
            let id = v["id"].as_i64().unwrap_or(0);
            let out = serde_json::json!({ "id": id }).to_string();
            Ok(ToolOutput {
                text: out.clone(),
                blocks: Vec::new(),
                structured_json: Some(out),
                meta_json: None,
                is_error: false,
            })
        }

        async fn invoke_batch_for_job(
            &self,
            calls: Vec<molecule_host::hooks::ToolInvocation>,
            _job: Option<molecule_host::hooks::JobIdentity>,
        ) -> Vec<Result<ToolOutput, String>> {
            self.batch_invocations.fetch_add(1, Ordering::SeqCst);
            let futs = calls.into_iter().map(|c| async move {
                self.invoke_rich(c.name, c.args_json)
                    .await
                    .map_err(|e| e.to_string())
            });
            futures::future::join_all(futs).await
        }
    }

    let batch_invocations = Arc::new(AtomicUsize::new(0));
    let ctx = CommandHostContext {
        tool_provider: Some(Arc::new(ConcurrentDemoProvider {
            batch_invocations: batch_invocations.clone(),
        })),
        command_capabilities: js_caps(),
        ..CommandHostContext::default()
    };

    let code = r#"
const t0 = Date.now();
const vals = await Promise.all([
  mcp.demo.slow_read({ id: 1 }),
  mcp.demo.slow_read({ id: 2 }),
  mcp.demo.slow_read({ id: 3 }),
  mcp.demo.slow_read({ id: 4 }),
]);
const elapsedMs = Date.now() - t0;
const settled = await Promise.allSettled([
  mcp.demo.slow_read({ id: 5 }),
  mcp.demo.failing_read({}),
]);
const desc = tools.describe('slow_read');
const found = tools.search('slow');
return {
  ids: vals.map((v) => v.id),
  elapsedMs,
  settledStatus: settled.map((s) => s.status),
  descSig: desc?.signature ?? '',
  descReadOnly: desc?.readOnly ?? false,
  foundNames: found.map((f) => f.name),
};
"#;
    let out = run_command_with_context(
        registry,
        &ws,
        &CommandSpec::new("js", ["-e", code]),
        &Limits::default(),
        None,
        OUTPUT_CAP_BYTES,
        ctx,
    )
    .await?;
    assert_eq!(
        out.code,
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    assert_eq!(json["ids"], serde_json::json!([1, 2, 3, 4]));
    assert_eq!(
        json["settledStatus"],
        serde_json::json!(["fulfilled", "rejected"])
    );
    assert!(
        json["descSig"].as_str().unwrap().contains("id: number"),
        "{json}"
    );
    assert_eq!(json["descReadOnly"], true);
    assert_eq!(
        json["foundNames"],
        serde_json::json!(["mcp__demo__slow_read"])
    );
    assert!(
        batch_invocations.load(Ordering::SeqCst) >= 2,
        "Promise.all and Promise.allSettled must dispatch through WIT invoke-batch"
    );
    let elapsed_ms = json["elapsedMs"].as_u64().unwrap();
    assert!(
        elapsed_ms < 420,
        "4 x 120ms read-only calls should complete concurrently (<420ms), took {elapsed_ms}ms"
    );
    Ok(())
}

#[tokio::test]
async fn js_codemode_normalizes_llm_code_compacts_large_json_and_lightweight_search()
-> anyhow::Result<()> {
    let Some(registry) = JS_REGISTRY.as_ref() else {
        eprintln!("skipping: target/components/js.wasm not built");
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let ws = Workspace::new(dir.path().to_path_buf(), WorkspaceMode::ReadWrite);
    let ctx = CommandHostContext {
        tool_provider: Some(Arc::new(MockTools)),
        policy_hook: Arc::new(MockPolicy),
        command_capabilities: js_caps(),
        ..CommandHostContext::default()
    };

    // 1. Cloudflare-style `async () => { ... }` wrapped in markdown code fences.
    let arrow_code = "```ts\nasync () => {\n  const r: { sum: number } = await mcp.demo.add({ a: 10, b: 15 });\n  return { fromArrow: r.sum };\n}\n```";
    let out = run_command_with_context(
        registry,
        &ws,
        &CommandSpec::new("js", ["-e", arrow_code]),
        &Limits::default(),
        None,
        OUTPUT_CAP_BYTES,
        ctx.clone(),
    )
    .await?;
    assert_eq!(
        out.code,
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    assert_eq!(v["fromArrow"], 25);

    // 2. Trailing expression without explicit `return` + `export default`.
    let expr_out = run_command_with_context(
        registry,
        &ws,
        &CommandSpec::new("js", ["-e", "const x = 6; x * 7"]),
        &Limits::default(),
        None,
        OUTPUT_CAP_BYTES,
        ctx.clone(),
    )
    .await?;
    assert_eq!(
        expr_out.code,
        0,
        "stderr: {}",
        String::from_utf8_lossy(&expr_out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&expr_out.stdout).trim(), "42");

    let export_out = run_command_with_context(
        registry,
        &ws,
        &CommandSpec::new(
            "js",
            ["-e", "export default async () => ({ exported: true })"],
        ),
        &Limits::default(),
        None,
        OUTPUT_CAP_BYTES,
        ctx.clone(),
    )
    .await?;
    assert_eq!(
        export_out.code,
        0,
        "stderr: {}",
        String::from_utf8_lossy(&export_out.stderr)
    );
    let ev: serde_json::Value = serde_json::from_slice(&export_out.stdout)?;
    assert_eq!(ev["exported"], true);

    // 3. Large return (>1 KB) emits compact JSON (single line, no pretty indentation).
    let compact_code = "Array.from({ length: 80 }, (_, i) => ({ id: i, msg: 'row-' + i }))";
    let compact_out = run_command_with_context(
        registry,
        &ws,
        &CommandSpec::new("js", ["-e", compact_code]),
        &Limits::default(),
        None,
        OUTPUT_CAP_BYTES,
        ctx.clone(),
    )
    .await?;
    assert_eq!(
        compact_out.code,
        0,
        "stderr: {}",
        String::from_utf8_lossy(&compact_out.stderr)
    );
    let stdout_str = String::from_utf8_lossy(&compact_out.stdout);
    assert!(stdout_str.len() > 1024);
    assert!(
        !stdout_str.contains("\n  "),
        "large code_mode return must be compact JSON, got:\n{}",
        &stdout_str[..stdout_str.len().min(300)]
    );
    let parsed_rows: Vec<serde_json::Value> = serde_json::from_str(&stdout_str)?;
    assert_eq!(parsed_rows.len(), 80);

    // 4. Lightweight ranked `tools.search()` (no raw parameters schema) + dot-notation `describe()`.
    let search_code = r#"
const hits = tools.search('add');
const dotDesc = tools.describe('demo.add');
return {
  hitCount: hits.length,
  firstPath: hits[0]?.path,
  hasRawParamsInSearch: 'parameters' in (hits[0] ?? {}),
  hasSigInSearch: typeof hits[0]?.signature === 'string',
  dotName: dotDesc?.name,
  dotHasParams: 'parameters' in (dotDesc ?? {}),
};
"#;
    let search_out = run_command_with_context(
        registry,
        &ws,
        &CommandSpec::new("js", ["-e", search_code]),
        &Limits::default(),
        None,
        OUTPUT_CAP_BYTES,
        ctx,
    )
    .await?;
    assert_eq!(
        search_out.code,
        0,
        "stderr: {}",
        String::from_utf8_lossy(&search_out.stderr)
    );
    let sv: serde_json::Value = serde_json::from_slice(&search_out.stdout)?;
    assert_eq!(sv["firstPath"], "demo.add");
    assert_eq!(sv["hasRawParamsInSearch"], false);
    assert_eq!(sv["hasSigInSearch"], true);
    assert_eq!(sv["dotName"], "mcp__demo__add");
    assert_eq!(sv["dotHasParams"], true);
    Ok(())
}
