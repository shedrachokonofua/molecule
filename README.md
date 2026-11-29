# Molecule

**High-density, capability-sandboxed WebAssembly AI agents.** Pack isolated coding, research, and MCP agents onto a single host in milliseconds — with an interactive REPL, bash shell, file tools, Python, TypeScript/JS, Git, subagents, background jobs, MCP `2026-07-28`, and JS/TS Code Mode, with zero containers, zero microVMs per run, and zero credentials in guest memory.

- **Built for density:** **1,000 concurrently active isolated agents in `561 MiB` total RSS** (`~0.39 MiB` marginal RAM per active agent, `1.4 s` to start all 1,000), sharing one compiled component registry per host and dropping to **0 RAM while idle** via serialized session hibernation.
- **Millisecond starts:** `2.39 ms` agent start, `0.31 ms` command spawn, `2.61 ms` subagent spawn (warm cache, release build).
- **Interactive CLI & REPL (`molecule chat` / `molecule run`):** `confirm` (`/c`), `yolo` (`/y`), and sandboxed `human` (`/u` & `!<cmd>`) modes, regex auto-approve rules, live token/cost metering, `--cost-limit` guardrails, structured JSON trajectories (`-o`), and `--json` NDJSON streaming.
- **Full MCP `2025-11-25` + `2026-07-28` (`molecule-mcp`):** Streamable HTTP, shared LRU tool & SHA-256 skill caches, `subscriptions/listen` invalidation, bounded per-server direct tools + on-demand discovery, Tasks polling, MRTR + interactive elicitation, Events, Skills, Resources, Prompts, multimodal `ContentBlock`s, `outputSchema`, and automatic FIFO write serialization.
- **Harness-side JS/TS Code Mode:** Execute model-written TypeScript inside StarlingMonkey SpiderMonkey (`js.wasm`) with typed `mcp.<server>.<tool>(args)` proxies routed back through host policy and `molecule-mcp`.
- **Capability-isolated by construction:** No raw sockets, no host exec, no host env vars, `cap-primitives` directory isolation (`/work` + explicit mounts), SSRF/DNS-rebinding-safe HTTP egress policies, and zero secrets in guest memory.

---

## Quickstart

### 1. Install the CLI

Install via Cargo (Rust 1.95+):

```sh
cargo install --git https://github.com/shedrachokonofua/molecule molecule-cli
```

Or download a prebuilt binary for Linux (`x86_64`) or macOS (`arm64`) from [GitHub Releases](https://github.com/shedrachokonofua/molecule/releases/latest):

```sh
# Example (macOS Apple Silicon — use x86_64-unknown-linux-gnu on Linux)
curl -fsSL https://github.com/shedrachokonofua/molecule/releases/latest/download/molecule-aarch64-apple-darwin.tar.gz | tar -xz -C ~/.local/bin
```

### 2. Download the WASI component bundle

Molecule runs agents and sandboxed commands (`bash`, `python3`, `js`, `git`, `rg`, `jq`, `sqlite3`, `coreutils`) as verified WebAssembly components. Download and SHA-256-verify the prebuilt bundle in one command:

```sh
molecule components update
```

<details>
<summary>Building WASI components from source instead (Linux x86_64)</summary>

```sh
git clone https://github.com/shedrachokonofua/molecule && cd molecule
bash tools/fetch-tool.sh wasi-sdk
bash tools/fetch-tool.sh cmake
scripts/build-components.sh
export MOLECULE_COMPONENTS="$PWD/target/components"
```

</details>

### 3. Export an API key and start

With `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` exported, `molecule` works with **zero config file**:

```sh
export ANTHROPIC_API_KEY=...   # or OPENAI_API_KEY=...
molecule chat
```

For custom endpoints (LiteLLM, OpenRouter, Ollama, vLLM), MCP servers, mounts, or egress rules, create `~/.config/molecule/config.toml`:

```toml
action_space = "tools"

[model]
url = "https://api.anthropic.com"
name = "claude-sonnet-4-5"
api = "anthropic"
api_key_env = "ANTHROPIC_API_KEY"
```

Inspect your resolved configuration at any time (all secrets and tokens are redacted):

```sh
molecule config show
```

### 4. Interactive REPL & automation examples

```sh
# Interactive REPL in the current directory (confirm mode by default on a TTY)
molecule chat

# Single-shot run with confirmation, $2.00 cost cap, and JSON trajectory recording
molecule run --confirm --cost-limit 2.0 -o run.traj.json "find why the parser test fails and fix it"

# Continue the most recent workspace session
molecule run -c "now add a regression test"

# Scriptable automation: NDJSON events on stderr, structured JSON summary on stdout
molecule run --json "summarize open TODOs in this repo"
```

---

## Why WebAssembly Agents? (Density First)

Most agent harnesses force a bad trade-off: an unsandboxed host shell (fast, dangerous under prompt injection) or a container / microVM per session (isolated, terrible density — every idle or bursty agent ties up a Linux kernel, runtime image, and hundreds of megabytes of RAM).

Molecule is designed for **high-density, multi-agent isolation** — one process serving many concurrent runs with sub-millisecond command isolation and zero-RAM hibernation between turns:

| | Container / microVM per session | Molecule (Wasmtime + WASI) |
|---|---|---|
| **Isolation unit** | Full OS + container/VM per session | **Fresh Wasmtime store** per run & per command |
| **Memory model** | 256 MiB+ *per sandbox* | **~0.39 MiB / active agent** (**1,000 concurrent runs in 561 MiB**) |
| **Idle sessions** | Warm pod/VM parked in RAM, or cold-boot penalty | **0 RAM** — serialize session bytes between turns, resume in ms |
| **Start latency** | seconds (~1–5 s+ pod/VM boot) | **2.39 ms** p50 warm start |
| **Command spawn** | container exec / fork | **0.31 ms** p50 fresh Wasm instance |
| **Subagent fan-out** | new pods/VMs or unisolated threads | **2.61 ms** p50 isolated store (lazy-queued past `max_concurrency`) |
| **Host sharing** | Per-pod MCP connections & caches | **Host-wide** `McpToolCache`, `McpSkillCache` & `subscriptions/listen` |
| **Secret isolation** | env vars / sidecar proxy | **Zero secrets in guest memory** (WIT capability boundary) |

How density stays tight under load:
- **Share the code, isolate the state:** `Registry::load_cached` compiles and maps `molecule-agent.wasm`, `python3.wasm`, `js.wasm`, `git.wasm`, `rg.wasm`, and `coreutils.wasm` once per host; each run and command allocates only its own bounded linear memory and `/work` descriptor.
- **Zero-cost idle sessions:** Conversation state serializes to a compact byte blob (`outcome.session`) at turn end and restores on any host in milliseconds — no parked containers waiting for the next user reply.
- **Lazy subagent queuing:** Queued subagents do not instantiate a Wasmtime store until they acquire a `max_concurrency` slot.
- **Host-wide MCP pooling:** `molecule-mcp` shares scoped tool lists, digest-verified skills, and `tools/list_changed` subscriptions across every session on the node.

Numbers above are measured release-build p50s on Linux x86_64 — see [`docs/perf/results.md`](docs/perf/results.md) for machine details and reproduction commands.

### When to use Molecule (and when not to)

| Great fit | Better served by a Linux container / VM |
|---|---|
| Interactive repo work, scripting, Python & TypeScript/JS tasks | Native compiled toolchains (`cargo`, `gcc`, `go`, `swift`) |
| MCP orchestration, Code Mode, research, triage, and ops agents | Arbitrary `apt` packages or native C-extension wheels |
| High-density multi-tenant platforms & parallel subagent swarms | Real browsers (Playwright/Chromium) or Docker-in-Docker |
| Untrusted inputs (feeds, web pages, emails) where prompt injection matters | OS-level daemons or privileged host administration |

---

## Interactive REPL (`molecule chat`)

Modeled after `mini-swe-agent`'s fast terminal loop, `molecule chat` maintains a persistent multi-turn session with session-owned background jobs, interactive MCP MRTR elicitation prompts, and live mode switching:

```text
molecule chat — workspace: /path/to/repo | mode: confirm | /help for commands

molecule [confirm]> !js /work/check.ts
fibonacci(10) = 55

molecule [confirm]> Add edge-case tests for negative inputs and run them.
tool call read_file {"path":"/work/check.ts"}        # read-only tools auto-approve
tool call edit_file {"path":"/work/check.ts", ...}

[confirm] edit_file {"path":"/work/check.ts", ...}
Enter/y approve | /y yolo | /u human shell | /q cancel | text = reject with feedback: y

[confirm] bash: js /work/check.ts
Enter/y approve | /y yolo | /u human shell | /q cancel | text = reject with feedback: /y
[mode] switched to yolo
tool result all 6 tests passed
usage: 1420 in, 185 out ($0.0070 total)

molecule [yolo]> /usage
[usage] 2 turns | 2680 in, 310 out | est. $0.0127
molecule [yolo]> /save ./session.traj.json
```

### Execution Modes & REPL Commands

- **Confirm (`/c`, default on a TTY):** Read-only tools (`read_file`, `glob`, `grep`, `update_plan`, `mcp__molecule__search_tools`) and `[agent] auto_approve` regexes run automatically. Mutating tool calls pause — press **Enter/`y`** to approve, **`/y`** to switch to YOLO, **`/u`** for the human sandbox shell, **`/q`** to cancel, or type **any text** to reject and send feedback straight back to the model.
- **YOLO (`/y`, `-y`/`--yolo`):** Execute every tool call immediately without asking.
- **Human (`/u` or `!<cmd>`):** Execute commands inside Molecule's **sandboxed `bash.wasm`** over `/work` — sharing the same mounts, HTTP egress policy, and MCP bridge without ever touching your raw host shell.

| Command | Action |
|---|---|
| `/c`, `/confirm` | Switch to confirm mode |
| `/y`, `/yolo` | Switch to YOLO mode |
| `/u`, `/human` | Open interactive sandboxed Wasm shell over `/work` |
| `!<cmd>` | Run one command inside the Wasm sandbox (e.g. `!python3 -m unittest`) |
| `/mode` | Print current execution mode |
| `/usage`, `/cost` | Show cumulative turns, tokens, and estimated USD cost |
| `/save [FILE]` | Atomically save the structured trajectory JSON |
| `/clear` | Reset conversation history for a fresh session |
| `/exit`, `/quit`, `/q` | Exit and stop any session background jobs |

---

## MCP `2025-11-25` + `2026-07-28` & JS/TS Code Mode

MCP runs on the **host** via `crates/molecule-mcp` — not inside Wasm — so OAuth/Bearer tokens, connection pools, runner-wide caches, and policy checks never cross into guest memory. Agents and Code Mode scripts reach MCP servers strictly across the typed `molecule:tools` WIT boundary.

### Protocol Support Matrix

| Capability | Spec / SEP | What Molecule implements |
|---|---|---|
| **Transport & auth** | MCP `2025-11-25` / `2026-07-28` | Streamable HTTP (`rmcp`), host-injected headers from `token_env`, W3C `traceparent` propagation, idle connection reaping |
| **Caching & invalidation** | `2026-07-28` cache hints + `subscriptions/listen` | Shared LRU `McpToolCache` honoring `ttlMs` and `cacheScope: "private"`, stale-while-revalidate background refresh, deduplicated `tools/list_changed` invalidation |
| **Lazy tool discovery** | Built-in | Per-server direct budget (≤32 tools/server, ≤64 total) exposed as `mcp__<server>__<tool>`; larger or overflow servers defer behind `mcp__molecule__search_tools` (24K-char cap with `<prefix>_* (N)` summaries) + `mcp__molecule__call_tool` |
| **Rich outputs & schemas** | `2025-11-25` / `2026-07-28` | Multimodal `ContentBlock` (`text`, `image`, `audio`, `resource_link`, embedded `resource`), `structuredContent`, `_meta`, `outputSchema`, and tool `annotations` |
| **Write safety** | Tool annotations | Parallel reads, automatic **FIFO serialization** for calls annotated `readOnlyHint == false` |
| **Long-running Tasks** | SEP-2663 (`io.modelcontextprotocol/tasks`) | Transparent `tasks/get` polling with live progress streaming and cancellation |
| **MRTR & Elicitation** | SEP-2322 | Auto-fulfills `roots/list` inside the loop; pauses on form/URL elicitation, prompts interactively in `molecule chat`, and resumes via `resume_pending_mrtr` |
| **Events** | SEP-3415 (`io.modelcontextprotocol/events`) | `mcp__molecule__mcp_events` (`list`, `poll`, `subscribe`, `drain`) backed by bounded `McpEventHub` |
| **Skills** | SEP-2640 (`io.modelcontextprotocol/skills`) | `mcp__molecule__mcp_skills` (`list`, `get`, `materialize`) with SHA-256 digest-verified `McpSkillCache` and non-shadowing writes under `/skills/mcp/<server>/<skill>/` |
| **Resources & Prompts** | Core MCP | Capability-gated `mcp__molecule__mcp_resources` and `mcp__molecule__mcp_prompts` |

### Harness-Side JS/TS Code Mode

When `js.wasm` is loaded alongside configured MCP servers, Molecule exposes **`mcp__molecule__code_mode`** (as well as `js`/`bun`/`node`/`tool` in `bash`). Model-written TypeScript runs inside an isolated StarlingMonkey SpiderMonkey Wasm instance with built-in proxies back to host-side `molecule-mcp`:

```ts
// Executed inside sandboxed js.wasm with zero credentials in guest memory:
const issues = await mcp.github.list_issues({ repo: "org/app", state: "open" });
const urgent = issues.filter((i: { labels: string[] }) => i.labels.includes("p0"));
for (const issue of urgent) {
  await mcp.slack.post_message({ channel: "#ops", text: `P0: ${issue.title}` });
}
console.log(`Escalated ${urgent.length} P0 issues`);
```

Every `mcp.<server>.<tool>(args)` call crosses WIT back to the host, passes through `PolicyHook` (respecting `confirm` mode, allowlists, and approvals), and invokes the remote MCP server via `molecule-mcp` — collapsing multi-step tool chains into one LLM turn without dumping raw intermediate payloads into context.

---

## Built-In Harness Capabilities

- **Sandboxed Wasm command suite (`commands/`):** `bash` (brush), `coreutils` (uutils), `rg` (ripgrep), `jq`, `git` (libgit2 + allowlisted smart HTTP), `python3` (CPython stdlib), `sqlite3`, and `js`/`bun`/`node`/`tool` (StarlingMonkey SpiderMonkey + TypeScript stripping).
- **Staged context engineering & lossless offloading:** At 60% of `context_window`, bulky middle tool outputs are stubbed in context while the **full original output is offloaded losslessly** to `/work/.molecule/tool-outputs/` so the agent can `rg` or slice details back on demand. At 85%, older middle turns are folded into a bounded summary while keeping the recent window verbatim.
- **Subagents (`task` tool):** Spawn isolated child runs in fresh Wasmtime stores sharing compiled modules. Configure `max_depth` and `max_concurrency`; choose `shared`, `read-only`, or empty `scratch` workspaces with optional subpath narrowing. Child token usage rolls up to ancestors and canceling a parent cascades to all descendants.
- **Session-owned background jobs:** Embedders (and `molecule chat`) attach `SessionJobs` so long-running bash commands, readiness-matched services (`ready-log` regex), and background subagents outlive individual turns while remaining bounded to the session.
- **Structured answers & plan tracking:** Optional JSON Schema `answer_schema` (with automatic validation retry) and built-in `update_plan` (`--plan`).
- **Fail-closed HTTP egress virtualization (`[[http]]`):** Guest `fetch()` in `js.wasm` is denied by default. When configured, `HttpEgressPolicy` resolves DNS on the host, blocks private/loopback/link-local/CGNAT/metadata IPs, pins resolved addresses against DNS rebinding, re-validates every redirect hop, and supports virtual authority routes (`[[http.routes]]`) with host-injected credentials.

---

## Architecture & Security Model

```
                 ┌────────────────── host (molecule CLI / your server) ──────────────────┐
  user / API ───▶│  molecule-host (Wasmtime)                                             │
                 │   ┌───────────────────────┐   molecule:process/spawn                  │
                 │   │ molecule-agent.wasm   │ ───────────────────────▶ bash, git, rg,   │
                 │   │ (ReAct loop + shell)  │                          python3, js/ts   │
                 │   └───────────┬───────────┘                          (1 store / cmd)  │
                 │               │ /work (cap-primitives preopen only)                   │
                 │   WIT imports: model, tools, policy, git, http ───────────────────────┼──▶ host-only boundary:
                 └───────────────────────────────────────────────────────────────────────┘    • molecule-mcp & caches
                                                                                              • API keys & OAuth tokens
                                                                                              • HTTP / Git allowlists
                                                                                              • PolicyHook & budgets
```

| WIT Package | Purpose |
|---|---|
| `molecule:agent` | Entry point (`run` with serialized session state), `control` (steer/approve/cancel), `events`, subagent `spawn`, and session `jobs` |
| `molecule:model` | Streaming chat completions (OpenAI, Anthropic, or custom) with multimodal content blocks |
| `molecule:process` | Spawn registered `.wasm` command components in fresh stores |
| `molecule:tools` | Host-provided tools (`molecule-mcp`, Code Mode, custom embedder tools) |
| `molecule:policy` | Per-tool-call `allow`, `deny(reason)`, or `ask(id)` verdicts |
| `molecule:git` | Allowlisted Git smart-HTTP with host-held credentials |

---

## CLI & Configuration Reference

### Key CLI Flags (`molecule run` & `molecule chat`)

| Flag | Purpose |
|---|---|
| `-C`, `--workspace DIR` | Directory mounted at `/work` (default: current directory) |
| `-c`, `--continue` | Continue the latest saved session for this workspace |
| `-r`, `--resume ID` | Resume a specific session (`molecule sessions` lists them) |
| `--ephemeral` / `--session FILE` | Disable session persistence, or store state in an explicit file |
| `--model URL` / `--model-name NAME` | Model endpoint base URL and model name |
| `--api openai\|anthropic` | Wire dialect |
| `--api-key-env VAR` | Host environment variable holding the API key |
| `--action-space tools\|bash` | File tools + bash (`tools`), or bash only (`bash`) |
| `--mode confirm\|yolo`, `-y`/`--yolo`, `--confirm` | Execution confirmation mode |
| `--max-turns N`, `--timeout SECS`, `--context-window N` | Step, deadline, and context bounds |
| `--cost-limit USD` | Cancel once estimated token spend reaches `USD` |
| `--system-prompt TEXT` / `--system-prompt-file FILE` | Override the default system prompt |
| `--plan` | Enable the agent's `update_plan` tool |
| `--reasoning-effort LEVEL` | Reasoning effort hint (`low`, `medium`, `high`) |
| `--mount HOST:GUEST[:ro\|rw]` | Attach extra host directories (repeatable; defaults to `ro`) |
| `--skills DIR` | Mount a skills directory read-only at `/skills` |
| `-o`, `--output FILE` | Write structured trajectory JSON (`events`, `usage`, `cost_usd`, `answer`) |
| `--json` (`run` only) / `-q`, `--quiet` | NDJSON stderr + JSON stdout summary, or final answer only |
| `--components DIR` / `--config FILE` | Override component directory or TOML config path |

### Full `config.toml` Example

Loaded from `--config FILE` or `$XDG_CONFIG_HOME/molecule/config.toml` (`~/.config/molecule/config.toml`). CLI flags override file settings.

```toml
components = "~/.local/share/molecule/components"
action_space = "tools"

[model]
url = "https://api.anthropic.com"
name = "claude-sonnet-4-5"
api = "anthropic"
# Supply the key via an env var OR a shell command (like apiKeyHelper / macOS Keychain):
api_key_env = "ANTHROPIC_API_KEY"
# api_key_command = "security find-generic-password -w -s molecule-api-key"
# Optional USD pricing overrides per 1M tokens for --cost-limit and /usage:
# input_cost_per_mtok = 3.0
# output_cost_per_mtok = 15.0

[agent]
mode = "confirm"
plan = true
auto_approve = ["^git (status|diff|log)", "^ls\\b"]
# trajectory_dir = "~/.local/state/molecule/trajectories"

[limits]
max_turns = 40
deadline_secs = 900
context_window = 200000
cost_limit_usd = 3.0
memory_mb = 1024

[subagents]
max_depth = 2
max_concurrency = 4

# Allowlisted Git remotes (absent = deny all remote git operations)
[[git.remotes]]
url = "https://github.com/my-org/"
token_env = "GITHUB_TOKEN"

# Optional host-mediated HTTP egress for js.wasm (absent = deny all fetch() calls)
[[http.direct]]
host = "api.github.com"
methods = ["GET"]
path_prefixes = ["/repos/"]

[[http.routes]]
virtual_authority = "internal.api"
upstream_base = "https://api.internal.example/v1"
token_env = "INTERNAL_API_TOKEN"

# Extra host mounts (mode defaults to "ro")
[[mounts]]
host = "~/reference-docs"
guest = "/docs"
mode = "ro"

# Streamable HTTP MCP servers
[[mcp]]
name = "docs"
url = "https://mcp.example.com/mcp"
token_env = "DOCS_MCP_TOKEN"
tools = ["search_*", "get_doc"]
```

**XDG state & cache paths:**
- Config: `$XDG_CONFIG_HOME/molecule/config.toml`
- Components: `$XDG_DATA_HOME/molecule/components`
- Compiled `.cwasm` cache: `$XDG_CACHE_HOME/molecule/compiled` (SHA-256 keyed; always safe to delete)
- Workspace sessions & trajectories: `$XDG_STATE_HOME/molecule/{sessions,trajectories}` (never written inside `/work`, never store credentials)

---

## Embedding Molecule in Rust

Embed Molecule in your own CLI, IDE, or multi-tenant server by combining `molecule-host` and `molecule-mcp`:

```rust
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use molecule_host::hooks::{
    ActionSpace, AgentConfig, AgentLimits, HostConfig, RunRequest, SpawnPolicy,
};
use molecule_host::limits::Limits;
use molecule_host::registry::Registry;
use molecule_host::run::Host;
use molecule_host::workspace::{Workspace, WorkspaceMode};
use molecule_mcp::{
    McpScope, McpToolCache, McpToolProvider, SharedMcpTools, StaticServerSource,
};

# async fn example(model_provider: Arc<dyn molecule_host::hooks::ModelProvider>) -> anyhow::Result<()> {
let components_dir = PathBuf::from("target/components");
let registry = Registry::load_cached(&components_dir, None)?;
let agent_bytes = std::fs::read(components_dir.join("molecule-agent.wasm"))?;

// Optional: attach Streamable HTTP MCP servers with shared caching
let mcp = Arc::new(McpToolProvider::new(
    Arc::new(StaticServerSource::new(vec![/* McpServerConfig { ... } */])),
    McpScope::new("tenant-a/agent-1"),
    Arc::new(McpToolCache::default()),
));

let host = Host::new(
    HostConfig::new(registry)
        .limits(Limits {
            epoch_deadline: Duration::from_secs(300),
            memory_bytes: 512 * 1024 * 1024,
        })
        .model_provider(model_provider)
        .tool_provider(Arc::new(SharedMcpTools(mcp)))
        .spawn_policy(SpawnPolicy {
            max_depth: 2,
            max_concurrency: 4,
        }),
);

let workspace = Workspace::new(PathBuf::from("./repo"), WorkspaceMode::ReadWrite);
let outcome = host
    .run_agent(
        &agent_bytes,
        workspace,
        RunRequest {
            input: "Summarize the architecture of this repo.".into(),
            config: AgentConfig {
                system_prompt: "You are a concise engineering assistant.".into(),
                action_space: ActionSpace::Tools,
                limits: AgentLimits {
                    max_turns: 20,
                    deadline_ms: 300_000,
                    context_window: 200_000,
                    spawn_depth_remaining: 2,
                    spawn_max_concurrency: 4,
                },
                answer_schema: None,
                plan: true,
                reasoning_effort: None,
            },
            session: None, // pass `Some(outcome.session)` on the next turn to resume
        },
    )
    .join()
    .await?;

println!("{}", outcome.answer);
# Ok(())
# }
```

- **Custom server discovery & interception:** Implement `molecule_mcp::ServerSource` for live credential rotation / per-request tool filtering, and `molecule_mcp::CallInterceptor` for host-side file brokering or custom middleware.
- **Session-owned background jobs:** Attach `molecule_host::jobs::SessionJobs::new()` via `HostConfig::jobs(...)` so background bash commands, readiness-checked services, and subagents survive individual turns.
- **wasmCloud embedding:** Use `molecule-wasmcloud::MoleculePlugin::new(HostConfig)` with `wash-runtime`'s `HostBuilder::with_plugin` to deploy Molecule agent components on wasmCloud host groups.

---

## Performance

Measured on Linux x86_64 (`AMD Ryzen 9 9950X`, 4 vCPU, Wasmtime 48.0.3, release build, warm `.cwasm` cache) — full methodology and reproduction steps in [`docs/perf/results.md`](docs/perf/results.md):

| Benchmark | Measured p50 |
|---|---|
| Agent run start | `2.39 ms` |
| Command spawn (`true` / `echo`) | `0.31 ms` |
| `python3 -c "print('ready')"` | `1.33 ms` |
| Subagent start (parent → first child event) | `2.61 ms` |
| `git log` / `git diff` / `git status` (Wasm libgit2) | `14.32 ms` / `20.44 ms` / `24.08 ms` |
| Idle host memory (full component registry loaded) | `178.49 MiB RSS` |
| **100 concurrent active agents** (parked mid-turn, warm cache) | **`204.11 MiB RSS`** (`123 ms` to start all 100) |
| **1,000 concurrent active agents** (parked mid-turn, warm cache) | **`561.38 MiB RSS`** (`~0.39 MiB/agent`, `1.40 s` to start all 1,000) |

Reproduce the concurrent density curve yourself (zero LLM tokens — uses an in-process mock model):

```sh
cargo run -p molecule-host --release --example density-memory
```

*(Note: concurrent RSS measures `molecule-agent.wasm` stores instantiated and parked mid-turn awaiting model I/O; active `python3.wasm`/`js.wasm` child commands temporarily allocate additional linear memory while executing and release it on exit.)*

---

## Repository Layout

```
wit/                   WIT interface packages (agent, model, process, tools, policy, git)
crates/
  molecule/            Agent SDK (ReAct loop, compaction, brush shell, tools, skills)
  molecule-host/       Wasmtime host runtime, sandboxing, jobs, HTTP egress
  molecule-mcp/        Host-side MCP 2025-11-25 + 2026-07-28 client & JS Code Mode
  molecule-cli/        Standalone CLI (`molecule chat`, `run`, `sessions`, `config`)
  molecule-wasmcloud/  wash-runtime plugin
agents/
  molecule-agent/      Stock general-purpose Wasm agent component
commands/              Build recipes for Wasm commands (bash, git, coreutils, rg, jq, python3, sqlite3, js)
docs/specs/            Architecture & design specifications
docs/perf/             Benchmarks and measured results
spikes/                Throwaway feasibility prototypes
```

---

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.

Command components bundle third-party open-source software under their respective licenses: libgit2 (GPLv2 with linking exception), uutils & brush (MIT), ripgrep (MIT/Unlicense), CPython (PSF), SQLite (Public Domain), and StarlingMonkey/SpiderMonkey (Apache-2.0/MPL-2.0). Each component's build recipe records its pinned upstream source and license.
