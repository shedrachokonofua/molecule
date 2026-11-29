# Molecule

**Capability-sandboxed WebAssembly AI agents.** Run coding, research, and MCP agents in milliseconds — with a real shell, file tools, Python, TypeScript/JS, Git, subagents, and Code Mode, without Docker, VMs, or credentials in guest memory.

- **Millisecond starts:** `2.39 ms` agent start, `0.31 ms` command spawn, `2.61 ms` subagent spawn (warm cache, release build).
- **Capability-isolated by construction:** No ambient host exec, no raw sockets, no host env vars, and no filesystem descriptors outside `/work`.
- **Zero credentials in the sandbox:** LLM keys, Git tokens, HTTP API secrets, and MCP auth headers stay strictly in the host across typed WIT interfaces.
- **Full MCP `2025-11-25` + `2026-07-28` & JS/TS Code Mode:** Shared tool/skill caches, lazy discovery, Tasks, MRTR elicitations, Events, Skills, and sandboxed TypeScript orchestration in SpiderMonkey (`js.wasm`).
- **Interactive CLI + embeddable Rust library:** Use `molecule chat` / `molecule run` directly from your terminal, or embed `molecule-host` + `molecule-mcp` in your own Rust service or wasmCloud host.

---

## Quickstart

### 1. Build components and install the CLI

Molecule runs agents and shell commands as WebAssembly components (WASI). Build the component bundle once and install the `molecule` binary:

```sh
git clone <repo-url> molecule && cd molecule

# Fetch WASI toolchains for C/C++ components (Linux x86_64) and build all .wasm components
bash tools/fetch-tool.sh wasi-sdk
bash tools/fetch-tool.sh cmake
scripts/build-components.sh

# Install the CLI
cargo install --path crates/molecule-cli
```

*(If your team publishes prebuilt components with a `SHA256SUMS` manifest, install them directly with `molecule components update --from 'https://example.com/components/{file}'`.)*

### 2. Configure a model provider

Set an OpenAI-compatible or Anthropic endpoint in `~/.config/molecule/config.toml` (or pass `--model` / `--api` flags):

```toml
components = "~/.local/share/molecule/components"
action_space = "tools"

[model]
url = "https://api.anthropic.com"
name = "claude-sonnet-4-5"
api = "anthropic"
api_key_env = "ANTHROPIC_API_KEY"
```

Verify your resolved configuration (all secrets are automatically redacted):

```sh
molecule config show
```

### 3. Run an agent

```sh
# Start an interactive REPL in the current directory (confirm mode by default on a TTY)
molecule chat

# Run a single task, enforce a $2.00 spend cap, and record the full trajectory
molecule run --confirm --cost-limit 2.0 -o run.traj.json "find why the parser test fails and fix it"

# Continue the most recent workspace session
molecule run -c "now add a regression test"

# Scriptable JSON mode (NDJSON events on stderr, JSON summary on stdout)
molecule run --json "summarize open TODOs in this repo"
```

---

## Why WebAssembly Agents?

Most coding and operations harnesses wrap an LLM loop in either an unsandboxed host shell (fast, risky under prompt injection) or a container / microVM per session (isolated, heavy to start and scale). Molecule occupies the space in between — **the SQLite of agent sandboxes**:

| | Container / microVM per task | Molecule (Wasmtime + WASI) |
|---|---|---|
| **Start latency** | seconds (~1–5 s+) | **2.39 ms** p50 warm start |
| **Command spawn** | container exec / fork | **0.31 ms** p50 fresh Wasm instance |
| **Subagent start** | new pod/VM or shared shell | **2.61 ms** p50 isolated store |
| **Idle host footprint** | 256 MiB+ per sandbox | **178.5 MiB** shared across all runs |
| **Local prerequisites** | Docker / KVM / daemon | single native binary |
| **Secret isolation** | env vars / loopback proxy | **zero secrets in guest memory** (WIT boundary) |

Numbers above are measured release-build p50s on Linux x86_64 — see [`docs/perf/results.md`](docs/perf/results.md) for machine details and reproduction commands.

### When to use Molecule (and when not to)

| Great fit | Better served by a Linux container / VM |
|---|---|
| Interactive repo exploration, scripting, Python & TypeScript/JS tasks | Native compiled toolchains (`cargo`, `gcc`, `go`, `swift`) |
| MCP orchestration, Code Mode, research, triage, and ops agents | Arbitrary `apt` packages or native C-extension wheels |
| High-density multi-tenant agent platforms & parallel subagent swarms | Real browsers (Playwright/Chromium) or Docker-in-Docker |
| Untrusted inputs (feeds, web pages, emails) where prompt injection matters | OS-level daemons or privileged system administration |

---

## What's in the Box

- **Agent SDK (`crates/molecule`) & Stock Agent (`agents/molecule-agent`)** — ReAct loop compiled to `wasm32-wasip2`, supporting bash-only (`bash`) or file+bash (`tools`) action spaces, staged context compaction with lossless tool-output offloading (`/work/.molecule/tool-outputs/`), plan tracking (`update_plan`), stuck detection, structured answers, resumable serialized sessions, mid-run steering/cancel, per-tool-call approvals, skills, and subagent `task` spawning.
- **Wasmtime Host (`crates/molecule-host`)** — Loads and caches compiled `.wasm` components, enforces memory/epoch deadlines, mounts `/work` + read-only/read-write extra host directories via `cap-primitives` (`openat`), manages session-owned background jobs, mediates HTTP egress (`HttpEgressPolicy`), and defines clean host traits (`ModelProvider`, `ToolProvider`, `PolicyHook`, `GitRemote`, `EventSink`, `ControlSource`).
- **Host-Side MCP & Code Mode (`crates/molecule-mcp`)** — Reusable MCP `2025-11-25` + `2026-07-28` Streamable HTTP client with shared tool & SHA-256-verified skill caches, `subscriptions/listen` invalidation, lazy discovery (>24 tools), Tasks polling, FIFO serialization for mutating tools, MRTR + elicitation pause/resume, SEP-3415 Events, SEP-2640 Skills, Resources/Prompts, and harness-side JS/TS Code Mode over `js.wasm`.
- **Standalone CLI (`crates/molecule-cli`)** — Turnkey terminal harness (`molecule chat`, `molecule run`, `molecule sessions`, `molecule components`, `molecule config`).
- **Sandboxed Command Suite (`commands/`)** — Curated POSIX + scripting tools compiled to Wasm:
  - `bash` (brush), `coreutils` (uutils), `rg` (ripgrep), `jq`
  - `git` (libgit2 + host-proxied smart HTTP)
  - `python3` (CPython stdlib)
  - `sqlite3`
  - `js` / `bun` / `node` / `tool` (StarlingMonkey SpiderMonkey with TypeScript stripping)
- **wasmCloud Plugin (`crates/molecule-wasmcloud`)** — Embed Molecule agents directly inside `wash-runtime` host groups.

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

1. **No ambient authority:** Guest components have no OS sockets, no process spawning outside the registered `.wasm` command set, and no access to host environment variables.
2. **Filesystem capability isolation:** Only the workspace directory (`/work`), read-only `/skills`, and explicitly attached `--mount` directories exist to the guest. Path traversal (`..`) and host symlinks escaping `/work` are blocked at the descriptor level.
3. **Host-side MCP & egress:** `molecule-mcp` and `HttpEgressPolicy` run in the host process — never inside Wasm — so credentials, connection pools, and policy enforcement stay outside guest reach even if a prompt-injected agent runs arbitrary JavaScript in `js.wasm`.

| WIT Package | Purpose |
|---|---|
| `molecule:agent` | Entry point (`run` with serialized session state), `control` (steer/approve/cancel), `events`, subagent `spawn`, and session `jobs` |
| `molecule:model` | Streaming chat completions (OpenAI, Anthropic, or custom) with multimodal content blocks |
| `molecule:process` | Spawn registered `.wasm` command components in fresh stores |
| `molecule:tools` | Host-provided tools (e.g. `molecule-mcp` servers, Code Mode, custom embedder tools) |
| `molecule:policy` | Per-tool-call `allow`, `deny(reason)`, or `ask(id)` verdicts |
| `molecule:git` | Allowlisted Git smart-HTTP with host-held credentials |

---

## Interactive Chat & CLI

### `molecule chat` (Interactive REPL)

Modeled after `mini-swe-agent`'s ergonomic terminal workflow, `molecule chat` runs a persistent multi-turn session with session-owned background jobs, live usage tracking, and three execution modes:

- **Confirm (`/c`, default on a TTY):** Read-only tools (`read_file`, `glob`, `grep`, `update_plan`, `mcp__molecule__search_tools`) and `[agent] auto_approve` regexes run automatically. Mutating tool calls pause and show the exact command/arguments:
  - Press **Enter** or `y` to approve.
  - Type **`/y`** to switch to YOLO mode and approve.
  - Type **`/u`** to open a sandboxed human shell over `/work`.
  - Type **`/q`** to cancel the turn.
  - Type **any other text** to reject the action and feed your instructions straight back to the model.
- **YOLO (`/y`, `-y`/`--yolo`):** Execute all tool calls immediately without pausing.
- **Human (`/u` or `!<cmd>`):** Run commands directly inside Molecule's sandboxed `bash.wasm` over `/work` — sharing the same mounts, HTTP egress policy, and MCP bridge without touching your host shell.

**REPL commands:**

| Command | Action |
|---|---|
| `/c`, `/confirm` | Switch to confirm mode |
| `/y`, `/yolo` | Switch to YOLO mode |
| `/u`, `/human` | Open interactive sandboxed Wasm shell over `/work` |
| `!<cmd>` | Run a single command in the Wasm sandbox (e.g. `!js /work/app.ts`) |
| `/mode` | Print current execution mode |
| `/usage`, `/cost` | Show cumulative turns, tokens, and estimated USD cost |
| `/save [FILE]` | Atomically save the full trajectory JSON |
| `/clear` | Reset conversation history for a fresh session |
| `/exit`, `/quit`, `/q` | End the session (and clean up background jobs) |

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

---

## MCP & Code Mode

Configure Streamable HTTP MCP servers in `~/.config/molecule/config.toml` — credentials are read from host environment variables and never enter the sandbox:

```toml
[[mcp]]
name = "docs"
url = "https://mcp.example.com/mcp"
token_env = "DOCS_MCP_TOKEN"
# Optional header/prefix override (defaults to Authorization: Bearer <token>)
# header = "X-Api-Key"
# prefix = ""
# Optional glob allowlist (omit to allow all tools on the server)
tools = ["search_*", "get_doc"]
```

- **Lazy discovery:** Up to 24 tools are advertised directly as `mcp__<server>__<tool>`. Beyond 24 tools, `molecule-mcp` automatically collapses them behind `mcp__molecule__search_tools` and `mcp__molecule__call_tool` to keep prompts lean.
- **MCP `2026-07-28` extensions:** Capability-gated meta-tools for Resources, Prompts, Events (SEP-3415), and Skills (SEP-2640), long-running Tasks polling, FIFO serialization for `readOnlyHint == false` writes, and MRTR elicitation pause/resume (prompted interactively in `molecule chat`).
- **Harness-side JS/TS Code Mode:** When `js.wasm` is present alongside MCP servers, `molecule-mcp` exposes `mcp__molecule__code_mode` (and `js`/`tool` in bash). Agent-written TypeScript executes inside an isolated SpiderMonkey instance with `tools` and `mcp.<server>.<tool>(args)` proxies routed back through `PolicyHook` and host-side `molecule-mcp` — letting the model chain, filter, and aggregate multiple MCP calls in one turn without flooding the context window.

---

## Configuration Reference

Settings live in `--config FILE` or `$XDG_CONFIG_HOME/molecule/config.toml` (`~/.config/molecule/config.toml`). CLI flags override config file fields.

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
# Optional custom USD pricing per 1M tokens for --cost-limit / /usage:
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
```

**State & cache paths (XDG):**
- Config: `$XDG_CONFIG_HOME/molecule/config.toml` (`~/.config/molecule/config.toml`)
- Installed components: `$XDG_DATA_HOME/molecule/components`
- Compiled `.cwasm` cache: `$XDG_CACHE_HOME/molecule/compiled` (SHA-256 keyed; always safe to delete)
- Workspace sessions & trajectories: `$XDG_STATE_HOME/molecule/{sessions,trajectories}` (never written inside `/work`, never store credentials)

---

## Embedding Molecule in Rust

Embed Molecule in your own CLI, desktop app, or multi-tenant server by combining `molecule-host` and `molecule-mcp`:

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
- **Session-owned background jobs:** Attach `molecule_host::jobs::SessionJobs::new()` via `HostConfig::jobs(...)` so background bash commands, services, and subagents survive individual turns.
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

---

## Repository Layout

```
wit/          WIT interface packages (agent, model, process, tools, policy, git)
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
