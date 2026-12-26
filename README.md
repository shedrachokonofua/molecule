# Molecule

**Run AI agents as sandboxed WebAssembly components: thousands per host, each starting in milliseconds.**

Molecule is a Rust agent harness built on Wasmtime. The agent loop, its shell, and every command it runs (`bash`, `git`, `python3`, `rg`, `jq`, `sqlite3`, JS/TS) are WebAssembly components. Each run and each command gets a fresh, isolated instance. Models, MCP servers, Git remotes, and HTTP are reached only through typed host interfaces.

It ships as a CLI (`molecule chat`, `molecule run`) and as Rust crates you can embed in your own server.

```text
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
```

> **Status:** early (0.1). The WIT interfaces, config format, and CLI may still change.

## Why WebAssembly

Most agent harnesses pick one of two options. An unsandboxed host shell is fast but dangerous once the agent reads untrusted text. A container or microVM per session is isolated but heavy: every session holds an OS image and its memory, even while it waits on the model.

Agents spend most of their time waiting on the model. Molecule makes that waiting cheap:

| | Measured |
|---|---|
| Agent run start | `2.39 ms` p50 |
| Command spawn (fresh instance) | `0.31 ms` p50 |
| Subagent start | `2.61 ms` p50 |
| Memory per agent waiting on the model | `~0.39 MiB` |
| 1,000 agents waiting on the model, one process | `561 MiB` RSS total |
| Idle session | no memory: state is saved as bytes between turns |

Three things to know about these numbers:

- They are warm-cache, release-build measurements with a mock model, so they exclude compilation and model latency.
- The `561 MiB` includes a fixed `~178 MiB` for the loaded component set (Python, coreutils, the JS engine, and the rest), which all agents share.
- Agents are measured while waiting on the model. A command such as `python3` or `js` uses extra memory while it runs and frees it on exit.

See [Performance](#performance) for the full table and how to reproduce it.

### When to use it

| Good fit | Use a container or VM instead |
|---|---|
| Many agents per host: support, triage, research, ops | Native toolchains (`cargo`, `gcc`, `go`, `swift`) |
| MCP orchestration and Code Mode | Arbitrary `apt` packages or Python wheels with C extensions |
| Agents that read untrusted input (web pages, email, feeds) | Real browsers (Playwright, Chromium) or Docker-in-Docker |
| Repo work in scripting languages: shell, Python stdlib, JS/TS | OS daemons or privileged host administration |

## Quickstart

### 1. Install the CLI

With Cargo (Rust 1.95 or newer):

```sh
cargo install --git https://github.com/shedrachokonofua/molecule molecule-cli
```

Or download a prebuilt binary for Linux (`x86_64`) or macOS (`arm64`) from [GitHub Releases](https://github.com/shedrachokonofua/molecule/releases/latest):

```sh
# macOS Apple Silicon; on Linux use molecule-x86_64-unknown-linux-gnu.tar.gz
mkdir -p ~/.local/bin
curl -fsSL https://github.com/shedrachokonofua/molecule/releases/latest/download/molecule-aarch64-apple-darwin.tar.gz | tar -xz -C ~/.local/bin
```

### 2. Download the components

The agent and its commands (`bash`, `python3`, `js`, `git`, `rg`, `jq`, `sqlite3`, `coreutils`) are WebAssembly components. This downloads the prebuilt bundle from the latest release and verifies each file against its SHA-256:

```sh
molecule components update
```

<details>
<summary>Build the components from source instead (Linux x86_64 only)</summary>

You need Rust (the version is pinned in `rust-toolchain.toml`) and Node.js with npm for the `js` recipe. A Nix dev shell is included (`nix develop`).

```sh
git clone https://github.com/shedrachokonofua/molecule && cd molecule
bash tools/fetch-tool.sh wasi-sdk
bash tools/fetch-tool.sh cmake
scripts/build-components.sh
export MOLECULE_COMPONENTS="$PWD/target/components"
```

</details>

### 3. Set an API key and start

With `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` exported, no config file is needed:

```sh
export ANTHROPIC_API_KEY=...   # or OPENAI_API_KEY=...
molecule chat
```

For another endpoint (LiteLLM, OpenRouter, Ollama, vLLM), a different model, MCP servers, mounts, or egress rules, create `~/.config/molecule/config.toml`:

```toml
action_space = "tools"

[model]
url = "https://api.anthropic.com"
name = "claude-sonnet-5-5"
api = "anthropic"
api_key_env = "ANTHROPIC_API_KEY"
```

Check what was resolved (secrets are redacted):

```sh
molecule config show
```

### 4. Run tasks

```sh
# Interactive session in the current directory (asks before mutating actions)
molecule chat

# One task, with a cost cap and a recorded trajectory
molecule run --confirm --cost-limit 2.0 -o run.traj.json "find why the parser test fails and fix it"

# Continue the latest session for this workspace
molecule run -c "now add a regression test"

# For scripts: NDJSON events on stderr, a JSON summary on stdout
molecule run --json "summarize open TODOs in this repo"
```

## How it works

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

The agent is a component that imports a small set of WIT interfaces. Anything it cannot import, it cannot do.

| WIT package | Purpose |
|---|---|
| `molecule:agent` | Entry point (`run` with serialized session state), `control` (steer, approve, cancel), `events`, subagent `spawn`, and session `jobs` |
| `molecule:model` | Streaming chat completions (OpenAI, Anthropic, or custom) with multimodal content blocks |
| `molecule:process` | Spawn registered `.wasm` command components in fresh stores |
| `molecule:tools` | Host-provided tools (`molecule-mcp`, Code Mode, custom embedder tools) |
| `molecule:policy` | Per-tool-call `allow`, `deny(reason)`, or `ask(id)` verdicts |
| `molecule:git` | Allowlisted Git smart-HTTP with host-held credentials |

### Security model

- **Isolation:** a fresh Wasmtime store per run, per command, and per subagent, each with bounded memory and a deadline.
- **Filesystem:** only `/work` and mounts you add, opened through `cap-primitives`. Paths cannot escape with `..` or symlinks.
- **Network:** no sockets in the guest. HTTP `fetch()` from `js.wasm` is denied unless you configure `[[http]]` rules. Allowed requests resolve DNS on the host, refuse private, loopback, link-local, CGNAT, and metadata addresses, pin the resolved IP, and re-check every redirect.
- **Credentials:** model keys, MCP tokens, and Git tokens live on the host and are attached there. They are never written into guest memory or session state.
- **Processes:** none. Every command is a registered `.wasm` component; there is no host `exec`, and Git hooks never run.
- **Policy:** every tool call, including calls made from Code Mode scripts, passes the host policy hook first.

### How density stays low

- **Shared code, isolated state.** The component set is compiled and mapped once per host. Each run allocates only its own linear memory and `/work` handle.
- **Sessions are bytes.** At the end of a turn the conversation serializes to a compact blob (`outcome.session`). Nothing stays parked in memory, and the next turn can resume on any host.
- **Lazy subagents.** A queued subagent gets no Wasmtime store until it takes a `max_concurrency` slot.
- **Host-wide MCP.** Connections, tool lists, and skill caches are shared across every session on the host.

The full design is in [`docs/specs/2026-10-13-molecule-design.md`](docs/specs/2026-10-13-molecule-design.md).

## What's in the box

- **Commands (`commands/`):** `bash` (brush), `coreutils` (uutils), `rg` (ripgrep), `jq`, `git` (libgit2 with allowlisted smart HTTP), `python3` (CPython, standard library), `sqlite3`, and `js`/`bun`/`node`/`tool` (StarlingMonkey with TypeScript stripping). Each recipe has its own README.
- **Context management** uses the smaller of the physical context window and a
  160,000-token soft window (overridable via SDK `Bounds.compaction_window`).
  At 70%, old tool outputs are stubbed if this saves at least 24,000 bytes.
  Results over 10,000 characters are offloaded to `/work/.molecule/outputs/`
  when writable. At 85%, older turns fold into a bounded summary. If the
  summary and its retry fail, the oldest fifth of the middle is removed in
  complete tool-call groups, preserving the task and recent turns.
- **Subagents (`task` tool):** isolated child runs with `max_depth` and `max_concurrency` limits and a `shared`, `read-only`, or empty `scratch` workspace. Child token usage rolls up to the parent, and canceling a parent cancels its children.
- **Model roles** — `HostConfig::model_provider` sets the default. Use
  `compaction_provider` for summaries and `subagent_provider` for child
  agents, including background jobs. Each unset role uses the primary
  provider. The host records `molecule.model.role` on each model span.
  Rebuild the stock agent and host together for the new `chat.compact`
  import. Existing guests using only `chat.complete` remain compatible.
- **Background jobs:** long-running commands, services with a readiness regex (`ready-log`), and background subagents can outlive a turn while staying bound to the session.
- **Structured answers and plans:** optional JSON Schema `answer_schema` with a validation retry, and an `update_plan` tool (`--plan`).
- **HTTP egress rules (`[[http]]`):** direct allowlists by host, method, and path, plus virtual routes (`[[http.routes]]`) where the host injects the credential.

## The REPL (`molecule chat`)

`molecule chat` is modeled on `mini-swe-agent`'s terminal loop: one persistent multi-turn session with three modes you can switch between at any prompt.

- **Confirm** (`/c`, the default on a TTY): read-only tools (`read_file`, `glob`, `grep`, `update_plan`, `mcp__molecule__search_tools`) and anything matching `[agent] auto_approve` run without asking. Mutating calls pause. Press **Enter** or **`y`** to approve, or type any text to reject the call and send that text to the model as feedback.
- **YOLO** (`/y`, `-y`, `--yolo`): run every tool call without asking.
- **Human** (`/u`, or `!<cmd>` for one command): you type commands into the same sandboxed `bash.wasm` the agent uses, over `/work`. Your host shell is never touched.

| Command | Action |
|---|---|
| `/c`, `/confirm` | Switch to confirm mode |
| `/y`, `/yolo` | Switch to YOLO mode |
| `/u`, `/human` | Open the sandboxed shell over `/work` |
| `!<cmd>` | Run one command in the sandbox (for example `!python3 -m unittest`) |
| `/mode` | Print the current mode |
| `/usage`, `/cost` | Show turns, tokens, and estimated cost so far |
| `/save [FILE]` | Save the trajectory JSON |
| `/clear` | Reset the conversation |
| `/exit`, `/quit`, `/q` | Exit and stop the session's background jobs |
| `/help` | List these commands |

## MCP and Code Mode

MCP runs on the **host** in `crates/molecule-mcp`, not inside WebAssembly. Tokens, connection pools, and caches never cross into the guest. Agents reach MCP servers only through the `molecule:tools` interface.

### Code Mode

When `js.wasm` is loaded and MCP servers are configured, the agent gets `mcp__molecule__code_mode`. The model writes TypeScript that calls MCP tools as functions, and the script runs in an isolated StarlingMonkey instance:

```ts
const issues = await mcp.github.list_issues({ repo: "org/app", state: "open" });
const urgent = issues.filter((i: { labels: string[] }) => i.labels.includes("p0"));
for (const issue of urgent) {
  await mcp.slack.post_message({ channel: "#ops", text: `P0: ${issue.title}` });
}
console.log(`Escalated ${urgent.length} P0 issues`);
```

Each `mcp.<server>.<tool>(args)` call goes back to the host, through the policy hook (confirm mode, allowlists, approvals), and out to the MCP server. A multi-step tool chain becomes one model turn, and intermediate payloads stay out of the context window.

### Protocol support

`molecule-mcp` is a Streamable HTTP client for MCP `2025-11-25` and `2026-07-28`.

| Capability | Spec / SEP | What Molecule implements |
|---|---|---|
| **Transport and auth** | MCP `2025-11-25` / `2026-07-28` | Streamable HTTP (`rmcp`), host-injected headers from `token_env`, W3C `traceparent` propagation, idle connection reaping |
| **Caching and invalidation** | `2026-07-28` cache hints + `subscriptions/listen` | Shared LRU `McpToolCache` honoring `ttlMs` and `cacheScope: "private"`, stale-while-revalidate refresh, deduplicated `tools/list_changed` invalidation |
| **Lazy tool discovery** | Built in | Up to 32 tools per server and 64 in total are exposed directly as `mcp__<server>__<tool>`; the rest sit behind `mcp__molecule__search_tools` (description capped at 24K characters, with `<prefix>_* (N)` summaries) and `mcp__molecule__call_tool` |
| **Rich outputs and schemas** | `2025-11-25` / `2026-07-28` | Multimodal `ContentBlock` (`text`, `image`, `audio`, `resource_link`, embedded `resource`), `structuredContent`, `_meta`, `outputSchema`, and tool `annotations` |
| **Write safety** | Tool annotations | Reads run in parallel; calls annotated `readOnlyHint == false` are serialized in FIFO order |
| **Long-running Tasks** | SEP-2663 (`io.modelcontextprotocol/tasks`) | `tasks/get` polling with progress streaming and cancellation |
| **MRTR and elicitation** | SEP-2322 | Answers `roots/list` inside the loop; pauses on form or URL elicitation, prompts in `molecule chat`, and resumes via `resume_pending_mrtr` |
| **Events** | SEP-3415 (`io.modelcontextprotocol/events`) | `mcp__molecule__mcp_events` (`list`, `poll`, `subscribe`, `drain`) backed by a bounded `McpEventHub` |
| **Skills** | SEP-2640 (`io.modelcontextprotocol/skills`) | `mcp__molecule__mcp_skills` (`catalog`, `list`, `get`, `read`, `materialize`) with SHA-256 and size verification, lazy file reads and a private read-only guest mount for materialization |
| **Resources and prompts** | Core MCP | Capability-gated `mcp__molecule__mcp_resources` and `mcp__molecule__mcp_prompts` |

### Loading skills

Mount local skills with `--skills DIR`. Each immediate subdirectory needs a
`SKILL.md` with YAML `name` and `description` fields. Folded and literal
descriptions are supported. The stock agent also discovers static skills
from connected MCP servers advertising the skills extension. It lists up to
64 entries in the prompt. The following tools work with the shell disabled.

| Tool | Example arguments | Result |
|---|---|---|
| `search_skills` | `{"query":"debug","offset":0}` | Up to 32 matching descriptions |
| `load_skill` | `{"name":"debugging-discipline"}` | Local instructions, revision and directory entries |
| `load_skill` | `{"name":"meridian/deploy-guide"}` | Server identity, manifest revision, verified instructions and list of files |
| `read_skill_file` | `{"name":"meridian/deploy-guide","path":"refs/check.md"}` | The requested text file |

When folding older history, compaction keeps up to four distinct successful
`load_skill` calls and their results, newest first for budget purposes. These
remain tool exchanges. The budget is 10% of estimated context bytes, capped
at 32 KiB. Oversized results and forced eviction leave a reload hint with
the skill name and SHA-256 revision when available. Failed loads are excluded.
Reloading goes through the current catalog and policy checks.
Remote manifests are checked again at load time. If the revision changed,
start a new run to refresh discovery. Dynamic manifests without digests
cannot be loaded. Only configure sources you trust to supply instructions.
The explicit MCP `materialize` action returns the actual guest path under
`/remote-skills/<revision>/mcp/<server>/<skill>/` for hosted calls.
This directory lasts for the run and its dependent jobs. Re-materialize on
a later run. The local skills directory remains untouched.

### Optional skill routing

The stock agent checks the catalog before acting. Manual `load_skill` works
without a second model. To evaluate recommendations on a workload approved
for Gemini, configure these variables in the CLI host environment.

| Setting | Meaning |
|---|---|
| `MOLECULE_SKILL_ROUTING` | `off` (default), `shadow` to record recommendations, or `activate` to request one skill before inference |
| `MOLECULE_DECISIONS_URL` | Full HTTPS URL of the trusted LiteLLM `/v1/decisions` endpoint |
| `MOLECULE_DECISIONS_KEY` | Host credential scoped to `gemini/gemini-decision-2` |
| `MOLECULE_TRACE_FILE` | New JSONL file outside the workspace for the local timeline |

**Both enabled modes send data to the configured provider.** Only enable
them for trusted agents and approved data, including child agents. The stock
agent includes up to 2 KiB of the latest user message, 1 KiB of recent
assistant text and the last 1 KiB of each of three recent tool outputs.
These excerpts may contain source code or sensitive data. They are truncated,
not redacted. Skill tool responses, structured reasoning and tool arguments
are excluded. Up to 64 unambiguous inactive names and descriptions are shared.
Additional skills remain searchable manually. Shadow mode also waits for
the decision so that its latency is measurable.

The router evaluates the assignment and changed evidence before the next
model call. It skips schema repairs and overflow retries. A unique top score
of at least 0.8 can trigger a `load_skill` call through normal policy and
revision checks. A tie, timeout (500 ms), or provider error leaves selection
to the agent. The timeout covers scoring only. Policy approval and MCP reads
can take longer. These defaults are provisional. A recommendation cannot
change actions already issued in the same batch.

In the trace, compare `molecule.skill.route` with `gen_ai.tool` by agent path
and `molecule.skill.id` (SHA-256 of the exact catalog name). Selection,
successful loading and following instructions are distinct events. The
trace records the first two. Decision input tokens are separate from the
main model usage and CLI spend limits.

Rust embedders can attach a `molecule_host::routing::SkillRouter` through
`HostConfig::skill_router`, with a `GeminiDecision` provider or their own
`DecisionProvider`. Upgrade the host before deploying the new stock agent,
which imports `molecule:agent/skill-routing@0.1.0` even when routing is off.
Existing agent components can continue to run without the new import.

### Inspecting a run

Set `MOLECULE_TRACE_FILE` to a new filename outside the workspace before
starting the standalone CLI. For example, run the following from a project.

```sh
MOLECULE_TRACE_FILE="$HOME/molecule-run.ndjson" molecule run "Explain the test suite"
```

Open [the run inspector](tools/trace-viewer.html) locally in a browser and
choose that file. It reads closed spans with relative microsecond timestamps,
parent IDs, model usage, tool and policy timings, and skill revisions where
available. Some spans overlap. A logical tool interval includes policy and
waiting. Provider dispatch is a separate span. The viewer sums model spans only. MCP dispatches
use the active OpenTelemetry context when available and record the outgoing
`traceparent` for correlation.

The CLI and viewer estimate model costs from reported usage, including cache
reads and writes. Separate routing requests are excluded. Missing usage or
unknown prices make the total incomplete (`null` in CLI JSON). A cost limit
requires known prices and cannot account for unreported tokens. Built-in
rates cover selected exact model IDs at standard
[Anthropic](https://platform.claude.com/docs/en/about-claude/pricing)
and [OpenAI](https://developers.openai.com/api/docs/pricing/) rates, assuming
five-minute Anthropic cache writes. Configure custom rates for aliases,
other cache durations, or special pricing. Explicit input pricing also sets
both cache rates unless overridden. Zero is a valid price.

The CLI refuses to overwrite a trace. Traces contain metadata such as model
and tool identifiers. Trajectories can include prompts, reasoning, arguments
and results. Keep both files private. JSON events and trajectories include
streaming deltas with message and block IDs. With `-o FILE` or automatic
trajectory saving, the CLI journals events alongside the destination as
`FILE.<random>.partial.jsonl`. It removes the journal after atomically saving
the final trajectory. After interruption, recover complete JSON lines and
discard any torn last line. Without a journal, chat retains at most 4,096
events or 8 MiB of serialized events for `/save` and marks truncation.

Embedders own their tracing subscriber. Use `EventSink::model_usage_with_cache`
and `estimate_cost` for detailed accounting. Model streams can implement
`reported_usage`, `usage_reported` and `cache_write_tokens` to distinguish
missing counts from zero and preserve usage on failure. Guest usage events
do not charge the CLI meter a second time. Rust callers should handle
optional costs in `UsageSnapshot` and `CostTracker::cost_usd()` and the
fallible optional rates from `pricing_for_model(&model)`.

## Reference

<details>
<summary><strong>CLI flags</strong> (<code>molecule run</code> and <code>molecule chat</code>)</summary>

| Flag | Purpose |
|---|---|
| `-C`, `--workspace DIR` | Directory mounted at `/work` (default: current directory) |
| `-c`, `--continue` | Continue the latest saved session for this workspace |
| `-r`, `--resume ID` | Resume a specific session (`molecule sessions` lists them) |
| `--ephemeral` / `--session FILE` | Save no session, or keep state in an explicit file |
| `--model URL` / `--model-name NAME` | Model endpoint base URL and model name |
| `--api openai\|anthropic` | Wire dialect |
| `--api-key-env VAR` | Host environment variable holding the API key |
| `--action-space tools\|bash` | File tools plus bash (`tools`), or bash only (`bash`) |
| `--mode confirm\|yolo`, `-y`/`--yolo`, `--confirm` | Confirmation mode |
| `--max-turns N`, `--timeout SECS`, `--context-window N` | Step, deadline, and context bounds |
| `--cost-limit USD` | Cancel once estimated spend reaches `USD` |
| `--system-prompt TEXT` / `--system-prompt-file FILE` | Override the default system prompt |
| `--plan` | Enable the `update_plan` tool |
| `--reasoning-effort LEVEL` | Reasoning effort hint (`low`, `medium`, `high`) |
| `--mount HOST:GUEST[:ro\|rw]` | Mount an extra host directory (repeatable; default `ro`) |
| `--skills DIR` | Mount a skills directory read-only at `/skills` |
| `-o`, `--output FILE` | Write the trajectory JSON (`events`, `usage`, `cost_usd`, `answer`) |
| `--json` (`run` only) / `-q`, `--quiet` | NDJSON on stderr plus a JSON summary on stdout, or the final answer only |
| `--components DIR` / `--config FILE` | Override the component directory or config path |

</details>

<details>
<summary><strong>Full <code>config.toml</code> example</strong></summary>

Loaded from `--config FILE` or `$XDG_CONFIG_HOME/molecule/config.toml` (`~/.config/molecule/config.toml`). CLI flags override the file.

```toml
components = "~/.local/share/molecule/components"
action_space = "tools"

[model]
url = "https://api.anthropic.com"
name = "claude-sonnet-5-5"
api = "anthropic"
# Supply the key through an env var OR a shell command (for example macOS Keychain):
api_key_env = "ANTHROPIC_API_KEY"
# api_key_command = "security find-generic-password -w -s molecule-api-key"
# Optional USD prices per 1M tokens, used by --cost-limit and /usage:
# input_cost_per_mtok = 3.0
# output_cost_per_mtok = 15.0
# cached_input_cost_per_mtok = 0.30
# cache_write_cost_per_mtok = 3.75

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

# Allowlisted Git remotes (absent = all remote Git operations are denied)
[[git.remotes]]
url = "https://github.com/my-org/"
token_env = "GITHUB_TOKEN"

# Host-mediated HTTP egress for js.wasm (absent = all fetch() calls are denied)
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

</details>

<details>
<summary><strong>Where state lives</strong></summary>

- Config: `$XDG_CONFIG_HOME/molecule/config.toml`
- Components: `$XDG_DATA_HOME/molecule/components`
- Compiled `.cwasm` cache: `$XDG_CACHE_HOME/molecule/compiled` (keyed by SHA-256; safe to delete)
- Sessions and trajectories: `$XDG_STATE_HOME/molecule/{sessions,trajectories}` (never written inside `/work`, never contain credentials)

</details>

## Embedding in Rust

Use `molecule-host` and `molecule-mcp` to run agents inside your own CLI, IDE, or multi-tenant server:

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

async fn example(model_provider: Arc<dyn molecule_host::hooks::ModelProvider>) -> anyhow::Result<()> {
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
    Ok(())
}
```

- **Your own server discovery and middleware:** implement `molecule_mcp::ServerSource` for credential rotation or per-request tool filtering, and `molecule_mcp::CallInterceptor` for host-side file brokering or custom middleware.
- **Model roles** — `HostConfig::model_provider` sets the default. Use
  `compaction_provider` for summaries and `subagent_provider` for child
  agents, including background jobs. Each unset role uses the primary
  provider. The host records `molecule.model.role` on each model span.
  Rebuild the stock agent and host together for the new `chat.compact`
  import. Existing guests using only `chat.complete` remain compatible.
- **Background jobs:** attach `molecule_host::jobs::SessionJobs::new()` with `HostConfig::jobs(...)` so background commands, services, and subagents outlive a single turn.
- **wasmCloud:** `molecule-wasmcloud::MoleculePlugin::new(HostConfig)` plugs into `wash-runtime`'s `HostBuilder::with_plugin` to run Molecule agents on wasmCloud hosts.

## Performance

Measured on Linux x86_64 (AMD Ryzen 9 9950X, 4 vCPUs under KVM, Wasmtime 48.0.3), release build, warm `.cwasm` cache, mock model:

| Benchmark | Measured |
|---|---|
| Agent run start | `2.39 ms` p50 |
| Command spawn (`true` / `echo`) | `0.31 ms` p50 |
| `python3 -c "print('ready')"` | `1.33 ms` p50 |
| Subagent start (parent to first child event) | `2.61 ms` p50 |
| `git log` / `git diff` / `git status` (libgit2 in Wasm) | `14.32 ms` / `20.44 ms` / `24.08 ms` p50 |
| Idle host, full component set loaded | `178.49 MiB` RSS |
| 100 agents waiting on the model | `204.11 MiB` RSS (`123 ms` to start all 100) |
| 1,000 agents waiting on the model | `561.38 MiB` RSS (`~0.39 MiB` per agent, `1.40 s` to start all 1,000) |

The latency rows and the idle figure are documented, with method and machine details, in [`docs/perf/results.md`](docs/perf/results.md). That document also records one missed target: idle host memory was meant to stay under 100 MiB.

The concurrent-agent rows come from the `density-memory` example, which you can run yourself. It uses an in-process mock model, so it makes no API calls:

```sh
cargo run -p molecule-host --release --example density-memory
```

## Repository layout

```
wit/                   WIT interface packages (agent, model, process, tools, policy, git)
crates/
  molecule/            Agent SDK (ReAct loop, compaction, brush shell, tools, skills)
  molecule-host/       Wasmtime host runtime, sandboxing, jobs, HTTP egress
  molecule-mcp/        Host-side MCP client and JS Code Mode
  molecule-cli/        The `molecule` CLI (`chat`, `run`, `sessions`, `components`, `config`)
  molecule-wasmcloud/  wash-runtime plugin
agents/
  molecule-agent/      The stock general-purpose agent component
commands/              Build recipes for the Wasm commands (bash, git, coreutils, rg, jq, python3, sqlite3, js)
docs/specs/            Design specification
docs/perf/             Benchmarks and measured results
spikes/                Throwaway feasibility prototypes
```

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.

Command components bundle third-party open-source software under their own licenses: libgit2 (GPLv2 with linking exception), uutils and brush (MIT), ripgrep (MIT/Unlicense), CPython (PSF), SQLite (public domain), and StarlingMonkey/SpiderMonkey (Apache-2.0/MPL-2.0). Each recipe records its pinned upstream source and license.
