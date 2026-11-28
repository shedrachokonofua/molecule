# molecule

**Rust WebAssembly agents.** Build AI agents as wasm components that get a
bash shell, a workspace, git and other tools — and start in milliseconds.

## Why

Agents that write code or run shell commands usually get a container or a
microVM per task: seconds to start, hundreds of megabytes each. molecule runs
each agent run as a wasm instance instead:

| | microVM per task | molecule |
|---|---|---|
| Start | ~4.5 s | a few milliseconds per request |
| Memory | 256 MiB+ | 178.49 MiB idle host with the built component registry |
| Isolation | VM | wasm instance per run and per command |

The numbers behind the molecule column are in
[docs/perf/results.md](docs/perf/results.md).

The trade-off: agents get a curated toolset compiled to wasm (`bash`, `git`,
`coreutils`, `rg`, `jq`, `python3`, `sqlite3`, and `js`/`bun`/`node`/`tool`
powered by StarlingMonkey SpiderMonkey with TypeScript stripping), not
arbitrary Linux binaries. Agents that need native C/Rust toolchains, a real
browser, or OS-level daemons are a poor fit.

## What's in the box

- **SDK** — the `molecule` crate: a ReAct agent loop, bash-first or file-tool
  action spaces, staged context management (compaction), plan tracking, stuck
  detection, structured answers, multi-turn sessions as a serialized state,
  steering and cancel mid-run, subagents through a `task` tool, per-tool-call
  approvals, skills, and a bash shell (brush) over the workspace. Compile your
  agent to `wasm32-wasip2`.
- **Stock agent** — `molecule-agent`, a general agent built with the SDK,
  configured by system prompt, model and action space. No code needed.
- **Host** — `molecule-host`, a wasmtime embedder that runs agent components:
  per-run workspaces, extra read-only/read-write host mounts, configurable HTTP
  egress policies, session-owned background jobs, a registry of command
  components, and the imports agents need (models, tools, git remotes) as
  traits you implement.
- **MCP & Code Mode** — `molecule-mcp`, a host-side Rust crate implementing an
  MCP `2025-11-25` + `2026-07-28` Streamable HTTP client (shared tool &
  verified skill caches, Tasks polling, MRTR + elicitation pause/resume,
  Events, Skills, Resources, Prompts) and harness-side JS/TS Code Mode over
  `js.wasm`. MCP runs in the host — not as a wasm component — so credentials,
  connection pools, and policy checks never enter the sandbox.
- **CLI** — `molecule run`, the reference embedder (including `[[mcp]]`
  servers and Code Mode out of the box).
- **Commands** — tools as wasm components that agents spawn from their shell:
  `bash` (brush), `git` (libgit2), coreutils (uutils), `rg`, `jq`, `python3`,
  `sqlite3`, and `js`/`bun`/`node`/`tool` (StarlingMonkey SpiderMonkey + TS).
- **wasmCloud plugin** — `molecule-wasmcloud` runs agents on wasmCloud host
  groups.

Subagents share one compiled component and prepared linker, then execute in
fresh stores with separate memory and workspace limits. A queued child does
not compile or instantiate before it acquires an execution slot.

```sh
cd repo && molecule chat                              # interactive REPL (confirm/yolo/human modes)
molecule run "find why the parser test fails and fix it"
molecule run -c -o run.traj.json "now add a regression test"
```

## How it works

```
             ┌──────────────── your program / molecule CLI ────────────────┐
  request ──▶│  molecule-host (wasmtime)                                    │
             │   ┌──────────────────────┐   molecule:process/spawn          │
             │   │ agent component      │ ─────────────▶ git, rg, python3,  │
             │   │ (SDK: loop + shell)  │                js/ts (one wasm    │
             │   └──────────┬───────────┘                instance per cmd)  │
             │              │ /work (only this run's directory)             │
             │   imports: molecule:model, molecule:tools, molecule:git ─────┼──▶ molecule-mcp +
             └──────────────────────────────────────────────────────────────┘    your host code:
                                                                                  MCP servers, keys,
                                                                                  policy, budgets
```

Agents have no sockets. Everything outside the agent's memory — model calls,
extra tools, git remotes — is a WIT import the embedder implements, so
credentials and network policy stay in the host program. molecule defines the
interfaces; it knows nothing about who implements them.

| WIT package | Purpose |
|---|---|
| `molecule:agent` | the agent's entry point (`run`, with session state in and out), control (steer, approve, cancel), events, and subagent `spawn` |
| `molecule:model` | chat completions, provided by the embedder |
| `molecule:process` | spawn a command component |
| `molecule:tools` | optional embedder-provided tools (e.g. MCP) |
| `molecule:policy` | allow, deny or ask before each tool call |
| `molecule:git` | git remote access with embedder-held credentials |

## Subagents

The stock agent exposes `task` while its remaining spawn depth is positive.
Configure the CLI's policy in its TOML config:

```toml
[subagents]
max_depth = 2
max_concurrency = 4
```

These are the defaults. Each child runs in a fresh store, inherits one less
depth, and shares its parent's remaining deadline, including while awaiting
host providers or a concurrency slot. Completed child model turns are charged
to every ancestor immediately, even if a child is later canceled. Sibling
spawns beyond the concurrency limit queue; canceling a parent stops its descendants.

Sequential tasks share `/work` by default; parallel tasks default to read-only.
A task can explicitly request `shared`, `read-only`, or an empty `scratch`
workspace, and an optional subpath can only narrow its access. Read-only
subpaths must already exist; narrowing cannot create directories. Child events
carry paths such as `root/child-1`. Embedders set the same limits through
`HostConfig::spawn_policy`; cloned registries reuse compiled agent binaries,
but every execution keeps its own store and workspace.

### Session-owned jobs

Embedders can attach a `molecule_host::jobs::SessionJobs` registry through
`HostConfig` to retain whole Bash commands and subagents outside a reply's
Wasmtime store. The registry owns execution and output; dropping a guest job
resource does not stop it. `end_reply` stops foreground jobs only, whereas
`stop_session` stops all jobs. Configure the session job deadline separately
from the reply deadline. Commands remain wasm components, not host OS shells.

Registration is acknowledged by the host observer before a prepared command
or agent begins execution. A refused registration aborts the prepared work.
Service readiness matches command stdout and remains distinct from exit;
commands do not gain sockets or host process capabilities.

When embedding concurrent approval flows, provide `HostConfig::job_generation`
and override `PolicyHook::check_for_job` and `ControlSource::poll_for_job`.
Both receive the same generation/native-id identity, so approvals must be
queued to the addressed job rather than drained by a different run. Waits use
the waiting reply's cancellation flag, not the reply that launched the job.
Session jobs retain their origin, and their model usage does not mutate the
spawning reply's ancestor totals. Output reads preserve UTF-8 boundaries.

## wasmCloud embedding

`molecule-wasmcloud::MoleculePlugin::new(HostConfig)` registers Molecule's
interfaces with an in-process wash-runtime host via `HostBuilder::with_plugin`.
Deploy one agent component per workload with a read-write host-path volume
mounted at `/work`, then call `MoleculePlugin::run` with the workload ID,
the same directory as a `Workspace`, a `RunRequest`, and a `ControlSource`.
The plugin checks the actual preopened directory identity before invoking the
agent; a different workspace or a missing/read-only `/work` mount is rejected.
The agent's file tools and spawned commands therefore share one workspace.
Calls on the same workload are serialized; different workloads keep separate
run state. The plugin uses the pinned wash-runtime revision in `tools/pins.env`.

## Git remotes

The git command has no sockets. `clone`, `fetch`, `pull` and `push` reach a
remote only through the CLI's HTTP hook, and only when the remote's URL is
covered by an entry in the config file:

```toml
[[git.remotes]]
url = "https://git.example/org/"
token_env = "GIT_TOKEN"

[[mcp]]
name = "docs"
url = "https://mcp.example.com/mcp"
token_env = "DOCS_MCP_TOKEN"
```

`url` is a prefix: `https://git.example/org/` allows that host and path, and
does not allow `https://git.example/org-other/` or any other host. The
longest matching prefix wins. `token_env` names a host environment variable
whose value is sent as an `Authorization` header (`Basic`, username
`x-access-token`); omit it for an anonymous remote. The variable's value is
read by the CLI and never handed to the agent or the git component. A URL
that matches nothing is refused before any request is made, and redirects are
not followed, so a credential cannot be sent to a host outside the list.
With no `[[git.remotes]]` entries every remote is denied.

## MCP & Code Mode

MCP runs in the host via `molecule-mcp` — not as a wasm component — so server
credentials, connection pools, runner-wide tool/skill caches, and policy hooks
stay outside the guest sandbox. Agents and Code Mode scripts reach MCP servers
strictly across the typed `molecule:tools` WIT boundary.

Configure Streamable HTTP MCP servers in `config.toml`:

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

- **Lazy discovery** — up to 24 tools are exposed directly as
  `mcp__<server>__<tool>`; beyond 24 tools, `molecule-mcp` collapses them behind
  `mcp__molecule__search_tools` and `mcp__molecule__call_tool` to keep prompts
  compact.
- **MCP `2026-07-28` extensions** — automatically exposes capability-gated
  meta-tools for Resources, Prompts, Events (SEP-3415), and Skills (SEP-2640),
  polls MCP Tasks to completion, serializes mutating (`readOnlyHint == false`)
  calls FIFO, and supports MRTR + elicitation pause/resume.
- **Harness-side JS/TS Code Mode** — when `js.wasm` is present alongside MCP
  servers, `molecule-mcp` exposes `mcp__molecule__code_mode` (and `js`/`tool`
  in bash), running agent-written TypeScript/JavaScript inside a sandboxed
  SpiderMonkey wasm instance with typed `tools` and `mcp.<server>.<tool>(args)`
  proxies routed back through `PolicyHook` and host-side `molecule-mcp`.

Embedders such as Daimyo reuse `molecule-mcp` directly via its `ServerSource`
and `CallInterceptor` traits (e.g. for dynamic grant updates, custom meta-tool
namespaces, or binary file brokering).

## Install

```sh
cargo install --git https://gitlab.home.shdr.ch/so/molecule.git molecule-cli
molecule components update
```

`molecule components update` downloads the agent and command components that
CI built on `main` (the `components` job's artifacts), checks each against the
published `SHA256SUMS`, and only then replaces the installed set in
`$XDG_DATA_HOME/molecule/components` (default
`~/.local/share/molecule/components`). `--from URL` downloads from elsewhere
(`{file}` in the URL stands for each file name) and `--dir DIR` installs
elsewhere.

To build the components yourself you need a Rust toolchain with the
`wasm32-wasip1` and `wasm32-wasip2` targets, plus `wasi-sdk` and `cmake` for
the C components, which this repository fetches into `.tools/` (Linux x86_64):

```sh
bash tools/fetch-tool.sh wasi-sdk
bash tools/fetch-tool.sh cmake
scripts/build-components.sh
cargo install --path crates/molecule-cli
```

`scripts/build-components.sh` builds every command component and the stock
agent into `target/components/`; point runs at it with `--components`,
`MOLECULE_COMPONENTS` or the config file's `components`.

## Run & Interactive Chat

**Single-shot (`molecule run`):**

```sh
molecule run "find why the parser test fails and fix it"
molecule run --confirm --cost-limit 2.0 -o run.traj.json "refactor the lexer"
molecule run --json "summarize open TODOs"
```

**Interactive REPL (`molecule chat`):**

```sh
molecule chat                          # starts in confirm mode on a TTY
molecule chat -y "audit auth routes"   # start directly in YOLO mode with an initial task
molecule config show                   # inspect resolved config (secrets redacted)
```

Modeled after `mini-swe-agent`, `molecule chat` runs a persistent multi-turn
session with session-owned background jobs, interactive MCP MRTR elicitation
prompts, and live mode switching:

- **Confirm mode (`/c`, default on a TTY):** read-only tools and `[agent] auto_approve`
  regexes run automatically; mutating calls pause for approval — press **Enter/`y`**
  to approve, **`/y`** to switch to YOLO, **`/u`** to drop into the sandboxed
  Wasm `bash` shell, **`/q`** to cancel, or type **any text** to reject with
  feedback delivered straight back to the model.
- **YOLO mode (`/y`, `-y` / `--yolo`):** execute every proposed tool call immediately.
- **Human mode (`/u` or `!<cmd>`):** run shell commands directly inside
  Molecule's sandboxed `bash.wasm` over `/work` (sharing mounts, HTTP egress
  policy, and MCP bridge — never touching the raw host shell).
- **REPL commands:** `/c`, `/y`, `/u`, `!<cmd>`, `/mode`, `/usage` (`/cost`),
  `/save [FILE]`, `/clear`, `/help`, `/exit`.

The agent works in the current directory, mounted at `/work`; `-C DIR`
(`--workspace`) picks another. Flags shared across `run` and `chat`:

| Flag | Purpose |
|---|---|
| `-c`, `--continue` | continue the latest session of this workspace |
| `-r`, `--resume ID` | resume a saved session of this workspace |
| `--ephemeral` | save no session for this run |
| `--session FILE` | resume from and write back to this file instead |
| `--model URL` | model endpoint base URL |
| `--model-name` | model name sent to the endpoint |
| `--api openai\|anthropic` | the dialect the endpoint speaks |
| `--api-key-env VAR` | environment variable holding the API key |
| `--action-space tools\|bash` | file tools plus bash, or bash only (default `bash`) |
| `--mode confirm\|yolo`, `-y`/`--yolo`, `--confirm` | execution confirmation mode |
| `--max-turns N`, `--timeout SECS`, `--context-window N` | turn, deadline, and context bounds |
| `--cost-limit USD` | cancel the run once estimated token spend reaches USD |
| `--system-prompt TEXT`, `--system-prompt-file FILE` | custom system prompt |
| `--plan` | enable the `update_plan` tool |
| `--reasoning-effort LEVEL` | forward reasoning effort hint (`low`, `medium`, `high`) |
| `--mount HOST:GUEST[:ro\|rw]` | attach extra host directory mounts (repeatable; default `ro`) |
| `-o`, `--output FILE` | write structured JSON trajectory (`events`, `usage`, `cost_usd`, `answer`) |
| `--json` (`run` only) | stream NDJSON events to stderr and structured JSON summary to stdout |
| `-q`, `--quiet` | suppress stderr trace; print only the final answer |
| `--skills DIR` | skills directory, mounted read-only at `/skills` |
| `--components DIR` | components directory |
| `--config FILE` | config file |

**Config.** Settings that stay the same across runs live in a TOML file,
`--config` or `$XDG_CONFIG_HOME/molecule/config.toml` (default
`~/.config/molecule/config.toml`) when it exists. A flag that is present wins
over the file. Run `molecule config show` to inspect the resolved settings with
all secrets redacted.

```toml
components = "~/.local/share/molecule/components"
action_space = "tools"

[model]
url = "https://api.example.com/v1"
name = "claude-sonnet-4-5"
api = "anthropic"
# The key: an environment variable, or a command that prints it.
api_key_env = "MODEL_API_KEY"
# api_key_command = "cat ~/.config/molecule/api-key"
# Optional cost rate overrides (USD per 1M tokens)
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

[[git.remotes]]
url = "https://git.example/org/"
token_env = "GIT_TOKEN"

# Optional host-mediated HTTP egress for js.wasm (default: deny all)
[[http.direct]]
host = "api.github.com"
methods = ["GET"]
path_prefixes = ["/repos/"]

[[http.routes]]
virtual_authority = "internal.api"
upstream_base = "https://upstream.example.com/v1"
token_env = "INTERNAL_API_TOKEN"

[[mounts]]
host = "~/docs"
guest = "/docs"
mode = "ro"

[[mcp]]
name = "docs"
url = "https://mcp.example.com/mcp"
token_env = "DOCS_MCP_TOKEN"
```

**API key.** `api_key_env` names the variable holding the key. Without it,
`api_key_command` runs through `sh -c` and its trimmed output is the key, as
Claude Code's `apiKeyHelper` does; `security find-generic-password -w -s NAME`
reads it from the macOS Keychain. An unset variable, a failing command or an
empty key stops the run.

**Components.** A run loads `--components`, else `$MOLECULE_COMPONENTS`, else
the config file's `components`, else the directory `components update`
installs into. A components directory inside the workspace is refused, since
the agent could change what later runs execute. Compiled components are cached
in `$XDG_CACHE_HOME/molecule/compiled` (default `~/.cache/molecule`), keyed by
each `.wasm`'s SHA-256, so a replaced component is recompiled; deleting the
cache is always safe.

**Sessions.** Every run is saved as a session of its workspace in
`$XDG_STATE_HOME/molecule/sessions` (default `~/.local/state/molecule`), one
directory per workspace keyed by a hash of its path, and the run prints the
session id on stderr. `-c` continues the latest session of the workspace,
`-r ID` a chosen one, and `molecule sessions` lists them. `--ephemeral` saves
nothing; `--session FILE` reads and writes that file instead. A session holds
conversation state only, never credentials, and nothing is written into the
workspace.

**Git allowlist.** Remote git works only for URLs covered by a
`[[git.remotes]]` entry, as described above. With no entries every remote is
denied.

**Subagents.** The `[subagents]` table sets how deep children may nest and how
many run at once. The stock agent exposes its `task` tool only while spawn
depth remains.

## Performance

[docs/perf/results.md](docs/perf/results.md) reports the spec §7 paths — run
start, command spawn, `git status`/`diff`/`log`, idle host memory, subagent
start and `python3` spawn — measured on the CI machine, each against its
target.

## Repository layout

```
docs/specs/   design
docs/perf/    measured performance against the spec §7 targets
spikes/       feasibility experiments (throwaway; each has its own build script)
wit/          WIT packages
crates/       molecule, molecule-host, molecule-mcp, molecule-cli, molecule-wasmcloud
agents/       molecule-agent
commands/     build recipes for the command components
```

## Building the spikes

The spikes are standalone experiments with their own scripts (Linux x86_64;
they use nix for toolchains and fetch wasi-sdk on first run):

```sh
cd spikes/lg2-wasi && ./build.sh          # libgit2 + lg2 as a WASI component
cd spikes/gogit-wasi && ./build.sh        # go-git CLI for wasip1
cd spikes/dulwich-wasi && ./fetch.sh      # Dulwich on CPython-for-WASI
```

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in molecule by you, as defined in the Apache-2.0
license, shall be dual licensed as above, without any additional terms or
conditions.

Command components bundle third-party software under their own licenses:
libgit2 (GPLv2 with linking exception), uutils and brush (MIT), ripgrep
(MIT/Unlicense), CPython (PSF), StarlingMonkey/SpiderMonkey (Apache-2.0/MPL-2.0). Each command's build recipe records its
license.
