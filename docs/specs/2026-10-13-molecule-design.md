# molecule — wasm agents for Daimyo

Status: design, 2026-10-13. Decisions below are backed by the spikes in
`spikes/README.md` (measured on aether's wasmCloud 2.10.3).

## 1. Goal

Daimyo agents whose work is model calls plus a shell, files, git and Python
run as WebAssembly on wasmCloud instead of a Kata VM per task:

| | Kata task (today) | molecule task |
|---|---|---|
| Task start | ~4.5 s (VM, sidecar, harness) | target < 100 ms (measured 6–30 ms per request) |
| Memory per running task | 256Mi–4Gi + sidecar + VM | a few MB of instance state |
| Isolation | microVM | wasm instance per task, per command |

Kata stays for agents that need Node, a browser, or arbitrary Linux binaries
(Claude Code, Codex, frontend work). molecule is a second runtime behind the
same Daimyo contract, not a replacement.

## 2. What an agent gets

- **Shell**: bash semantics via brush (Rust, in-process), with external
  commands spawned as separate wasm components.
- **Commands** (each a precompiled `wasi:cli/command` component): coreutils
  (uutils), `rg`, `jq` (jaq), `git` (a thin Rust CLI over git2-rs, linked
  against libgit2 built for WASI; `lg2` measured 8–21 ms and ~5 MB per
  command), `python3` (CPython, pre-initialised), `sqlite3`.
- **Files**: a per-task workspace directory, the task's only filesystem.
- **Network**: none directly. Models, MCP tools and git remotes go through the
  Daimyo gateway under the agent's grants (§5).

Out of scope: Node/npm, browsers, native binaries, GPU.

## 3. Components

```mermaid
flowchart LR
  E[Daimyo engine] -- "A2A message/stream + task token" --> H
  subgraph host [molecule-host: wasmCloud host group 'daimyo']
    H[harness component] -- "molecule:process/spawn" --> P[command components<br/>coreutils, rg, jq, git, python3]
    H -.- W[(per-task workspace)]
    P -.- W
  end
  H -- "only allowed egress" --> G[daimyo-gateway]
  G --> L[LiteLLM: per-task budget]
  G --> M[MCP grants: allow/ask/deny]
  G --> R[git remotes: grant credentials]
  W <-- "session save/restore" --> S[(org S3 bucket)]
```

### 3.1 Harness (`molecule-harness`, Rust, wasm32-wasip2)

Exports `wasi:http/incoming-handler` and speaks Daimyo's existing agent
contract (A2A `message/stream`, `/readyz`, agent card), so the engine needs a
launcher backend, not a new protocol. One harness serves every molecule agent;
the agent's system prompt, model, action space and grants come from the
revision config, as for the built-in `claude-code` harness.

The loop follows arXiv 2609.20804 ("An Empirical Study of Harness Design for
Coding Agents"):

- **ReAct loop**: model call → tool calls → observations, streamed as Daimyo
  events.
- **Action space**, per agent: `bash` (default; capable models do best and
  cheapest with bash only), or `bash` plus `read_file`, `write_file`,
  `edit_file`, `glob`, `grep` for bash-weak models.
- **Context management, staged**: at 60% of the window replace stale bulky
  tool outputs in the middle region with stubs; at 85% fold the oldest middle
  turns into a running summary (a tool-free call to the same model). The
  system prompt, the task and the recent turns stay verbatim. No recall store:
  the paper finds it rarely used and accuracy-neutral.
- **Planning**: an optional `update_plan` tool, on by default; the current
  plan is injected each turn, not stored in history.
- **Stuck detection**: after 5 identical consecutive calls inject a one-time
  nudge; after 8 identical failing calls end the task.
- **Structured answers**: an operation's `outputSchema` is enforced on the
  final answer, as the other harnesses do.

### 3.2 Shell

brush (sd2k fork, pinned; move to upstream brush when its wasm support lands)
runs inside the harness instance. Lessons from the spike are design rules:

- Output is captured through brush's open-file table
  (`ExecutionParameters::set_fd`), never shell redirection (WASI has no dup2).
- Every spawned command receives brush's tracked cwd explicitly; nothing
  relies on the process cwd (WASI has no real chdir).
- `printf`, `grep -r`, `ls`, … come from uutils/ripgrep components, not
  hand-rolled builtins.

### 3.3 Host (`molecule-host`)

A wasmCloud host binary built on `wash-runtime` (wasmCloud's "custom host"
path), deployed as the `daimyo` host group. It adds two things a stock host
cannot do:

1. **Per-task workspace scoping.** Each request's store preopens only
   `<volume>/<task-id>` as `/work`, chosen from the authenticated task id the
   engine sends. A stock host preopens a volume per workload, which would let
   one task read another's files; per-request scoping makes isolation
   structural.
2. **`molecule:process` plugin.** `spawn(cmd, args, env, cwd, stdin)` returns
   a child with streamed stdout/stderr and an exit code. The host instantiates
   the named command component from its registry in a fresh store with the
   same workspace preopen, an epoch deadline, a memory cap and no sockets.
   Components are precompiled when the host starts (gogit: ~500 ms cold vs
   12–16 ms precompiled; the git component: ~25 ms per command).

The command registry is versioned with the host image: each command is a
component built in this repo (`commands/`), pinned by digest.

### 3.4 Gateway (`daimyo-gateway`, in the Daimyo repo)

The Kata sidecar's grant logic as a shared service, keyed by task token:
model proxy (LiteLLM, per-task budget accounting), MCP proxy (allow/ask/deny,
approvals, audit), and a git smart-HTTP proxy for `git` grants (allowed
remotes, credentials from the grant, `push` optionally `ask`). The git
command's custom libgit2 transport speaks smart HTTP to it over `wasi:http`;
credentials never enter wasm memory. The
harness workload's `allowedHosts` is the gateway alone.

### 3.5 Workspace and sessions

A task's workspace is `<volume>/<task-id>` on the host's local volume and is
deleted when the task ends. Sessions save it to the org bucket when they go
cold and restore it on resume, exactly as Kata sessions do (§11a.2 of the
Daimyo spec), so a session can resume on any host.

## 4. Daimyo integration

- Agent spec gains `runtime: molecule` (Kata stays the default); the revision
  config carries the harness settings above.
- Launcher backend `MoleculeBackend`: one `WorkloadDeployment` per agent
  revision on the `daimyo` host group (deployed once, ~4 s; reused by every
  task); per task the engine mints grants into the gateway (no Secret, no pod)
  and opens the A2A stream to the revision's Service with the task token.
- Conformance: the existing conformance kit runs against molecule agents
  unchanged; that is the acceptance bar for the backend.

## 5. Security model

- One wasm instance per task request; one per spawned command.
- Filesystem: only the task's workspace, by preopen.
- Network: the harness reaches the gateway only (`allowedHosts`); commands
  have no sockets.
- Credentials: held by the gateway, scoped by task token and grant.
- Hooks and processes: none exist; git hooks never run.

## 6. Performance targets

| Path | Target | Evidence |
|---|---|---|
| Task start (request → first event, excluding model) | p50 < 100 ms | brush probe 6–30 ms end to end |
| Command spawn (precompiled) | p50 < 10 ms | gogit 12–16 ms incl. work |
| git status/diff/log | p50 < 50 ms | libgit2 `lg2` 8–21 ms |
| Host memory, idle | < 100Mi | 2.10.3 host idles at 7–32Mi |

Each is a Grafana panel from the host's and harness's own metrics.

## 7. Repository layout

```
harness/     molecule-harness (Rust component)
host/        molecule-host (Rust, wash-runtime + plugins), container image
commands/    build recipes for command components (uutils, ripgrep, jaq,
             git = Rust CLI over git2-rs + patched libgit2, python3, sqlite3)
wit/         molecule:process and any other molecule WIT packages
spikes/      throwaway feasibility work (not built by CI)
docs/specs/  this document
```

## 8. Milestones

1. **Host and commands**: `molecule-host` with per-task workspace scoping and
   the process plugin; command components built and precompiled; measured
   against §6.
2. **Harness**: agent loop, action spaces, staged context management, stuck
   detection, A2A contract; runs against a test model endpoint.
3. **Daimyo**: gateway (model + MCP), `MoleculeBackend`, `runtime: molecule`;
   conformance kit passes.
4. **Git remotes and sessions**: gateway git proxy, workspace save/restore.

## 9. Risks

- brush is a fork today; upstream wasm support is in progress.
- wash-runtime's embedding API moves quickly (2.x minor releases add plugin
  APIs); pin the version and upgrade deliberately.
- libgit2 needs three small WASI patches and a compat file (spikes/lg2-wasi);
  carry them until libgit2 takes WASI support upstream. Dulwich (complete,
  ~37 MB per command) is the fallback git.
- python3 is a ~25 MB pre-initialised component; its memory per instance is
  the main host sizing input. CPython-on-WASI builds differ (one lacks zlib);
  the build recipe pins the componentize-py runtime, which has it.
