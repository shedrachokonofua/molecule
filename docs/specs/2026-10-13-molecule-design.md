# molecule — Rust wasm agents

Status: design, 2026-10-13. Decisions are backed by the spikes in
`spikes/README.md` (measured on wasmtime and wasmCloud 2.10.3).

## 1. What molecule is

A toolkit for building and running AI agents as WebAssembly components, with
no dependency on any control plane:

- **SDK** (Rust): write an agent as a wasm component — the agent loop,
  tools, context management, and a bash shell over a workspace.
- **Agent** (`molecule-agent`): a ready-made general agent built with the SDK,
  configured by prompt, model and action space; most users never write code.
- **Host** (Rust): runs agent components — a wasmtime embedder library and a
  `molecule` CLI — and provides what agents import: models, commands,
  workspace.
- **Commands**: tools as wasm components (`git`, coreutils, `rg`, `jq`,
  `python3`, `sqlite3`) that agents spawn from their shell.

Everything an agent touches outside its own memory comes through WIT imports
the embedder implements. molecule defines those interfaces; it does not know
who implements them. Daimyo is one embedder (§8), alongside the standalone
CLI, wasmCloud, or any wasmtime program.

Why wasm: a task starts in milliseconds instead of seconds (measured 6–60 ms
per request vs ~4.5 s for a Kata VM), costs megabytes instead of hundreds, and
is isolated per task and per command by construction.

Out of scope: Node/npm, browsers, arbitrary native binaries, GPU. Agents that
need those stay on container/VM runtimes.

## 2. Interfaces (WIT)

molecule's contract is a small set of WIT packages, versioned in `wit/`:

| Package | Direction | Purpose |
|---|---|---|
| `molecule:agent/run` | agent exports | `run(request) -> outcome`, with `request` = input, config (system prompt, action space, limits), and an optional session state (§2.2); `outcome` carries the answer and the new session state |
| `molecule:agent/control` | agent imports | `poll() -> list<control>`: steering messages, approval decisions and cancel, delivered between steps (§2.3) |
| `molecule:agent/events` | agent imports | `emit(event)`: final events (text, reasoning, tool call, tool result, plan, usage) and live deltas (§2.1) — the agent's progress, streamed to the embedder |
| `molecule:agent/spawn` | agent imports (optional) | start subagents and wait for their outcomes (§2.4) |
| `molecule:model/chat` | agent imports | one chat-completion call (messages, tools) returning a stream of deltas and a final message; the embedder decides which provider, credentials and budget |
| `molecule:process/spawn` | agent imports | run a named command with args, env, cwd, stdin; stream stdout/stderr; exit code |
| `molecule:tools/call` | agent imports (optional) | extra tools the embedder offers (e.g. MCP), listed and invoked by name |
| `molecule:policy/check` | agent imports | allow, deny or ask for each tool call before it runs (§2.5) |
| `wasi:filesystem` | agent imports | the workspace, preopened as `/work`; skills, read-only, as `/skills` (§2.6) |
| `molecule:workspace/remote` | agent imports | an embedder's remote workspace (e.g. a VM worktree) that the shell and file tools act on instead of `/work`; `describe()` is `none` for a local run (`2026-12-19-remote-workspace.md`) |
| `wasi:clocks`, `wasi:random` | agent imports | as usual |

No `wasi:sockets` and no `wasi:http`: an agent reaches the outside only
through `model`, `tools` and the commands the host chooses to provide. That
keeps credentials out of the component and makes network policy the
embedder's decision.

### 2.1 Live deltas

An agent streams its output while it is produced, not only when a message
ends. A delta is `{msg, block, kind, offset, text}`:

- `msg`: the model message id, unique within a run; `block`: the content
  block's index within that message.
- `kind`: `text`, `reasoning`, `tool-args` (a tool call's arguments as the
  model writes them) or `tool-output` (a running command's stdout/stderr).
- `offset`: Unicode scalar values of this block already sent before `text`; a
  block's first delta has offset 0.

The final `text` and `reasoning` events carry the same `msg` and `block`, so
an embedder knows which deltas they replace. Deltas are lossy by design: an
embedder may drop, coalesce or not forward them, and a consumer that missed
some (or joined mid-block, seeing a first offset above 0) waits for the final
event, which is always authoritative. Deltas are never part of the agent's
history or any persisted transcript.

### 2.2 Sessions

A run is one turn; a conversation is many runs over one session state. The
SDK serializes its state at the end of each run — the transcript as compaction
left it, the running summary, the plan, compaction counters and pending
tool-call ids — as a versioned opaque blob in `outcome.session`. The embedder
stores it and passes it back in the next `request.session`; the agent resumes
exactly where the conversation stood, with compaction already applied. The
workspace persists separately (the embedder's directory), so a session is
state blob plus workspace and needs no long-lived instance: a resumed turn
costs one instance start (tens of milliseconds). Unknown or newer state
versions are refused with an error, never guessed. The state never contains
credentials (the agent never holds any).

### 2.3 Steering and cancel

The SDK calls `control.poll()` between steps (before each model call and after
each tool result) and applies what it gets:

- `steer(message)`: appended as a user message before the next model call, so a
  person can redirect a running turn without restarting it;
- `approval(id, decision)`: resolves a pending `ask` (§2.5);
- `cancel(reason)`: the loop stops at the next step, emits a final `canceled`
  outcome with its session state (the turn's work so far is kept), and returns.

Cancel is cooperative first. If the agent has not returned within the
embedder's grace period, the host stops it with wasmtime epoch interruption;
the session then resumes from the previous state.

### 2.4 Subagents

`spawn(request) -> subagent` starts a child run in a new instance — the same
agent component or a named agent from the host's registry — with its own
context window, and `subagent.wait() -> outcome` returns only its final answer
(and usage) to the parent. This keeps exploration and parallel work out of the
parent's context; at tens of milliseconds per instance, spawning is cheap.

- Workspace: `shared` (same `/work`), `read-only` (same files, writes refused)
  or `scratch` (an empty directory of its own); `shared` is the default only for
  sequential use, parallel children default to `read-only`.
- Limits: the host enforces a maximum depth and a maximum number of concurrent
  children per run; model spend is charged to the parent run's budget, so the
  embedder sees one bill per turn.
- Events: a child's events reach the embedder tagged with its path
  (`parent/child-2`), so a UI can fold them under the tool call that spawned it.
- Cancel propagates: canceling the parent cancels its children.

The SDK exposes this to the model as a `task` tool
(`{description, prompt, agent?, workspace?}`, several in one turn run in
parallel up to the limit). Children cannot spawn beyond the depth limit; the
tool is absent at the deepest level.

### 2.5 Approvals

Before every tool call the SDK asks `policy.check(call)`: `allow` runs it,
`deny(reason)` returns the reason to the model as the tool result (the run
continues), and `ask(id)` waits for `approval(id, decision)` through
`control.poll()`, up to the run's deadline. The embedder owns the policy
(rules, prompts to a person, audit); molecule only guarantees no tool runs
without a decision. The CLI's default policy allows everything inside the
workspace and asks on the terminal for nothing else.

### 2.6 Skills

Skills are directories with a `SKILL.md` (front matter `name`, `description`)
plus any scripts or references. The embedder mounts them read-only at
`/skills`. The SDK lists each skill's name and description in the system
prompt and nothing else; the agent reads a skill's files with its normal tools
when the task calls for it, and runs its scripts as commands. Large skill
libraries cost a line each until used.

## 3. SDK (`molecule` crate)

For agents written in Rust and compiled to `wasm32-wasip2`:

- **Loop**: a ReAct loop — model call → tool calls → observations — emitting
  events as it goes. Bounded by max turns, a deadline, and stuck detection.
- **Streaming**: model deltas (`text`, `reasoning`, `tool-args`) and spawned
  commands' output (`tool-output`) are forwarded as live deltas (§2.1),
  coalesced per block every ~50 ms or ~1 KB with each block's first delta sent
  at once (time to first token), and flushed before the block's final event.
  They are excluded from the history the loop keeps and from context
  management.
- **Action spaces** (after arXiv 2609.20804, "An Empirical Study of Harness
  Design for Coding Agents"): `tools` (default) = `bash` plus `read_file`,
  `write_file`, `edit_file`, `glob`, `grep`; or `bash` only, opt-in per agent.
  Bash-only is cheaper and more accurate for strong models on shell-centric
  work (fewer, larger actions), but even strong models skip file edits far
  more often without edit tools on repository tasks, and weak models fail
  outright. Plus embedder tools from `molecule:tools`.
- **Tool calls never end a run.** A call to a tool that does not exist (a
  common habit from training, and the paper's main bash-only failure) returns
  an error observation listing the available tools; in bash-only mode the
  usual file tools (`read_file`, `grep`, …) run as their shell equivalents.
  Tool errors are observations, never exceptions. Results over 10k characters are
  offloaded when writable. Up to 8 read-only calls in one turn run
  in parallel.
- **Edit safety**: `write_file`/`edit_file` refuse a file not read in this run
  or changed on disk since it was read (content hash). After an edit, a fast
  read-only check (syntax/lint, when a checker command exists for the file
  type) is appended to the result.
- **Context management, staged** uses a soft window of 160k tokens by default,
  capped by the physical context window. At 70%, stub older tool outputs when
  doing so saves at least 24,000 bytes. At 85%, fold the middle into a running
  summary of at most 16,384 bytes. If summarization and a tool-free retry fail,
  drop the oldest fifth of the middle through a complete tool-result batch.
  Preserve the system prompt, task and recent window (30% of the soft window,
  at least the last two turns).
- **Planning**: an `update_plan` tool, on by default; the current plan is
  injected each turn, not kept in history. It keeps weak models going long
  enough to edit (+11.6 points on SWE-Bench for the weakest model studied) and
  cuts strong models' cost (~30%) mostly by stopping redundant re-verification,
  at a 0.4–2 point accuracy cost; off is a per-agent option.
- **Stuck detection**: after 5 identical consecutive calls inject a one-time
  nudge; after 8 identical failing calls stop.
- **Structured answers**: an optional JSON Schema the final answer must match.
- **Shell**: brush (bash semantics, in-process). Builtins run in the agent;
  every other command goes through `molecule:process/spawn` with brush's
  tracked cwd. Output is captured through brush's file table, never shell
  redirection (WASI has no dup2); nothing relies on the process cwd (WASI has
  no chdir).

The SDK is a library: `molecule-agent` is a thin binary over it, and anyone
can build their own agent component with different tools or loop policy.

## 4. Commands

Each command is a `wasi:cli/command` component with the workspace preopened at
`/work`, no network, and no process spawning of its own. The host precompiles
them at start (spawn is then milliseconds; ~500 ms without precompiling).

| Command | Implementation | Measured |
|---|---|---|
| `git` | thin Rust CLI over git2-rs, linked against libgit2 built for WASI | `lg2`: 1.77 MB, 8–21 ms, ~5 MB per command |
| coreutils | uutils | — |
| `rg`, `jq` | ripgrep, jaq | — |
| `python3` | CPython via componentize-py, pre-initialised | Dulwich-in-CPython: 24–73 ms, ~37 MB per command |
| `sqlite3` | SQLite C via wasi-sdk | — |

Remote git (`clone`, `fetch`, `push`) uses a libgit2 transport over a host
import (`molecule:git/remote`) so credentials and allowed remotes stay with
the embedder. Dulwich (complete, heavier) is the fallback git.

## 5. Host (`molecule-host` crate and `molecule` CLI)

A wasmtime embedder that implements the imports in §2:

- **Instances**: one agent instance per run; one instance per spawned
  command and per subagent, each in a fresh store with an epoch deadline and
  a memory cap.
- **Workspace**: each request's store preopens only that run's directory as
  `/work`; commands get the same preopen. A run cannot see another's files.
- **Commands**: a registry of command components (name → component), loaded
  and precompiled at start.
- **Embedder hooks**: `model`, `tools`, `policy`, `control`, `git/remote`,
  an optional remote workspace, session-state storage and event delivery are
  traits the embedding program implements. The CLI implements them with an OpenAI- or Anthropic-compatible
  endpoint from its config, keeps session state in a local file per
  conversation, reads steering and cancel from the terminal, and prints
  events; other embedders supply their own.
- **Subagents**: the host runs `agent/spawn` with the depth, concurrency and
  workspace rules of §2.4, and charges a child's model calls to its parent.
- **Packaging**: a library for programs that embed wasmtime, and the same
  pieces as a wasmCloud host plugin (`wash-runtime` `HostPlugin`) so agents run
  on wasmCloud host groups.

`molecule run --model <endpoint> --workspace ./dir "fix the failing test"`
runs the stock agent locally, end to end.

## 6. Security model

- Isolation: a wasm instance per run, per command and per subagent.
- Filesystem: only the run's workspace, by preopen; skills read-only.
- Network: none in agents or commands; models, tools and git remotes are host
  imports, so the embedder holds credentials and enforces policy.
- No processes, no hooks: git hooks never run.
- Every tool call passes `policy.check` first (§2.5).
- Subagents are bounded by depth and concurrency, cannot widen their
  workspace, and spend from their parent's budget (§2.4).
- Session state holds no credentials and is versioned; the agent refuses a
  state it does not understand (§2.2).

## 7. Performance targets

| Path | Target | Evidence |
|---|---|---|
| Run start (request → first event, excluding model) | p50 < 100 ms | brush probe 6–30 ms per request |
| Command spawn (precompiled) | p50 < 10 ms | gogit 12–16 ms incl. work |
| `git status/diff/log` | p50 < 50 ms | `lg2` 8–21 ms |
| Host memory, idle | < 100 MiB | wasmCloud 2.10.3 host idles at 7–32 MiB |

## 8. Embedders

molecule ships with the CLI as its reference embedder. Others build on the
host library or the wasmCloud plugin. **Daimyo** wraps molecule from its own
repository: it implements `molecule:model` and `molecule:tools` over its grant
gateway (budgets, MCP allow/ask/deny, audit), `molecule:git/remote` over
git grants, maps molecule events to its task events, and exposes runs through
its usual agent contract. Nothing in this repository depends on Daimyo.

## 9. Repository layout

```
wit/          molecule:agent (run, control, events, spawn), molecule:model,
              molecule:process, molecule:tools, molecule:policy, molecule:git
              WIT packages
crates/
  molecule/        the SDK (loop, tools, context management, shell)
  molecule-host/   wasmtime embedder: imports, workspace scoping, commands
  molecule-cli/    the `molecule` CLI (reference embedder)
  molecule-wasmcloud/  wasmCloud host plugin over molecule-host
agents/
  molecule-agent/  the stock agent component
commands/     build recipes for command components (git, uutils, ripgrep,
              jaq, python3, sqlite3)
spikes/       throwaway feasibility work (not built by CI)
docs/specs/   this document
```

## 10. Milestones

1. **WIT and host**: the WIT packages; `molecule-host` with workspace scoping,
   the command registry and `process/spawn`; `git` and coreutils as commands;
   measured against §7.
2. **SDK and agent**: loop, action spaces, staged context management, stuck
   detection, structured answers, sessions (§2.2), steering and cancel (§2.3),
   approvals (§2.5) and skills (§2.6); `molecule-agent`; `molecule run`
   against a real model endpoint, including a multi-turn session.
3. **Subagents**: `agent/spawn` in the host and the `task` tool in the SDK
   (§2.4); measured child start and a parallel fan-out.
4. **More commands and remotes**: `rg`, `jq`, `python3`, `sqlite3`;
   `git/remote` transport.
5. **wasmCloud plugin**: `molecule-wasmcloud`; runs on a host group.

## 11. Risks

- brush is a fork today; upstream wasm support is in progress.
- libgit2 needs three small WASI patches and a compat file (spikes/lg2-wasi);
  carry them until libgit2 takes WASI support upstream.
- wasmtime and wash-runtime embedding APIs move quickly; pin and upgrade
  deliberately.
- `python3` is a ~25 MB pre-initialised component; its per-instance memory is
  the main host sizing input. CPython-on-WASI builds differ (one lacks zlib);
  the recipe pins the componentize-py runtime, which has it.
