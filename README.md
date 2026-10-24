# molecule

**Rust WebAssembly agents.** Build AI agents as wasm components that get a
bash shell, a workspace, git and other tools — and start in milliseconds.

> **Status: design and feasibility spikes.** The design is settled
> ([docs/specs/2026-10-13-molecule-design.md](docs/specs/2026-10-13-molecule-design.md))
> and each risky piece has been proven in [spikes/](spikes/README.md). The SDK,
> host and CLI described below are not built yet; sections marked *planned*
> describe the target, not something you can install today.

## Why

Agents that write code or run shell commands usually get a container or a
microVM per task: seconds to start, hundreds of megabytes each. molecule runs
each agent run as a wasm instance instead:

| | microVM per task | molecule (measured in spikes) |
|---|---|---|
| Start | ~4.5 s | 6–60 ms per request |
| Memory | 256 MiB+ | a few MiB per instance |
| Isolation | VM | wasm instance per run and per command |

The trade-off: agents get a POSIX-ish toolset compiled to wasm (bash, git,
coreutils, ripgrep, Python), not arbitrary Linux binaries. Agents that need
Node, a browser or native tools are a poor fit.

## What's in the box *(planned)*

- **SDK** — the `molecule` crate: a ReAct agent loop, bash-first or file-tool
  action spaces, staged context management (compaction), plan tracking, stuck
  detection, structured answers, multi-turn sessions as a serialized state,
  steering and cancel mid-run, subagents through a `task` tool, per-tool-call
  approvals, skills, and a bash shell (brush) over the workspace. Compile your
  agent to `wasm32-wasip2`.
- **Stock agent** — `molecule-agent`, a general agent built with the SDK,
  configured by system prompt, model and action space. No code needed.
- **Host** — `molecule-host`, a wasmtime embedder that runs agent components:
  per-run workspaces, a registry of command components, and the imports agents
  need (models, tools, git remotes) as traits you implement.
- **CLI** — `molecule run`, the reference embedder.
- **Commands** — tools as wasm components that agents spawn from their shell:
  `git` (libgit2), coreutils (uutils), `rg`, `jq`, `python3`, `sqlite3`.
- **wasmCloud plugin** — run agents on wasmCloud host groups.

Subagents share one compiled component and prepared linker, then execute in
fresh stores with separate memory and workspace limits. A queued child does
not compile or instantiate before it acquires an execution slot.

```sh
# planned
molecule run --model https://api.example.com/v1 --workspace ./repo \
  "find why the parser test fails and fix it"
```

## How it works

```
             ┌──────────────── your program / molecule CLI ────────────────┐
  request ──▶│  molecule-host (wasmtime)                                    │
             │   ┌──────────────────────┐   molecule:process/spawn          │
             │   │ agent component      │ ───────────────▶ git, rg, python3 │
             │   │ (SDK: loop + shell)  │                  (one instance    │
             │   └──────────┬───────────┘                   per command)    │
             │              │ /work (only this run's directory)             │
             │   imports: molecule:model, molecule:tools, molecule:git ──────┼──▶ your code:
             └──────────────────────────────────────────────────────────────┘    providers, keys,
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


## What the spikes proved

All measured on wasmtime and wasmCloud 2.10.3; details in
[spikes/README.md](spikes/README.md).

- **Bash in wasm**: brush runs functions, loops, arrays, pipelines and
  redirects over a preopened workspace; 6–30 ms per request end to end.
- **git in wasm**: libgit2 built for WASI with three small patches — 1.77 MB,
  8–21 ms and ~5 MB per command, output identical to native git. Dulwich
  (Python) also works, at ~37 MB per command.
- **wasmCloud**: long-running streaming requests (10 min), host-enforced egress
  allowlists, and per-group host sizing.

## Repository layout

```
docs/specs/   design
spikes/       feasibility experiments (throwaway; each has its own build script)
wit/          WIT packages                      (planned)
crates/       molecule, molecule-host, molecule-cli, molecule-wasmcloud (planned)
agents/       molecule-agent                    (planned)
commands/     build recipes for command components (planned)
```

## Building the spikes

The spikes are standalone experiments with their own scripts (Linux x86_64;
they use nix for toolchains and fetch wasi-sdk on first run):

```sh
cd spikes/lg2-wasi && ./build.sh          # libgit2 + lg2 as a WASI component
cd spikes/gogit-wasi && ./build.sh        # go-git CLI for wasip1
cd spikes/dulwich-wasi && ./fetch.sh      # Dulwich on CPython-for-WASI
```

## Roadmap

1. WIT packages and `molecule-host`: workspace scoping, command registry,
   `process/spawn`; `git` and coreutils as commands.
2. SDK and `molecule-agent`; `molecule run` end to end against a real model.
3. More commands (`rg`, `jq`, `python3`, `sqlite3`) and git remotes.
4. wasmCloud host plugin.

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
(MIT/Unlicense), CPython (PSF). Each command's build recipe records its
license.
