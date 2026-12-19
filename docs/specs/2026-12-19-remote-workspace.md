# Remote workspaces

Status: design, 2026-12-19. Extends §2 (WIT), §3 (SDK tools) and §5 (host
hooks) of `2026-10-13-molecule-design.md`.

## Problem

Some sessions need hands that wasm commands cannot provide: a native
toolchain (cargo, node, a Nix flake), arbitrary binaries, a real kernel. The
embedder already has such an environment — for example a VM holding a git
worktree — and wants the agent's shell and file tools to act on it, while the
agent loop, model calls, policy and session state stay in molecule.

A session with a remote workspace runs **all** of `bash`, `read_file`,
`write_file`, `edit_file`, `glob` and `grep` against that one remote tree.
There is no local mirror and no sync. A session without one behaves exactly
as before: `/work` preopen plus wasm commands.

## Where to intercept

Built-in tools are not host calls today: the SDK runs them inside the guest
over `wasi:filesystem` (the `/work` preopen) and `molecule:process/spawn`
(brush, wasm commands). Three places could route them remotely.

| Option | Guest change | Tool semantics | Cost |
|---|---|---|---|
| (a) Host dispatch: the guest forwards whole builtin calls to the host, which runs them | small (forward by name) | re-implemented on the host: the read ledger, `edit_file` exact-once, paging, image sniffing, AGENTS.md discovery and result formats would exist twice and drift; the ledger lives in guest session state, so the host copy cannot see it | one call per tool |
| (b) Implement `wasi:filesystem` and `process/spawn` over the remote | none | exact for files, but `bash` stays brush-in-wasm: every command in a pipeline becomes its own remote exec with buffered stdin, builtins like `cd`/`test -f` become per-syscall round trips, and it is not a native shell | one round trip per syscall; `glob`/`grep` walk the tree remotely file by file |
| (c) **SDK I/O seam**: the SDK keeps every tool's logic and swaps only its I/O primitives (exec a script, read bytes, compare-and-write bytes, list candidates for a glob, grep) for a host import | the SDK gains a remote branch; the stock agent selects it when the host reports a remote workspace | identical by construction: the same ledger, exact-once edit, paging, image and AGENTS.md code runs; only the bytes come from elsewhere | one call per primitive; `bash` is one native `bash -c` |

No option keeps the guest unchanged *and* the semantics exact: (b) leaves the
guest alone but cannot give a native shell and is chatty, (a) moves semantics
out of the SDK. We choose **(c)**. The guest change is contained in
`molecule::remote` (new), remote branches in `molecule::tools`, and the stock
agent's selection of the backend.

## Interfaces

### WIT: `molecule:workspace/remote@0.1.0`

Imported by the `agent` world. `describe()` returns `none` when the run has no
remote workspace, and the agent then behaves exactly as before. Paths are
root-relative (`src/lib.rs`; empty is the root). Every call carries the tool
call id, so the host can trace and the embedder can audit it.

- `exec(call-id, {command, cwd, env, stdin, timeout-ms})` runs one bash
  script and returns `{exit-code, stdout, stderr, truncated, timed-out}`.
- `read-file(call-id, path, max-bytes)` returns bytes, or `not-found`,
  `too-large(size)` or `failed`.
- `write-file(call-id, path, content, expect)` creates parents and writes.
  With `expect`, the write happens only if the file's current bytes equal
  `expect` (`conflict` otherwise): this is what keeps `edit_file` exact-once
  when something else changes the file between the read and the write.
- `glob(call-id, pattern)` returns root-relative regular-file paths. It may
  return a **superset**; the SDK applies the exact `glob::Pattern` match and
  sort it uses locally.
- `grep(call-id, pattern, path, max-matches)` returns `{path, line, text}`
  with Rust `regex` syntax (ripgrep's), case-sensitive, text files only.

### Host hook: `RemoteWorkspace`

`molecule_host::hooks::RemoteWorkspace` is the embedder's trait, configured
with `HostConfig::remote_workspace(Arc<dyn RemoteWorkspace>)` like
`tool_provider`. The host implements the WIT import over it and owns:

- **path confinement**: absolute paths, `..`, NUL and backslashes are refused
  before the embedder sees them, and a subagent's `subpath` is prefixed;
- **timeouts**: each exec gets `min(requested, remote_exec_timeout, time left
  in the run)`, and the host abandons a call that overruns that by a grace
  period, reporting it as timed out;
- **output bounds**: at most `REMOTE_MAX_OUTPUT_BYTES` per stream reach the
  guest, with `truncated` set;
- **read-only scopes**: writes are refused, and execs carry `read_only` so
  the embedder can mount read-only or refuse;
- **telemetry**: a `molecule.workspace.remote` span per call, parented to the
  tool's `gen_ai.tool` span and carrying the same `gen_ai.operation.name`,
  `gen_ai.tool.name` and `gen_ai.tool.call.id`.

The embedder must still confine paths on its side (resolve symlinks and
refuse anything outside the root): the host can only check the text.

## Behaviour in remote mode

- `bash`: each call is a fresh native `bash` process at the workspace root
  with the agent's environment. `cd` and exported variables do not carry
  over between calls (unlike the local brush session). Output arrives when the
  command exits (no live `tool-output` deltas). An optional `timeout` (ms)
  argument bounds a call.
- File tools: the same results, errors and formats as locally (grep uses the
  in-process `path:line:text` format with root-relative paths). `/work/...`
  and `/workspace/...` paths map to the remote root. Read-only mounts such as
  `/skills` stay local.
- After `edit_file`, the syntax check (`bash -n`, `jq empty`) runs remotely.
- Large tool outputs are still offloaded to the local `/work/.molecule/outputs`,
  and `read_file` reads that one directory locally.
- Subagents: `shared` and `read-only` children use the same remote workspace
  (narrowed by `subpath`); a `scratch` child gets a local empty directory, as
  before.

### Not supported in this slice

- Session background jobs (`run_in_background`, the `jobs` tool, named
  services): `jobs.enabled()` is false, so they are neither advertised nor
  accepted.
- Persistent shell state across `bash` calls, and streaming output.
- Wasm commands: the guest does not spawn local commands for built-in tools
  in remote mode.

## Tool descriptions

In remote mode the stock agent replaces the `bash` description: commands run
in a native Linux environment, followed by `describe()`'s free text and its
command list. That substitution is confined to the remote branch so the local
description can evolve independently.
