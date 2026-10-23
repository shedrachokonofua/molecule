# git

A `git` command component for molecule, built for `wasm32-wasip2`. It is a
porcelain subset over libgit2. Local command stdout matches native git for the
supported operations; remote progress output is intentionally minimal.

## Supported commands

- `init`
- `add <path>...`
- `status` and `status --porcelain` / `-s`
- `diff` (worktree) and `diff --cached` / `--staged`
- `log`, `log --oneline`, `log -n <count>`
- `commit -m <message>`
- `branch` (list) and `branch <name>`
- `checkout <branch>` and `checkout -b <branch>`
- `show <rev>`
- `clone [-q] <url> [<directory>]`
- `fetch [-q] [<remote> [<refspec>...]]` (defaults to `origin`)
- `pull [-q] [--ff-only] [<remote> [<branch>]]`
- `push [-q] [<remote> [<refspec>...]]`

Pull uses the current branch's configured upstream unless overridden. Only
fast-forwards are allowed. A safe checkout happens before advancing the branch:
overlapping local edits or untracked collisions abort; unrelated changes remain.
Detached HEAD is refused for pull and push. Push defaults to the current branch
on its configured remote (or `origin`), and server ref rejections fail the command.
Unsupported remote options are errors rather than silently ignored.

HTTP, HTTPS and git URLs use a stateless libgit2 smart subtransport over the
import-only `molecule:git/remote@0.1.0` bindings. Each action gets a fresh host
connection: first read requests the advertisement; first write begins a single
stateless service POST. Credentials, URL policy and HTTP are host responsibilities.
The component has no socket or HTTP imports; it cannot run credential helpers.
Relative paths still resolve through the host's `.` preopen for command cwd.
The host links the remote connection resource for both captured and streaming
commands, including local porcelain. Every connection goes through the
configured `GitRemote` hook: `HostConfig::git_remote` for agent-spawned
commands (including subagents), `run_command_with_git_remote` and
`spawn_command_with_git_remote` for direct runs. The `molecule` CLI installs
an HTTP hook from `[[git.remotes]]` (see the repository README): each entry
is a URL prefix, and an optional `token_env` is sent only as an
`Authorization` header held by the host. Without a configured hook
the default policy denies every connection.
The CLI checks canonical URLs using the HTTP client's URL parser, including
percent-encoded parent-segment normalization, before selecting credentials.
The canonical origin must match and the path must stay at or beneath the
configured prefix; redirects are not followed.

Author and committer come from `GIT_AUTHOR_*` and `GIT_COMMITTER_*`, including
dates in unix-seconds or ISO 8601 form. Hooks never run.

## Build

`build.sh` produces `target/components/git.wasm` at the repository root:

1. downloads the pinned git2 0.20.2 crate and libgit2 v1.9.1 source, verifying
   each sha256 in `pins.env`;
2. applies `patches/git2-wasi.patch` to git2 and `apply.sh` to libgit2;
3. builds libgit2 with wasi-sdk 27 (via `tools/fetch-tool.sh`) into a prefix;
4. builds the component with rustc's default `wasm32-wasip2` linker, then fails if
   the artifact imports `wasi:sockets` or `wasi:http`, or lacks `molecule:git/remote`.

wasi-sdk only compiles libgit2 and supplies the `libwasi-emulated-*.a`
archives. Its clang is not the final linker: it links `wasi:sockets` imports
into every program that uses stdio, which the molecule host does not provide.
The scanner always uses the checksum-pinned wasm-tools in `pins.env`. `apply.sh`
is idempotent; its fourth patch replaces socket streams only under `__wasi__`.

```sh
bash commands/git/build.sh
```

## Licences

- libgit2 is licensed under GPLv2 with a linking exception.
- git2-rs is licensed under MIT OR Apache-2.0.
- The molecule code in this directory is licensed under MIT OR Apache-2.0,
  like the rest of the repository.
