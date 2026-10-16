# git

A `git` command component for molecule, built for `wasm32-wasip2`. It is a
porcelain subset over libgit2 whose stdout is byte-identical to native git for
the supported operations.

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

Author and committer come from `GIT_AUTHOR_*` and `GIT_COMMITTER_*`, including
dates in unix-seconds or ISO 8601 form. Hooks never run.

## Build

`build.sh` produces `target/components/git.wasm` at the repository root:

1. downloads the pinned git2 0.20.2 crate and libgit2 v1.9.1 source, verifying
   each sha256 in `pins.env`;
2. applies `patches/git2-wasi.patch` to git2 and `apply.sh` to libgit2;
3. builds libgit2 with wasi-sdk 27 (via `tools/fetch-tool.sh`) into a prefix;
4. builds the component with rustc's default `wasm32-wasip2` linker, then fails if
   the artifact imports `wasi:sockets`.

wasi-sdk only compiles libgit2 and supplies the `libwasi-emulated-*.a`
archives. Its clang is not the final linker: it links `wasi:sockets` imports
into every program that uses stdio, which the molecule host does not provide.

```sh
bash commands/git/build.sh
```

## Licences

- libgit2 is licensed under GPLv2 with a linking exception.
- git2-rs is licensed under MIT OR Apache-2.0.
- The molecule code in this directory is licensed under MIT OR Apache-2.0,
  like the rest of the repository.
