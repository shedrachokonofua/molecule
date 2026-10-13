Throwaway feasibility spikes. Nothing here is product code; each spike answers
one question. Results below were measured on aether's wasmCloud 2.10.3,
`hostgroup-daimyo` (1 host, 2Gi, `/var/molecule/workspace` preopened as `/work`).

## brush-http — can a wasm component give an agent bash over real files?

A bash-compatible shell (brush, sd2k fork rev 94f4a93) with sd2k/conch's
builtins, served as a `wasi:http` component. Imports are plain WASI 0.2 only.

Works: functions, loops, arithmetic, arrays, `[[ ]]`, `case`, `while read`
over pipes, `>`/`>>`/`{ …; } >` redirects, pipelines, `jq`, `grep -c`, `head`,
`wc`, `cat`, `ls`, `mkdir -p`; files persist across requests on the volume.
4.7MB component, ready 4s after deploy, ~1–9ms of shell time per request,
6–30ms end to end; the host went from 7Mi idle to 315Mi with it warm.

Limits found:
- No `dup2` on WASI: `exec >file` fails. Capture output through brush's
  open-file table (`ExecutionParameters::set_fd`), not shell redirection.
- No real `chdir`: builtins resolve relative paths against the process cwd
  (wasi-libc emulation, set with `set_current_dir`), not brush's tracked cwd,
  so after `cd sub` they still see the old directory. Spawned commands (the
  host-plugin design) receive brush's cwd explicitly and avoid this.
- `printf` is compiled out of brush on wasm (`cfg(any(unix, windows))`).
- conch's builtins are stopgaps (`grep -r` unsupported, `ls` prints one line
  into a pipe); real tools come from spawning uutils et al. as components.
- 2000 single-line `>>` appends took 4.6s (~2ms per open through WASI).
- External commands (`rg`, `git`, `python3`) exit 126 without a host that
  implements process spawning.

## dulwich-wasi — git in wasm, unmodified

Dulwich (mature pure-Python git, full porcelain CLI) on CPython for WASI
(VMware Wasm Labs 3.12 build, which includes zlib), under wasmtime with the
repo preopened at `/` (`./fetch.sh` gets the runtime and wheels).

Verified against native git on the same repo: `status` (modified, deleted,
untracked), `log`, `diff` (git format, deleted files included), `add`, `rm`,
`commit`, `branch`, `checkout` (refuses over local changes), `merge` (merge
commit); native `git log --graph` shows the expected history, `git fsck` is
clean. ~0.6s per command, mostly interpreter start (a pre-initialised runtime
like eryx's or componentize-py's removes most of it).

No changes to dulwich; two shims on PYTHONPATH (`shim/`):
- `mmap.py`: WASI has no mmap; its constructor raises OSError, which dulwich
  already handles by reading files instead.
- `sitecustomize.py`: WASI cannot spawn processes; process creation reports
  FileNotFoundError, which dulwich treats as "no hook". Hooks never run.

Limits: CPython on WASI preview 1 has no usable sockets, so `clone`/`fetch`/
`push` need the gateway (network git with the grant's credentials) or a
CPython with wasi:sockets. Brett Cannon's CPython 3.15 WASI build lacks zlib,
so it cannot run dulwich; the runtime choice matters.

## dulwich-component — git as one pre-initialised component

The same Dulwich, packaged by componentize-py (0.25.1) as a
`wasi:cli/command` component (`app.py`): every dulwich/urllib3 module is
imported at build time, because componentize-py's snapshot only carries
modules imported then (a lazily imported `dulwich.worktree` was missing until
they all were). Its CPython has zlib. 35MB component.

Precompiled under wasmtime: `status` 26ms, `log` 24ms, `diff` 28ms, `commit`
50ms, `merge` 73ms (vs ~600ms per command for CPython starting cold); native
git agrees with the results and `git fsck` is clean. Dulwich reports a
fast-forward as "Created merge commit <head>"; the history is correct.

## gogit-wasi — the Go alternative, for comparison

`go-git/cli` (`gogit`) builds for wasip1 with the stock Go toolchain
(`./build.sh`; tags `osusergo,netgo`): `init`, `add`, `commit`, `checkout`,
`tag`, `rev-list` work (native git reads the commits), 12–16ms per command
precompiled, 69.7MB module. But it is a conformance-test tool: no `status`,
no `log`, `diff` is `--no-index` only. Dulwich covers git; gogit does not.

gitoxide (gix 0.80) does not build for wasm32-wasip2 without patching several
crates (io-close, gix-fs, gix-index, gix-worktree-state, …); not pursued.

## Rust git engines on WASI (checked 2026-10-13)

The two Rust engines are gitoxide and libgit2 (via git2-rs); other Rust git
tools (jj, GitButler, gitui, Radicle) build on one of them. Neither builds for
wasm32-wasip2 unmodified:
- gitoxide 0.80: io-close, gix-fs, gix-index, gix-worktree-state need small
  cfg fixes (see above); no full porcelain CLI.
- libgit2 1.9.7 (libgit2-sys 0.18.8, default features off, wasi-sdk 27): treats
  WASI as Unix and fails on pwd.h (sysdir.c), sys/wait.h (unix/process.c),
  getuid/getppid/getpgid/getsid/getgid (rand.c seeding), geteuid (fs_path.c),
  POLLPRI (streams/socket.c).

Decision: Dulwich now; upstream gitoxide's WASI fixes and revisit if the
milestone-1 memory numbers justify a Rust git.

## lg2-wasi — libgit2 (C) as a WASI component: the light git

libgit2 v1.9.1 and its `lg2` example CLI built for wasm32-wasip2 with wasi-sdk
27 (`./build.sh`). Network, threads and SSH off. WASI portability is three
small patches (`apply.sh`) plus one compat file (`patches/wasi-process.c`):
no passwd database (falls back to $HOME), `POLLPRI` absent, no processes
(process API reports unsupported; only SSH-exec and credential helpers use
it), and fixed uid/gid/pid values (libgit2 only seeds its PRNG with them and
compares file ownership). Link: wasi-emulated mman/getpid/signal/clocks and
an 8MB stack (the default overflowed into the heap in `status`/`diff`).

1.77MB component. Precompiled under wasmtime: `log` 8ms, `diff` 12ms,
`commit` 15ms, `status` 21ms; peak RSS ~24MB, i.e. ~5MB above wasmtime's
19.5MB floor (Dulwich: ~37MB above it). Output matches native git (`status`,
`diff` incl. deleted files, `log`; `add`+`commit` produce a commit native git
reads; `git fsck` clean).

lg2 is libgit2's example CLI, so its porcelain is partial: add, blame,
checkout, clone, commit, config, describe, diff, fetch, log, ls-files, merge,
push, remote, stash, status, tag (+ plumbing); no branch, rm, mv, reset,
`checkout -b`. libgit2 itself implements all of them.

Decision: molecule's git is libgit2 with its own thin Rust CLI over git2-rs
(linked against this patched libgit2), covering the porcelain agents use;
the patches are generic WASI support worth offering upstream. Dulwich is the
fallback.
