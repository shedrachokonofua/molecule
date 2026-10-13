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

## gogit-wasi — git without porting anything

`go-git/cli` (`gogit`) built with the stock Go toolchain for wasip1
(`./build.sh`; build tags `osusergo,netgo`), run under wasmtime with the
workspace preopened at `/`.

Works: `init`, `add`, `commit` (native git reads the commits; `git fsck` is
clean), `rev-list`, `cat-file`, `tag`, `checkout`. 69.7MB module; 12–16ms per
command precompiled (~500ms when wasmtime recompiles it each run).

molgit (`molgit/`, 9.9MB) fills gogit's gaps over the go-git library: `status`
(identical to `git status --short`), `log`, `diff A B` (same hunks as `git diff`)
and a worktree `diff` against HEAD (go-git has no worktree-diff API, so it
compares the HEAD blob with the file on disk; unlike `git diff` it includes
untracked files). Built and run like gogit.

Go's wasip1 has no sockets, so `clone`/`fetch`/`push` need either the gateway
(network git with the grant's credentials, outside the sandbox) or a wasip3 Go
toolchain like conch's. The workspace must be preopened at `/`: go-git walks
up to `/` looking for `.git`.

gitoxide (gix 0.80) does not build for wasm32-wasip2 without patching several
crates (io-close, gix-fs, gix-index, gix-worktree-state, …); not pursued.
