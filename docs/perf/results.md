# Performance results

Measured on 2026-10-24 in the ci_exec sandbox, benchmark source commit
`bdae43e8353901687f9b5fa9e5d9486447b0e994`. These are release-build,
warm-cache measurements, not cold compilation or model-network latency.

## Machine

- CPU: AMD Ryzen 9 9950X 16-Core Processor, exposed through KVM as 4 cores,
  4 logical CPUs, one thread per core.
- RAM: 10,417,892 KiB reported by `/proc/meminfo` (9.94 GiB); no swap.
- OS: Debian GNU/Linux 13 (trixie), x86_64.
- Kernel: Linux 6.18.35.
- Rust: rustc 1.99.0 (b940084d7 2026-09-28).
- Wasmtime: 48.0.3, the library version in Cargo.lock; Criterion: 0.5.1.

## Results

Targets are from design spec section 7. The spec assigns no numeric target to
subagent or Python startup; those rows cannot honestly be called met or missed.

| Path | Target | Measured p50 | Met or missed |
|---|---|---|---|
| Run start | < 100 ms | 2.39 ms | met |
| Command spawn | < 10 ms | 0.31 ms | met |
| git status | < 50 ms | 24.08 ms | met |
| git diff | < 50 ms | 20.44 ms | met |
| git log | < 50 ms | 14.32 ms | met |
| Host memory, idle | < 100 MiB | 178.49 MiB RSS | missed |
| Subagent start | not specified | 2.61 ms | N/A: no target |
| python3 spawn | not specified | 1.33 ms | N/A: no target |

### Idle memory miss

The loaded registry exceeds the target. Five fresh processes measured
178.5117, 178.4805, 178.2578, 178.4922 and 178.5664 MiB; the median is
178.4922 MiB. The same executable with an empty registry measured 4.59 MiB.
The excess therefore appears when loading the built component set, not merely
from linking the host executable or running an agent. `Registry::load` eagerly
loads every `.wasm` in the components directory, including the stock agent.
It reads wasm and cached compiled bytes and deserializes each component into
one engine. The cached Python component alone is 65,911,688 bytes; coreutils
is 24,105,952 bytes, and the stock agent cache is approximately 17 MiB.
These are file sizes, not a claimed per-component RSS attribution. Retained
allocator pages versus live component data have not been profiled separately.

An earlier measurement inside the Criterion process was 471.26 MiB. The
separate executable avoids harness allocations and allocations retained by
other benchmarks; it does not subtract any loaded component or process RSS.
The target remains missed rather than being redefined as incremental memory.

## Method

`crates/molecule-host/benches/perf.rs` uses Criterion with a fixed-sample JSON
report alongside its normal statistical output. Report p50 is the nearest-rank
median of individual measured durations, not Criterion's estimate of average
iteration time. Every batch performs one additional, unrecorded warmup. Compile,
registry loading and fixture creation are outside timing. Components and their
`.cwasm` caches were already built before this run. Missing components skip
the corresponding timing path.

- Run start: 100 runs using ScriptedModel, from `Host::run_agent` to the first
  event. The agent is precompiled; no real model or network request occurs.
  Each run is joined before starting the next.
- Command spawn: 100 `true` and 100 `echo hello` commands, pooled into one
  200-sample p50. Commands execute via `process::run_command`; output capture
  and completion are included, compilation is not.
- Git: 100 samples each, through the wasm git command, on a temporary repository
  with one initial commit, a modified tracked README and an untracked file.
  Measures plain `status`, `diff` and `log`; no remote or native git timing.
- Host memory: `/proc/self/status` VmRSS immediately after `Registry::load`
  and `Host::new`, in the separate `idle-memory` example, with no runs started.
  The row reports the median of five fresh processes, not a latency percentile.
- Subagent start: 50 parent runs, timed from parent `Host::run_agent` until
  its first child-path event. Includes the scripted parent task dispatch as
  well as child startup; it is not isolated child instantiation time.
- Python: 20 `python3 -c "print('ready')"` commands, including completion and
  output capture but excluding the extra warmup command.

## Reproduce

Run in the repository CI image, with the pinned tools and components:

```sh
bash tools/fetch-tool.sh wasi-sdk
bash tools/fetch-tool.sh cmake
scripts/build-components.sh
cargo bench -p molecule-host --no-run
BENCH_REPORT=1 BENCH_REPORT_DIR=/workspace/repo/target/perf-report \
  cargo bench -p molecule-host --bench perf -- --quick
cargo build -p molecule-host --release --example idle-memory
for sample in 1 2 3 4 5; do
  target/release/examples/idle-memory
done
```

`BENCH_REPORT_DIR` is absolute because Cargo runs the benchmark with the crate
as its working directory. Without the override reports are written beneath
`crates/molecule-host/target/bench/`. The idle-memory example writes its JSON
to stdout and accepts the same `MOLECULE_COMPONENTS` directory override as the
host test helpers. Do not compare these warm results with cold compilation.

## Verification limits

At the measured commit, formatting, workspace all-target Clippy with warnings
denied, benchmark compilation, and all timing paths passed in ci_exec.
The component-enabled workspace test command exceeded the sandbox deadline
while running host integration tests; it did not complete, so no full-suite
pass is claimed here. The merge-request pipeline remains the merge gate.
