# molecule: notes for agents

`docs/specs/2026-10-13-molecule-design.md` is authoritative. `spikes/` holds
throwaway reference work: reuse its findings, never build or edit it.

## Building and testing

Your own container has no Rust toolchain. Run builds and tests with Cicada's
`ci_exec` tool: it runs your last pushed commit in the image this
repository's own pipeline built for that commit (`deploy/ci`, published as
`registry.gitlab.home.shdr.ch/so/molecule/ci:<commit sha>`; rust 1.99.0 on
trixie, wasm32-wasip1/wasip2 installed), and the sandbox persists for the
session, so `target/` and `.tools/` stay warm. Push first. The image runs
as uid 10001 with only `/workspace` writable; the `[ci] env` in
`.cicada/workflow.toml` redirects HOME/CARGO_HOME under `/workspace/home`.

- Fast checks: `cargo fmt --all -- --check`,
  `cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo test --workspace`.
- Components: `bash tools/fetch-tool.sh wasi-sdk && bash tools/fetch-tool.sh cmake && scripts/build-components.sh`,
  then `MOLECULE_REQUIRE_COMPONENTS=1 cargo test --workspace`. A single
  recipe: `bash commands/<name>/build.sh` or `bash agents/molecule-agent/build.sh`.
- Long runs: pass a larger `timeout` to `ci_exec` (up to 4 h).

The GitLab pipeline (`.gitlab-ci.yml`) is the merge gate; it runs the same
commands.

## Command cwd

Command components resolve relative paths through a `.` preopen of
`CommandSpec.cwd` (`/work` or `/work/<rel>`), taken from the workspace's held
directory. `getcwd` still reports `/`: wasi-libc ignores `initial-cwd`. A cwd
outside `/work` is rejected.
