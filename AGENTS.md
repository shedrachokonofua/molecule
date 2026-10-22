# molecule: notes for agents

`docs/specs/2026-10-13-molecule-design.md` is authoritative. `spikes/` holds
throwaway reference work: reuse its findings, never build or edit it.

## Building and testing

Your own container has no Rust toolchain. Run builds and tests with Cicada's
`ci_exec` tool: it runs your last pushed commit in this repository's CI image
(rust 1.99.0 on trixie, wasm32-wasip1/wasip2 installed), and the sandbox
persists for the session, so `target/` and `.tools/` stay warm. Push first.

- Fast checks: `cargo fmt --all -- --check`,
  `cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo test --workspace`.
- Components: `bash tools/fetch-tool.sh wasi-sdk && bash tools/fetch-tool.sh cmake && scripts/build-components.sh`,
  then `MOLECULE_REQUIRE_COMPONENTS=1 cargo test --workspace`. A single
  recipe: `bash commands/<name>/build.sh` or `bash agents/molecule-agent/build.sh`.
- Long runs: pass a larger `timeout` to `ci_exec` (up to 4 h).

The GitLab pipeline (`.gitlab-ci.yml`) is the merge gate; it runs the same
commands.

## Known gap

Until the git-remote task lands its host fix, command components resolve
relative paths against `/` instead of `CommandSpec.cwd`. Tests that run
command components use absolute `/work/...` paths and do not work around the
gap elsewhere.
