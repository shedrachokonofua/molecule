# jq

[jaq](https://github.com/01mf02/jaq) 3.1.1, a jq clone, built as a
`wasm32-wasip2` command component with `cargo build --release --locked` against
the SHA-256 verified pinned jaq crate with the fd-lock path patch into
`target/components/jq.wasm`. It is registered as `jq` and, through
`target/components/jq.names`, as `jaq`.

- Built with `--no-default-features`, which drops mimalloc.
- License: jaq is MIT.

Build with `bash commands/jq/build.sh` from the repository root.
