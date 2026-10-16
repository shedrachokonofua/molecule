# coreutils

The `coreutils` command: [uutils coreutils](https://github.com/uutils/coreutils)
0.12.0 built as one multicall binary for `wasm32-wasip2`. Each utility
(`ls`, `cat`, `wc`, …) is the same component, selected by `argv[0]`.

## License

uutils coreutils is licensed under the MIT license. This component bundles
it unmodified and carries no additional license terms.

## Build

    bash commands/coreutils/build.sh

This runs `cargo install coreutils@=0.12.0` with `feat_wasm` into
`commands/coreutils/target/install`, then writes two files at the repository
root:

- `target/components/coreutils.wasm`, the multicall binary;
- `target/components/coreutils.names`, one utility name per line, taken from
  the binary's own `--list` output (without `coreutils` itself). The host
  registers each name against `coreutils.wasm`.
