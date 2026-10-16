# python3

CPython as a `wasi:cli/command` component, pre-initialised by componentize-py.
It runs `python3 -c CODE`, `python3 SCRIPT`, or a script on stdin, with zlib
included, and imports no `wasi:sockets` or `wasi:http` interface.

## Build

```sh
bash commands/python3/build.sh
```

`build.sh` reads `pins.env`, downloads componentize-py, wasm-tools and wac into
`commands/python3/.tools/`, and verifies each archive's SHA-256 on every run before
re-extracting it, so a cached tool is never run without a digest check. It then:

1. assembles `target/wit/` from `wit/world.wit`, the repository's `wit/agent.wit`
   and `wit/worlds.wit` (as the `molecule:agent` dependency), and the
   repository's `wasi-*` and `molecule-*` packages, flattened into `deps/`;
2. runs `componentize-py componentize app`, which pre-imports the stdlib;
3. lists the component's `wasi:sockets` and `wasi:http` imports and, if any,
   composes `deny-sockets/` with `wac plug`, which answers every such import with
   `access-denied`;
4. re-checks the imports and fails if any remain;
5. writes `target/components/python3.wasm` at the repository root.

The build needs `cargo` with the `wasm32-wasip2` target to build `deny-sockets/`.

## Tests

```sh
bash commands/python3/build.sh
MOLECULE_REQUIRE_COMPONENTS=1 cargo test -p molecule-host --test python3
```

## Licenses

This component bundles third-party software under its own licenses:

- **CPython** is licensed under the Python Software Foundation License.
- **componentize-py** is licensed under Apache-2.0 WITH LLVM-exception.
