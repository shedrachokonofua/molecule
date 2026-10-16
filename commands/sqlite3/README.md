# sqlite3

The `sqlite3` command: SQLite's own shell (`shell.c`) linked with the
amalgamation (`sqlite3.c`) into a `wasm32-wasip2` command component.

## License

SQLite is in the public domain. The SQLite authors dedicate the code to the
public domain, so this component carries no license obligations of its own.

## Pins

`pins.env` pins SQLite 3.50.4 by URL and SHA-256. `build.sh` verifies the
archive digest before it compiles anything.

## Build

    bash commands/sqlite3/build.sh

This fetches wasi-sdk through `tools/fetch-tool.sh` and writes
`target/components/sqlite3.wasm`. Run it from the repository root or any
directory; it resolves paths from its own location.

## Build flags

- `SQLITE_NOHAVE_SYSTEM`: wasi-libc has no `system()`. `shell.c` calls it from
  `.system`, `edit()`, and `.open`; this define compiles those calls out.
- `-Oz -flto`: wasi-sdk 27's wasip2 stdio links an object that imports
  `wasi:sockets`. The host never links sockets, so the component fails to
  instantiate unless LTO drops the unreachable import.
