# js command component

StarlingMonkey (SpiderMonkey compiled to `wasm32-wasip2`, Wizer pre-initialized)
packaged as a Molecule command component (`js.wasm`, aliased as `bun`, `node`,
and `tool`).

Capabilities are strictly host-gated via `CommandCapabilities`:
- `wasi:http/outgoing-handler` is mediated by the host's configured `HttpHandler`
  (denied by default; zero `wasi:sockets` imports).
- `molecule:tools/call` runs through the host's `PolicyHook` + `ToolProvider`
  to power both the `tool` CLI (`tool list|describe|call`) and JS CodeMode
  (`js -e`, `bun -e`, `node -e`).
- TypeScript and ESM scripts are stripped/lowered in-process with bundled
  `sucrase` (no external runtime or toolchain needed at execution time).
