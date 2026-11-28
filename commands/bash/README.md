# bash command component

Runs one whole shell script with the molecule SDK's brush shell
(`BashSession`). The host's session job registry spawns it as
`bash -c <script>`; brush builtins run in-process and every other command
name is forwarded to the host through `molecule:process/spawn`, so scripts
compose the other command components (coreutils, rg, git, ...).

It is a wasm32-wasip2 component, never an OS process. Exit code, stdout and
stderr pass through unchanged. Build with `bash build.sh`; output lands in
`target/components/bash.wasm` at the repository root.
