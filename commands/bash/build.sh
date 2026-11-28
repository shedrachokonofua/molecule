#!/usr/bin/env bash
# Builds the `bash` command component (wasm32-wasip2) from the SDK's brush
# shell. Output at the repository root: target/components/bash.wasm.
# The registry lists it as the `bash` command; session jobs spawn it as
# `bash -c <script>`.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

cargo build --release --target wasm32-wasip2

COMPONENTS="$HERE/../../target/components"
mkdir -p "$COMPONENTS"
cp target/wasm32-wasip2/release/bash_command.wasm "$COMPONENTS/bash.wasm"
rm -f "$COMPONENTS/bash.cwasm"

echo "built $COMPONENTS/bash.wasm ($(wc -c < "$COMPONENTS/bash.wasm") bytes)"
