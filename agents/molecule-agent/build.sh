#!/usr/bin/env bash
# Builds the stock molecule agent as a wasm32-wasip2 component at
# target/components/molecule-agent.wasm.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../.."

cargo build --release -p molecule-agent --target wasm32-wasip2

COMPONENTS=target/components
mkdir -p "$COMPONENTS"
cp target/wasm32-wasip2/release/molecule_agent.wasm "$COMPONENTS/molecule-agent.wasm"

echo "built $COMPONENTS/molecule-agent.wasm ($(wc -c < "$COMPONENTS/molecule-agent.wasm") bytes)"
