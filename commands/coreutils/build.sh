#!/usr/bin/env bash
# Builds the uutils coreutils multicall binary as the `coreutils` command
# component (wasm32-wasip2). Output at the repository root:
# target/components/coreutils.wasm and coreutils.names, one utility per line.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../.."

INSTALL_ROOT=commands/coreutils/target/install
COMPONENTS=target/components

cargo install coreutils@=0.12.0 --locked --no-default-features --features feat_wasm \
  --target wasm32-wasip2 --root "$INSTALL_ROOT"

mkdir -p "$COMPONENTS"
cp "$INSTALL_ROOT/bin/coreutils.wasm" "$COMPONENTS/coreutils.wasm"
# Registry::load reuses an existing .cwasm instead of recompiling the .wasm.
rm -f "$COMPONENTS/coreutils.cwasm"

names="$(cargo run -q -p molecule-host --example run-command -- "$COMPONENTS" coreutils --list | grep -v -x coreutils)"
printf '%s\n' "$names" > "$COMPONENTS/coreutils.names"

echo "built $COMPONENTS/coreutils.wasm ($(wc -c < "$COMPONENTS/coreutils.wasm") bytes)"
