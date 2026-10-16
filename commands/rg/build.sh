#!/usr/bin/env bash
# Builds ripgrep =15.2.0 as a wasm32-wasip2 component into target/components/rg.wasm.
# Default features only: the pcre2 feature stays off.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
INSTALL_ROOT="$REPO_ROOT/target/commands/rg"

cargo install ripgrep \
  --version '=15.2.0' \
  --locked \
  --target wasm32-wasip2 \
  --root "$INSTALL_ROOT"

mkdir -p "$REPO_ROOT/target/components"
cp "$INSTALL_ROOT/bin/rg.wasm" "$REPO_ROOT/target/components/rg.wasm"
rm -f "$REPO_ROOT/target/components/rg.cwasm"
