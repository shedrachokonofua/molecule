#!/usr/bin/env bash
# Builds jaq =3.1.1 (a jq clone) as a wasm32-wasip2 component into target/components/jq.wasm.
# --no-default-features drops the mimalloc allocator.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
INSTALL_ROOT="$REPO_ROOT/target/commands/jq"

cargo install jaq \
  --version '=3.1.1' \
  --locked \
  --no-default-features \
  --target wasm32-wasip2 \
  --root "$INSTALL_ROOT"

mkdir -p "$REPO_ROOT/target/components"
cp "$INSTALL_ROOT/bin/jaq.wasm" "$REPO_ROOT/target/components/jq.wasm"
printf 'jaq\n' > "$REPO_ROOT/target/components/jq.names"
