#!/usr/bin/env bash
set -euo pipefail

RECIPE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$RECIPE_DIR/../.." && pwd)"
cd "$RECIPE_DIR"

set -a
# shellcheck disable=SC1091
source pins.env
set +a

TOOL_DIR="$RECIPE_DIR/.tools"
TARGET_DIR="$RECIPE_DIR/target"
WIT_DIR="$TARGET_DIR/wit"
OUT_WASM="$REPO_ROOT/target/components/python3.wasm"
COMPONENTIZE_PY="$TOOL_DIR/componentize-py/componentize-py"
WASM_TOOLS="$TOOL_DIR/wasm-tools/wasm-tools"
WAC="$TOOL_DIR/wac"

download_verified() {
  local url="$1" sha="$2" dest="$3"
  if [[ -f "$dest" ]] && [[ "$(sha256sum "$dest" | awk '{print $1}')" == "$sha" ]]; then
    return 0
  fi
  local tmp
  tmp="$(mktemp)"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$url" -o "$tmp"
  elif command -v wget >/dev/null 2>&1; then
    wget -qO "$tmp" "$url"
  else
    python3 -c "import urllib.request, sys; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" "$url" "$tmp"
  fi
  local actual
  actual="$(sha256sum "$tmp" | awk '{print $1}')"
  if [[ "$actual" != "$sha" ]]; then
    rm -f "$tmp"
    echo "SHA256 mismatch for $url: expected $sha, got $actual" >&2
    exit 1
  fi
  mv "$tmp" "$dest"
}

install_tools() {
  mkdir -p "$TOOL_DIR"

  if [[ ! -x "$COMPONENTIZE_PY" ]]; then
    download_verified "$COMPONENTIZE_PY_URL" "$COMPONENTIZE_PY_SHA256" "$TOOL_DIR/componentize-py.tar.gz"
    mkdir -p "$TOOL_DIR/componentize-py"
    tar -xzf "$TOOL_DIR/componentize-py.tar.gz" -C "$TOOL_DIR/componentize-py"
  fi

  if [[ ! -x "$WASM_TOOLS" ]]; then
    download_verified "$WASM_TOOLS_URL" "$WASM_TOOLS_SHA256" "$TOOL_DIR/wasm-tools.tar.gz"
    mkdir -p "$TOOL_DIR/wasm-tools"
    tar -xzf "$TOOL_DIR/wasm-tools.tar.gz" -C "$TOOL_DIR/wasm-tools" --strip-components=1
  fi

  if [[ ! -x "$WAC" ]]; then
    download_verified "$WAC_URL" "$WAC_SHA256" "$WAC"
    chmod +x "$WAC"
  fi
}

assemble_wit() {
  rm -rf "$WIT_DIR"
  mkdir -p "$WIT_DIR/deps/molecule-agent"

  cp "$RECIPE_DIR/wit/world.wit" "$WIT_DIR/world.wit"
  cp "$REPO_ROOT/wit/agent.wit" "$REPO_ROOT/wit/worlds.wit" "$WIT_DIR/deps/molecule-agent/"

  local dep
  for dep in "$REPO_ROOT"/wit/deps/molecule-*.wit "$REPO_ROOT"/wit/deps/wasi-*.wit; do
    cp "$dep" "$WIT_DIR/deps/"
  done
}

socket_imports() {
  "$WASM_TOOLS" component wit "$1" | grep -E '^\s*import (wasi:sockets|wasi:http)/' || true
}

build_component() {
  "$COMPONENTIZE_PY" -d "$WIT_DIR" -w python3 componentize app -o "$TARGET_DIR/python3.wasm"
}

compose_deny_sockets() {
  local deny_dir="$RECIPE_DIR/deny-sockets"
  cargo build --manifest-path "$deny_dir/Cargo.toml" --release --target wasm32-wasip2
  "$WAC" plug \
    --plug "$deny_dir/target/wasm32-wasip2/release/deny_sockets.wasm" \
    "$TARGET_DIR/python3.wasm" \
    -o "$TARGET_DIR/python3.composed.wasm"
  mv "$TARGET_DIR/python3.composed.wasm" "$TARGET_DIR/python3.wasm"
}

main() {
  install_tools
  assemble_wit
  build_component

  local imports
  imports="$(socket_imports "$TARGET_DIR/python3.wasm")"
  if [[ -n "$imports" ]]; then
    echo "Satisfying sockets imports with deny-sockets:"
    echo "$imports"
    compose_deny_sockets
  fi

  local remaining
  remaining="$(socket_imports "$TARGET_DIR/python3.wasm")"
  if [[ -n "$remaining" ]]; then
    echo "python3.wasm still imports sockets or http:" >&2
    echo "$remaining" >&2
    exit 1
  fi

  mkdir -p "$(dirname "$OUT_WASM")"
  cp "$TARGET_DIR/python3.wasm" "$OUT_WASM"
  rm -f "${OUT_WASM%.wasm}.cwasm"
  echo "wrote $OUT_WASM"
}

main "$@"
