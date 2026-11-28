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
OUT_WASM="$REPO_ROOT/target/components/js.wasm"
OUT_NAMES="$REPO_ROOT/target/components/js.names"
WASM_TOOLS="$TOOL_DIR/wasm-tools/wasm-tools"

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

extract_verified() {
  local archive="$1" dir="$2"
  shift 2
  rm -rf "$dir"
  mkdir -p "$dir"
  tar -xf "$archive" -C "$dir" "$@"
}

ensure_node() {
  if command -v node >/dev/null 2>&1 && command -v npm >/dev/null 2>&1; then
    local major
    major="$(node -p 'process.versions.node.split(".")[0]')"
    if [[ "$major" -ge 22 ]]; then
      NODE_BIN="$(command -v node)"
      NPM_BIN="$(command -v npm)"
      return 0
    fi
  fi
  mkdir -p "$TOOL_DIR"
  download_verified "$NODE_URL" "$NODE_SHA256" "$TOOL_DIR/node.tar.xz"
  extract_verified "$TOOL_DIR/node.tar.xz" "$TOOL_DIR/node" --strip-components=1
  export PATH="$TOOL_DIR/node/bin:$PATH"
  NODE_BIN="$TOOL_DIR/node/bin/node"
  NPM_BIN="$TOOL_DIR/node/bin/npm"
}

install_tools() {
  mkdir -p "$TOOL_DIR" "$TARGET_DIR"
  ensure_node

  download_verified "$WASM_TOOLS_URL" "$WASM_TOOLS_SHA256" "$TOOL_DIR/wasm-tools.tar.gz"
  extract_verified "$TOOL_DIR/wasm-tools.tar.gz" "$TOOL_DIR/wasm-tools" --strip-components=1

  if [[ ! -d "$RECIPE_DIR/node_modules/@bytecodealliance/componentize-js" ]]; then
    if [[ -f "$RECIPE_DIR/package-lock.json" ]]; then
      "$NPM_BIN" ci --no-audit --no-fund
    else
      "$NPM_BIN" install --no-audit --no-fund
    fi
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

bundle_js() {
  "$RECIPE_DIR/node_modules/.bin/esbuild" \
    "$RECIPE_DIR/src/app.mjs" \
    --bundle \
    --format=esm \
    --platform=neutral \
    --main-fields=module,main \
    --external:wasi:* \
    --external:molecule:* \
    --outfile="$TARGET_DIR/app.bundle.mjs"
}

build_component() {
  "$NODE_BIN" --input-type=module - "$TARGET_DIR/app.bundle.mjs" "$WIT_DIR" "$TARGET_DIR/js.wasm" <<'EOF'
import { componentize } from '@bytecodealliance/componentize-js';
import { writeFile } from 'node:fs/promises';

const [sourcePath, witPath, outPath] = process.argv.slice(2);
const { component } = await componentize({
  sourcePath,
  witPath,
  worldName: 'js',
  disableFeatures: ['fetch-event'],
});
await writeFile(outPath, component);
EOF
}

verify_no_sockets() {
  local wit
  wit="$("$WASM_TOOLS" component wit "$TARGET_DIR/js.wasm")"
  if grep -E 'wasi:sockets' <<<"$wit"; then
    echo "js.wasm must never import wasi:sockets!" >&2
    exit 1
  fi
}

main() {
  install_tools
  assemble_wit
  bundle_js
  build_component
  verify_no_sockets

  mkdir -p "$(dirname "$OUT_WASM")"
  cp "$TARGET_DIR/js.wasm" "$OUT_WASM"
  rm -f "${OUT_WASM%.wasm}.cwasm"
  printf 'bun\nnode\ntool\n' > "$OUT_NAMES"
  echo "built $OUT_WASM ($(wc -c < "$OUT_WASM") bytes)"
}

main "$@"
