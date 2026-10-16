#!/usr/bin/env bash
set -euo pipefail

RECIPE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$RECIPE_DIR/../.." && pwd)"

set -a
# shellcheck disable=SC1091
source "$RECIPE_DIR/pins.env"
set +a

WORK_DIR="$REPO_ROOT/target/sqlite3"
OUT_DIR="$REPO_ROOT/target/components"
ZIP="$WORK_DIR/$(basename "$SQLITE_URL")"
SRC_DIR="$WORK_DIR/$(basename "$SQLITE_URL" .zip)"

mkdir -p "$WORK_DIR" "$OUT_DIR"

download() {
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$SQLITE_URL" -o "$1"
  elif command -v wget >/dev/null 2>&1; then
    wget -qO "$1" "$SQLITE_URL"
  else
    python3 -c "import urllib.request, sys; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" "$SQLITE_URL" "$1"
  fi
}

extract() {
  if command -v unzip >/dev/null 2>&1; then
    unzip -q -o "$1" -d "$2"
  else
    python3 -m zipfile -e "$1" "$2"
  fi
}

if [[ ! -f "$ZIP" ]]; then
  download "$ZIP.partial"
  mv "$ZIP.partial" "$ZIP"
fi

ACTUAL_SHA="$(sha256sum "$ZIP" | awk '{print $1}')"
if [[ "$ACTUAL_SHA" != "$SQLITE_SHA256" ]]; then
  rm -f "$ZIP"
  echo "SHA256 mismatch for sqlite $SQLITE_VERSION: expected $SQLITE_SHA256, got $ACTUAL_SHA" >&2
  exit 1
fi

if [[ ! -f "$SRC_DIR/sqlite3.c" ]]; then
  rm -rf "$SRC_DIR"
  extract "$ZIP" "$WORK_DIR"
fi

WASI_SDK="$REPO_ROOT/$(bash "$REPO_ROOT/tools/fetch-tool.sh" wasi-sdk)"

# wasi-libc has no system(); shell.c's .system, edit() and .open calls are
# compiled out under this define rather than linked against a missing symbol.
# wasi-sdk 27's wasip2 stdio links __wasilibc_fd_renumber.o, which imports
# wasi:sockets. The host never links sockets, so LTO must drop the unreachable
# imports; without it the component fails to instantiate.
"$WASI_SDK/bin/clang" --target=wasm32-wasip2 -Oz -flto \
  -DSQLITE_OMIT_LOAD_EXTENSION \
  -DSQLITE_THREADSAFE=0 \
  -DSQLITE_OMIT_POPEN \
  -DSQLITE_NOHAVE_SYSTEM \
  -D_WASI_EMULATED_SIGNAL \
  -D_WASI_EMULATED_PROCESS_CLOCKS \
  -D_WASI_EMULATED_GETPID \
  -D_WASI_EMULATED_MMAN \
  "$SRC_DIR/shell.c" "$SRC_DIR/sqlite3.c" \
  -lwasi-emulated-signal \
  -lwasi-emulated-process-clocks \
  -lwasi-emulated-getpid \
  -lwasi-emulated-mman \
  -o "$OUT_DIR/sqlite3.wasm"

# Registry::load reuses an existing .cwasm instead of recompiling the .wasm.
rm -f "$OUT_DIR/sqlite3.cwasm"

echo "built $OUT_DIR/sqlite3.wasm ($(wc -c < "$OUT_DIR/sqlite3.wasm") bytes)"
