#!/usr/bin/env bash
# Builds jaq (a jq clone) as a wasm32-wasip2 component into target/components/jq.wasm.
# --no-default-features drops the mimalloc allocator.
set -euo pipefail

RECIPE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$RECIPE_DIR/../.." && pwd)"

set -a
# shellcheck disable=SC1091
source "$RECIPE_DIR/pins.env"
set +a

WORK_DIR="$REPO_ROOT/target/commands/jq"
OUT_DIR="$REPO_ROOT/target/components"
CRATE="$WORK_DIR/jaq-$JAQ_VERSION.crate"
SRC_DIR="$WORK_DIR/jaq-$JAQ_VERSION"

mkdir -p "$WORK_DIR" "$OUT_DIR"

download() {
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$JAQ_URL" -o "$1"
  elif command -v wget >/dev/null 2>&1; then
    wget -qO "$1" "$JAQ_URL"
  else
    python3 -c "import urllib.request, sys; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" "$JAQ_URL" "$1"
  fi
}

if [[ ! -f "$CRATE" ]]; then
  download "$CRATE.partial"
  mv "$CRATE.partial" "$CRATE"
fi

ACTUAL_SHA="$(sha256sum "$CRATE" | awk '{print $1}')"
if [[ "$ACTUAL_SHA" != "$JAQ_SHA256" ]]; then
  rm -f "$CRATE"
  echo "SHA256 mismatch for jaq $JAQ_VERSION: expected $JAQ_SHA256, got $ACTUAL_SHA" >&2
  exit 1
fi

# Re-extracted on every run: the [workspace] line appended below must not stack.
# The extracted crate gets its own [workspace] so cargo does not adopt the
# repository workspace, which excludes commands/.
rm -rf "$SRC_DIR"
tar -xzf "$CRATE" -C "$WORK_DIR"
cp "$RECIPE_DIR/Cargo.lock" "$SRC_DIR/Cargo.lock"
printf '\n[workspace]\n' >> "$SRC_DIR/Cargo.toml"

# The lock is copied in and built with --locked; it is never regenerated here.
cargo build --release --locked --no-default-features --target wasm32-wasip2 \
  --manifest-path "$SRC_DIR/Cargo.toml" \
  --config "patch.crates-io.fd-lock.path=\"$RECIPE_DIR/fd-lock-patch\""

cp "$SRC_DIR/target/wasm32-wasip2/release/jaq.wasm" "$OUT_DIR/jq.wasm"

# Registry::load reuses an existing .cwasm instead of recompiling the .wasm.
rm -f "$OUT_DIR/jq.cwasm"
printf 'jaq\n' > "$OUT_DIR/jq.names"

echo "built $OUT_DIR/jq.wasm ($(wc -c < "$OUT_DIR/jq.wasm") bytes)"
