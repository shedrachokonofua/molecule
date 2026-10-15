#!/usr/bin/env bash
set -euo pipefail

TOOL="${1:-}"
if [[ "$TOOL" != "wasi-sdk" && "$TOOL" != "cmake" ]]; then
  echo "Usage: $0 <wasi-sdk|cmake>" >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PINS_FILE="$REPO_ROOT/tools/pins.env"

if [[ ! -f "$PINS_FILE" ]]; then
  echo "pins file not found: $PINS_FILE" >&2
  exit 1
fi

# Load pins
set -a
# shellcheck disable=SC1090
source "$PINS_FILE"
set +a

case "$TOOL" in
  wasi-sdk)
    URL="$WASI_SDK_URL"
    EXPECTED_SHA="$WASI_SDK_SHA256"
    ;;
  cmake)
    URL="$CMAKE_URL"
    EXPECTED_SHA="$CMAKE_SHA256"
    ;;
esac

INSTALL_DIR="$REPO_ROOT/.tools/$TOOL"
REL_INSTALL_DIR=".tools/$TOOL"

if [[ -d "$INSTALL_DIR" && -f "$INSTALL_DIR/.installed" ]]; then
  echo "$REL_INSTALL_DIR"
  exit 0
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

ARCHIVE="$TMP_DIR/archive.tar.gz"

if command -v curl >/dev/null 2>&1; then
  curl -fsSL "$URL" -o "$ARCHIVE"
elif command -v wget >/dev/null 2>&1; then
  wget -qO "$ARCHIVE" "$URL"
elif command -v python3 >/dev/null 2>&1; then
  python3 -c "import urllib.request, sys; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" "$URL" "$ARCHIVE"
else
  echo "No download tool available (curl, wget, python3)" >&2
  exit 1
fi

ACTUAL_SHA="$(sha256sum "$ARCHIVE" | awk '{print $1}')"
if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
  echo "SHA256 mismatch for $TOOL: expected $EXPECTED_SHA, got $ACTUAL_SHA" >&2
  exit 1
fi

mkdir -p "$INSTALL_DIR"
tar -xzf "$ARCHIVE" -C "$INSTALL_DIR" --strip-components=1
touch "$INSTALL_DIR/.installed"

echo "$REL_INSTALL_DIR"
