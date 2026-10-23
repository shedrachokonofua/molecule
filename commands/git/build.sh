#!/usr/bin/env bash
# Builds the `git` command component (wasm32-wasip2) against libgit2 v1.9.1
# compiled for WASI with wasi-sdk 27. Output: target/components/git.wasm at the
# repository root. Run from anywhere; needs curl or wget or python3, sha256sum,
# tar, perl, pkg-config and the rust wasm32-wasip2 target.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
cd "$HERE"

set -a
# shellcheck disable=SC1091
source "$HERE/pins.env"
set +a

TARGET="$HERE/target"
DL="$TARGET/dl"
mkdir -p "$DL"

fetch() {
  local url="$1" sha="$2" dest="$3"
  if [[ ! -f "$dest" ]] || [[ "$(sha256sum "$dest" | awk '{print $1}')" != "$sha" ]]; then
    if command -v curl >/dev/null 2>&1; then
      curl -fsSL "$url" -o "$dest.part"
    elif command -v wget >/dev/null 2>&1; then
      wget -qO "$dest.part" "$url"
    else
      python3 -c "import urllib.request, sys; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" "$url" "$dest.part"
    fi
    mv "$dest.part" "$dest"
  fi
  local actual
  actual="$(sha256sum "$dest" | awk '{print $1}')"
  if [[ "$actual" != "$sha" ]]; then
    echo "SHA256 mismatch for $dest: expected $sha, got $actual" >&2
    exit 1
  fi
}

# --- git2: fetch, verify, extract, apply the WASI patch -------------------
GIT2_DIR="$TARGET/vendor/git2"
GIT2_ARCHIVE="$DL/$(basename "$GIT2_URL")"
fetch "$GIT2_URL" "$GIT2_SHA256" "$GIT2_ARCHIVE"
rm -rf "$GIT2_DIR"
mkdir -p "$GIT2_DIR"
tar -xzf "$GIT2_ARCHIVE" -C "$GIT2_DIR" --strip-components=1
(cd "$GIT2_DIR" && git apply --no-index -p1 "$HERE/patches/git2-wasi.patch")

# --- libgit2: fetch, verify, extract, apply the WASI patches --------------
LG2_SRC="$TARGET/libgit2"
LG2_ARCHIVE="$DL/libgit2-$(basename "$LIBGIT2_URL")"
fetch "$LIBGIT2_URL" "$LIBGIT2_SHA256" "$LG2_ARCHIVE"
rm -rf "$LG2_SRC"
mkdir -p "$LG2_SRC"
tar -xzf "$LG2_ARCHIVE" -C "$LG2_SRC" --strip-components=1
"$HERE/apply.sh" "$LG2_SRC" >/dev/null

# --- wasi-sdk and cmake through the shared fetch script -------------------
WASI_SDK="$REPO_ROOT/$(bash "$REPO_ROOT/tools/fetch-tool.sh" wasi-sdk | tail -n1)"
CMAKE="$REPO_ROOT/$(bash "$REPO_ROOT/tools/fetch-tool.sh" cmake | tail -n1)/bin/cmake"

# --- libgit2 for wasm32-wasip2, installed into a prefix --------------------
LG2_BUILD="$TARGET/libgit2-build"
LG2_PREFIX="$TARGET/libgit2-prefix"
rm -rf "$LG2_BUILD" "$LG2_PREFIX"
"$CMAKE" -S "$LG2_SRC" -B "$LG2_BUILD" \
  -DCMAKE_TOOLCHAIN_FILE="$WASI_SDK/share/cmake/wasi-sdk-p2.cmake" \
  -DWASI_SDK_PREFIX="$WASI_SDK" \
  -DCMAKE_INSTALL_PREFIX="$LG2_PREFIX" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF \
  -DBUILD_TESTS=OFF \
  -DBUILD_CLI=OFF \
  -DBUILD_EXAMPLES=OFF \
  -DUSE_HTTPS=OFF \
  -DUSE_SSH=OFF \
  -DUSE_THREADS=OFF \
  -DUSE_NTLMCLIENT=OFF \
  -DUSE_GSSAPI=OFF \
  -DUSE_AUTH_NEGOTIATE=OFF \
  -DUSE_HTTP_PARSER=builtin \
  -DREGEX_BACKEND=builtin \
  -DUSE_BUNDLED_ZLIB=ON \
  -DUSE_SHA1=CollisionDetection \
  -DUSE_SHA256=Builtin \
  -DCMAKE_C_FLAGS="-D_WASI_EMULATED_MMAN -D_WASI_EMULATED_SIGNAL -D_WASI_EMULATED_PROCESS_CLOCKS -D_WASI_EMULATED_GETPID" \
  -DCMAKE_EXE_LINKER_FLAGS="-lwasi-emulated-mman -lwasi-emulated-getpid -lwasi-emulated-signal -lwasi-emulated-process-clocks -Wl,-z,stack-size=8388608" \
  >"$TARGET/libgit2-configure.log"
"$CMAKE" --build "$LG2_BUILD" --parallel >"$TARGET/libgit2-build.log"
"$CMAKE" --install "$LG2_BUILD" >"$TARGET/libgit2-install.log"

# --- the component ----------------------------------------------------------
export LIBGIT2_NO_VENDOR=1
export PKG_CONFIG_PATH="$LG2_PREFIX/lib/pkgconfig"
export PKG_CONFIG_ALLOW_CROSS=1
export CC_wasm32_wasip2="$WASI_SDK/bin/clang"
export AR_wasm32_wasip2="$WASI_SDK/bin/llvm-ar"
# The final link uses rustc's default wasm32-wasip2 linker: wasi-sdk's clang links
# wasi:sockets imports into every stdio user, which the molecule host does not link.
# wasi-sdk only supplies the emulated libc archives that libgit2 needs.
EMULIB="$TARGET/emulib"
mkdir -p "$EMULIB"
cp "$WASI_SDK/share/wasi-sysroot/lib/wasm32-wasip2"/libwasi-emulated-*.a "$EMULIB/"
export RUSTFLAGS="-L $EMULIB -C link-arg=-lwasi-emulated-mman -C link-arg=-lwasi-emulated-getpid -C link-arg=-lwasi-emulated-signal -C link-arg=-lwasi-emulated-process-clocks -C link-arg=-z -C link-arg=stack-size=8388608"

cargo build --manifest-path "$HERE/Cargo.toml" --release --target wasm32-wasip2

COMPONENTS="$REPO_ROOT/target/components"
mkdir -p "$COMPONENTS"
cp "$TARGET/wasm32-wasip2/release/git.wasm" "$COMPONENTS/git.wasm"

# The molecule host links no wasi:sockets. A failed WIT read must abort the build, not
# pass as "no sockets", so the command's status is checked before the grep.
[[ -s "$COMPONENTS/git.wasm" ]] || { echo "git.wasm missing or empty" >&2; exit 1; }
# Always use the pinned scanner, regardless of ambient PATH tools.
WT_DIR="$TARGET/wasm-tools"
WT_ARCHIVE="$DL/$(basename "$WASM_TOOLS_URL")"
fetch "$WASM_TOOLS_URL" "$WASM_TOOLS_SHA256" "$WT_ARCHIVE"
rm -rf "$WT_DIR"
mkdir -p "$WT_DIR"
tar -xzf "$WT_ARCHIVE" -C "$WT_DIR" --strip-components=1
WASM_TOOLS="$WT_DIR/wasm-tools"
WIT="$("$WASM_TOOLS" component wit "$COMPONENTS/git.wasm")" || {
  echo "wasm-tools could not read the WIT of git.wasm" >&2
  exit 1
}
if grep -E -q 'import wasi:(sockets|http)' <<<"$WIT"; then
  echo "git.wasm imports forbidden wasi:sockets or wasi:http" >&2
  exit 1
fi
if ! grep -q 'import molecule:git/remote@0.1.0' <<<"$WIT"; then
  echo "git.wasm is missing molecule:git/remote" >&2
  exit 1
fi

echo "built $COMPONENTS/git.wasm ($(wc -c < "$COMPONENTS/git.wasm") bytes)"
