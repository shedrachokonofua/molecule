#!/bin/sh
# Builds libgit2 v1.9.1 and its lg2 example CLI as a wasm32-wasip2 component.
# Run from spikes/lg2-wasi. Needs nix (cmake) and wasi-sdk 27 at $WASI_SDK.
set -eu
WASI_SDK=${WASI_SDK:-/tmp/wasi-sdk}
if [ ! -d "$WASI_SDK" ]; then
  curl -sfL https://github.com/WebAssembly/wasi-sdk/releases/download/wasi-sdk-27/wasi-sdk-27.0-x86_64-linux.tar.gz | tar xz -C /tmp
  mv /tmp/wasi-sdk-27.0-x86_64-linux "$WASI_SDK"
fi
[ -d libgit2 ] || git clone -q --depth 1 --branch v1.9.1 https://github.com/libgit2/libgit2
./apply.sh >/dev/null
nix shell nixpkgs#cmake -c cmake -S libgit2 -B build \
  -DCMAKE_TOOLCHAIN_FILE="$WASI_SDK/share/cmake/wasi-sdk-p2.cmake" -DWASI_SDK_PREFIX="$WASI_SDK" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTS=OFF -DBUILD_CLI=OFF -DBUILD_EXAMPLES=ON \
  -DUSE_HTTPS=OFF -DUSE_SSH=OFF -DUSE_THREADS=OFF -DUSE_NTLMCLIENT=OFF -DUSE_GSSAPI=OFF -DUSE_AUTH_NEGOTIATE=OFF \
  -DUSE_HTTP_PARSER=builtin -DREGEX_BACKEND=builtin -DUSE_BUNDLED_ZLIB=ON \
  -DUSE_SHA1=CollisionDetection -DUSE_SHA256=Builtin \
  -DCMAKE_C_FLAGS="-D_WASI_EMULATED_MMAN -D_WASI_EMULATED_SIGNAL -D_WASI_EMULATED_PROCESS_CLOCKS -D_WASI_EMULATED_GETPID" \
  -DCMAKE_EXE_LINKER_FLAGS="-lwasi-emulated-mman -lwasi-emulated-getpid -lwasi-emulated-signal -lwasi-emulated-process-clocks -Wl,-z,stack-size=8388608" >/dev/null
nix shell nixpkgs#cmake -c cmake --build build -j8 >/dev/null
cp build/examples/lg2 lg2.wasm
echo "built lg2.wasm ($(wc -c < lg2.wasm) bytes)"
echo "run: wasmtime run --dir <repo>::/ --dir <home>::/home --env HOME=/home lg2.wasm <command>"
