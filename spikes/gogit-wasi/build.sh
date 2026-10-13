#!/bin/sh
# Builds go-git/cli's `gogit` for wasip1 and a wasmtime-precompiled copy.
# Run from spikes/gogit-wasi. Needs nix (go, wasmtime).
set -eu
[ -d src ] || git clone -q --depth 1 https://github.com/go-git/cli src
(cd src && nix shell nixpkgs#go -c sh -c 'GOOS=wasip1 GOARCH=wasm go build -tags osusergo,netgo -ldflags="-s -w" -o ../gogit.wasm ./cmd/gogit')
nix shell nixpkgs#wasmtime -c wasmtime compile gogit.wasm -o gogit.cwasm
echo "built gogit.wasm ($(wc -c < gogit.wasm) bytes) and gogit.cwasm"
echo "run: wasmtime run --allow-precompiled --dir <repo>::/ --env PWD=/ --env HOME=/ gogit.cwasm <command>"
