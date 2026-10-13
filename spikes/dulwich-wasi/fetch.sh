#!/bin/sh
# Fetches CPython for WASI (VMware Wasm Labs build: has zlib) and dulwich +
# urllib3 as pure-Python wheels. Run from spikes/dulwich-wasi. Needs nix.
set -eu
if [ ! -f vmw/bin/python-3.12.0.wasm ]; then
  mkdir -p vmw
  curl -sfL https://github.com/vmware-labs/webassembly-language-runtimes/releases/download/python%2F3.12.0%2B20231211-040d5a6/python-3.12.0-wasi-sdk-20.0.tar.gz | tar xz -C vmw
fi
rm -rf site && mkdir site
for pkg in dulwich urllib3; do
  url=$(curl -s "https://pypi.org/pypi/$pkg/json" | nix shell nixpkgs#jq -c jq -r '[.urls[] | select(.filename | endswith("py3-none-any.whl"))][0].url')
  curl -sfL -o "/tmp/$pkg.whl" "$url"
  nix shell nixpkgs#unzip -c unzip -q -o "/tmp/$pkg.whl" -d site
  rm "/tmp/$pkg.whl"
done
echo "run (repo preopened at /):"
echo "  wasmtime run --dir <repo>::/ --dir site::/site --dir shim::/shim --dir vmw/usr::/usr \\"
echo "    --env PYTHONPATH=/shim:/site --env HOME=/ vmw/bin/python-3.12.0.wasm -m dulwich <command>"
