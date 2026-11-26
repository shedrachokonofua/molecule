{
  description = "Molecule development shell";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.11";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "aarch64-darwin" ];
      forAll = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAll (pkgs: {
        # Rust itself comes from rust-toolchain.toml through rustup (1.99.0,
        # rustfmt, clippy, wasm32-wasip1/wasip2). The component recipes fetch
        # their pinned tools (wasi-sdk, componentize-py, wasm-tools, wac) into
        # .tools/ and target/; this shell supplies what they shell out to, as
        # the CI image (deploy/ci/Dockerfile) does.
        default = pkgs.mkShell {
          packages = with pkgs; [
            rustup
            stdenv.cc
            pkg-config
            cmake
            perl
            python3
            curl
            unzip
            git
          ];
        };
      });
    };
}
