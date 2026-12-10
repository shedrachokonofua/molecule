# Molecule CI base image: the toolchain every check/test job needs.
#
#   rust:1.99.0-trixie — matches rust-toolchain.toml (fmt, clippy, cargo);
#                        trixie (glibc 2.41) because the pinned componentize-py
#                        v0.25.1 binary requires GLIBC_2.39.
#
# rustfmt/clippy and the wasm32-wasip1/wasip2 targets are installed at build
# time: daimyo runs this image as the Cicada ci_exec/acceptance sandbox as
# uid 10001, which cannot write /usr/local/rustup, so rustup must find
# everything already there. Writable state lives under /workspace (the
# sandbox's only volume); the [ci] env in .cicada/workflow.toml redirects
# HOME/CARGO_HOME there.
#
# The `components` job's other tools (wasi-sdk, cmake, componentize-py,
# wasm-tools, wac) are pinned downloads into the workspace (.tools/,
# target/) by tools/fetch-tool.sh and the commands/*/build.sh recipes —
# they install at job time into writable workspace paths, so they are not
# baked into this image.
#
# Rebuilt by the `build:ci` job on every pipeline (see .gitlab-ci.yml).

FROM docker.io/library/rust:1.99.0-trixie@sha256:81015672d6939b0265f09adf96d5de125482bb1330106076956b0518e74edc90

RUN rustup component add rustfmt clippy \
    && rustup target add wasm32-wasip2 wasm32-wasip1 \
    && rustup show

# Smoke-check the selection offline, from a directory carrying the repo's own
# rust-toolchain.toml, with rustup's dist server aimed at a closed port: a
# missing toolchain or component fails the build (connection refused) instead
# of silently downloading at job time.
COPY rust-toolchain.toml /tmp/toolchain-check/rust-toolchain.toml
RUN cd /tmp/toolchain-check \
    && export RUSTUP_DIST_SERVER=http://127.0.0.1:9 RUSTUP_UPDATE_ROOT=http://127.0.0.1:9 \
    && rustc --version \
    && cargo fmt --version \
    && cargo clippy --version \
    && rustup target list --installed | grep -Fx wasm32-wasip2 \
    && rustup target list --installed | grep -Fx wasm32-wasip1 \
    && rm -rf /tmp/toolchain-check

# Tools the component recipes shell out to at job time (previously supplied
# by the rust base image / runner): curl or python3 for pinned downloads,
# perl and pkg-config for the git recipe, unzip for the sqlite3 recipe.
# git itself is molecule's own wasip2 component, not a host tool.
RUN rm -f /etc/apt/apt.conf.d/docker-clean \
    && echo 'Binary::apt::APT::Keep-Downloaded-Packages "true";' > /etc/apt/apt.conf.d/keep-cache
RUN --mount=type=cache,id=apt-cache-molecule-ci,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=apt-lib-molecule-ci,target=/var/lib/apt,sharing=locked \
    apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        perl \
        pkg-config \
        unzip

# daimyo runs this image as uid 10001 with only /workspace writable: tools
# must be readable/executable by any uid.
RUN chmod -R a+rX /usr/local/rustup /usr/local/cargo
