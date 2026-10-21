#!/usr/bin/env bash
# Usage: check.sh <repo-dir>. Runs the repo's test from inside it, so the
# test's `source ./src.sh` resolves against that repo.
set -euo pipefail
cd "$1" && bash test.sh
