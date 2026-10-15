#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p target/components

shopt -s nullglob

recipes=()
for recipe in commands/*/build.sh; do
  recipes+=("$recipe")
done

for recipe in agents/*/build.sh; do
  recipes+=("$recipe")
done

for recipe in "${recipes[@]}"; do
  echo "Building component: $recipe"
  bash "$recipe"
done

exit 0
