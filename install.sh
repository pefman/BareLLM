#!/usr/bin/env bash
# Build & install every binary crate in the workspace (release mode).
set -euo pipefail
cd "$(dirname "$0")"

for manifest in crates/*/Cargo.toml; do
    grep -q '^\[\[bin\]\]' "$manifest" || continue
    pkg="${manifest%/Cargo.toml}"
    echo "==> cargo install --path $pkg"
    cargo install --path "$pkg" --locked --force
done