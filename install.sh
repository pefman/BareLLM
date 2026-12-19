#!/usr/bin/env bash
# Build & install every binary crate in the workspace (release mode).
# A crate that declares a `gpu` feature is installed with it on.
# barellm-cli without that feature is the CPU binary: `gen` and `serve`
# never call CUDA, so the GPU stays empty and no fallback line is printed.
set -euo pipefail
cd "$(dirname "$0")"

for manifest in crates/*/Cargo.toml; do
    grep -q '^\[\[bin\]\]' "$manifest" || continue
    pkg="${manifest%/Cargo.toml}"
    args=(--path "$pkg" --locked --force)
    if grep -Eq '^gpu[[:space:]]*=' "$manifest"; then
        args+=(--features gpu)
    fi
    echo "==> cargo install ${args[*]}"
    cargo install "${args[@]}"
done