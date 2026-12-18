# Vast Basalt Release-Download Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the Vast.ai basalt start script install the latest GitHub release archive of basalt instead of cloning and cmake-building from source on every boot.

**Architecture:** `tools/vast/vast-basalt.sh` (functionally unchanged — it never built anything; it only uploads the start script, reboots, and tunnels) uploads `tools/vast/basalt-onstart.sh` to `/root/onstart.sh` on the instance. The rewrite replaces that script's clone+cmake section with: resolve the latest tag via GitHub's `/releases/latest` redirect (skips prereleases), pick the asset via `uname -m`, download + verify SHA-256 against the release's `release.json` manifest (one retry), unpack to `/workspace/basalt-<tag>-linux-<arch>/`, `uv sync` the server venv, download the model into a stable `/workspace/models/` (migrating the old in-checkout location once), log `basalt doctor`, and serve unchanged.

**Tech Stack:** bash (`set -eu`), curl, python3 (json, manifest parse only), sha256sum, uv, GitHub release archives.

**Spec:** design approved in chat 2026-12-18 (no separate doc): download the latest release instead of building from scratch; idempotent per boot; self-updating across boots; model decoupled from the release dir; serve invocation unchanged.

## Global Constraints

- No source build on the instance: no cmake/git/compiler deps; the instance needs only curl, tar, python3, and uv (uv stays a hard requirement, as in the old script).
- Verified facts this plan argues from (all read from real sources 2026-12-18):
  - Latest stable resolves via the `https://github.com/jesdga95/basalt/releases/latest` redirect → `tag/v0.8.0`; prerelease `-test.vmm*` tags are excluded by GitHub.
  - Archive `basalt-vX.Y.Z-linux-{x64,arm64}.tar.gz` unpacks to `basalt-vX.Y.Z-linux-<arch>/` containing `bin/basalt`, `serve/`, `tools/`, `data/`, `pyproject.toml`, `uv.lock`; no Python env, no CUDA libs.
  - `release.json` at the same tag lists per-asset `name`/`platform`/`size`/`sha256` and `min_driver: 580`.
  - Serve contract for v0.8.0 (docs/models/qwen4-35b-a3b.md): `bin/basalt serve PACK --kv int8 --max-context N` — the old invocation (`--port 8081 --max-context 262144 --max-running 2 --kv int8`, positional model) stays valid.
  - Model download per the v0.8.0 README: `uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models`.
  - Release archives need glibc ≥ 2.38 (Ubuntu 24.04+), driver R580+, and `libcublas.so.13` at run time.
- Idempotent: re-running onstart with the same version skips the download; a newer tag installs into its own dir and the old release dir is removed after a successful unpack.
- Failures `die()` with a message into `/root/basalt-onstart.log` — the log `vast-basalt.sh` step 8 points the user at.
- `tools/vast/vast-basalt.sh` gets no functional change.

## Review Focus

- GitHub unreachable or the tag format changes at boot → must die with a clear log line, never start a half-installed server. (Task 1, dry-run covers resolution.)
- Truncated/corrupt download → SHA-256 mismatch must retry once, then die; never unpack a bad archive. (Task 1, dry-run verifies against the real manifest.)
- Pre-existing instance state from the old script: source checkout at `/workspace/basalt` holding the model → model must be migrated, checkout left alone with a log note. (Task 1, dry-run simulates.)
- Ubuntu 22.04 image (glibc 2.35) → must fail early with the pointer to the source-build path, not at the binary's first exec. (Task 1, glibc snippet checked locally.)
- A prerelease tag (`v0.8.0-test.vmm3`) must never be selected. (Task 1, dry-run asserts a stable `vX.Y.Z` tag.)

---

### Task 1: Rewrite the onstart script to the release-download path

**Files:**
- Modify: `tools/vast/basalt-onstart.sh` (whole file, 73 lines → ~120)

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces: the instance-side contract — `BIN=/workspace/basalt-<tag>-linux-<arch>/bin/basalt`, model at `/workspace/models/Qwen4-35B-A3B-NVFP4.basalt`, serve on :8081, everything logged to `/root/basalt-onstart.log`. `vast-basalt.sh`'s tunnel + HTTP wait keeps working against that.

- [ ] **Step 1: Write the new script.** Replace the deps/code/build sections with the Architecture flow. Keep: header comment (updated), `note`/`die`, `set -eu`, the pgrep serve guard, and the serve block. Exact values: `REPO=jesdga95/basalt`, `MODELS_DIR=/workspace/models`, serve flags `--port 8081 --max-context 262144 --max-running 2 --kv int8`, doctor run with `--models-dir /workspace/models`, logged non-fatally.
- [ ] **Step 2: Syntax + lint.** Run `bash -n tools/vast/basalt-onstart.sh` and `shellcheck tools/vast/basalt-onstart.sh` (if installed). Expected: no errors.
- [ ] **Step 3: Dry-run the risky logic on the dev box** (read-only network + scratch under /tmp/opencode; never launches basalt or any model):
  - TAG-resolution snippet → expect a stable `vX.Y.Z` tag (not `-test`).
  - Manifest sha one-liner with `PLATFORM=x64` → expect 64 hex chars.
  - Download the real `basalt-<tag>-linux-x64.tar.gz`, verify its sha256 against the manifest, `tar tzf` shows the `basalt-<tag>-linux-x64/` top dir, unpack, confirm `bin/basalt` exists.
  - Simulate the stale-release-dir cleanup and the model-migration snippets against fake dirs → expect the current dir kept, the old pack moved.
- [ ] **Step 4: Commit.** Repo style `<crate>: <summary>` — this is `tools/vast`, so `tools/vast: <summary>` with gate evidence in the body (no Rust changed; `cargo test --workspace` result recorded).

### Task 2: Repo gate + report

- [ ] **Step 1:** Run `cargo test --workspace` (the repo gate; nothing Rust changed, but it is the documented evidence). Expected: all pass.
- [ ] **Step 2:** Report to the user: what changed, the dry-run evidence, and the one behavioral risk (glibc/driver/cuBLAS on the instance image, now surfaced as a clear boot-log line).