#!/usr/bin/env bash
# /root/onstart.sh — runs automatically on Vast container start (SSH runtype).
#
# This is the "start script" attached to the instance by tools/vast/vast-basalt.sh.
# It installs deps, builds basalt, downloads the Qwen4 NVFP4 model, and serves it
# on :8081. Idempotent: safe to re-run on every boot (skips steps already done).
#
# Original sketch by pefman; hardened for: uv (basalt uses pip-less venvs and has
# no requirements.txt), idempotent clone/build/download, background serve, and a boot log.
set -eu

LOG=/root/basalt-onstart.log
note() { echo "[onstart $(date -Is)] $*" | tee -a "$LOG"; }
export DEBIAN_FRONTEND=noninteractive

# --- deps (only if missing) ---
if ! command -v cmake >/dev/null 2>&1 || ! command -v git >/dev/null 2>&1; then
  note "installing apt deps"
  apt-get update -y
  apt-get install -y git cmake build-essential python3-pip python3-venv
fi

# --- code ---
cd /workspace
if [ ! -d basalt/.git ]; then
  note "cloning basalt"
  git clone https://github.com/jesdga95/basalt
fi
cd basalt

# --- build ---
if [ ! -d build ]; then
  note "configuring cmake"
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
fi
note "building basalt"
cmake --build build -j"$(nproc)"

# Resolve the built binary (your original used bin/basalt; fall back to build/bin).
BIN="bin/basalt"
[ -f "$BIN" ] || BIN="build/bin/basalt"
if [ ! -f "$BIN" ]; then
  note "ERROR: basalt binary not found after build (looked for bin/basalt, build/bin/basalt)"
  exit 1
fi

# --- python env (basalt uses uv; uv venvs are pip-less, so use uv, not pip) ---
command -v uv >/dev/null 2>&1 || { note "ERROR: uv not found on PATH"; exit 1; }
[ -d .venv ] || { note "creating venv (uv)"; uv venv .venv; }
note "installing huggingface_hub (model-download CLI)"
uv pip install --python .venv/bin/python huggingface_hub

# --- model (skip if already downloaded) ---
mkdir -p models
MODEL_FILE=models/Qwen4-35B-A3B-NVFP4.basalt
if [ ! -f "$MODEL_FILE" ]; then
  note "downloading Qwen4-35B-A3B NVFP4 (this is the slow part)"
  .venv/bin/hf download jesdga/Qwen4-35B-A3B-Basalt \
    Qwen4-35B-A3B-NVFP4.basalt \
    --local-dir models
fi

# --- serve (background so onstart exits cleanly; log separately) ---
if pgrep -f 'bin/basalt serve' >/dev/null 2>&1; then
  note "basalt serve already running"
else
  note "launching basalt serve on :8081 (log: /root/basalt-serve.log)"
  nohup "$BIN" serve "$MODEL_FILE" \
    --port 8081 --max-context 262144 --max-running 2 --kv int8 \
    > /root/basalt-serve.log 2>&1 &
fi

note "onstart complete — server should be up on :8081 shortly"