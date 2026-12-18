#!/usr/bin/env bash
# /root/onstart.sh — runs automatically on Vast container start (SSH runtype).
#
# This is the "start script" attached to the instance by tools/vast/vast-basalt.sh.
# It installs deps, downloads the latest basalt release archive (no source build),
# makes the server's python env with uv, downloads the Qwen4 NVFP4 model into a
# stable location, and serves it on :8081. Idempotent: safe to re-run on every
# boot — steps already done are skipped, and a newer release replaces the
# installed one.
#
# Original sketch by pefman; hardened for: uv (basalt uses pip-less venvs and has
# no requirements.txt), idempotent download/extract, background serve, and a boot log.
set -eu

LOG=/root/basalt-onstart.log
note() { echo "[onstart $(date -Is)] $*" | tee -a "$LOG"; }
die()  { note "ERROR: $*"; exit 1; }
export DEBIAN_FRONTEND=noninteractive

REPO=jesdga95/basalt
WORK=/workspace
MODELS_DIR=$WORK/models
MODEL_NAME=Qwen4-35B-A3B-NVFP4.basalt
MODEL_FILE=$MODELS_DIR/$MODEL_NAME

# --- deps (only if missing; nothing is compiled anymore, so no toolchain) ---
if ! command -v curl >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
  note "installing apt deps"
  apt-get update -y
  apt-get install -y curl python3
fi
command -v uv  >/dev/null 2>&1 || die "uv not found on PATH (install it: https://docs.astral.sh/uv/getting-started/installation/)"
command -v tar >/dev/null 2>&1 || die "tar not found on PATH"

# --- precheck: the prebuilt archives need glibc 2.38+ (Ubuntu 24.04+) ---
GLIBC=$(ldd --version 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+$' || true)
if [ -n "$GLIBC" ]; then
  gmaj=${GLIBC%%.*}
  gmin=${GLIBC##*.}
  if [ "$gmaj" -lt 2 ] || { [ "$gmaj" -eq 2 ] && [ "$gmin" -lt 38 ]; }; then
    die "glibc $GLIBC is older than 2.38: the prebuilt basalt archives need glibc 2.38+ (Ubuntu 24.04+). Use a newer image, or build basalt from source (see the git history of this script)."
  fi
fi

# --- resolve the latest release (GitHub's /releases/latest skips prereleases) ---
TAG=$(curl -fsSI "https://github.com/$REPO/releases/latest" \
        | sed -n 's/^[Ll]ocation:.*\/tag\/\([^[:space:]]*\).*/\1/p')
[ -n "$TAG" ] || die "could not resolve the latest release tag of $REPO (is github.com reachable?)"
case "$TAG" in
  v*) ;;
  *) die "unexpected release tag from github.com/$REPO: $TAG" ;;
esac

ARCH=$(uname -m)
case "$ARCH" in
  x86_64)  PLATFORM=x64 ;;
  aarch64) PLATFORM=arm64 ;;
  *) die "unsupported architecture '$ARCH': release archives exist for linux-x64 and linux-arm64" ;;
esac

ASSET="basalt-${TAG}-linux-${PLATFORM}.tar.gz"
RELEASE_DIR="$WORK/basalt-${TAG}-linux-${PLATFORM}"
BIN="$RELEASE_DIR/bin/basalt"
note "latest release: $TAG (linux-$PLATFORM)"

# --- download + verify + unpack (skipped when this version is already installed) ---
if [ -x "$BIN" ]; then
  note "basalt $TAG already installed at $RELEASE_DIR"
else
  WANT_SHA=$(curl -fsSL "https://github.com/$REPO/releases/download/$TAG/release.json" \
      | python3 -c 'import json,sys; d=json.load(sys.stdin); print(next(a["sha256"] for a in d["assets"] if a["platform"]=="linux-"+sys.argv[1]))' "$PLATFORM") \
    || die "could not read the asset sha256 from the $TAG release manifest"

  ok=0
  for attempt in 1 2; do
    note "downloading $ASSET (attempt $attempt)"
    curl -fSL --retry 2 -o "$WORK/$ASSET" \
      "https://github.com/$REPO/releases/download/$TAG/$ASSET" || true
    if [ -f "$WORK/$ASSET" ] && [ "$(sha256sum "$WORK/$ASSET" | cut -d' ' -f1)" = "$WANT_SHA" ]; then
      ok=1
      break
    fi
    note "download failed or checksum mismatch: $ASSET"
    rm -f "$WORK/$ASSET"
  done
  [ "$ok" = 1 ] || die "could not get a verified copy of $ASSET"

  note "unpacking $ASSET"
  tar xzf "$WORK/$ASSET" -C "$WORK" || die "failed to unpack $ASSET"
  [ -x "$BIN" ] || die "$BIN is missing after unpacking $ASSET"
  rm -f "$WORK/$ASSET"

  # older release dirs are stale now that the model lives outside them
  for d in "$WORK"/basalt-v*/; do
    [ -d "$d" ] || continue
    if [ "${d%/}" != "$RELEASE_DIR" ]; then
      note "removing stale release dir: $d"
      rm -rf "$d"
    fi
  done
fi

# the old script's source checkout: no longer used, left in place
if [ -d "$WORK/basalt/.git" ]; then
  note "note: the old source checkout at $WORK/basalt is no longer used (safe to delete)"
fi

# --- python env (uv sync makes .venv from the release's uv.lock; a no-op when in sync) ---
note "uv sync (server .venv in $RELEASE_DIR)"
(cd "$RELEASE_DIR" && uv sync) >>"$LOG" 2>&1 || die "uv sync failed in $RELEASE_DIR (see $LOG)"

# --- model (stable location outside the release dir; skip if already downloaded) ---
mkdir -p "$MODELS_DIR"
OLD_MODEL="$WORK/basalt/models/$MODEL_NAME"
if [ ! -f "$MODEL_FILE" ] && [ -f "$OLD_MODEL" ]; then
  note "moving the model from the old location: $OLD_MODEL -> $MODEL_FILE"
  mv "$OLD_MODEL" "$MODEL_FILE"
fi
if [ ! -f "$MODEL_FILE" ]; then
  note "downloading Qwen4-35B-A3B NVFP4 (this is the slow part)"
  (cd "$MODELS_DIR" && uv tool run --from huggingface-hub hf download \
     jesdga/Qwen4-35B-A3B-Basalt "$MODEL_NAME" --local-dir .) \
    || die "model download failed (jesdga/Qwen4-35B-A3B-Basalt)"
fi

# --- health check (log-only; serve re-runs the same checks before it starts) ---
if "$BIN" doctor --models-dir "$MODELS_DIR" >>"$LOG" 2>&1; then
  note "doctor: ok"
else
  note "doctor: problems reported (details in $LOG); continuing — serve re-runs the same checks"
fi

# --- serve (background so onstart exits cleanly; log separately) ---
# Ask the server itself, not the process list: `basalt serve` re-execs into
# the python server + engine, so no cmdline says "basalt serve", and the port
# binds at once (even while the model is still loading).
if [ "$(curl -s -o /dev/null -m 3 -w '%{http_code}' http://localhost:8081/v1/models)" = 200 ]; then
  note "basalt is already serving on :8081"
else
  note "launching basalt serve on :8081 (log: /root/basalt-serve.log)"
  cd "$RELEASE_DIR"
  nohup "$BIN" serve "$MODEL_FILE" \
    --port 8081 --max-context 262144 --max-running 2 --kv int8 \
    > /root/basalt-serve.log 2>&1 &
fi

note "onstart complete — server should be up on :8081 shortly"