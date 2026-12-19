#!/usr/bin/env bash
# BareLLM perf epic Task 1 (todo #64): Phase 0 decode benchmark harness.
#
# Runs `barellm gen` scenarios against the real model, parses the gen
# progress reporter + the end-of-decode `io-accounting:` summary line from
# stderr, and writes one verdict JSON per scenario:
#
#   {"scenario","tss_steady","tokens","io":{"trunk","expert","ple"},
#    "kb_per_token_ple","verdict"}
#
# steady-state t/s = median of per-token deltas (d_tokens / d_elapsed)
# after the first BENCH_WARMUP (default 32) tokens. The progress line and
# the io line are PINNED by unit tests in crates/barellm-cli/src/api/core.rs
# (`progress_line` / `IoStats::line`); the parser below is pinned against
# fixture stderr by `--self-test` (dry-run: no model, no GPU, no launch).
#
# Scenarios (Step 6 agreed plan): short 64 / tool-shaped 144 / long 256
# tokens. The long scenario samples RSS/MemAvailable/VRAM of the real gen
# process every BENCH_SAMPLE_INTERVAL seconds (trajectory for Review Focus
# 3 / M11 watchdog validation).
#
# USAGE
#   tools/bench_decode.sh              # run all scenarios (builds gpu bin first)
#   BUILD=0 tools/bench_decode.sh      # skip the build
#   tools/bench_decode.sh --self-test  # parser fixture test only (dry-run)
#
# ENV (defaults)
#   BIN=target/release/barellm  MODEL=$REPO_ROOT/models/Qwen4-35B-A3B-NVFP4.barellm
#   BUILD=1             run `cargo build --release -p barellm-cli --features gpu`
#                       first (a plain `cargo build --release` would leave a
#                       NON-gpu binary; gen would silently fall back to CPU
#                       and the baseline would misreport).
#   BENCH_WARMUP=32     warmup tokens excluded from steady-state t/s
#   BENCH_TIMEOUT=3600  per-scenario gen timeout (s)
#   BENCH_SAMPLE_INTERVAL=5  long-run trajectory sampling period (s)
#   PROMPT              gen prompt (same for all scenarios; the tool-shaped
#                       scenario is length-shaped, gen carries no tools)
#
# This harness LAUNCHES a full LLM run (`barellm gen` on the real model).
# Per AGENTS.md it must only be run with the user's explicit go (basalt off
# + agreed test plan). It never touches Strata/basalt processes. The
# --self-test mode is dry-run (fixture only) and safe any time.
set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${BIN:-$REPO_ROOT/target/release/barellm}"
MODEL="${MODEL:-$REPO_ROOT/models/Qwen4-35B-A3B-NVFP4.barellm}"
BUILD="${BUILD:-1}"
BENCH_WARMUP="${BENCH_WARMUP:-32}"
BENCH_TIMEOUT="${BENCH_TIMEOUT:-3600}"
BENCH_SAMPLE_INTERVAL="${BENCH_SAMPLE_INTERVAL:-5}"
PROMPT="${PROMPT:-Explain the theory of relativity in simple terms.}"

# Scenarios: name:max_tokens (Step 6 agreed plan).
SCENARIOS=("short:64" "tool_shaped:144" "long:256")

mkdir -p /tmp/opencode
WORK="$(mktemp -d /tmp/opencode/bench_decode.XXXXXX)"
RESULTS=()
SAMPLER_PID=""

log() { printf '[%s] %s\n' "$(date +%T)" "$*"; }

cleanup() {
  if [ -n "$SAMPLER_PID" ] && kill -0 "$SAMPLER_PID" 2>/dev/null; then
    kill "$SAMPLER_PID" 2>/dev/null
  fi
}
trap cleanup EXIT

# ---------------------------------------------------------------- verdict parser
# Pinned formats (source of truth: crates/barellm-cli/src/api/core.rs):
#   [progress] X/Y tokens (R tok/s, T s elapsed)   <- progress_line()
#   io-accounting: trunk=<bytes> experts=<bytes> ple=<bytes>  <- IoStats::line()
cat > "$WORK/parse_verdict.py" <<'PYEOF'
#!/usr/bin/env python3
"""todo #64 bench harness parser: one gen stderr log -> verdict JSON.

Usage: parse_verdict.py <stderr_log> <scenario> <warmup> <rc>

steady-state t/s = median of per-token deltas (d_tokens / d_elapsed) over
progress points after the first `warmup` tokens. Verdict: "ok" iff rc==0,
tokens>0, the io-accounting line parsed, and tss was computed; else "fail"
(Phase 0 measures — thresholds are ruled in the epic ledger, not here).
Exit 0 on ok, 1 on fail.

Decode samples are the `[progress]` record. A live meter joins those
records with CR on one row; a finished phase and the io line use
newlines. Prefill rows omit `[progress]` and must not count.
"""
import json
import re
import statistics
import sys

log_path, scenario, warmup, rc = sys.argv[1:5]
warmup = int(warmup)
rc = int(rc)

prog_re = re.compile(r"\[progress\] (\d+)/(\d+) tokens \((\S+) tok/s, ([0-9.]+)s elapsed\)")
io_re = re.compile(r"io-accounting: trunk=(\d+) experts=(\d+) ple=(\d+)")

progress = []
io = None
with open(log_path, "r", errors="replace") as f:
    for line in f:
        for m in prog_re.finditer(line):
            progress.append((int(m.group(1)), float(m.group(4))))
        m = io_re.search(line)
        if m:
            io = (int(m.group(1)), int(m.group(2)), int(m.group(3)))

tokens = progress[-1][0] if progress else 0
# Per-token deltas: consecutive progress points; the delta covering token
# x1 is (x1 - x0) / (t1 - t0). Skip warmup-covered tokens and same-clock
# samples (no rate information).
rates = []
for (x0, t0), (x1, t1) in zip(progress, progress[1:]):
    if x1 <= warmup:
        continue
    dt = t1 - t0
    if dt <= 0:
        continue
    rates.append((x1 - x0) / dt)
tss = statistics.median(rates) if rates else None

trunk, expert, ple = io if io is not None else (0, 0, 0)
kb_ple = round(ple / 1024.0 / tokens, 4) if tokens else None
ok = rc == 0 and tokens > 0 and io is not None and tss is not None
out = {
    "scenario": scenario,
    "tss_steady": round(tss, 4) if tss is not None else None,
    "tokens": tokens,
    "io": {"trunk": trunk, "expert": expert, "ple": ple},
    "kb_per_token_ple": kb_ple,
    "verdict": "ok" if ok else "fail",
}
print(json.dumps(out))
sys.exit(0 if ok else 1)
PYEOF

# ---------------------------------------------------------------- self-test (dry-run)
# Parser fixture test: synthetic stderr in the PINNED gen formats, checked
# against hand-computed expectations. No model, no GPU, no launch.
self_test() {
  log "=== SELF-TEST: parser fixture dry-run (no model, no GPU) ==="
  python3 - "$WORK" "$BENCH_WARMUP" <<'PYEOF'
import json
import subprocess
import sys

work, warmup = sys.argv[1], int(sys.argv[2])
parser = f"{work}/parse_verdict.py"
fails = []


def check(cond, msg):
    if not cond:
        fails.append(msg)


def run_parser(log_path, scenario, rc):
    p = subprocess.run(
        [sys.executable, parser, log_path, scenario,
         str(warmup), str(rc)],
        capture_output=True, text=True)
    return p.returncode, json.loads(p.stdout)


def gen_fixture(path, n_tokens, warmup_rate, steady_rate, io_line):
    """Progress lines in the exact core.rs progress_line() format: warmup
    tokens at `warmup_rate` s/token, the rest at `steady_rate` s/token;
    optional trailing io-accounting line."""
    lines = []
    t = 0.0
    for i in range(1, n_tokens + 1):
        t += warmup_rate if i <= warmup else steady_rate
        r = i / t  # cumulative tok/s (R field)
        lines.append(
            f"[progress] {i}/{n_tokens} tokens ({r} tok/s, {t:.3f}s elapsed)")
    if io_line:
        lines.append(io_line)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# Case 1 (ok): 64 tokens, warmup 1.0 s/tok, steady 0.5 s/tok, io line with
# the exact IoStats::line() spelling. Expect tss == 2.0 (1/0.5), tokens 64,
# io (123456, 789, 65536), kb_per_token_ple == 65536/1024/64 == 1.0.
ok_log = f"{work}/fixture_ok.stderr"
gen_fixture(ok_log, 64, 1.0, 0.5,
            "io-accounting: trunk=123456 experts=789 ple=65536")
rc, v = run_parser(ok_log, "short", 0)
check(rc == 0 and v["verdict"] == "ok", f"case1 verdict not ok (rc={rc}): {v}")
check(v["tss_steady"] == 2.0, f"case1 tss {v['tss_steady']} != 2.0")
check(v["tokens"] == 64, f"case1 tokens {v['tokens']} != 64")
check(v["io"] == {"trunk": 123456, "expert": 789, "ple": 65536},
      f"case1 io wrong: {v['io']}")
check(v["kb_per_token_ple"] == 1.0, f"case1 kb/tok {v['kb_per_token_ple']} != 1.0")
check(set(v) == {"scenario", "tss_steady", "tokens", "io",
                 "kb_per_token_ple", "verdict"},
      f"case1 schema drift: {sorted(v)}")

# Case 2 (fail): no io-accounting line -> verdict fail, io zeros.
noio_log = f"{work}/fixture_no_io.stderr"
gen_fixture(noio_log, 64, 1.0, 0.5, None)
rc, v = run_parser(noio_log, "short", 0)
check(rc == 1 and v["verdict"] == "fail", f"case2 verdict not fail: {v}")
check(v["io"] == {"trunk": 0, "expert": 0, "ple": 0}, f"case2 io wrong: {v['io']}")

# Case 3 (fail): run shorter than warmup -> no steady deltas -> tss null.
short_log = f"{work}/fixture_short.stderr"
gen_fixture(short_log, 16, 1.0, 0.5,
            "io-accounting: trunk=1 experts=2 ple=3")
rc, v = run_parser(short_log, "short", 0)
check(rc == 1 and v["verdict"] == "fail", f"case3 verdict not fail: {v}")
check(v["tss_steady"] is None, f"case3 tss not null: {v['tss_steady']}")

# Case 4 (fail): nonzero gen rc even with a complete log.
rc, v = run_parser(ok_log, "short", 1)
check(rc == 1 and v["verdict"] == "fail", f"case4 verdict not fail: {v}")

# Case 5 (ok): the same 64 samples joined by CR, the way a live decode
# meter writes one row. A prefill row without `[progress]` must not
# change the token count or the steady rate.
cr_log = f"{work}/fixture_cr.stderr"
t = 0.0
parts = []
for i in range(1, 65):
    t += 1.0 if i <= warmup else 0.5
    r = i / t
    parts.append(f"[progress] {i}/64 tokens ({r} tok/s, {t:.3f}s elapsed)")
with open(cr_log, "w") as f:
    f.write(
        "prefill |bar| 999/1000 tokens (1000.00 tok/s, 1.000s elapsed)\n"
        + "\r".join(parts)
        + "\nio-accounting: trunk=123456 experts=789 ple=65536\n"
    )
rc, v = run_parser(cr_log, "short", 0)
check(rc == 0 and v["verdict"] == "ok", f"case5 verdict not ok (rc={rc}): {v}")
check(v["tss_steady"] == 2.0, f"case5 tss {v['tss_steady']} != 2.0")
check(v["tokens"] == 64, f"case5 tokens {v['tokens']} != 64")

if fails:
    print("SELF-TEST FAIL")
    for f in fails:
        print("  -", f)
    sys.exit(1)
print("SELF-TEST PASS: parser + fixture formats pinned "
      "(5 cases: ok / no-io / short-run / nonzero-rc / cr-meter)")
PYEOF
}

# ---------------------------------------------------------------- pre-flight
for t in python3 awk timeout pgrep; do
  command -v "$t" >/dev/null 2>&1 || { log "ERROR: missing required tool: $t"; exit 2; }
done

# --self-test runs after the tool pre-flight: python3 presence is checked
# before the fixture dry-run executes (todo #71 ordering fix).
if [ "${1:-}" = "--self-test" ]; then
  self_test
  exit $?
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  log "WARNING: nvidia-smi not found — long-run VRAM samples will read n/a"
fi

if [ "$BUILD" = "1" ]; then
  log "building gpu-feature release binary (incremental if up to date)"
  (cd "$REPO_ROOT" && cargo build --release -p barellm-cli --features gpu) \
    || { log "ERROR: gpu-feature build failed"; exit 2; }
fi
[ -x "$BIN" ] || { log "ERROR: binary not found/executable: $BIN (set BUILD=1 or build manually)"; exit 2; }
[ -f "$MODEL" ] || { log "ERROR: model not found: $MODEL"; exit 2; }
log "work dir: $WORK"
log "binary:   $BIN"
log "model:    $MODEL"
log "warmup:   $BENCH_WARMUP tokens; timeout: ${BENCH_TIMEOUT}s/scenario"

# ---------------------------------------------------------------- runners
# Locate the `barellm gen` PID. `$!` after `timeout ... &` is the TIMEOUT
# WRAPPER's pid, not gen's: the wrapper's /proc/<p>/exe resolves to the
# timeout binary, and nvidia-smi compute-apps keyed on it never match. The
# baseline long_samples.log caught this red-handed — rss flat at 2,332 KiB
# (the wrapper) + vram n/a while the real gen process sat at ~6.6-6.9 GiB
# (todo #71 sampler fix). pgrep -f gives cmdline candidates (the wrapper
# matches too — its argv contains the binary path); the real gen process is
# the candidate whose /proc/<p>/exe resolves to the binary itself.
find_gen_pid() {
  local raw="$1" want exe p
  # pgrep pattern = the path AS LAUNCHED (that is what appears in cmdlines;
  # canonicalizing it would miss symlinked paths); exe comparison canonical.
  want=$(readlink -f "$raw" 2>/dev/null) || return 1
  for p in $(pgrep -f "$raw" 2>/dev/null); do
    exe=$(readlink -f "/proc/$p/exe" 2>/dev/null) || continue
    if [ "$exe" = "$want" ]; then
      echo "$p"
      return 0
    fi
  done
  return 1
}

# Long-run trajectory sampler for the `long` scenario (trajectory log; M11
# bounds validation happens off-line from this log, in the epic ledger).
# Samples the GEN process (located via find_gen_pid — NOT the timeout
# wrapper) every BENCH_SAMPLE_INTERVAL s: rss_kib = VmRSS from
# /proc/<pid>/status, avail_kib = MemAvailable from /proc/meminfo,
# vram_mib = whole-GPU memory.used (nvidia-smi --query-gpu; the old
# per-compute-apps query keyed on the wrapper PID could never match).
# While no gen process is running (exec gap at scenario start, tail after
# gen exit, between scenarios) the sample records pid=none and is skipped
# by offline analysis. Stops when the timeout wrapper is gone.
sample_resources() {
  local wrapper="$1" bin="$2" log="$3" pid rss avail vram
  while :; do
    pid=$(find_gen_pid "$bin") || pid=""
    if [ -z "$pid" ]; then
      kill -0 "$wrapper" 2>/dev/null || break  # scenario over
      echo "t=$(date +%T) pid=none rss_kib=n/a avail_kib=n/a vram_mib=n/a" >> "$log"
      sleep "$BENCH_SAMPLE_INTERVAL"
      continue
    fi
    sleep "$BENCH_SAMPLE_INTERVAL"
    # Re-locate: gen may have exited during the interval.
    pid=$(find_gen_pid "$bin") || pid=""
    [ -z "$pid" ] && continue
    rss=$(awk '/^VmRSS:/{print $2}' "/proc/$pid/status" 2>/dev/null)
    avail=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo 2>/dev/null)
    vram=""
    if command -v nvidia-smi >/dev/null 2>&1; then
      vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
        | head -n 1 | tr -d ' ')
    fi
    echo "t=$(date +%T) pid=$pid rss_kib=${rss:-n/a} avail_kib=${avail:-n/a} vram_mib=${vram:-n/a}" >> "$log"
  done
}

run_scenario() {
  local name="$1" max_tokens="$2" t0 t1 dt wrapper_pid rc
  log "  $name: gen --max-tokens $max_tokens --temp 0 --seed 0"
  t0=$(date +%s)
  timeout "$BENCH_TIMEOUT" "$BIN" gen "$MODEL" "$PROMPT" \
    --max-tokens "$max_tokens" --temp 0 --seed 0 \
    > "$WORK/$name.stdout" 2> "$WORK/$name.stderr" &
  wrapper_pid=$!  # the TIMEOUT wrapper's pid — NOT barellm gen's (see find_gen_pid)
  if [ "$name" = "long" ]; then
    # Long-run trajectory: RSS/avail/VRAM every BENCH_SAMPLE_INTERVAL s.
    # The sampler locates the real gen process itself from $BIN.
    sample_resources "$wrapper_pid" "$BIN" "$WORK/long_samples.log" &
    SAMPLER_PID=$!
  fi
  wait "$wrapper_pid"
  rc=$?
  if [ -n "$SAMPLER_PID" ]; then
    wait "$SAMPLER_PID" 2>/dev/null
    SAMPLER_PID=""
  fi
  t1=$(date +%s); dt=$(( t1 - t0 ))
  log "  $name: gen exit rc=$rc (${dt}s wall)"
  [ "$rc" -eq 124 ] && log "  $name: TIMEOUT after ${BENCH_TIMEOUT}s"
  if python3 "$WORK/parse_verdict.py" "$WORK/$name.stderr" "$name" \
      "$BENCH_WARMUP" "$rc" > "$WORK/$name.verdict.json"; then
    RESULTS+=("$name|ok|${dt}s")
  else
    RESULTS+=("$name|fail|${dt}s")
  fi
  log "  $name: $(cat "$WORK/$name.verdict.json")"
}

log "=== decode benchmark scenarios ==="
for scen in "${SCENARIOS[@]}"; do
  name="${scen%%:*}"
  max_tokens="${scen##*:}"
  run_scenario "$name" "$max_tokens"
done

# ---------------------------------------------------------------- summary
log "=== SUMMARY ==="
pass=0; fail=0
for r in "${RESULTS[@]}"; do
  name="${r%%|*}"; rest="${r#*|}"; verdict="${rest%%|*}"; timing="${rest#*|}"
  log "  $verdict  $name  (${timing})"
  case "$verdict" in ok) pass=$(( pass + 1 )) ;; *) fail=$(( fail + 1 )) ;; esac
done
overall=0
[ "$fail" -gt 0 ] && overall=1
log "scenarios: $pass ok / $fail failed"
log "verdicts + stderr logs + long-run trajectory: $WORK/"
{
  for r in "${RESULTS[@]}"; do echo "$r"; done
  echo "passed=$pass failed=$fail overall=$overall"
} > "$WORK/summary.txt"
exit "$overall"
