#!/usr/bin/env bash
# BareLLM v1.0 Task 6 (todo #60): tool-call end-to-end rig.
#
# Starts `barellm serve` on the real campaign model, runs the scenarios in
# crates/barellm-cli/tests/fixtures/tool_test_cases.json against the live
# server (plus a standalone `gen --chat` smoke), asserts structure with a
# python verdict harness, and records every response + timing for the SDD
# ledger. A watchdog kills the server on RSS > 40 GiB or MemAvailable <
# 20 GiB (3 s poll) or at the hard cap, per the plan's Global Constraints
# (epic M11 bounds — see the WATCHDOG_* defaults below).
#
# USAGE
#   tools/serve_test.sh            # run everything (builds the gpu binary first)
#   BUILD=0 tools/serve_test.sh    # skip the build (binary already gpu-built)
#   PORT=18000 tools/serve_test.sh # pin the port (default: pick a free one)
#
# ENV (defaults)
#   BIN=target/release/barellm  MODEL=$REPO_ROOT/models/Qwen4-35B-A3B-NVFP4.barellm
#   FIXTURE=crates/barellm-cli/tests/fixtures/tool_test_cases.json
#   BUILD=1            run `cargo build --release -p barellm-cli --features gpu`
#                      first (a plain `cargo build --release` would leave a
#                      NON-gpu binary; serve's GPU path is cfg-gated).
#   REQ_TIMEOUT=1800   per-HTTP-request curl --max-time (s)
#   GEN_TIMEOUT=1200   gen --chat timeout (s)
#   HEALTH_TIMEOUT=600 wait for /health after launch (model load, s)
#   DISCONNECT_HEALTH_TIMEOUT=300  /health poll after a mid-stream disconnect (s)
#   RIG_TIMEOUT=10800  whole-rig hard cap (s)
#   WATCHDOG_RSS_KIB / WATCHDOG_AVAIL_KIB / WATCHDOG_POLL  watchdog bounds
#
# ORDER (deliberate): the gen --chat smoke runs FIRST as a standalone phase —
# a second GPU process alongside serve would contend for VRAM. Then serve
# comes up for the HTTP scenarios; disconnect_resilience runs LAST because
# the server keeps decoding a disconnected request (single-threaded) before
# it can answer /health again.
#
# This rig LAUNCHES a full LLM run. Per AGENTS.md it must only be run with
# the user's explicit go (basalt off + agreed test plan). It never touches
# Strata/basalt processes.
set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${BIN:-$REPO_ROOT/target/release/barellm}"
MODEL="${MODEL:-$REPO_ROOT/models/Qwen4-35B-A3B-NVFP4.barellm}"
FIXTURE="${FIXTURE:-$REPO_ROOT/crates/barellm-cli/tests/fixtures/tool_test_cases.json}"
HOST="127.0.0.1"
PORT="${PORT:-}"
BUILD="${BUILD:-1}"
REQ_TIMEOUT="${REQ_TIMEOUT:-1800}"
GEN_TIMEOUT="${GEN_TIMEOUT:-1200}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-600}"
DISCONNECT_HEALTH_TIMEOUT="${DISCONNECT_HEALTH_TIMEOUT:-300}"
RIG_TIMEOUT="${RIG_TIMEOUT:-10800}"
# Watchdog bounds — epic profile (M11, design §10); v1.0's 12 GiB bound
# predates residency. Avail floor unchanged from v1.0.
WATCHDOG_RSS_KIB="${WATCHDOG_RSS_KIB:-41943040}"      # 40 GiB
WATCHDOG_AVAIL_KIB="${WATCHDOG_AVAIL_KIB:-20971520}"  # 20 GiB
WATCHDOG_POLL="${WATCHDOG_POLL:-3}"

mkdir -p /tmp/opencode
WORK="$(mktemp -d /tmp/opencode/serve_test.XXXXXX)"
RESULTS=()
SERVE_PID=""
WATCHDOG_PID=""

log() { printf '[%s] %s\n' "$(date +%T)" "$*"; }

cleanup() {
  [ -n "$WATCHDOG_PID" ] && kill "$WATCHDOG_PID" 2>/dev/null
  if [ -n "$SERVE_PID" ] && kill -0 "$SERVE_PID" 2>/dev/null; then
    log "stopping serve (pid $SERVE_PID)"
    kill "$SERVE_PID" 2>/dev/null
    sleep 1
    kill -9 "$SERVE_PID" 2>/dev/null
  fi
}
trap cleanup EXIT

# ---------------------------------------------------------------- pre-flight
for t in curl python3 jq awk ps timeout; do
  command -v "$t" >/dev/null 2>&1 || { log "ERROR: missing required tool: $t"; exit 2; }
done
[ -f "$FIXTURE" ] || { log "ERROR: fixture not found: $FIXTURE"; exit 2; }
[ -f "$MODEL" ] || { log "ERROR: model not found: $MODEL"; exit 2; }

if [ "$BUILD" = "1" ]; then
  log "building gpu-feature release binary (incremental if up to date)"
  (cd "$REPO_ROOT" && cargo build --release -p barellm-cli --features gpu) \
    || { log "ERROR: gpu-feature build failed"; exit 2; }
fi
[ -x "$BIN" ] || { log "ERROR: binary not found/executable: $BIN (set BUILD=1 or build manually)"; exit 2; }
log "work dir: $WORK"
log "binary:   $BIN"
log "model:    $MODEL"

# ---------------------------------------------------------------- verdict harness
cat > "$WORK/assert.py" <<'PYEOF'
#!/usr/bin/env python3
"""Task 6 verdict harness: evaluate one scenario's `expect` against the
response the rig captured. Reads the fixture (endpoint + expect), the
response file (payload), and optional sidecars (<resp>.status, <resp>.gen_rc).
Exit 0 = PASS, 1 = FAIL."""
import json
import os
import sys

fixture_path, scen_id, resp_path = sys.argv[1], sys.argv[2], sys.argv[3]
fix = json.load(open(fixture_path))
scen = next((s for s in fix["scenarios"] if s["id"] == scen_id), None)
if scen is None:
    print(f"FAIL [{scen_id}]: not in fixture")
    sys.exit(1)
endpoint = scen["endpoint"]
expect = scen.get("expect", {})
raw = open(resp_path, "rb").read().decode("utf-8", "replace")

fails = []
notes = []


def check(cond, msg):
    if not cond:
        fails.append(msg)


CONTROL = "<|"  # control-token prefix (im_start/im_end/...): never in output


def arg_contains(args_obj, want):
    if not isinstance(args_obj, dict):
        return False, "arguments did not parse to a JSON object"
    for field, sub in want.items():
        v = args_obj.get(field)
        if v is None:
            return False, f"argument field '{field}' missing"
        if sub.lower() not in str(v).lower():
            return False, f"argument '{field}'={v!r} does not contain '{sub}'"
    return True, ""


status = None
if os.path.exists(resp_path + ".status"):
    status = open(resp_path + ".status").read().strip()
gen_rc = None
if os.path.exists(resp_path + ".gen_rc"):
    try:
        gen_rc = int(open(resp_path + ".gen_rc").read().strip())
    except ValueError:
        pass

if endpoint in ("chat_buffered", "messages", "responses"):
    if status is not None and status != "200":
        check(False, f"HTTP status {status} != 200; body head: {raw[:300]!r}")
    else:
        try:
            v = json.loads(raw)
        except Exception as e:
            check(False, f"response is not valid JSON: {e}")
            v = None
        if v is not None:
            finish = text = tool_name = tool_args = None
            leak_src = []
            if endpoint == "chat_buffered":
                ch = (v.get("choices") or [{}])[0]
                finish = ch.get("finish_reason")
                msg = ch.get("message", {})
                text = msg.get("content")
                leak_src.append(msg.get("reasoning_content") or "")
                tcs = msg.get("tool_calls")
                if tcs:
                    fn = tcs[0].get("function", {})
                    tool_name = fn.get("name")
                    a = fn.get("arguments")
                    try:
                        tool_args = json.loads(a) if a else None
                    except Exception:
                        tool_args = None
                        notes.append(f"tool arguments not JSON: {a!r}")
                leak_src.append(text or "")
            elif endpoint == "messages":
                finish = v.get("stop_reason")
                for b in v.get("content", []):
                    t = b.get("type")
                    if t == "text" and text is None:
                        text = b.get("text")
                        leak_src.append(text or "")
                    if t == "tool_use":
                        tool_name = b.get("name")
                        tool_args = b.get("input")  # already an object
            else:  # responses
                finish = v.get("finish_reason")
                for item in v.get("output", []):
                    it = item.get("type")
                    if it == "message":
                        for part in item.get("content", []):
                            pt = part.get("type")
                            if pt == "output_text" and text is None:
                                text = part.get("text")
                                leak_src.append(text or "")
                            if pt == "reasoning_text":
                                leak_src.append(part.get("text") or "")
                    if it == "function_call":
                        tool_name = item.get("name")
                        a = item.get("arguments")
                        try:
                            tool_args = json.loads(a) if a else None
                        except Exception:
                            tool_args = None
                            notes.append(f"arguments not JSON: {a!r}")
            notes.append(
                f"finish={finish!r} tool={tool_name!r} args={tool_args!r} "
                f"text_len={len(text) if text else 0}"
            )
            if "finish_reason" in expect:
                check(
                    finish == expect["finish_reason"],
                    f"finish_reason {finish!r} != {expect['finish_reason']!r}",
                )
            if "tool_name" in expect:
                check(
                    tool_name == expect["tool_name"],
                    f"tool name {tool_name!r} != {expect['tool_name']!r}",
                )
            if "tool_arg_contains" in expect:
                ok, why = arg_contains(tool_args, expect["tool_arg_contains"])
                check(ok, f"tool-args check failed: {why} (args={tool_args!r})")
            if expect.get("content_nonempty"):
                check(
                    isinstance(text, str) and text.strip() != "",
                    f"expected a non-empty text answer, got {text!r}",
                )
            if expect.get("no_control_token_leak"):
                joined = "".join(leak_src)
                check(
                    CONTROL not in joined,
                    f"control-token leak {CONTROL!r} in output: {joined[:200]!r}",
                )

elif endpoint == "chat_stream":
    if status is not None and status != "200":
        check(False, f"HTTP status {status} != 200")
    else:
        has_done = False
        chunks = []
        for ln in raw.split("\n"):
            if not ln.startswith("data: "):
                continue
            data = ln[6:].strip()
            if data == "[DONE]":
                has_done = True
                continue
            if not data:
                continue
            try:
                chunks.append(json.loads(data))
            except Exception:
                pass
        reasoning_idx = other_idx = None
        tool_name = None
        arg_parts = []
        finish = None
        for i, c in enumerate(chunks):
            ch0 = (c.get("choices") or [{}])[0]
            delta = ch0.get("delta", {})
            fr = ch0.get("finish_reason")
            if fr:
                finish = fr
            if "reasoning_content" in delta and reasoning_idx is None:
                reasoning_idx = i
            if ("content" in delta or "tool_calls" in delta) and other_idx is None:
                other_idx = i
            for tc in delta.get("tool_calls") or []:
                fn = tc.get("function", {})
                if fn.get("name"):
                    tool_name = fn["name"]
                if "arguments" in fn:
                    arg_parts.append(fn["arguments"])
        tool_args = None
        if arg_parts:
            joined = "".join(arg_parts)
            try:
                tool_args = json.loads(joined)
            except Exception:
                tool_args = None
                notes.append(f"streamed args not JSON: {joined!r}")
        notes.append(
            f"chunks={len(chunks)} reasoning_idx={reasoning_idx} "
            f"other_idx={other_idx} finish={finish!r} tool={tool_name!r} "
            f"args={tool_args!r} done={has_done}"
        )
        if expect.get("sse_has_done"):
            check(has_done, "stream did not end with 'data: [DONE]'")
        if expect.get("sse_reasoning_first"):
            check(reasoning_idx is not None, "no reasoning_content deltas in stream")
            check(
                reasoning_idx is not None
                and (other_idx is None or reasoning_idx < other_idx),
                f"reasoning deltas not first: reasoning_idx={reasoning_idx} "
                f"other_idx={other_idx}",
            )
        if "sse_finish_reason" in expect:
            check(
                finish == expect["sse_finish_reason"],
                f"stream finish_reason {finish!r} != {expect['sse_finish_reason']!r}",
            )
        if "tool_name" in expect:
            check(
                tool_name == expect["tool_name"],
                f"streamed tool name {tool_name!r} != {expect['tool_name']!r}",
            )
        if "tool_arg_contains" in expect:
            ok, why = arg_contains(tool_args, expect["tool_arg_contains"])
            check(ok, f"streamed tool-args check failed: {why} (args={tool_args!r})")

elif endpoint == "gen_chat":
    if gen_rc is not None:
        check(gen_rc == 0, f"gen exit code {gen_rc} != 0 (see <resp>.stderr)")
    text = raw
    alpha = sum(1 for c in text if c.isalpha())
    notes.append(f"stdout_len={len(text)} alpha_chars={alpha}")
    if expect.get("stdout_nonempty"):
        check(text.strip() != "", "gen --chat stdout is empty")
    if "min_alpha_chars" in expect:
        check(
            alpha >= expect["min_alpha_chars"],
            f"only {alpha} alphabetic chars (< {expect['min_alpha_chars']})",
        )
    if expect.get("no_control_token_leak"):
        check(
            CONTROL not in text,
            f"control-token leak {CONTROL!r} in gen output: {text[:200]!r}",
        )

elif endpoint == "disconnect":
    try:
        v = json.loads(raw)
    except Exception as e:
        check(False, f"disconnect result is not JSON: {e}")
        v = {}
    notes.append(f"disconnect result: {v}")
    if expect.get("health_after"):
        check(
            v.get("health_status") == "200",
            f"/health after disconnect -> {v.get('health_status')!r} (want 200)",
        )
    if "curl_rc" in expect:
        # 28 = curl hit --max-time mid-stream, i.e. a REAL disconnect. Any
        # other rc means the server closed the connection on its own (e.g.
        # decode failed instantly), so no mid-stream resilience was tested.
        rc = v.get("curl_rc")
        check(
            rc == expect["curl_rc"],
            f"curl rc {rc!r} != {expect['curl_rc']!r} (want 28 = real "
            "mid-stream kill; server closed on its own otherwise)",
        )

else:
    check(False, f"unknown endpoint {endpoint!r}")

for n in notes:
    print("    note:", n)
if fails:
    print(f"  FAIL [{scen_id}]")
    for f in fails:
        print("    -", f)
    sys.exit(1)
print(f"  PASS [{scen_id}]")
sys.exit(0)
PYEOF

# ---------------------------------------------------------------- scenario runners
record() { RESULTS+=("$1|$2|$3"); }  # id|verdict|timing

run_http() {
  local id="$1" endpoint="$2" path
  case "$endpoint" in
    responses) path="/v1/responses" ;;
    messages) path="/v1/messages" ;;
    *) path="/v1/chat/completions" ;;
  esac
  jq ".scenarios[] | select(.id==\"$id\") | .request" "$FIXTURE" > "$WORK/$id.request.json"
  local status
  if [ "$endpoint" = "chat_stream" ]; then
    status=$(curl -sN --max-time "$REQ_TIMEOUT" -X POST \
      -H "Content-Type: application/json" -d @"$WORK/$id.request.json" \
      -o "$WORK/$id.response" -w "%{http_code}" "http://$HOST:$PORT$path")
  else
    status=$(curl -s --max-time "$REQ_TIMEOUT" -X POST \
      -H "Content-Type: application/json" -d @"$WORK/$id.request.json" \
      -o "$WORK/$id.response" -w "%{http_code}" "http://$HOST:$PORT$path")
  fi
  echo "$status" > "$WORK/$id.status"
  local bytes; bytes=$(wc -c < "$WORK/$id.response" 2>/dev/null || echo 0)
  log "  $id: HTTP $status ($bytes bytes) via $path"
}

run_gen_chat() {
  local id="$1" prompt mt
  prompt=$(jq -r ".scenarios[] | select(.id==\"$id\") | .prompt" "$FIXTURE")
  mt=$(jq -r ".scenarios[] | select(.id==\"$id\") | .max_tokens" "$FIXTURE")
  log "  $id: gen --chat \"$prompt\" --max-tokens $mt --temp 0"
  timeout "$GEN_TIMEOUT" "$BIN" gen "$MODEL" "$prompt" \
    --max-tokens "$mt" --temp 0 --chat \
    > "$WORK/$id.response" 2> "$WORK/$id.stderr"
  local rc=$? bytes
  echo "$rc" > "$WORK/$id.gen_rc"
  bytes=$(wc -c < "$WORK/$id.response" 2>/dev/null || echo 0)
  log "  $id: gen exit rc=$rc ($bytes bytes stdout)"
}

run_disconnect() {
  local id="$1" health deadline
  jq ".scenarios[] | select(.id==\"$id\") | .request" "$FIXTURE" > "$WORK/$id.request.json"
  log "  $id: streaming request, curl --max-time 1 (kill mid-stream)"
  curl -sN --max-time 1 -X POST -H "Content-Type: application/json" \
    -d @"$WORK/$id.request.json" "http://$HOST:$PORT/v1/chat/completions" \
    -o "$WORK/$id.stream_partial" 2>/dev/null
  local curl_rc=$?
  log "  $id: curl rc=$curl_rc (28 = max-time kill); server keeps decoding — polling /health"
  health="000"
  deadline=$(( $(date +%s) + DISCONNECT_HEALTH_TIMEOUT ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    health=$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 "http://$HOST:$PORT/health" 2>/dev/null)
    [ "$health" = "200" ] && break
    sleep "$WATCHDOG_POLL"
  done
  log "  $id: /health -> $health"
  printf '{"curl_rc":%d,"health_status":"%s"}\n' "$curl_rc" "$health" > "$WORK/$id.response"
}

run_scenario() {
  local id="$1" endpoint t0 t1 dt
  endpoint=$(jq -r ".scenarios[] | select(.id==\"$id\") | .endpoint" "$FIXTURE")
  t0=$(date +%s)
  case "$endpoint" in
    gen_chat) run_gen_chat "$id" ;;
    disconnect) run_disconnect "$id" ;;
    chat_buffered|chat_stream|responses|messages) run_http "$id" "$endpoint" ;;
    *) log "  ERROR: unknown endpoint '$endpoint'"; record "$id" "FAIL" "0s"; return ;;
  esac
  t1=$(date +%s); dt=$(( t1 - t0 ))
  if [ -f "$WORK/$id.response" ]; then
    if python3 "$WORK/assert.py" "$FIXTURE" "$id" "$WORK/$id.response"; then
      record "$id" "PASS" "${dt}s"
    else
      record "$id" "FAIL" "${dt}s"
    fi
  else
    log "  ERROR: no response file for $id"
    record "$id" "FAIL" "${dt}s"
  fi
}

server_alive() { [ -n "$SERVE_PID" ] && kill -0 "$SERVE_PID" 2>/dev/null; }

watchdog_fn() {
  local deadline=$(( $(date +%s) + RIG_TIMEOUT )) rss avail
  while kill -0 "$SERVE_PID" 2>/dev/null; do
    sleep "$WATCHDOG_POLL"
    rss=$(ps -o rss= -p "$SERVE_PID" 2>/dev/null | tr -d ' ')
    avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
    echo "t=$(date +%T) rss=$(( ${rss:-0} / 1024 ))MiB avail=$(( ${avail:-0} / 1048576 ))GiB" >> "$WORK/watchdog.log"
    [ -z "$rss" ] && continue
    if [ "$rss" -gt "$WATCHDOG_RSS_KIB" ]; then
      echo "WATCHDOG KILL: RSS $(( rss / 1024 ))MiB > $(( WATCHDOG_RSS_KIB / 1024 ))MiB" >> "$WORK/watchdog.log"
      touch "$WORK/watchdog_kill"; kill -9 "$SERVE_PID" 2>/dev/null; return 1
    fi
    if [ "$avail" -lt "$WATCHDOG_AVAIL_KIB" ]; then
      echo "WATCHDOG KILL: MemAvailable $(( avail / 1048576 ))GiB < $(( WATCHDOG_AVAIL_KIB / 1048576 ))GiB" >> "$WORK/watchdog.log"
      touch "$WORK/watchdog_kill"; kill -9 "$SERVE_PID" 2>/dev/null; return 1
    fi
    if [ "$(date +%s)" -ge "$deadline" ]; then
      echo "HARD TIMEOUT ${RIG_TIMEOUT}s reached" >> "$WORK/watchdog.log"
      touch "$WORK/watchdog_timeout"; kill -9 "$SERVE_PID" 2>/dev/null; return 1
    fi
  done
  echo "server exited on its own at $(date +%T)" >> "$WORK/watchdog.log"
}

# ================================================================ PHASE A: gen smoke
# Standalone (no server): a second GPU process would contend with serve.
log "=== PHASE A: gen --chat smoke (standalone) ==="
run_scenario gen_chat_smoke

# ================================================================ PHASE B: serve
log "=== PHASE B: serve-backed scenarios ==="
if [ -z "$PORT" ]; then
  PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
fi
log "starting serve on $HOST:$PORT (pid will follow)"
"$BIN" serve "$MODEL" --host "$HOST" --port "$PORT" \
  > "$WORK/serve_stdout.log" 2> "$WORK/serve_stderr.log" &
SERVE_PID=$!
log "serve pid=$SERVE_PID"
watchdog_fn &
WATCHDOG_PID=$!

# Wait for /health (model load can take a while).
log "waiting for /health (up to ${HEALTH_TIMEOUT}s)…"
RIG_FATAL=0
health_ok=0
deadline=$(( $(date +%s) + HEALTH_TIMEOUT ))
while [ "$(date +%s)" -lt "$deadline" ]; do
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 "http://$HOST:$PORT/health" 2>/dev/null)
  if [ "$code" = "200" ]; then health_ok=1; break; fi
  if ! server_alive; then log "ERROR: serve died during load"; break; fi
  sleep 3
done
if [ "$health_ok" != "1" ]; then
  log "ERROR: /health never came up (server_alive=$(server_alive && echo yes || echo no))"
  log "--- serve stderr (tail) ---"; tail -20 "$WORK/serve_stderr.log" 2>/dev/null
  RIG_FATAL=1
else
  log "/health is up."
  # Order: disconnect LAST (it leaves the server decoding a disconnected req).
  for id in chat_buffered_tool_call chat_stream_tool_call chat_multiturn_tool_result \
            responses_tool_call messages_tool_call disconnect_resilience; do
    if ! server_alive; then
      log "ERROR: serve is gone before $id — aborting remaining scenarios"
      RIG_FATAL=1
      break
    fi
    log "--- scenario: $id ---"
    run_scenario "$id"
  done
fi

# ================================================================ summary
log "=== SUMMARY ==="
pass=0; fail=0
for r in "${RESULTS[@]}"; do
  id="${r%%|*}"; rest="${r#*|}"; verdict="${rest%%|*}"; timing="${rest#*|}"
  log "  $verdict  $id  (${timing})"
  case "$verdict" in PASS) pass=$(( pass + 1 )) ;; *) fail=$(( fail + 1 )) ;; esac
done
overall=0
if [ -f "$WORK/watchdog_kill" ]; then log "  WATCHDOG KILLED the server (resource cap)"; overall=1; fi
if [ -f "$WORK/watchdog_timeout" ]; then log "  WATCHDOG HARD TIMEOUT"; overall=1; fi
if [ "$fail" -gt 0 ]; then overall=1; fi
if [ "${RIG_FATAL:-0}" = "1" ]; then log "  RIG FATAL (server failed to start or died mid-run)"; overall=1; fi
log "scenarios: $pass passed / $fail failed"
log "full responses + watchdog log: $WORK/"
log "summary written to $WORK/summary.txt"
{
  for r in "${RESULTS[@]}"; do echo "$r"; done
  echo "passed=$pass failed=$fail overall=$overall"
} > "$WORK/summary.txt"
exit "$overall"
