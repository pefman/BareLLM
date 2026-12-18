#!/usr/bin/env bash
#
# vast-basalt.sh — attach the basalt start script to a Vast.ai instance, reboot it
# so the model downloads + the server launches on boot, then open an ssh tunnel so
# the remote LLM is reachable locally.
#
# Usage:
#   ./vast-basalt.sh [INSTANCE_ID]
#
# Env overrides:
#   INSTANCE_ID   instance to target          (default: list running instances and pick one)
#   ONSTART       start-script file to attach (default: ./basalt-onstart.sh beside this script)
#   LOCAL_PORT    local port to forward        (default: 5555; falls back to 8081 if busy)
#   REMOTE_PORT   port basalt serves on box    (default: 8081)
#   NO_WAIT=1     don't wait for the server; just open the tunnel and exit
#   FORCE_REBOOT=1  attach + reboot even if basalt is already running
#
# Notes:
#   * The ssh endpoint (direct IP:port from `vastai ssh-url`) changes across reboots,
#     so it is re-queried after reboot — a hardcoded IP:port like 85.195.201.222:40113 goes stale.
#   * Local 5555 is occupied by your local basalt (the one powering this assistant);
#     the script detects that and falls back to 8081 unless you free 5555 first.
#   * If basalt is already running on the instance (GET /v1/models on
#     REMOTE_PORT answers 200), the script skips attach+reboot and just opens
#     the tunnel; interactively it asks first (default: skip). FORCE_REBOOT=1
#     forces the full flow. A process-list scan is not used: `basalt serve`
#     re-execs into `python -m serve.server` + the engine, so no surviving
#     command line says "basalt serve".
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONSTART="${ONSTART:-$HERE/basalt-onstart.sh}"
LOCAL_PORT="${LOCAL_PORT:-5555}"
REMOTE_PORT="${REMOTE_PORT:-8081}"
WAIT=1; [ "${NO_WAIT:-0}" = "1" ] && WAIT=0

log()  { printf '\033[1;34m[vast-basalt]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[vast-basalt] error:\033[0m %s\n' "$*" >&2; exit 1; }

command -v vastai >/dev/null 2>&1 || die "vastai CLI not found (https://vast.ai/developers/cli)"
command -v jq     >/dev/null 2>&1 || die "jq not found"
[ -f "$ONSTART" ] || die "start script not found: $ONSTART"

# --- 1. choose a running instance (arg/env wins; else pick from a list) ---
INSTANCE_ID="${1:-${INSTANCE_ID:-}}"
if [ -z "$INSTANCE_ID" ]; then
  log "fetching running instances..."
  TSV=$(vastai show instances --raw 2>/dev/null \
        | jq -r '.[] | select(.actual_status=="running") |
                 [ .id,
                   (.gpu_name // "?"),
                   ((.gpu_ram // 0)/1024|round),
                   ((.dph_total // 0)*100|round/100),
                   (.geolocation // .country_code // "?"),
                   (.label // "-")
                 ] | @tsv')
  [ -n "$TSV" ] || die "no running instances found. See all with 'vastai show instances' (rent one: vastai search offers '...' && vastai create instance <offer> --image <img> --ssh --direct)"

  echo
  printf '  %-3s %-10s %-18s %-6s %-7s %-18s %s\n' '#' 'ID' 'GPU' 'VRAM' '$/hr' 'Location' 'Label'
  printf '  %-3s %-10s %-18s %-6s %-7s %-18s %s\n' '---' '----------' '------------------' '------' '-------' '------------------' '-----'
  ID_LIST=()
  i=1
  while IFS=$'\t' read -r id gpu ram dph loc label; do
    printf '  %-3s %-10s %-18s %-6s %-7s %-18s %s\n' "$i" "$id" "$gpu" "${ram}G" "$dph" "$loc" "$label"
    ID_LIST+=("$id")
    i=$((i+1))
  done <<< "$TSV"
  echo

  if [ -t 0 ]; then
    read -r -p "  Install on which? [1-${#ID_LIST[@]}], or paste a full instance ID (q to quit): " SEL
  else
    die "no TTY and no INSTANCE_ID given — run interactively in a terminal, or pass an id: $0 <instance-id>"
  fi
  case "$SEL" in
    q|Q)          log "  aborted."; exit 0 ;;
    ''|*[!0-9]*)  die "  invalid selection: '$SEL'" ;;
  esac
  if [ "$SEL" -ge 1 ] && [ "$SEL" -le "${#ID_LIST[@]}" ]; then
    INSTANCE_ID="${ID_LIST[$((SEL-1))]}"
  else
    INSTANCE_ID="$SEL"   # out-of-range number => treat as a full instance ID
  fi
fi
log "target instance: $INSTANCE_ID"

# helper: "host port" — the canonical endpoint from `vastai ssh-url`
# (e.g. ssh://root@62.107.30.25:59136). NOTE: `show instance`'s ssh_host/ssh_port
# is the *proxy* address, which can be unreachable; ssh-url gives the direct one.
ssh_endpoint() {
  local url host port
  url=$(vastai ssh-url --raw "$INSTANCE_ID" 2>/dev/null | tr -d '[:space:]')
  host=${url#*://}; host=${host#*@}   # ssh://root@HOST:PORT -> HOST:PORT
  port=${host##*:}                    # PORT (after last colon)
  host=${host%%:*}                    # HOST (before first colon)
  printf '%s %s\n' "$host" "$port"
}

EP=$(ssh_endpoint)
SSH_HOST=${EP%% *}; SSH_PORT=${EP##* }
{ [ -n "$SSH_HOST" ] && [ -n "$SSH_PORT" ]; } \
  || die "could not read ssh endpoint for $INSTANCE_ID (check: vastai ssh-url $INSTANCE_ID)"
log "ssh endpoint: root@$SSH_HOST -p $SSH_PORT"

SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=10)

# --- 1b. don't reboot a running basalt by accident ---
# Ask the instance's basalt directly: GET /v1/models on REMOTE_PORT (the
# server binds the port at once, even while the model is still loading, so
# this answers during start-up too). 200 = up and serving: skip attach+reboot
# and just tunnel. Any other answer means something holds the port and a
# reboot would not free it for basalt — leave it alone and say so.
SKIP_REBOOT=0
if [ "${FORCE_REBOOT:-0}" = 1 ]; then
  log "FORCE_REBOOT=1: running the full attach+reboot flow"
else
  code=$(ssh "${SSH_OPTS[@]}" -p "$SSH_PORT" "root@$SSH_HOST" \
    "curl -s -o /dev/null -m 3 -w '%{http_code}' 'http://localhost:$REMOTE_PORT/v1/models'" \
    2>/dev/null || true)
  case "$code" in
    200)
      log "basalt is up on the instance (HTTP 200 from :$REMOTE_PORT/v1/models)."
      if [ -t 0 ]; then
        read -r -p "  Attach the start script + reboot anyway? [y/N] " ANS || ANS=''
        case "$ANS" in
          y|Y) : ;;                    # full flow
          *)   SKIP_REBOOT=1 ;;        # default (incl. EOF): leave it alone
        esac
      else
        SKIP_REBOOT=1
        log "  non-interactive: opening the tunnel only (FORCE_REBOOT=1 for the full flow)"
      fi
      ;;
    000|"")
      : ;;                             # nothing serving (or ssh failed): full flow
    *)
      log "something is answering on :$REMOTE_PORT (HTTP $code), but not basalt's /v1/models."
      SKIP_REBOOT=1
      log "  not rebooting a port basalt could not rebind; FORCE_REBOOT=1 to force the full flow."
      ;;
  esac
fi

if [ "$SKIP_REBOOT" = 0 ]; then
  # --- 2. attach the start script (/root/onstart.sh runs on container start) ---
  log "uploading start script to /root/onstart.sh ..."
  ssh "${SSH_OPTS[@]}" -p "$SSH_PORT" "root@$SSH_HOST" \
    'cat > /root/onstart.sh && chmod +x /root/onstart.sh' < "$ONSTART" \
    || die "failed to write /root/onstart.sh over ssh (key auth? is the instance up?)"
  log "start script attached."

  # --- 3. reboot so it runs on next boot ---
  log "rebooting instance $INSTANCE_ID ..."
  vastai reboot instance "$INSTANCE_ID" >/dev/null || die "reboot failed"

  # --- 4. wait for it to come back running ---
  log "waiting for instance to reach 'running' ..."
  sleep 10  # let the stop register so we don't read a stale 'running'
  for i in $(seq 1 60); do
    st=$(vastai show instance "$INSTANCE_ID" --raw 2>/dev/null | jq -r '.actual_status // empty')
    if [ "$st" = "running" ]; then log "instance is running."; break; fi
    [ "$i" -lt 60 ] || die "instance did not reach 'running' in time (last status: ${st:-?})"
    sleep 5
  done
  sleep 3  # let sshd settle

  # --- 5. re-fetch ssh endpoint (host/port change across reboots!) ---
  EP=$(ssh_endpoint)
  SSH_HOST=${EP%% *}; SSH_PORT=${EP##* }
  log "ssh endpoint after reboot: root@$SSH_HOST -p $SSH_PORT"
else
  log "skipping attach+reboot — the endpoint stays: root@$SSH_HOST -p $SSH_PORT"
fi

# --- 6. pick a free local port (5555 is taken by local basalt) ---
port_in_use() { ss -ltn 2>/dev/null | grep -qE ":$1([^0-9]|$)"; }
if port_in_use "$LOCAL_PORT"; then
  log "WARNING: local port $LOCAL_PORT is busy (your local basalt?). Falling back to 8081."
  log "         To use $LOCAL_PORT instead, stop that process, then: LOCAL_PORT=$LOCAL_PORT $0"
  LOCAL_PORT=8081
  port_in_use "$LOCAL_PORT" && die "local ports 5555 and 8081 are both busy; set LOCAL_PORT=<free port>"
fi

# --- 7. open the tunnel (backgrounded) ---
log "opening ssh tunnel: local :$LOCAL_PORT -> remote :$REMOTE_PORT"
ssh -f -N -o ExitOnForwardFailure=yes "${SSH_OPTS[@]}" \
  -L "$LOCAL_PORT:localhost:$REMOTE_PORT" -p "$SSH_PORT" "root@$SSH_HOST" \
  || die "tunnel failed to open (is ExitOnForwardFailure tripping on a busy port?)"

# --- 8. optionally wait for basalt to finish downloading + serving ---
if [ "$WAIT" = 1 ]; then
  log "waiting for basalt to download the model + start serving on :$REMOTE_PORT ..."
  log "  (10-20 min typical; watch: ssh -p $SSH_PORT root@$SSH_HOST 'tail -f /root/basalt-onstart.log')"
  for i in $(seq 1 120); do
    # curl -w prints "000" on connection failure by itself; do NOT add `|| echo 000`
    # (that doubled it to "000000" and tripped the != "000" test -> false "up").
    code=$(curl -s -o /dev/null -w '%{http_code}' -m 3 "http://127.0.0.1:$LOCAL_PORT/" 2>/dev/null)
    if [ "$code" != "000" ] && [ -n "$code" ]; then
      log "basalt is up (HTTP $code). Test:"
      log "  curl -s http://127.0.0.1:$LOCAL_PORT/v1/models | jq"
      log "stop tunnel: pkill -f 'ssh -f -N.*$LOCAL_PORT:localhost:$REMOTE_PORT'"
      exit 0
    fi
    [ $((i % 4)) -eq 0 ] && log "  ...still waiting ($((i*15))s elapsed)"
    sleep 15
  done
  log "WARNING: server not up after 30 min. Check: ssh -p $SSH_PORT root@$SSH_HOST 'tail -n 50 /root/basalt-onstart.log /root/basalt-serve.log'"
fi

log "tunnel open. Local LLM endpoint: http://127.0.0.1:$LOCAL_PORT"
log "stop it with: pkill -f 'ssh -f -N.*$LOCAL_PORT:localhost:$REMOTE_PORT'"