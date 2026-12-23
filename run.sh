#!/usr/bin/env bash
# Entry point for the standalone Vienna Operator A Digital Network Twin (Linux/macOS).
# Replaces run.ps1 with full feature parity plus optional Cloudflare Quick Tunnel support.
#
# Examples:
#   ./run.sh --setup
#   ./run.sh --all --workers 4
#   ./run.sh --run-name city --materials --workers 4
#   ./run.sh --run-name city --materials --resume --workers 2
#   ./run.sh --run-name "exp_brick_s03" --simulate --validate --calibrate
#   ./run.sh --run-name "stephansplatz_3km" --center-x 625600 --center-y 482900 --eval-km 3 \
#            --prepare --build-scene --simulate --validate --calibrate
#   ./run.sh --run-name "enb518_focus" --center-enb 518 --eval-km 2 --prepare --build-scene --simulate --validate
#   ./run.sh --list-runs
#   ./run.sh --gui
#   ./run.sh --gui --tunnel
#   ./run.sh --gui --tunnel=cloudflare

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/.venv"
VENV_PY="$VENV/bin/python"
SRC="$ROOT/src"
TESTS="$ROOT/tests"

# Colors (disabled when stdout is not a TTY)
if [[ -t 1 ]]; then
  C_CYAN='\033[0;36m'
  C_GREEN='\033[0;32m'
  C_YELLOW='\033[0;33m'
  C_GRAY='\033[0;90m'
  C_RED='\033[0;31m'
  C_RESET='\033[0m'
else
  C_CYAN=''
  C_GREEN=''
  C_YELLOW=''
  C_GRAY=''
  C_RED=''
  C_RESET=''
fi

write_step() {
  printf "\n${C_CYAN}==> %s${C_RESET}\n" "$1"
}

usage() {
  cat <<'EOF'
Usage: ./run.sh [OPTIONS]

Pipeline / Action Flags (both --kebab-case and -PascalCase are accepted):
  --setup, -Setup              Create standalone .venv & install requirements.txt
  --prepare, -Prepare          Prepare Operator A data -> data/processed/
  --build-scene, -BuildScene   Build 3D terrain, buildings & meas_2km -> data/scene/
  --test, -Test                Run all pytest suites (physics, what-if, GUI API)
  --simulate, -Simulate        Run full 4-EARFCN baseline ray tracing -> outputs/baseline/
  --validate, -Validate        Compute KPIs, metrics & 2D plots -> outputs/baseline/
  --calibrate, -Calibrate      Run mentor-bounded calibration -> outputs/calibrated/
  --all, -All                  Prepare, build, simulate, validate, calibrate and test
  --joint, -Joint              Calibrate, alternate global/regional PSO and TX updates, trace and compare
                               Use --joint --workers 4 for parallel particles and ray-tracing batches
  --materials, -Materials      Prepare, build, calibrate, fit five methods and trace all buildings
                               Add to --all to include the raw baseline and tests as well
  --workers N                  Maximum concurrent GPU subprocesses (default 1)
  --material-regions N         Building regions (default 6, use 1 for one shared material)
  --resume                     Continue a named --joint or --materials run from saved stages
  --gui, -Gui                  Launch interactive 3D & What-If GUI server
  --save-results               Save reports and material run checkpoints to Drive or VDT_RESULTS_DIR
  --no-save-results            Disable automatic Drive persistence on Colab
  --list-runs, -ListRuns       List default and all named experiment runs

Run & Study Area Options:
  --run-name, -RunName NAME        Named experiment run under outputs/runs/NAME/
  --config, -Config PATH           Optional YAML config override
  --center-x, -CenterX FLOAT       Study area center X (EPSG:31287)
  --center-y, -CenterY FLOAT       Study area center Y (EPSG:31287)
  --center-lat, -CenterLat FLOAT   Study area center latitude (WGS84)
  --center-lon, -CenterLon FLOAT   Study area center longitude (WGS84)
  --center-enb, -CenterEnb INT     Center study area on Operator A eNB ID
  --eval-km, -EvalKm FLOAT         Evaluation window width in km
  --guard-km, -GuardKm FLOAT       Guard-band simulation domain width in km
  --cell-size-m, -CellSizeM FLOAT  Evaluation grid resolution in meters
  --python, -Python PATH           Explicit Python interpreter for creating .venv

GUI & Sharing Options:
  --host HOST                      Bind host for GUI server (default from config)
  --port PORT                      Bind port for GUI server (default from config, 8000)
  --tunnel [PROVIDER]              Expose GUI publicly and verify HTTP 200 before printing URL.
                                   Providers: auto (default: pinggy -> cloudflare -> localhost.run),
                                              pinggy (fast SSH:443 wildcard DNS, 60m session),
                                              cloudflare / cloudflared (verified DNS + retry),
                                              localhost.run / ssh (SSH:22 fallback)
  -h, --help                       Show this help message
EOF
}

# Parse CLI flags
SETUP=0
PREPARE=0
BUILD_SCENE=0
TEST=0
SIMULATE=0
VALIDATE=0
CALIBRATE=0
MATERIALS=0
WORKERS=1
REGIONS=""
RESUME=0
GUI=0
SAVE_RESULTS=0
SAVE_RESULTS_EXPLICIT=0
if [[ "${VDT_COLAB:-0}" == 1 || -n "${COLAB_RELEASE_TAG:-}" || "$ROOT" == /content/* || -d /content/drive/MyDrive ]]; then
  SAVE_RESULTS=1
fi
ALL=0
JOINT=0
LIST_RUNS=0
TUNNEL=0
TUNNEL_PROVIDER="auto"

RUN_NAME=""
CONFIG=""
CENTER_X=""
CENTER_Y=""
CENTER_LAT=""
CENTER_LON=""
CENTER_ENB=""
EVAL_KM=""
GUARD_KM=""
CELL_SIZE_M=""
PYTHON_BIN=""
GUI_HOST=""
GUI_PORT=""

require_val() {
  if [[ $# -lt 2 || -z "${2+x}" ]]; then
    printf "${C_RED}Error: option %s requires a value.${C_RESET}\n" "$1" >&2
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  arg="$1"
  val=""
  if [[ "$arg" == --*=* ]]; then
    val="${arg#*=}"
    arg="${arg%%=*}"
    set -- "$arg" "$val" "${@:2}"
  fi

  case "$arg" in
    -h|--help|-Help)
      usage
      exit 0
      ;;
    --setup|-Setup)             SETUP=1; shift ;;
    --prepare|-Prepare)         PREPARE=1; shift ;;
    --build-scene|-BuildScene)  BUILD_SCENE=1; shift ;;
    --test|-Test)               TEST=1; shift ;;
    --simulate|-Simulate)       SIMULATE=1; shift ;;
    --validate|-Validate)       VALIDATE=1; shift ;;
    --calibrate|-Calibrate)     CALIBRATE=1; shift ;;
    --materials|-Materials)     MATERIALS=1; shift ;;
    --workers|-Workers)                  require_val "$@"; WORKERS="$2"; shift 2 ;;
    --material-regions|-MaterialRegions)         require_val "$@"; REGIONS="${2:-0}"; shift 2 ;;
    --resume|-Resume)                   RESUME=1; shift ;;
    --gui|-Gui)                 GUI=1; shift ;;
    --all|-All)                 ALL=1; shift ;;
    --joint|-Joint)             JOINT=1; MATERIALS=1; shift ;;
    --save-results)              SAVE_RESULTS=1; SAVE_RESULTS_EXPLICIT=1; shift ;;
    --no-save-results)           SAVE_RESULTS=0; SAVE_RESULTS_EXPLICIT=0; shift ;;
    --list-runs|-ListRuns)      LIST_RUNS=1; shift ;;
    --tunnel|-Tunnel)
      TUNNEL=1
      if [[ $# -ge 2 && "$2" != -* ]]; then
        TUNNEL_PROVIDER="$2"
        shift 2
      else
        shift
      fi
      ;;

    --run-name|-RunName)        require_val "$@"; RUN_NAME="$2"; shift 2 ;;
    --config|-Config)           require_val "$@"; CONFIG="$2"; shift 2 ;;
    --center-x|-CenterX)        require_val "$@"; CENTER_X="$2"; shift 2 ;;
    --center-y|-CenterY)        require_val "$@"; CENTER_Y="$2"; shift 2 ;;
    --center-lat|-CenterLat)    require_val "$@"; CENTER_LAT="$2"; shift 2 ;;
    --center-lon|-CenterLon)    require_val "$@"; CENTER_LON="$2"; shift 2 ;;
    --center-enb|-CenterEnb)    require_val "$@"; CENTER_ENB="$2"; shift 2 ;;
    --eval-km|-EvalKm)          require_val "$@"; EVAL_KM="$2"; shift 2 ;;
    --guard-km|-GuardKm)        require_val "$@"; GUARD_KM="$2"; shift 2 ;;
    --cell-size-m|-CellSizeM)   require_val "$@"; CELL_SIZE_M="$2"; shift 2 ;;
    --python|-Python)           require_val "$@"; PYTHON_BIN="$2"; shift 2 ;;
    --host|-Host)               require_val "$@"; GUI_HOST="$2"; shift 2 ;;
    --port|-Port)               require_val "$@"; GUI_PORT="$2"; shift 2 ;;
    *)
      printf "${C_RED}Unknown option: %s${C_RESET}\n" "$arg" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ ! "$WORKERS" =~ ^[1-9][0-9]*$ || ! "${REGIONS:-6}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Error: --workers and --material-regions require positive integers." >&2
  exit 2
fi
if [[ "$MATERIALS" -eq 0 && ( "$RESUME" -eq 1 || -n "$REGIONS" ) ]]; then
  echo "Error: --resume and --material-regions require --joint or --materials." >&2
  exit 2
fi
if [[ "$RESUME" -eq 1 && ( -z "$RUN_NAME" || -n "$CONFIG$CENTER_X$CENTER_Y$CENTER_LAT$CENTER_LON$CENTER_ENB$EVAL_KM$GUARD_KM$CELL_SIZE_M" ||
      "$PREPARE$BUILD_SCENE$SIMULATE$VALIDATE$CALIBRATE$ALL" != 000000 ) ]]; then
  echo "Error: resume with --run-name NAME (--joint or --materials) --resume and the original settings." >&2
  exit 2
fi
if [[ "$MATERIALS" -eq 1 && "$RESUME" -eq 0 ]]; then
  campaign=materials
  if (( JOINT )); then campaign=joint; fi
  RUN_NAME="${RUN_NAME:-${campaign}_$(date -u +%Y%m%d_%H%M%S)}"
  if [[ -e "$ROOT/outputs/runs/$RUN_NAME" ]]; then
    echo "Error: run already exists. Choose a new --run-name or use --materials --resume." >&2
    exit 2
  fi
  PREPARE=1
  BUILD_SCENE=1
  if [[ "$VALIDATE" -eq 1 ]]; then SIMULATE=1; fi
fi
export VDT_WORKERS="$WORKERS"

# Ensure NVIDIA / OptiX shared libraries are visible on Colab/Linux
if [[ -d /usr/lib64-nvidia ]]; then
  case ":${LD_LIBRARY_PATH:-}:" in
    *":/usr/lib64-nvidia:"*) ;;
    *) export LD_LIBRARY_PATH="/usr/lib64-nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
  esac
fi

initialize_venv() {
  if [[ -x "$VENV_PY" ]]; then
    return 0
  fi

  write_step "Creating standalone Python virtual environment in .venv"
  if command -v uv >/dev/null 2>&1; then
    local uv_py_arg=()
    if [[ -n "$PYTHON_BIN" ]]; then
      uv_py_arg=(--python "$PYTHON_BIN")
    else
      uv_py_arg=(--python 3.11)
    fi
    uv venv --seed "${uv_py_arg[@]}" "$VENV"
    echo "  Using interpreter: $VENV_PY ($("$VENV_PY" --version 2>&1))"
    write_step "Installing requirements from requirements.txt (via uv)"
    uv pip install --python "$VENV_PY" -r "$ROOT/requirements.txt"
  else
    local py_cmd=""
    if [[ -n "$PYTHON_BIN" ]]; then
      py_cmd="$PYTHON_BIN"
    elif command -v python3.11 >/dev/null 2>&1; then
      py_cmd="$(command -v python3.11)"
    elif command -v python3.12 >/dev/null 2>&1; then
      py_cmd="$(command -v python3.12)"
    elif command -v python3 >/dev/null 2>&1; then
      py_cmd="$(command -v python3)"
    elif command -v python >/dev/null 2>&1; then
      py_cmd="$(command -v python)"
    else
      printf "${C_RED}Error: No suitable Python 3 interpreter found.${C_RESET}\n" >&2
      exit 1
    fi

    echo "  Using interpreter: $py_cmd ($("$py_cmd" --version 2>&1))"
    "$py_cmd" -m venv "$VENV"
    write_step "Upgrading pip & installing requirements from requirements.txt"
    "$VENV_PY" -m pip install --upgrade pip
    "$VENV_PY" -m pip install -r "$ROOT/requirements.txt"
  fi
}

invoke_py_step() {
  local title="$1"
  local script_name="$2"
  local script_path="$SRC/$script_name"

  if [[ ! -f "$script_path" ]]; then
    printf "\n${C_YELLOW}[Skip] %s is not implemented yet (%s).${C_RESET}\n" "$script_name" "$title"
    return 0
  fi

  write_step "$title"
  local t0 t1 elapsed
  t0="$(date +%s.%N)"
  "$VENV_PY" "$script_path" || {
    local rc=$?
    # Dr.Jit/OptiX can occasionally crash on first kernel compilation; retry once with cached kernels.
    printf "${C_YELLOW}    %s failed (exit code %d) - retrying once...${C_RESET}\n" "$script_name" "$rc"
    "$VENV_PY" "$script_path" || return $?
  }
  t1="$(date +%s.%N)"
  elapsed="$(awk -v t0="$t0" -v t1="$t1" 'BEGIN { printf "%.1f", t1 - t0 }')"
  printf "${C_GRAY}    finished in %s s${C_RESET}\n" "$elapsed"
}

save_results() {
  if [[ "$SAVE_RESULTS" -eq 1 ]]; then
    python3 "$SRC/save_results.py" "$1"
  fi
}

sync_named_run() {
  local run_id="${VDT_RUN_NAME:-$RUN_NAME}"
  if [[ "$SAVE_RESULTS" -eq 1 && -n "$run_id" && -d "$ROOT/outputs/runs/$run_id" ]]; then
    python3 "$SRC/save_results.py" sync "$run_id"
  fi
}

unset VDT_PERSIST_DIR
if (( SAVE_RESULTS && MATERIALS )); then
  mode=start
  if (( RESUME )); then mode=restore; fi
  VDT_PERSIST_DIR="$(python3 "$SRC/save_results.py" "$mode" "$RUN_NAME")"
  export VDT_PERSIST_DIR
  echo "Persistent run: $VDT_PERSIST_DIR"
elif (( SAVE_RESULTS && GUI )) && [[ -n "$RUN_NAME" && ! -d "$ROOT/outputs/runs/$RUN_NAME" && "$ALL$PREPARE$BUILD_SCENE$SIMULATE$CALIBRATE" == 00000 ]]; then
  python3 "$SRC/save_results.py" restore "$RUN_NAME"
elif (( SAVE_RESULTS && (ALL || SIMULATE || CALIBRATE || VALIDATE || GUI || SAVE_RESULTS_EXPLICIT) )); then
  save_results check
elif [[ "$SAVE_RESULTS" -eq 1 ]]; then
  SAVE_RESULTS=0
fi
initialize_venv

export PYTHONIOENCODING="utf-8"
export PYTHONUNBUFFERED="1"
export VDT_RUN_NAME=""
export VDT_CONFIG=""

GUI_STARTED=0
cleanup() {
  local rc=$?
  if [[ -n "${GUI_PID:-}" ]] && kill -0 "$GUI_PID" 2>/dev/null; then
    kill "$GUI_PID" 2>/dev/null || true
  fi
  if [[ -n "${TUNNEL_PID:-}" ]] && kill -0 "$TUNNEL_PID" 2>/dev/null; then
    kill "$TUNNEL_PID" 2>/dev/null || true
  fi
  if [[ -n "${TUNNEL_LOG:-}" && -f "$TUNNEL_LOG" ]]; then
    rm -f "$TUNNEL_LOG" 2>/dev/null || true
  fi
  if (( rc && SAVE_RESULTS && MATERIALS )); then
    sync_named_run || echo "Could not sync partial run files" >&2
    save_results incomplete || echo "Could not export partial results" >&2
  elif (( rc && SAVE_RESULTS )) && [[ -n "${VDT_RUN_NAME:-$RUN_NAME}" ]]; then
    sync_named_run || echo "Could not sync partial run files" >&2
  elif [[ "$GUI_STARTED" -eq 1 && "$SAVE_RESULTS" -eq 1 ]]; then
    sync_named_run || { [[ "$rc" -ne 0 ]] || exit 1; }
    save_results gui || { [[ "$rc" -ne 0 ]] || exit 1; }
  fi
  unset VDT_RUN_NAME VDT_CONFIG || true
}
trap 'exit 130' INT
trap 'exit 143' TERM
trap cleanup EXIT

wait_for_local_gui() {
  local host="$1"
  local port="$2"
  local pid="$3"
  local deadline=$(( $(date +%s) + 30 ))
  while (( $(date +%s) < deadline )); do
    if ! kill -0 "$pid" 2>/dev/null; then
      printf "${C_RED}Error: GUI server exited before becoming ready.${C_RESET}\n" >&2
      return 1
    fi
    if curl -fsS --max-time 2 -o /dev/null "http://${host}:${port}/" 2>/dev/null; then
      return 0
    fi
    sleep 0.5
  done
  printf "${C_RED}Error: GUI server did not respond on http://%s:%s within 30s.${C_RESET}\n" "$host" "$port" >&2
  return 1
}

check_public_url_http200() {
  local url="$1"
  local code
  code="$(curl -sS --max-time 15 -o /dev/null -w '%{http_code}' "${url}/" 2>/dev/null || true)"
  [[ "$code" == "200" ]]
}

check_doh_dns_ready() {
  local host="$1"
  local resp
  resp="$(curl -fsS --max-time 5 \
    -H "accept: application/dns-json" \
    "https://cloudflare-dns.com/dns-query?name=${host}&type=A" 2>/dev/null || true)"
  [[ "$resp" == *'"Status":0'* && "$resp" == *'"Answer":'* ]]
}

start_pinggy_tunnel() {
  local target_host="$1"
  local target_port="$2"
  if ! command -v ssh >/dev/null 2>&1; then
    printf "${C_YELLOW}  ssh is not installed; cannot use Pinggy tunnel.${C_RESET}\n" >&2
    return 1
  fi

  TUNNEL_LOG="$(mktemp -t vdt_pinggy_tunnel.XXXXXX.log)"
  write_step "Opening fast SSH:443 tunnel (Pinggy) to http://${target_host}:${target_port}"
  ssh -p 443 \
      -o BatchMode=yes \
      -o ConnectTimeout=10 \
      -o StrictHostKeyChecking=no \
      -o UserKnownHostsFile=/dev/null \
      -o ServerAliveInterval=30 \
      -o ServerAliveCountMax=3 \
      -T -R "0:${target_host}:${target_port}" a.pinggy.io \
      </dev/null >"$TUNNEL_LOG" 2>&1 &
  TUNNEL_PID=$!

  local url=""
  local deadline=$(( $(date +%s) + 20 ))
  while (( $(date +%s) < deadline )); do
    if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
      break
    fi
    url="$(grep -Eo 'https://[a-zA-Z0-9.-]*pinggy[a-zA-Z0-9.-]*' "$TUNNEL_LOG" 2>/dev/null \
      | grep -Ev '^https://(dashboard|pinggy)\.pinggy\.io$' \
      | head -n 1 || true)"
    if [[ -n "$url" ]]; then
      break
    fi
    sleep 0.5
  done

  if [[ -z "$url" ]]; then
    printf "${C_YELLOW}  Pinggy did not return a tunnel URL.${C_RESET}\n" >&2
    kill "$TUNNEL_PID" 2>/dev/null || true
    TUNNEL_PID=""
    return 1
  fi

  echo "  Verifying ${url} ..."
  local verify_deadline=$(( $(date +%s) + 20 ))
  while (( $(date +%s) < verify_deadline )); do
    if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
      break
    fi
    if check_public_url_http200 "$url"; then
      TUNNEL_URL="$url"
      ACTIVE_TUNNEL_PROVIDER="Pinggy (ssh:443, 60m free session)"
      return 0
    fi
    sleep 1
  done

  printf "${C_YELLOW}  Pinggy URL (%s) did not pass HTTP 200 check.${C_RESET}\n" "$url" >&2
  kill "$TUNNEL_PID" 2>/dev/null || true
  TUNNEL_PID=""
  return 1
}

start_ssh_tunnel() {
  local target_host="$1"
  local target_port="$2"
  if ! command -v ssh >/dev/null 2>&1; then
    printf "${C_YELLOW}  ssh is not installed; cannot use localhost.run tunnel.${C_RESET}\n" >&2
    return 1
  fi

  TUNNEL_LOG="$(mktemp -t vdt_ssh_tunnel.XXXXXX.log)"
  write_step "Opening instant SSH tunnel (localhost.run) to http://${target_host}:${target_port}"
  ssh -o BatchMode=yes \
      -o ConnectTimeout=10 \
      -o StrictHostKeyChecking=no \
      -o UserKnownHostsFile=/dev/null \
      -o ServerAliveInterval=30 \
      -o ServerAliveCountMax=3 \
      -T -R "80:${target_host}:${target_port}" nokey@localhost.run \
      </dev/null >"$TUNNEL_LOG" 2>&1 &
  TUNNEL_PID=$!

  local url=""
  local deadline=$(( $(date +%s) + 20 ))
  while (( $(date +%s) < deadline )); do
    if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
      break
    fi
    url="$(grep -Eo 'https://[a-zA-Z0-9.-]+\.lhr\.life' "$TUNNEL_LOG" 2>/dev/null | tail -n 1 || true)"
    if [[ -n "$url" ]]; then
      break
    fi
    sleep 0.5
  done

  if [[ -z "$url" ]]; then
    printf "${C_YELLOW}  localhost.run did not return a tunnel URL.${C_RESET}\n" >&2
    kill "$TUNNEL_PID" 2>/dev/null || true
    TUNNEL_PID=""
    return 1
  fi

  echo "  Verifying ${url} ..."
  local verify_deadline=$(( $(date +%s) + 30 ))
  while (( $(date +%s) < verify_deadline )); do
    if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
      break
    fi
    if check_public_url_http200 "$url"; then
      TUNNEL_URL="$url"
      ACTIVE_TUNNEL_PROVIDER="localhost.run (ssh)"
      return 0
    fi
    sleep 1
  done

  printf "${C_YELLOW}  localhost.run URL (%s) did not pass HTTP 200 check.${C_RESET}\n" "$url" >&2
  kill "$TUNNEL_PID" 2>/dev/null || true
  TUNNEL_PID=""
  return 1
}

start_cloudflare_tunnel() {
  local target_host="$1"
  local target_port="$2"
  if ! command -v cloudflared >/dev/null 2>&1; then
    printf "${C_YELLOW}  cloudflared is not installed.${C_RESET}\n" >&2
    return 1
  fi

  local attempt
  for attempt in 1 2; do
    if [[ -n "${TUNNEL_LOG:-}" && -f "$TUNNEL_LOG" ]]; then
      rm -f "$TUNNEL_LOG" 2>/dev/null || true
    fi
    TUNNEL_LOG="$(mktemp -t vdt_cf_tunnel.XXXXXX.log)"
    write_step "Opening Cloudflare Quick Tunnel (attempt ${attempt}/2) to http://${target_host}:${target_port}"
    cloudflared tunnel --url "http://${target_host}:${target_port}" </dev/null >"$TUNNEL_LOG" 2>&1 &
    TUNNEL_PID=$!

    local url=""
    local deadline=$(( $(date +%s) + 20 ))
    while (( $(date +%s) < deadline )); do
      if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
        break
      fi
      url="$(grep -Eo 'https://[a-zA-Z0-9.-]+\.trycloudflare\.com' "$TUNNEL_LOG" 2>/dev/null | head -n 1 || true)"
      if [[ -n "$url" ]]; then
        break
      fi
      sleep 0.5
    done

    if [[ -z "$url" ]]; then
      printf "${C_YELLOW}  cloudflared did not return a URL on attempt %d.${C_RESET}\n" "$attempt" >&2
      kill "$TUNNEL_PID" 2>/dev/null || true
      TUNNEL_PID=""
      continue
    fi

    local host="${url#https://}"
    echo "  Waiting 15s for Cloudflare DNS to publish ${host} (avoids 60s NXDOMAIN cache) ..."
    sleep 15
    local dns_ready=0
    local dns_deadline=$(( $(date +%s) + 120 ))
    while (( $(date +%s) < dns_deadline )); do
      if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
        break
      fi
      if check_doh_dns_ready "$host"; then
        dns_ready=1
        break
      fi
      sleep 3
    done

    if [[ "$dns_ready" -eq 1 ]]; then
      echo "  DNS ready; verifying HTTP 200 on ${url} ..."
      local http_deadline=$(( $(date +%s) + 20 ))
      while (( $(date +%s) < http_deadline )); do
        if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
          break
        fi
        if check_public_url_http200 "$url"; then
          TUNNEL_URL="$url"
          ACTIVE_TUNNEL_PROVIDER="Cloudflare Quick Tunnel"
          return 0
        fi
        sleep 2
      done
    else
      printf "${C_YELLOW}  Cloudflare DNS did not propagate for %s within 120s.${C_RESET}\n" "$host" >&2
    fi

    kill "$TUNNEL_PID" 2>/dev/null || true
    TUNNEL_PID=""
  done

  return 1
}

if [[ "$MATERIALS" -eq 1 ]] && ! "$VENV_PY" -c 'from sklearn.cluster import KMeans'; then
  echo "Install material dependencies with $VENV_PY -m pip install -r $ROOT/materials/requirements.txt" >&2
  exit 1
fi

if [[ "$LIST_RUNS" -eq 1 ]]; then
  "$VENV_PY" "$SRC/run_setup.py" --list-runs
  exit 0
fi

RUN_PREPARE=$(( PREPARE || ALL ))
RUN_BUILD_SCENE=$(( BUILD_SCENE || ALL ))
RUN_TEST=$(( TEST || ALL ))
RUN_SIMULATE=$(( SIMULATE || ALL ))
RUN_VALIDATE=$(( VALIDATE || ALL ))
RUN_CALIBRATE=$(( CALIBRATE || ALL ))

HAS_AREA_FLAGS=0
if [[ -n "$CENTER_X" || -n "$CENTER_Y" || -n "$CENTER_LAT" || -n "$CENTER_LON" || \
      -n "$CENTER_ENB" || -n "$EVAL_KM" || -n "$GUARD_KM" || -n "$CELL_SIZE_M" ]]; then
  HAS_AREA_FLAGS=1
fi

if [[ -n "$RUN_NAME" || -n "$CONFIG" || "$HAS_AREA_FLAGS" -eq 1 ]]; then
  setup_args=("$SRC/run_setup.py")
  [[ -n "$RUN_NAME" ]]    && setup_args+=(--run-name "$RUN_NAME")
  [[ -n "$CONFIG" ]]      && setup_args+=(--config "$CONFIG")
  [[ -n "$CENTER_X" ]]    && setup_args+=(--center-x "$CENTER_X")
  [[ -n "$CENTER_Y" ]]    && setup_args+=(--center-y "$CENTER_Y")
  [[ -n "$CENTER_LAT" ]]  && setup_args+=(--center-lat "$CENTER_LAT")
  [[ -n "$CENTER_LON" ]]  && setup_args+=(--center-lon "$CENTER_LON")
  [[ -n "$CENTER_ENB" ]]  && setup_args+=(--center-enb "$CENTER_ENB")
  [[ -n "$EVAL_KM" ]]     && setup_args+=(--eval-km "$EVAL_KM")
  [[ -n "$GUARD_KM" ]]    && setup_args+=(--guard-km "$GUARD_KM")
  [[ -n "$CELL_SIZE_M" ]] && setup_args+=(--cell-size-m "$CELL_SIZE_M")

  if [[ "$RESUME" -eq 1 || ( "$GUI" -eq 1 && "$RUN_PREPARE" -eq 0 && "$RUN_BUILD_SCENE" -eq 0 && "$RUN_TEST" -eq 0 && \
        "$RUN_SIMULATE" -eq 0 && "$RUN_VALIDATE" -eq 0 && "$RUN_CALIBRATE" -eq 0 ) ]]; then
    setup_args+=(--gui-only)
  fi

  write_step "Configuring Run & Study Area"
  setup_out="$("$VENV_PY" "${setup_args[@]}")"
  while IFS= read -r line; do
    if [[ "$line" == RUN_NAME=* ]]; then
      export VDT_RUN_NAME="${line#RUN_NAME=}"
    elif [[ "$line" == SNAPSHOT_PATH=* ]]; then
      export VDT_CONFIG="${line#SNAPSHOT_PATH=}"
    elif [[ -n "$line" ]]; then
      echo "  $line"
    fi
  done <<< "$setup_out"

  if [[ -n "$VDT_RUN_NAME" ]]; then
    printf "${C_GREEN}  Active Run: %s -> outputs/runs/%s/${C_RESET}\n" "$VDT_RUN_NAME" "$VDT_RUN_NAME"
  fi
fi

if [[ "$SETUP" -eq 1 ]]; then
  write_step "Environment ready ($VENV_PY)"
  "$VENV_PY" --version
fi

if [[ "$RUN_PREPARE" -eq 1 ]]; then
  invoke_py_step "Preparing Operator A data (prepare_data.py)" "prepare_data.py"
fi

if [[ "$RUN_BUILD_SCENE" -eq 1 ]]; then
  invoke_py_step "Building 3D terrain & building scene (build_scene.py)" "build_scene.py"
fi

if [[ "$RUN_SIMULATE" -eq 1 ]]; then
  invoke_py_step "Running multi-band baseline simulation (simulator.py)" "simulator.py"
  sync_named_run
  save_results simulation
fi

if [[ "$RUN_VALIDATE" -eq 1 && "$MATERIALS" -eq 0 ]]; then
  invoke_py_step "Validating baseline against measurements (validate.py)" "validate.py"
  sync_named_run
  save_results validation
fi

if [[ "$MATERIALS" -eq 1 ]]; then
  write_step "Calibrating transmitters and optimizing full-scene materials ($WORKERS workers)"
  material_args=()
  if (( JOINT )); then material_args+=(--joint); fi
  if [[ -n "$REGIONS" ]]; then material_args+=(--regions "$REGIONS"); fi
  if [[ "$RESUME" -eq 1 ]]; then material_args+=(--resume); fi
  if [[ "$RUN_VALIDATE" -eq 1 ]]; then material_args+=(--validate-baseline); fi
  (cd "$ROOT" && "$VENV_PY" -m src.materials.pipeline "${material_args[@]}")
  sync_named_run
  save_results materials
elif [[ "$RUN_CALIBRATE" -eq 1 ]]; then
  invoke_py_step "Running bounded calibration (calibrate.py)" "calibrate.py"
  sync_named_run
  save_results calibration
fi

if [[ "$RUN_TEST" -eq 1 ]]; then
  if [[ -d "$TESTS" ]] && compgen -G "$TESTS/test_*.py" >/dev/null; then
    write_step "Running physics & geometry tests (pytest)"
    VDT_PERSIST_DIR="" VDT_COLAB=0 VDT_WORKERS=1 "$VENV_PY" -m pytest "$TESTS" -v
  else
    printf "\n${C_YELLOW}[Skip] No test_*.py files found yet in %s.${C_RESET}\n" "$TESTS"
  fi
fi

if [[ "$SAVE_RESULTS_EXPLICIT" -eq 1 && "$MATERIALS" -eq 0 && "$GUI" -eq 0 && "$RUN_SIMULATE" -eq 0 && "$RUN_VALIDATE" -eq 0 && "$RUN_CALIBRATE" -eq 0 ]]; then
  sync_named_run
  save_results manual
fi

if [[ "$GUI" -eq 1 ]]; then
  app_path="$SRC/app.py"
  if [[ ! -f "$app_path" ]]; then
    printf "\n${C_YELLOW}[Skip] app.py is not implemented yet (Interactive GUI).${C_RESET}\n"
  else
    write_step "Starting Interactive 3D & What-If GUI"
    GUI_STARTED=1
    gui_args=("$app_path")
    [[ -n "$VDT_RUN_NAME" ]] && gui_args+=(--run-name "$VDT_RUN_NAME")
    [[ -n "$VDT_CONFIG" ]]   && gui_args+=(--config "$VDT_CONFIG")
    [[ -n "$GUI_HOST" ]]     && gui_args+=(--host "$GUI_HOST")
    [[ -n "$GUI_PORT" ]]     && gui_args+=(--port "$GUI_PORT")

    if [[ "$TUNNEL" -eq 1 ]]; then
      local_provider=""
      case "$TUNNEL_PROVIDER" in
        auto)                       local_provider="auto" ;;
        pinggy)                     local_provider="pinggy" ;;
        ssh|localhost.run|lhr)      local_provider="ssh" ;;
        cloudflare|cloudflared|cf)  local_provider="cloudflare" ;;
        *)
          printf "${C_RED}Error: unknown --tunnel provider '%s'. Use auto, pinggy, cloudflare, or localhost.run.${C_RESET}\n" "$TUNNEL_PROVIDER" >&2
          exit 1
          ;;
      esac

      effective_port="${GUI_PORT:-8000}"
      tunnel_target_host="127.0.0.1"
      if [[ -n "$GUI_HOST" && "$GUI_HOST" != "0.0.0.0" && "$GUI_HOST" != "::" ]]; then
        tunnel_target_host="$GUI_HOST"
      fi

      "$VENV_PY" "${gui_args[@]}" &
      GUI_PID=$!

      wait_for_local_gui "$tunnel_target_host" "$effective_port" "$GUI_PID"

      TUNNEL_URL=""
      ACTIVE_TUNNEL_PROVIDER=""
      if [[ "$local_provider" == "pinggy" ]]; then
        start_pinggy_tunnel "$tunnel_target_host" "$effective_port" || true
      elif [[ "$local_provider" == "ssh" ]]; then
        start_ssh_tunnel "$tunnel_target_host" "$effective_port" || true
      elif [[ "$local_provider" == "cloudflare" ]]; then
        start_cloudflare_tunnel "$tunnel_target_host" "$effective_port" || true
      else
        if ! start_pinggy_tunnel "$tunnel_target_host" "$effective_port"; then
          printf "${C_YELLOW}  Falling back to Cloudflare Quick Tunnel...${C_RESET}\n"
          if ! start_cloudflare_tunnel "$tunnel_target_host" "$effective_port"; then
            printf "${C_YELLOW}  Falling back to localhost.run SSH tunnel...${C_RESET}\n"
            start_ssh_tunnel "$tunnel_target_host" "$effective_port" || true
          fi
        fi
      fi

      if [[ -z "$TUNNEL_URL" ]]; then
        printf "${C_RED}Error: failed to establish a verified public tunnel.${C_RESET}\n" >&2
        exit 1
      fi

      printf "\n${C_GREEN}========================================================================${C_RESET}\n"
      printf "${C_GREEN}  Public GUI URL (verified HTTP 200): %s${C_RESET}\n" "$TUNNEL_URL"
      printf "${C_GREEN}  Local  GUI URL:                     http://%s:%s${C_RESET}\n" "$tunnel_target_host" "$effective_port"
      printf "${C_GREEN}  Tunnel Provider:                    %s${C_RESET}\n" "$ACTIVE_TUNNEL_PROVIDER"
      printf "${C_GREEN}========================================================================${C_RESET}\n\n"

      wait "$GUI_PID"
    else
      "$VENV_PY" "${gui_args[@]}"
    fi
  fi
fi

if [[ "$JOINT" -eq 0 && "$SAVE_RESULTS_EXPLICIT" -eq 0 && "$MATERIALS" -eq 0 && "$SETUP" -eq 0 && "$RUN_PREPARE" -eq 0 && "$RUN_BUILD_SCENE" -eq 0 && "$RUN_TEST" -eq 0 && \
      "$RUN_SIMULATE" -eq 0 && "$RUN_VALIDATE" -eq 0 && "$RUN_CALIBRATE" -eq 0 && "$GUI" -eq 0 ]]; then
  printf "${C_YELLOW}No action switch provided. Use --setup, --all, --prepare, --build-scene, --test, --simulate, --validate, --calibrate, --materials, --list-runs, or --gui.${C_RESET}\n"
fi
