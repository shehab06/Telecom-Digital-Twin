#!/usr/bin/env bash
# Bootstrap script for the Vienna Operator A Digital Network Twin on Linux / Colab.
#
# What this script does:
#   1. Installs required system packages (tmux, unzip, xz-utils, curl, ca-certificates).
#   2. Installs uv (if missing) for fast standalone Python 3.11 environment management.
#   3. Creates .venv and installs all Python dependencies from requirements.txt.
#   4. Installs cloudflared (for Cloudflare Quick Tunnels via ./run.sh --gui --tunnel).
#   5. Downloads the Vienna 4G dataset archive from Google Drive (or restores it
#      from mounted Google Drive at /content/drive/MyDrive/Telecom-Digital-Twin),
#      replaces cell_info with the updated spreadsheet from Google Drive/Sheets,
#      decompresses the BKM/GLM GeoTIFF rasters, places all 5 required files
#      under data/raw/, and caches them to mounted Google Drive for future VMs.
#   6. Prepares the Google Drive results directory (/content/drive/MyDrive/Telecom-Digital-Twin/results)
#      so run.sh automatically saves checkpoints, named runs, and report ZIPs to Drive.
#   7. Verifies the environment (tmux, Python/.venv, Sionna RT GPU backend, dataset, Drive).
#
# Usage:
#   ./setup.sh [OPTIONS]

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/.venv"
VENV_PY="$VENV/bin/python"
RAW_DIR="$ROOT/data/raw"

DEFAULT_DRIVE_URL="https://drive.google.com/file/d/1EduOwOoN_zDCADHXyoDqQam0oSVwy1Bq/view?usp=drive_link"
DRIVE_URL="${DATASET_DRIVE_URL:-$DEFAULT_DRIVE_URL}"
DEFAULT_CELL_INFO_URL="https://docs.google.com/spreadsheets/d/1ewHSpJkZq14Hhra52Sz3h7mAnGUQEMfB/edit?usp=drive_link&ouid=108092722544957185839&rtpof=true&sd=true"
CELL_INFO_URL="${CELL_INFO_URL:-$DEFAULT_CELL_INFO_URL}"
LOCAL_ARCHIVE=""
PYTHON_BIN=""
FORCE_DATA=0
SKIP_DATA=0
SKIP_CLOUDFLARED=0
KEEP_ARCHIVE=0
USE_DRIVE=1
DRIVE_MOUNT="/content/drive"
DRIVE_ROOT="${VDT_DRIVE_DIR:-$DRIVE_MOUNT/MyDrive/Telecom-Digital-Twin}"
DRIVE_DATASET_DIR="$DRIVE_ROOT/dataset/raw"
DRIVE_RESULTS_DIR="$DRIVE_ROOT/results"

# Colors (disabled when stdout is not a TTY)
if [[ -t 1 ]]; then
  C_CYAN='\033[0;36m'
  C_GREEN='\033[0;32m'
  C_YELLOW='\033[0;33m'
  C_RED='\033[0;31m'
  C_RESET='\033[0m'
else
  C_CYAN=''
  C_GREEN=''
  C_YELLOW=''
  C_RED=''
  C_RESET=''
fi

write_step() {
  printf "\n${C_CYAN}==> %s${C_RESET}\n" "$1"
}

write_ok() {
  printf "${C_GREEN}[OK]${C_RESET} %s\n" "$1"
}

write_warn() {
  printf "${C_YELLOW}[Warn]${C_RESET} %s\n" "$1"
}

write_err() {
  printf "${C_RED}[Error]${C_RESET} %s\n" "$1" >&2
}

usage() {
  cat <<EOF
Usage: ./setup.sh [OPTIONS]

Options:
  --drive-url URL       Override Google Drive URL or file ID for the dataset
                        (default: $DEFAULT_DRIVE_URL)
  --cell-info-url URL   Override Google Sheets/Drive URL or file ID for cell_info
                        (default: $DEFAULT_CELL_INFO_URL)
  --archive PATH        Use a local dataset .zip archive instead of downloading
  --force-data          Re-download and re-extract dataset even if files already exist
  --skip-data           Skip dataset download & extraction
  --skip-cloudflared    Skip installing cloudflared
  --keep-archive        Save downloaded zip as ./Vienna-full-4G-dataset-main.zip
  --no-drive            Skip caching dataset / preparing results folder on /content/drive
  --python PATH         Explicit Python interpreter for creating .venv
  -h, --help            Show this help message
EOF
}

require_val() {
  if [[ $# -lt 2 || -z "${2+x}" ]]; then
    write_err "Option $1 requires a value."
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  arg="$1"
  if [[ "$arg" == --*=* ]]; then
    val="${arg#*=}"
    arg="${arg%%=*}"
    set -- "$arg" "$val" "${@:2}"
  fi

  case "$arg" in
    -h|--help)            usage; exit 0 ;;
    --drive-url)          require_val "$@"; DRIVE_URL="$2"; shift 2 ;;
    --cell-info-url)      require_val "$@"; CELL_INFO_URL="$2"; shift 2 ;;
    --archive)            require_val "$@"; LOCAL_ARCHIVE="$2"; shift 2 ;;
    --python)             require_val "$@"; PYTHON_BIN="$2"; shift 2 ;;
    --force-data)         FORCE_DATA=1; shift ;;
    --skip-data)          SKIP_DATA=1; shift ;;
    --skip-cloudflared)   SKIP_CLOUDFLARED=1; shift ;;
    --keep-archive)       KEEP_ARCHIVE=1; shift ;;
    --no-drive)           USE_DRIVE=0; shift ;;
    *)
      write_err "Unknown option: $arg"
      usage >&2
      exit 1
      ;;
  esac
done

# Helper for privileged commands (root vs sudo)
SUDO=""
if [[ "$(id -u)" -ne 0 ]]; then
  if command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
  fi
fi

# Ensure common user-local bin paths and NVIDIA/OptiX libraries are visible
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if [[ -d /usr/lib64-nvidia ]]; then
  case ":${LD_LIBRARY_PATH:-}:" in
    *":/usr/lib64-nvidia:"*) ;;
    *) export LD_LIBRARY_PATH="/usr/lib64-nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
  esac
fi

install_system_packages() {
  write_step "Checking & installing system packages (tmux, unzip, xz, curl)"

  local need_pkgs=()
  command -v tmux >/dev/null 2>&1  || need_pkgs+=(tmux)
  command -v unzip >/dev/null 2>&1 || need_pkgs+=(unzip)
  command -v xz >/dev/null 2>&1    || need_pkgs+=(xz-utils)
  command -v curl >/dev/null 2>&1  || need_pkgs+=(curl)

  if [[ ${#need_pkgs[@]} -eq 0 ]]; then
    write_ok "System tools already installed ($(tmux -V), unzip, xz, curl)"
    return 0
  fi

  echo "  Installing missing packages: ${need_pkgs[*]}"
  if command -v apt-get >/dev/null 2>&1; then
    $SUDO env DEBIAN_FRONTEND=noninteractive apt-get update -qq
    $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ca-certificates "${need_pkgs[@]}"
  elif command -v dnf >/dev/null 2>&1; then
    local dnf_pkgs=("${need_pkgs[@]/xz-utils/xz}")
    $SUDO dnf install -y -q ca-certificates "${dnf_pkgs[@]}"
  elif command -v yum >/dev/null 2>&1; then
    local yum_pkgs=("${need_pkgs[@]/xz-utils/xz}")
    $SUDO yum install -y -q ca-certificates "${yum_pkgs[@]}"
  elif command -v pacman >/dev/null 2>&1; then
    local pac_pkgs=("${need_pkgs[@]/xz-utils/xz}")
    $SUDO pacman -Sy --noconfirm "${pac_pkgs[@]}"
  else
    write_err "Unsupported package manager. Please install manually: ${need_pkgs[*]}"
    exit 1
  fi

  write_ok "Installed: $(tmux -V)"
}

install_uv_if_missing() {
  if command -v uv >/dev/null 2>&1; then
    write_ok "uv already installed ($(uv --version))"
    return 0
  fi

  write_step "Installing uv (fast Python & package manager)"
  if curl -LsSf https://astral.sh/uv/install.sh | sh; then
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    if command -v uv >/dev/null 2>&1; then
      write_ok "Installed $(uv --version)"
      return 0
    fi
  fi

  write_warn "Could not install uv; will fall back to system python3 -m venv + pip."
  if command -v apt-get >/dev/null 2>&1; then
    $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv python3-pip || true
  fi
}

setup_python_env() {
  write_step "Setting up Python virtual environment & installing requirements.txt"

  if [[ -f "$ROOT/run.sh" ]]; then
    chmod +x "$ROOT/run.sh"
  fi

  if [[ ! -x "$VENV_PY" ]]; then
    if command -v uv >/dev/null 2>&1; then
      local uv_py_arg=(--python 3.11)
      [[ -n "$PYTHON_BIN" ]] && uv_py_arg=(--python "$PYTHON_BIN")
      uv venv --seed "${uv_py_arg[@]}" "$VENV"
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
      else
        write_err "No suitable Python 3 interpreter found."
        exit 1
      fi
      "$py_cmd" -m venv "$VENV"
    fi
  fi

  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV_PY" -r "$ROOT/requirements.txt"
  else
    "$VENV_PY" -m pip install --upgrade pip
    "$VENV_PY" -m pip install -r "$ROOT/requirements.txt"
  fi

  write_ok "Python environment ready: $VENV_PY ($("$VENV_PY" --version 2>&1))"
}

install_cloudflared() {
  if [[ "$SKIP_CLOUDFLARED" -eq 1 ]]; then
    write_warn "Skipping cloudflared installation (--skip-cloudflared)."
    return 0
  fi

  if command -v cloudflared >/dev/null 2>&1; then
    write_ok "cloudflared already installed ($(cloudflared --version 2>&1 | head -n 1))"
    return 0
  fi

  write_step "Installing cloudflared (for Cloudflare Quick Tunnels)"
  local arch
  case "$(uname -m)" in
    x86_64|amd64)  arch="amd64" ;;
    aarch64|arm64) arch="arm64" ;;
    *)
      write_warn "Unsupported CPU arch $(uname -m) for cloudflared binary; skipping."
      return 0
      ;;
  esac

  local dl_url="https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${arch}"
  local target="/usr/local/bin/cloudflared"
  local tmp_cf
  tmp_cf="$(mktemp)"

  curl -fsSL "$dl_url" -o "$tmp_cf"
  chmod +x "$tmp_cf"

  if [[ -w /usr/local/bin ]]; then
    mv "$tmp_cf" "$target"
  elif [[ -n "$SUDO" ]]; then
    $SUDO mv "$tmp_cf" "$target"
    $SUDO chmod +x "$target"
  else
    mkdir -p "$HOME/.local/bin"
    target="$HOME/.local/bin/cloudflared"
    mv "$tmp_cf" "$target"
  fi

  write_ok "Installed: $("$target" --version 2>&1 | head -n 1)"
}

DATASET_REL_FILES=(
  "cell_info/cell_info_final_lte V2.xlsx"
  "scanner/scanner_data_lte.parquet"
  "phone/phone_data_lte.parquet"
  "city_model/bkm_complete_31287.tif"
  "city_model/glm_complete_31287.tif"
)

drive_mounted() {
  [[ "$USE_DRIVE" -eq 1 ]] || return 1
  if [[ -n "${VDT_DRIVE_DIR:-}" ]]; then
    mkdir -p "$DRIVE_ROOT" 2>/dev/null && [[ -w "$DRIVE_ROOT" ]]
  else
    mountpoint -q "$DRIVE_MOUNT" 2>/dev/null && [[ -d "$DRIVE_MOUNT/MyDrive" && -w "$DRIVE_MOUNT/MyDrive" ]]
  fi
}

dataset_ready_in() {
  local base="$1"
  local rel
  for rel in "${DATASET_REL_FILES[@]}"; do
    [[ -s "$base/$rel" ]] || return 1
  done
  is_valid_xlsx "$base/cell_info/cell_info_final_lte V2.xlsx"
}

dataset_ready() {
  dataset_ready_in "$RAW_DIR"
}

copy_file_atomic() {
  local src="$1"
  local dst="$2"
  local expected_size actual_size partial
  mkdir -p "$(dirname "$dst")"
  expected_size="$(stat -c '%s' "$src")"
  partial="$(mktemp "$(dirname "$dst")/.copy.XXXXXXXX.partial")"
  if cp -f "$src" "$partial"; then
    actual_size="$(stat -c '%s' "$partial")"
    if [[ "$actual_size" == "$expected_size" ]]; then
      mv -f "$partial" "$dst"
      return 0
    fi
  fi
  rm -f "$partial"
  return 1
}

setup_drive_storage() {
  if drive_mounted; then
    mkdir -p "$DRIVE_DATASET_DIR" "$DRIVE_RESULTS_DIR/runs"
    write_ok "Google Drive mounted -> $DRIVE_ROOT (results will auto-save to $DRIVE_RESULTS_DIR)"
  elif [[ "$USE_DRIVE" -eq 1 && ( -n "${COLAB_RELEASE_TAG:-}" || "$ROOT" == /content/* ) ]]; then
    write_warn "Google Drive is not mounted at $DRIVE_MOUNT."
    write_warn "Mount it in a Colab notebook cell before running run.sh:"
    write_warn "  from google.colab import drive; drive.mount('/content/drive')"
  fi
}

restore_dataset_from_drive() {
  drive_mounted || return 1
  dataset_ready_in "$DRIVE_DATASET_DIR" || return 1

  write_step "Restoring Vienna 4G dataset from Google Drive ($DRIVE_DATASET_DIR)"
  local rel
  for rel in "${DATASET_REL_FILES[@]}"; do
    echo "  Copying $rel from Drive..."
    copy_file_atomic "$DRIVE_DATASET_DIR/$rel" "$RAW_DIR/$rel" || return 1
  done
  dataset_ready
}

save_dataset_to_drive() {
  drive_mounted || return 0
  dataset_ready || return 0

  write_step "Syncing Vienna 4G dataset to Google Drive ($DRIVE_DATASET_DIR)"
  local rel src dst src_sz dst_sz copied=0
  for rel in "${DATASET_REL_FILES[@]}"; do
    src="$RAW_DIR/$rel"
    dst="$DRIVE_DATASET_DIR/$rel"
    src_sz="$(stat -c '%s' "$src")"
    dst_sz="$(stat -c '%s' "$dst" 2>/dev/null || echo -1)"
    if [[ "$FORCE_DATA" -eq 0 && -s "$dst" && "$src_sz" == "$dst_sz" ]]; then
      continue
    fi
    echo "  Saving $rel to Drive ($(du -h "$src" | cut -f1))..."
    copy_file_atomic "$src" "$dst"
    copied=$((copied + 1))
  done
  if [[ "$copied" -eq 0 ]]; then
    write_ok "Google Drive dataset cache is already up to date ($DRIVE_DATASET_DIR)"
  else
    write_ok "Saved $copied dataset file(s) to Google Drive ($DRIVE_DATASET_DIR)"
  fi
}

extract_drive_id() {
  local input="$1"
  local re_file='/file/d/([A-Za-z0-9_-]+)'
  local re_sheet='/spreadsheets/d/([A-Za-z0-9_-]+)'
  local re_param='[?&]id=([A-Za-z0-9_-]+)'
  if [[ "$input" =~ $re_file ]]; then
    echo "${BASH_REMATCH[1]}"
  elif [[ "$input" =~ $re_sheet ]]; then
    echo "${BASH_REMATCH[1]}"
  elif [[ "$input" =~ $re_param ]]; then
    echo "${BASH_REMATCH[1]}"
  else
    echo "$input"
  fi
}

is_valid_xlsx() {
  local path="$1"
  [[ -s "$path" ]] &&
  unzip -tqq "$path" >/dev/null 2>&1 &&
  unzip -l "$path" 2>/dev/null | grep -q "xl/workbook.xml"
}

download_cell_info() {
  local source_url="$1"
  local dest="$2"
  local tmp_xlsx="$TMP_DIR/cell_info.xlsx"

  echo "  Downloading replacement cell_info spreadsheet..."
  local re_sheet='/spreadsheets/d/([A-Za-z0-9_-]+)'
  if [[ "$source_url" =~ $re_sheet ]]; then
    local sheet_id="${BASH_REMATCH[1]}"
    local export_url="https://docs.google.com/spreadsheets/d/${sheet_id}/export?format=xlsx"
    if ! curl -fsSL "$export_url" -o "$tmp_xlsx" || ! is_valid_xlsx "$tmp_xlsx"; then
      write_warn "Direct Google Sheets export failed; falling back to gdown..."
      rm -f "$tmp_xlsx"
      download_from_gdrive "$source_url" "$tmp_xlsx"
    fi
  elif [[ "$source_url" == http://* || "$source_url" == https://* ]] && [[ "$source_url" != *"drive.google.com"* ]]; then
    curl -fsSL "$source_url" -o "$tmp_xlsx"
  else
    download_from_gdrive "$source_url" "$tmp_xlsx"
  fi

  if ! is_valid_xlsx "$tmp_xlsx"; then
    write_err "Downloaded cell_info file is not a valid .xlsx spreadsheet: $source_url"
    write_err "Verify the Google Sheets/Drive link is publicly shared ('Anyone with the link')."
    exit 1
  fi

  mkdir -p "$(dirname "$dest")"
  mv -f "$tmp_xlsx" "$dest"
  echo "  Replaced $(basename "$dest") -> $dest ($(du -h "$dest" | cut -f1))"
}

download_from_gdrive() {
  local drive_input="$1"
  local out_file="$2"
  local drive_id
  drive_id="$(extract_drive_id "$drive_input")"
  local uc_url="https://drive.google.com/uc?id=${drive_id}"

  echo "  Downloading Google Drive file ID: $drive_id"
  if command -v uvx >/dev/null 2>&1; then
    uvx gdown "$uc_url" -O "$out_file"
  else
    if ! "$VENV_PY" -c "import gdown" >/dev/null 2>&1; then
      "$VENV_PY" -m pip install --quiet gdown
    fi
    "$VENV_PY" -m gdown "$uc_url" -O "$out_file"
  fi
}

place_single_file() {
  local search_root="$1"
  local filename="$2"
  local dest="$3"

  local found
  found="$(find "$search_root" -type f -name "$filename" | head -n 1 || true)"
  if [[ -z "$found" ]]; then
    write_err "Could not find expected dataset file '$filename' inside extracted archive."
    exit 1
  fi
  mkdir -p "$(dirname "$dest")"
  cp -f "$found" "$dest"
  echo "  Placed $(basename "$dest") -> $dest"
}

place_geotiff() {
  local search_root="$1"
  local tif_name="$2"
  local dest="$3"

  local found_tif found_xz
  found_tif="$(find "$search_root" -type f -name "$tif_name" | head -n 1 || true)"
  found_xz="$(find "$search_root" -type f -name "${tif_name}.xz" | head -n 1 || true)"

  mkdir -p "$(dirname "$dest")"
  if [[ -n "$found_tif" ]]; then
    cp -f "$found_tif" "$dest"
    echo "  Placed $tif_name -> $dest"
  elif [[ -n "$found_xz" ]]; then
    echo "  Decompressing ${tif_name}.xz -> $dest (using all CPU threads)..."
    xz -dc -T0 "$found_xz" > "$dest"
    echo "  Decompressed $tif_name ($(du -h "$dest" | cut -f1))"
  else
    write_err "Could not find '$tif_name' or '${tif_name}.xz' inside extracted archive."
    exit 1
  fi
}

setup_dataset() {
  if [[ "$SKIP_DATA" -eq 1 ]]; then
    write_warn "Skipping dataset setup (--skip-data)."
    return 0
  fi

  if [[ "$FORCE_DATA" -eq 0 ]] && dataset_ready; then
    write_ok "All 5 raw dataset files are already present under $RAW_DIR (use --force-data to re-download)."
    save_dataset_to_drive
    return 0
  fi

  if [[ "$FORCE_DATA" -eq 0 ]] && restore_dataset_from_drive; then
    write_ok "Dataset restored from Google Drive -> $RAW_DIR"
    return 0
  fi

  write_step "Downloading & extracting Vienna 4G dataset"

  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "${TMP_DIR:-}"' EXIT

  local archive_path=""
  if [[ -n "$LOCAL_ARCHIVE" ]]; then
    if [[ ! -f "$LOCAL_ARCHIVE" ]]; then
      write_err "Local archive not found: $LOCAL_ARCHIVE"
      exit 1
    fi
    archive_path="$LOCAL_ARCHIVE"
    echo "  Using local archive: $archive_path"
  else
    if [[ "$KEEP_ARCHIVE" -eq 1 ]]; then
      archive_path="$ROOT/Vienna-full-4G-dataset-main.zip"
    else
      archive_path="$TMP_DIR/dataset.zip"
    fi
    download_from_gdrive "$DRIVE_URL" "$archive_path"
  fi

  if [[ ! -s "$archive_path" ]] || ! unzip -tqq "$archive_path" >/dev/null 2>&1; then
    write_err "Downloaded file is not a valid zip archive: $archive_path"
    write_err "Verify the Google Drive link is publicly shared ('Anyone with the link') and not rate-limited."
    exit 1
  fi

  echo "  Unzipping archive..."
  local extract_dir="$TMP_DIR/extracted"
  mkdir -p "$extract_dir"
  unzip -q -o "$archive_path" -d "$extract_dir"

  echo "  Populating $RAW_DIR ..."
  place_single_file "$extract_dir" "scanner_data_lte.parquet" "$RAW_DIR/scanner/scanner_data_lte.parquet"
  place_single_file "$extract_dir" "phone_data_lte.parquet"   "$RAW_DIR/phone/phone_data_lte.parquet"
  place_geotiff     "$extract_dir" "bkm_complete_31287.tif"   "$RAW_DIR/city_model/bkm_complete_31287.tif"
  place_geotiff     "$extract_dir" "glm_complete_31287.tif"   "$RAW_DIR/city_model/glm_complete_31287.tif"
  download_cell_info "$CELL_INFO_URL" "$RAW_DIR/cell_info/cell_info_final_lte V2.xlsx"

  if ! dataset_ready; then
    write_err "Dataset verification failed: one or more required files are missing or empty."
    exit 1
  fi

  write_ok "Dataset ready under $RAW_DIR"
  save_dataset_to_drive
}

verify_environment() {
  write_step "Verifying project setup"

  echo "  tmux:        $(tmux -V)"
  echo "  python:      $("$VENV_PY" --version 2>&1) ($VENV_PY)"
  if command -v cloudflared >/dev/null 2>&1; then
    echo "  cloudflared: $(cloudflared --version 2>&1 | head -n 1)"
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "  GPU:         $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)"
  fi

  "$VENV_PY" -c "
import drjit as dr, mitsuba as mi, sionna.rt as rt
print(f'  sionna-rt:   active variant={mi.variant()}, cuda={bool(dr.has_backend(dr.JitBackend.CUDA))}, llvm={bool(dr.has_backend(dr.JitBackend.LLVM))}')
"

  if [[ "$SKIP_DATA" -eq 0 ]]; then
    echo "  Raw dataset files:"
    ls -lh \
      "$RAW_DIR/cell_info/cell_info_final_lte V2.xlsx" \
      "$RAW_DIR/scanner/scanner_data_lte.parquet" \
      "$RAW_DIR/phone/phone_data_lte.parquet" \
      "$RAW_DIR/city_model/bkm_complete_31287.tif" \
      "$RAW_DIR/city_model/glm_complete_31287.tif" | sed 's/^/    /'
  fi

  if drive_mounted; then
    echo "  Drive root:  $DRIVE_ROOT"
    echo "  Drive data:  $DRIVE_DATASET_DIR"
    echo "  Drive out:   $DRIVE_RESULTS_DIR"
    local saved_runs
    saved_runs="$(find "$DRIVE_RESULTS_DIR/runs" -mindepth 1 -maxdepth 1 -type d -printf '%f ' 2>/dev/null || true)"
    if [[ -n "$saved_runs" ]]; then
      echo "  Saved runs:  $saved_runs"
    fi
  fi

  cat <<'EOF'

Setup complete! Next steps:
  1. Run joint global -> cluster material optimization (auto-saves to Google Drive):
       tmux new -s twin
       ./run.sh --run-name joint_v1 --joint --workers 4

  2. Or run all 5 material optimization methods (15 min cap each, auto-saves to Drive):
       ./run.sh --run-name mat_v5 --materials --workers 4

  3. Resume an interrupted run on a fresh Colab VM (auto-restores from Drive):
       ./run.sh --run-name joint_v1 --joint --resume --workers 4

  4. Launch the 3D & What-If GUI (auto-restores from Drive if needed):
       ./run.sh --run-name joint_v1 --gui --tunnel
EOF
}

# Run all setup steps
setup_drive_storage
install_system_packages
install_uv_if_missing
setup_python_env
install_cloudflared
setup_dataset
verify_environment
