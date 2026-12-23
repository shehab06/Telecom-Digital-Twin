#!/usr/bin/env bash
# Transport only. All project commands execute inside the Colab VM.
set -euo pipefail
cd "$(dirname "$0")"
session=${1:?session} gpu=${2:?gpu} keep=${3:?keep}
shift 3
[[ $session =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || exit 2
tools="$HOME/.local/share/telecom-colab"
if ! command -v colab >/dev/null; then
    if [[ ! -x $tools/cli/bin/colab ]]; then
        python3 -m pip install --target "$tools/cli" google-colab-cli==0.8.1
    fi
    export PATH="$tools/cli/bin:$PATH" PYTHONPATH="$tools/cli${PYTHONPATH:+:$PYTHONPATH}"
fi
# WSL has no desktop Secret Service by default. Use Windows user protection
# for all CLI processes, including the SSH proxy, unless explicitly configured.
if [[ -z ${PYTHON_KEYRING_BACKEND:-} && -x /mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe ]]; then
    export PYTHONPATH="$PWD/tools${PYTHONPATH:+:$PYTHONPATH}"
    export PYTHON_KEYRING_BACKEND=colab_wsl_keyring.WindowsKeyring
fi
case $1 in
    stop|status) exec colab "$1" -s "$session" ;;
esac

pipeline=() gui=0 all=0 setup=0 reports=0 materials=0 resume=0
for arg in "$@"; do
    case $arg in
        -All) all=1; reports=1 ;;
        -Joint|-Materials) materials=1; reports=1 ;;
        -Resume) resume=1 ;;
        -Setup) setup=1 ;;
        -Gui) gui=1; continue ;;
        -Simulate|-Validate|-Calibrate) reports=1 ;;
    esac
    pipeline+=("$arg")
done
# Keep the Colab one-command workflow, using the same calibrated study as SSH.
if (( all && !materials )); then pipeline+=(-Joint); materials=1; fi
if (( materials )) && [[ " $* " != *" -RunName "* ]]; then
    if (( resume )); then echo 'Resume needs -RunName NAME' >&2; exit 2; fi
    pipeline+=(-RunName "study_$(date -u +%Y%m%d_%H%M%S)")
fi
inputs=("data/raw/cell_info/cell_info_final_lte V2.xlsx"
        data/raw/{scanner/scanner,phone/phone}_data_lte.parquet)
inputs+=(data/raw/city_model/{bkm,glm}_complete_31287.tif)
mkdir -p "$tools/checksums" outputs/colab
manifest=()
for file in "${inputs[@]}"; do
    [[ -s $file ]] || { echo "Missing input: $file" >&2; exit 1; }
    # Avoid re-reading multi-GB GeoTIFFs through WSL on every invocation.
    signature=$(stat -c '%n:%i:%s:%y:%z' "$PWD/$file" | sha256sum | cut -d' ' -f1)
    memo="$tools/checksums/$signature"
    digest=$(cat "$memo" 2>/dev/null || true)
    if [[ ! $digest =~ ^[0-9a-f]{64}$ ]]; then
        echo "Checking $file..."
        digest=$(sha256sum < "$file" | cut -d' ' -f1)
        echo "$digest" > "$memo"
    fi
    manifest+=("$digest" "$file")
done
key="$tools/id_ed25519"
[[ -f $key ]] || ssh-keygen -q -t ed25519 -N '' -f "$key"
if ! colab status -s "$session"; then
    if (( !all && !materials && !setup )) && [[ " $* " != *" -Prepare "* ]]; then
        echo 'No active runtime. Start with .\run.ps1 -All -KeepSession first.' >&2
        exit 1
    fi
    colab new -s "$session" --gpu "$gpu"
    if (( (all || materials) && !keep )); then
        trap 'colab stop -s "$session"' EXIT
    fi
fi
if [[ ! $(trap -p EXIT) ]]; then
    echo "Session stays active. Release it with: .\run.ps1 -Stop -Session $session"
fi
remote() { colab ssh -s "$session" -i "$key" -- "$@"; }
remote 'nvidia-smi --query-gpu=name --format=csv && mkdir -p /content/twin'

# Never include raw inputs in the recurring code upload.
tar --exclude=__pycache__ --exclude='results/*/runs' -czf - \
    src tests web config results docs/implementation/PHASE_2_PROFILES.csv \
    setup.sh run.sh requirements.txt materials/requirements.txt tools/drive_cache.sh |
    remote 'cd /content/twin && tar -xzf - && sed -i "s/\r$//" setup.sh run.sh'

if ! remote 'mountpoint -q /content/drive && test -d /content/drive/MyDrive'; then
    colab drivemount -s "$session" /content/drive
fi
cache() { remote bash /content/twin/tools/drive_cache.sh "$@"; }
echo "Checking Google Drive dataset cache..."
missing=$(cache restore "${manifest[@]}")
for ((i=0; i<${#manifest[@]}; i+=2)); do
    digest=${manifest[i]} file=${manifest[i+1]}
    if grep -Fxq "upload:$digest" <<< "$missing"; then
        echo "Uploading $file to Google Drive..."
        gzip -1c "$file" | cache store "$digest" "$file"
    fi
done
echo "Dataset ready."
remote "cd /content/twin && if [[ $setup == 1 || ! -x .venv/bin/python ]] || ! sha256sum -c .dependencies >/dev/null 2>&1; then
    bash setup.sh --skip-data --skip-cloudflared && sha256sum requirements.txt materials/requirements.txt setup.sh > .dependencies
fi"
run_pipeline() {
    remote bash -c 'cd /content/twin && export VDT_COLAB=1 && exec bash run.sh "$@"' twin "$@"
}
pipeline_rc=0
if (( !gui || all || setup || reports )) || [[ " $* " == *" -Prepare "* || " $* " == *" -BuildScene "* || " $* " == *" -Test "* ]]; then
    run_pipeline "${pipeline[@]}" || pipeline_rc=$?
fi
if (( pipeline_rc )); then
    (( all || materials )) || exit "$pipeline_rc"
    echo "Pipeline failed (exit $pipeline_rc). Attempting to download partial results." >&2
fi
if (( reports )); then
    suffix=""
    if (( pipeline_rc )); then suffix="-incomplete"; fi
    archive="outputs/colab/$session-$(date -u +%Y%m%d-%H%M%S)$suffix.zip"
    remote 'cd /content/twin && export_dir=$(mktemp -d) && VDT_RESULTS_DIR="$export_dir" .venv/bin/python src/save_results.py remote && mv "$export_dir"/*.zip /content/twin-report.zip && rmdir "$export_dir"'
    colab download -s "$session" /content/twin-report.zip "$archive.partial"
    mv "$archive.partial" "$archive"
    echo "Downloaded $archive"
fi
if (( pipeline_rc )); then exit "$pipeline_rc"; fi
if (( gui )); then
    # Keep the unauthenticated GUI private: forward only the local loopback port.
    gui_args=()
    for ((i=0; i<${#pipeline[@]}; i++)); do
        case ${pipeline[i]} in
            -RunName|-Config) gui_args+=("${pipeline[i]}" "${pipeline[i+1]}") ;;
        esac
    done
    printf -v command ' %q' bash run.sh -Gui --host 127.0.0.1 --port 8000 "${gui_args[@]}"
    echo "Open http://localhost:8000 once the remote server starts."
    ssh -i "$key" -o "ProxyCommand=colab ssh --proxy-mode -s $session -i '$key'" \
        -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=accept-new \
        -o UserKnownHostsFile=/dev/null -L 127.0.0.1:8000:127.0.0.1:8000 \
        root@colab-runtime "cd /content/twin && exec $command"
fi
