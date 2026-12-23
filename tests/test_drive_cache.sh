#!/usr/bin/env bash
# Exercise the real transfer and restore code with tiny inputs and no Google account.
set -euo pipefail
cd "$(dirname "$0")/.."
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cp colab.sh "$scratch"
sed 's/\r$//' run.sh > "$scratch/run.sh"
mkdir -p "$scratch/tools"
sed "s|/content/|$scratch/content/|g" tools/drive_cache.sh > "$scratch/tools/drive_cache.sh"
cd "$scratch"
export HOME=$PWD PATH="$PWD:$PATH"
mkdir -p src tests web config results materials docs/implementation .local/share/telecom-colab \
    data/raw/{city_model,phone,scanner,cell_info} content/{twin,drive/MyDrive}
touch setup.sh requirements.txt materials/requirements.txt docs/implementation/PHASE_2_PROFILES.csv .local/share/telecom-colab/id_ed25519
for name in phone/phone_data_lte.parquet scanner/scanner_data_lte.parquet \
    'cell_info/cell_info_final_lte V2.xlsx' city_model/{glm,bkm}_complete_31287.tif; do
    echo "$name" > "data/raw/$name"
done
printf '#!/bin/bash\nexit 0\n' > mountpoint
cat > colab <<'EOF'
#!/bin/bash
set -eu
if [[ $1 == download ]]; then touch "$5"; exit 0; fi
[[ $1 == ssh ]] || exit 0
shift 6
case "$*" in
    *'exec bash run.sh'*'-All'*)
        bash -c "${3//\/content\/twin/content\/twin}" "${@:4}" ;;
    *'tar -xzf'*) tar -xzf - -C content/twin
        test -f content/twin/materials/requirements.txt
        test ! -e content/twin/data/raw/phone/phone_data_lte.parquet ;;
    *'drive_cache.sh'*)
        [[ $3 != store ]] || echo "$5" >> uploads
        bash tools/drive_cache.sh "${@:3}" ;;
esac
EOF
chmod +x colab mountpoint
run_fresh_vm() {
    rm -rf content/twin/data
    : > uploads
    bash colab.sh test T4 1 -Prepare
    diff -r data/raw content/twin/data/raw
}
run_fresh_vm
[[ $(wc -l < uploads) == 5 ]]
run_fresh_vm
[[ ! -s uploads ]]
echo changed >> data/raw/cell_info/*.xlsx
run_fresh_vm
[[ $(cat uploads) == 'data/raw/cell_info/cell_info_final_lte V2.xlsx' ]]
echo broken > content/drive/MyDrive/Telecom-Digital-Twin/dataset/bkm*.gz
run_fresh_vm
[[ $(cat uploads) == data/raw/city_model/bkm_complete_31287.tif ]]
echo 'Drive cache tests passed'

# Exercise both runners without allocating a GPU.
rm -rf content/twin/data
mkdir -p content/twin/.venv/bin
touch src/{prepare_data,build_scene,simulator,validate,calibrate}.py tests/test_stub.py
cat > content/twin/.venv/bin/python <<'EOF'
#!/bin/bash
echo "$*" >> "$HOME/steps"
if [[ -n ${FAIL_METHOD:-} && $* == *"--method $FAIL_METHOD" ]]; then exit 17; fi
EOF
chmod +x content/twin/.venv/bin/python
bash colab.sh test T4 1 -All
diff -u - <(grep 'src.materials' steps) <<'EOF'
-m src.materials prepare --tx-source baseline
-m src.materials ablation
-m src.materials smoke
-m src.materials fit --method bo
-m src.materials fit --method adam
-m src.materials fit --method lbfgsb
-m src.materials fit --method pso
-m src.materials fit --method pso_adam
-m src.materials fit --method bo_categorical
-m src.materials finalize --score-production
EOF
: > steps
rm -rf content/twin/data
rc=0
FAIL_METHOD=adam bash colab.sh test T4 1 -All || rc=$?
[[ $rc == 17 ]]
compgen -G 'outputs/colab/*-incomplete.zip' >/dev/null
if grep -q finalize steps; then exit 1; fi
: > steps
rm -rf content/twin/data
bash colab.sh test T4 1 -All -Joint
[[ $(grep 'src.materials' steps) == '-m src.materials.joint' ]]
echo 'Colab material runner tests passed'
