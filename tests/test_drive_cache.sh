#!/usr/bin/env bash
# Exercise the real transfer and restore code with tiny inputs and no Google account.
set -euo pipefail
cd "$(dirname "$0")/.."
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cp colab.sh "$scratch"
mkdir -p "$scratch/tools"
sed "s|/content/|$scratch/content/|g" tools/drive_cache.sh > "$scratch/tools/drive_cache.sh"
cd "$scratch"
export HOME=$PWD PATH="$PWD:$PATH"
mkdir -p src tests web config results docs/implementation .local/share/telecom-colab \
    data/raw/{city_model,phone,scanner,cell_info} content/{twin,drive/MyDrive}
touch setup.sh run.sh requirements.txt docs/implementation/PHASE_2_PROFILES.csv .local/share/telecom-colab/id_ed25519
for name in phone/phone_data_lte.parquet scanner/scanner_data_lte.parquet \
    'cell_info/cell_info_final_lte V2.xlsx' city_model/{glm,bkm}_complete_31287.tif; do
    echo "$name" > "data/raw/$name"
done
printf '#!/bin/bash\nexit 0\n' > mountpoint
cat > colab <<'EOF'
#!/bin/bash
set -eu
[[ $1 == ssh ]] || exit 0
shift 6
case "$*" in
    *'tar -xzf'*) tar -xzf - -C content/twin; test ! -e content/twin/data/raw/phone/phone_data_lte.parquet ;;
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
