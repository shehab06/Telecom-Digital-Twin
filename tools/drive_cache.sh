#!/usr/bin/env bash
# Runs on Colab. Keep compressed, verified inputs across VM lifetimes.
set -euo pipefail
cd /content/twin
drive=/content/drive
if ! mountpoint -q "$drive" || [[ ! -d $drive/MyDrive ]]; then
    echo "Google Drive is not mounted; refusing to cache on temporary VM storage." >&2
    exit 1
fi
cache="$drive/MyDrive/Telecom-Digital-Twin/dataset"
mkdir -p "$cache"
action=$1
shift
matches() { [[ -s $1 && $(sha256sum < "$1" | cut -d' ' -f1) == "$digest" ]]; }
publish() {
    local partial
    partial=$(mktemp "$cache/.upload.XXXXXXXX")
    cp "$1" "$partial" && mv -f "$partial" "$entry" || {
        rm -f "$partial"
        return 1
    }
}
while (( $# )); do
    digest=$1 file=$2
    shift 2
    [[ $digest =~ ^[0-9a-f]{64}$ && $file == data/raw/* && $file != *..* ]] || exit 2
    mkdir -p "$(dirname "$file")"
    entry="$cache/${file##*/}.$digest.gz"
    if [[ $action == restore ]]; then
        if matches "$file"; then
            if [[ ! -s $entry ]]; then
                echo "Saving existing VM input to Drive: $file" >&2
                gzip -1c "$file" > "$file.gz.tmp"
                publish "$file.gz.tmp"
                rm -f "$file.gz.tmp"
            fi
            continue
        fi
        if [[ -s $entry ]]; then
            echo "Restoring from Drive: $file" >&2
            if gzip -dc "$entry" > "$file.tmp" && matches "$file.tmp"; then
                mv -f "$file.tmp" "$file"
                continue
            fi
            rm -f "$file.tmp"
            echo "Drive copy failed verification: $file" >&2
        fi
        echo "upload:$digest"
    elif [[ $action == store ]]; then
        cat > "$file.gz.tmp"
        gzip -dc "$file.gz.tmp" > "$file.tmp"
        matches "$file.tmp" || { echo "Checksum mismatch: $file" >&2; exit 1; }
        publish "$file.gz.tmp"
        mv -f "$file.tmp" "$file"
        rm -f "$file.gz.tmp"
    else
        exit 2
    fi
done
