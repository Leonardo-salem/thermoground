#!/usr/bin/env bash
# RGBT-Ground annotations and images -> data/rgbt_ground/ (about 10.4 GB)
set -euo pipefail
cd "$(dirname "$0")/.."

# pinned: the revision that was current when the data for every reported run was downloaded (2026-09-29)
base=https://huggingface.co/datasets/JiawenXi/RGBT-Ground-Dataset/resolve/1d465486f730b627db1aa077714846d1267f3c98
mkdir -p data/tmp data/rgbt_ground
for f in ann_flir ann_m3fd ann_mfad data_flir data_m3fd data_mfad; do
    curl -fL --retry 5 -C - -o "data/tmp/$f.tar" "$base/$f.tar"
    tar -xf "data/tmp/$f.tar" -C data/rgbt_ground
    rm "data/tmp/$f.tar"
done
