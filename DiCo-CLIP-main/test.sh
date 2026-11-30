#!/usr/bin/env sh
set -eu
if [ "$#" -lt 5 ]; then
    echo "Usage: sh test.sh split0 pascal GPU_ID SHOT CHECKPOINT [extra test.py arguments]" >&2
    exit 2
fi
fold="${1#split}"
dataset="$2"
gpu="$3"
shot="$4"
weight="$5"
shift 5
case "$fold" in 0|1|2|3) ;; *) echo "Fold must be split0..split3" >&2; exit 2;; esac
case "$dataset" in pascal|coco) ;; *) echo "Dataset must be pascal or coco" >&2; exit 2;; esac
case "$shot" in 1|5) ;; *) echo "Shot must be 1 or 5" >&2; exit 2;; esac
cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
export CUDA_VISIBLE_DEVICES="$gpu"
export MPLBACKEND=Agg
exec "${PYTHON:-python}" test.py --config "config/$dataset/${dataset}_split${fold}_resnet50_dico_clip.yaml" --shot "$shot" --weight "$weight" "$@"
