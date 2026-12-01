#!/usr/bin/env sh
set -eu
if [ "$#" -lt 4 ]; then
    echo "Usage: sh train.sh split0 pascal GPU_IDS SHOT [extra train.py arguments]" >&2
    exit 2
fi
fold="${1#split}"
dataset="$2"
gpu="$3"
shot="$4"
shift 4
case "$fold" in 0|1|2|3) ;; *) echo "Fold must be split0..split3" >&2; exit 2;; esac
case "$dataset" in pascal|coco) ;; *) echo "Dataset must be pascal or coco" >&2; exit 2;; esac
case "$shot" in 1|5) ;; *) echo "Shot must be 1 or 5" >&2; exit 2;; esac
nproc=0
remaining_gpus="$gpu"
seen_gpus=,
while :; do
    gpu_id="${remaining_gpus%%,*}"
    case "$gpu_id" in
        ''|*[!0-9]*) echo "Use comma-separated GPU IDs such as 0 or 0,1" >&2; exit 2;;
    esac
    case "$seen_gpus" in
        *",$gpu_id,"*) echo "Training GPU IDs must be distinct" >&2; exit 2;;
    esac
    seen_gpus="${seen_gpus}${gpu_id},"
    nproc=$((nproc + 1))
    case "$remaining_gpus" in
        *,*) remaining_gpus="${remaining_gpus#*,}" ;;
        *) break ;;
    esac
done
batch_override=0
for argument in "$@"; do
    case "$argument" in
        --batch-size|--batch-size=*|batch_size) batch_override=1 ;;
    esac
done
if [ "$batch_override" -eq 0 ]; then
    case "$shot" in 1) batch_size=8 ;; 5) batch_size=3 ;; esac
    # Insert before extra arguments so --opts remains the final argument group.
    set -- --batch-size "$batch_size" "$@"
fi
cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
export CUDA_VISIBLE_DEVICES="$gpu"
export MPLBACKEND=Agg
if [ "$nproc" -gt 1 ]; then
    exec "${PYTHON:-python}" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$nproc" train.py --config "config/$dataset/${dataset}_split${fold}_resnet50_dico_clip.yaml" --shot "$shot" "$@"
fi
exec "${PYTHON:-python}" train.py --config "config/$dataset/${dataset}_split${fold}_resnet50_dico_clip.yaml" --shot "$shot" "$@"
