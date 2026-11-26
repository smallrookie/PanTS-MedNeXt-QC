#!/usr/bin/env bash
# Train with the original PanTS plans and PanCrop.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/train_pants.sh [OPTIONS]

  --gpu IDS          Comma-separated GPU IDs such as 0,1,2,3. Defaults to CUDA_VISIBLE_DEVICES or 0,1,2,3.
  --workers N        Data augmentation workers per GPU. Defaults to nnU-Net settings. Use 0 for single-process debugging.
  --batch-per-gpu N  Batch size per GPU. Defaults to the original plans value, currently 2.
  --val-set SET      Per-epoch validation set: full (default), validation, or a custom preprocessed validation directory.
  --resume           Resume training from the selected model's checkpoint.
  --dry-run          Check paths and print the command without starting training or creating output directories.
  --prepare-only     Prepare the derived plans and data links without starting training.
  -h, --help         Show this help message.

The script uses python from the active environment by default. Set PYTHON_BIN to override it.
Set PANTS_MODEL to mednext-l-k3 (default) or mednext-l-k5.
Default preprocessing root: data/nnunet/nnUNet_preprocessed in the workspace (override with nnUNet_preprocessed).
Results root: data/nnunet/nnUNet_results in the workspace (override with nnUNet_results).

Training uses dataset 3, configuration 3d_fullres, and fold all. Multi-GPU training reuses the preprocessed data
and derives its configuration from the original 1 mm plans. The default batch size is 2 per GPU (8 across four GPUs).
Training uses imagesTr. By default, per-epoch validation patches are sampled from imagesTr.
Set PANTS_VALIDATION_DIR or pass --val-set validation / DIR to use a prepared independent validation directory.
nnU-Net writes training logs to fold_all under the model's results directory.
EOF
}

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-python}"
gpu="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
dry_run=false
prepare_only=false
batch_per_gpu=""
validation_set=full
default_preprocessed="$project_root/data/nnunet/nnUNet_preprocessed"
extra_args=()

while (($#)); do
    case "$1" in
        --gpu|--workers|--batch-per-gpu)
            if (($# < 2)); then
                echo "$1 requires an argument." >&2
                exit 2
            fi
            if [[ "$1" == --gpu ]]; then
                gpu="$2"
                if [[ -z "$gpu" ]]; then echo "The GPU ID list cannot be empty." >&2; exit 2; fi
            elif [[ "$1" == --workers ]]; then
                if [[ ! "$2" =~ ^(0|[1-9][0-9]*)$ ]]; then
                    echo "--workers must be a nonnegative integer." >&2
                    exit 2
                fi
                export nnUNet_n_proc_DA="$2"
            else
                if [[ ! "$2" =~ ^[1-9][0-9]*$ ]]; then
                    echo "--batch-per-gpu must be a positive integer." >&2
                    exit 2
                fi
                batch_per_gpu="$2"
            fi
            shift 2
            ;;
        --resume) extra_args+=(--c); shift ;;
        --val-set)
            if (($# < 2)) || [[ -z "${2:-}" || "$2" == --* ]]; then
                echo "--val-set requires full, validation, or a directory path." >&2
                exit 2
            fi
            validation_set="$2"
            shift 2
            ;;
        --dry-run) dry_run=true; shift ;;
        --prepare-only) prepare_only=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

IFS=',' read -r -a gpu_ids <<< "$gpu"
declare -A seen_gpus=()
for gpu_id in "${gpu_ids[@]}"; do
    if [[ ! "$gpu_id" =~ ^([0-9]+|GPU-[a-zA-Z0-9-]+|MIG-[a-zA-Z0-9/-]+)$ || -n "${seen_gpus[$gpu_id]:-}" ]]; then
        echo "Expected a list of unique GPU IDs such as 0,1,2,3. Received: $gpu" >&2
        exit 2
    fi
    seen_gpus[$gpu_id]=1
done
if [[ "$gpu" == *, ]]; then echo "The GPU ID list cannot end with a comma." >&2; exit 2; fi
num_gpus="${#gpu_ids[@]}"

if ! command -v -- "$python_bin" >/dev/null 2>&1; then
    echo "Python interpreter not found at $python_bin. Set PYTHON_BIN to the Python interpreter in your nnU-Net environment." >&2
    exit 1
fi

export nnUNet_raw="${nnUNet_raw:-$project_root/data/nnunet/nnUNet_raw}"
# nnU-Net expects the root directory above Dataset003_PanTS_regions.
source_preprocessed="${nnUNet_preprocessed:-$default_preprocessed}"
export nnUNet_preprocessed="$source_preprocessed"
export nnUNet_results="${nnUNet_results:-$project_root/data/nnunet/nnUNet_results}"
export PYTHONPATH="$project_root/third_party/nnunet_pants${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$gpu"
export nnUNet_compile="${nnUNet_compile:-true}"

model_name="${PANTS_MODEL:-mednext-l-k3}"
case "$model_name" in
    mednext-l-k3|mednext-l-k5) trainer="nnUNetTrainerMedNeXtLK${model_name##*k}" ;;
    *) echo "Unsupported PANTS_MODEL: $model_name" >&2; exit 2 ;;
esac
plans_name=nnUNetResEncUNetMPlansIso1x1x1
dataset_dir="$source_preprocessed/Dataset003_PanTS_regions"
default_validation_dir="$dataset_dir/validation"
if [[ -n "${PANTS_VALIDATION_DIR:-}" ]]; then
    export PANTS_VALIDATION_DIR
elif [[ -f "$default_validation_dir/manifest.json" ]]; then
    export PANTS_VALIDATION_DIR="$default_validation_dir"
else
    unset PANTS_VALIDATION_DIR
fi
case "$validation_set" in
    full) unset PANTS_EPOCH_VALIDATION_DIR ;;
    validation)
        export PANTS_VALIDATION_DIR="${PANTS_VALIDATION_DIR:-$default_validation_dir}"
        export PANTS_EPOCH_VALIDATION_DIR="$PANTS_VALIDATION_DIR"
        ;;
    *)
        export PANTS_VALIDATION_DIR="${PANTS_VALIDATION_DIR:-$validation_set}"
        export PANTS_EPOCH_VALIDATION_DIR="$validation_set"
        ;;
esac
plans_file="$dataset_dir/$plans_name.json"
for required in "$plans_file" "$dataset_dir/dataset.json"; do
    if [[ ! -f "$required" ]]; then
        echo "Missing preprocessing file: $required" >&2
        exit 1
    fi
done
if ((num_gpus > 1)) || [[ -n "$batch_per_gpu" ]]; then
    batch_suffix="${batch_per_gpu:+_B${batch_per_gpu}}"
    export nnUNet_preprocessed="$project_root/data/nnunet/nnUNet_preprocessed_ddp${num_gpus}${batch_suffix}"
    plans_name="${plans_name}_DDP${num_gpus}"
    plans_name="${plans_name}${batch_suffix}"
fi
plans_args=("$plans_file" "$nnUNet_preprocessed" "$plans_name" "$num_gpus")
if "$dry_run"; then
    plans_args+=(--dry-run)
fi
if [[ -n "$batch_per_gpu" ]]; then
    plans_args+=(--batch-per-gpu "$batch_per_gpu")
fi
"$python_bin" "$project_root/scripts/prepare_training_plans.py" "${plans_args[@]}"

command_args=("$python_bin" -m nnunetv2.run.run_training
    3 3d_fullres all -tr "$trainer" -p "$plans_name" -num_gpus "$num_gpus" "${extra_args[@]}")
model_dir="$nnUNet_results/Dataset003_PanTS_regions/${trainer}__${plans_name}__3d_fullres/fold_all"
printf 'nnUNet_preprocessed=%s\nnnUNet_results=%s\nCUDA_VISIBLE_DEVICES=%s\n' \
    "$nnUNet_preprocessed" "$nnUNet_results" "$CUDA_VISIBLE_DEVICES"
printf 'Results directory: %s\n' "$model_dir"
printf 'Command: '
printf '%q ' "${command_args[@]}"
printf '\n'
if "$dry_run"; then
    exit 0
fi
if "$prepare_only"; then
    echo "Configuration and symbolic links are ready. Training was not started."
    exit 0
fi

has_checkpoint=false
for name in checkpoint_final.pth checkpoint_latest.pth checkpoint_best.pth; do
    if [[ -s "$model_dir/$name" ]]; then
        has_checkpoint=true
        break
    fi
done
if (( ${#extra_args[@]} )) && ! "$has_checkpoint"; then
    echo "No $model_name checkpoint is available to resume training in $model_dir." >&2
    exit 1
fi
if (( ! ${#extra_args[@]} )) && "$has_checkpoint"; then
    echo "A $model_name checkpoint already exists in $model_dir. Use --resume to continue training." >&2
    exit 1
fi
"$python_bin" "$project_root/scripts/check_mednext.py"

export PYTHONUNBUFFERED=1
exec "${command_args[@]}"
