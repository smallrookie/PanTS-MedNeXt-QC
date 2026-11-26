#!/usr/bin/env bash
# Use the original PanTS planner to extract fingerprints, plan experiments, and preprocess the training set.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/preprocess_pants.sh [OPTIONS]

  --num-processes N  Worker processes for preprocessing and fingerprint extraction. Defaults to SLURM_CPUS_PER_TASK or 4.
  --verify           Also verify the integrity of the training images and labels.
  --no-pbar          Disable the progress bar for background logs.
  --dry-run          Print the configuration and command without preprocessing or creating output directories.
  -h, --help         Show this help message.

The script uses python from the active environment by default. Set PYTHON_BIN to override it.
Override the default paths with nnUNet_raw, nnUNet_preprocessed, and nnUNet_results.
Preprocessing uses dataset 3, nnUNetPlannerResEncMIso1x1x1, and configuration 3d_fullres.
The script preprocesses only the training set and writes logs to outputs/preprocessing/.
EOF
}

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-python}"
num_processes="${SLURM_CPUS_PER_TASK:-4}"
dry_run=false
extra_args=()

while (($#)); do
    case "$1" in
        --num-processes)
            if (($# < 2)); then
                echo "--num-processes requires a positive integer." >&2
                exit 2
            fi
            num_processes="$2"
            shift 2
            ;;
        --verify) extra_args+=(--verify_dataset_integrity); shift ;;
        --no-pbar) extra_args+=(--no_pbar); shift ;;
        --dry-run) dry_run=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ ! "$num_processes" =~ ^[1-9][0-9]*$ ]]; then
    echo "Expected a positive integer for --num-processes. Received: $num_processes" >&2
    exit 2
fi
if ! command -v -- "$python_bin" >/dev/null 2>&1; then
    echo "Python interpreter not found at $python_bin. Set PYTHON_BIN to the Python interpreter in your nnU-Net environment." >&2
    exit 1
fi

export nnUNet_raw="${nnUNet_raw:-$project_root/data/nnunet/nnUNet_raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-$project_root/data/nnunet/nnUNet_preprocessed}"
export nnUNet_results="${nnUNet_results:-$project_root/data/nnunet/nnUNet_results}"
# Use the workspace copy of nnunet_pants in the main process and its child processes.
export PYTHONPATH="$project_root/third_party/nnunet_pants${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

dataset_dir="$nnUNet_raw/Dataset003_PanTS_regions"
if [[ ! -f "$dataset_dir/dataset.json" || ! -d "$dataset_dir/imagesTr" || ! -d "$dataset_dir/labelsTr" ]]; then
    echo "Training dataset not found at $dataset_dir. Run scripts/convert_to_nnunet.py first." >&2
    exit 1
fi

command_args=("$python_bin" -m nnunetv2.experiment_planning.plan_and_preprocess_entrypoints
    -d 3 -pl nnUNetPlannerResEncMIso1x1x1 -c 3d_fullres
    -np "$num_processes" -npfp "$num_processes" "${extra_args[@]}")

printf 'nnUNet_raw=%s\nnnUNet_preprocessed=%s\nnnUNet_results=%s\n' \
    "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"
printf 'Command: '
printf '%q ' "${command_args[@]}"
printf '\n'
if "$dry_run"; then
    exit 0
fi

log_dir="$project_root/outputs/preprocessing"
mkdir -p "$nnUNet_preprocessed" "$nnUNet_results" "$log_dir"
log_file="$log_dir/pants_$(date +%Y%m%d_%H%M%S)_$$.log"
printf 'Log file: %s\n' "$log_file"
"${command_args[@]}" 2>&1 | tee "$log_file"
printf 'Preprocessing complete: %s/Dataset003_PanTS_regions/nnUNetResEncUNetMPlansIso1x1x1_3d_fullres\n' \
    "$nnUNet_preprocessed"
