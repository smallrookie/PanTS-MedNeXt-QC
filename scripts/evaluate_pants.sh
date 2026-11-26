#!/usr/bin/env bash
# Run MedNeXt-L-K3 inference on a directory of CT NIfTI files and optionally evaluate against reference masks.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/evaluate_pants.sh --input-dir DIR --output-dir DIR [OPTIONS]

Run MedNeXt-L-K3 segmentation on single-channel CT NIfTI files named <case-id>_0000.nii.gz.
Predictions are written as <case-id>.nii.gz in their original image geometry (label 28 = pancreatic_lesion).
When --label-dir is provided, the script also computes PanTS detection and segmentation metrics.

Required:
  --input-dir DIR     Directory containing input CTs (<case-id>_0000.nii.gz).
  --output-dir DIR    Directory where predicted masks (and optional summary_sens_spec.json) are written.

Options:
  --label-dir DIR     Optional directory containing reference masks (<case-id>.nii.gz) for evaluation.
  --model-dir DIR     Model directory containing dataset.json, plans.json, and fold_all/.
                      Defaults to models/MedNeXtLK3 in the repository root.
  --checkpoint NAME   Checkpoint filename inside fold_all/ (default: checkpoint_best.pth).
  --gpu-id ID         Physical GPU ID to use (defaults to CUDA_VISIBLE_DEVICES or 0).
  --num-processes N   Worker processes for evaluation (default: 8).
  -h, --help          Show this help message.

Environment:
  PYTHON_BIN          Python interpreter in the segmentation environment (default: python).
EOF
}

argument_error() {
    printf '%s\n' "$1" >&2
    usage >&2
    exit 2
}

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
input_dir=""
output_dir=""
label_dir=""
model_dir="$root/models/MedNeXtLK3"
checkpoint="checkpoint_best.pth"
gpu_id="${CUDA_VISIBLE_DEVICES:-0}"
num_processes=8

while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --input-dir|--output-dir|--label-dir|--model-dir|--checkpoint|--gpu-id|--num-processes)
            if (( $# < 2 )) || [[ -z "${2:-}" || "$2" == --* ]]; then
                argument_error "$1 requires a value."
            fi
            case "$1" in
                --input-dir) input_dir="$2" ;;
                --output-dir) output_dir="$2" ;;
                --label-dir) label_dir="$2" ;;
                --model-dir) model_dir="$2" ;;
                --checkpoint) checkpoint="$2" ;;
                --gpu-id) gpu_id="$2" ;;
                --num-processes) num_processes="$2" ;;
            esac
            shift 2
            ;;
        *) argument_error "Unknown argument: $1" ;;
    esac
done

if [[ -z "$input_dir" || -z "$output_dir" ]]; then
    argument_error "Both --input-dir and --output-dir are required."
fi
if [[ ! "$num_processes" =~ ^[1-9][0-9]*$ ]]; then
    argument_error "--num-processes must be a positive integer."
fi
if [[ ! "$gpu_id" =~ ^([0-9]+|GPU-[a-zA-Z0-9-]+|MIG-[a-zA-Z0-9/-]+)$ ]]; then
    argument_error "Set --gpu-id (or CUDA_VISIBLE_DEVICES) to a single GPU ID."
fi

python_bin="${PYTHON_BIN:-python}"
if ! command -v -- "$python_bin" >/dev/null 2>&1; then
    echo "Python interpreter not found at $python_bin. Set PYTHON_BIN to the Python interpreter in your segmentation environment." >&2
    exit 1
fi

if [[ ! -d "$input_dir" ]]; then
    echo "Input directory not found: $input_dir" >&2
    exit 1
fi
if [[ -n "$label_dir" && ! -d "$label_dir" ]]; then
    echo "Label directory not found: $label_dir" >&2
    exit 1
fi

checkpoint_path="$checkpoint"
if [[ "$checkpoint_path" != /* ]]; then
    checkpoint_path="$model_dir/fold_all/$checkpoint"
fi
for required in "$model_dir/dataset.json" "$model_dir/plans.json" "$checkpoint_path"; do
    if [[ ! -f "$required" || ! -r "$required" || ! -s "$required" ]]; then
        echo "Expected a readable, nonempty file at $required." >&2
        exit 1
    fi
done

repo="$root/third_party/nnunet_pants"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="$gpu_id"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export nnUNet_compile=false

"$python_bin" "$root/scripts/check_mednext.py"
mkdir -p -- "$output_dir"

printf 'Model directory: %s\nCheckpoint: %s\nInput directory: %s\nOutput directory: %s\nGPU: %s\n' \
    "$model_dir" "$checkpoint" "$input_dir" "$output_dir" "$gpu_id"

"$python_bin" -c "import sys; from nnunetv2.inference.predict_from_raw_data import predict_entry_point_modelfolder; sys.argv = ['nnUNetv2_predict_from_modelfolder', *sys.argv[1:]]; predict_entry_point_modelfolder()" \
    -m "$model_dir" -i "$input_dir" -o "$output_dir" \
    -f all -chk "$checkpoint" -device cuda

if [[ -n "$label_dir" ]]; then
    summary="$output_dir/summary_sens_spec.json"
    "$python_bin" -m nnunetv2.custom_code.evaluate_predictions_sens_spec \
        "$label_dir" "$output_dir" \
        -djfile "$model_dir/dataset.json" -pfile "$model_dir/plans.json" \
        -np "$num_processes" -o "$output_dir/summary_sens_spec.pending.json"
    mv -- "$output_dir/summary_sens_spec.pending.json" "$summary"
    "$python_bin" "$root/scripts/print_segmentation_metrics.py" "$summary"
fi
