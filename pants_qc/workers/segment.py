#!/usr/bin/env python3
"""Single-file PanTS segmentation worker, launched by PanTS_Seg_Tool."""

import argparse
import json
import os
from pathlib import Path
import sys

# This file is also launched directly by the isolated Conda seg interpreter.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pants_qc.paths import MODEL_DIR, VENDOR_DIR, case_id_from_image, resolve_path
from pants_qc.tools.segmentation.masks import export_masks

CODE = VENDOR_DIR
MODEL = MODEL_DIR


def run(image_path, output_dir, targets, gpu_id="0", save_probabilities=False):
    image, output = resolve_path(image_path), resolve_path(output_dir)
    dataset = json.loads((MODEL / "dataset.json").read_text())
    definitions = {name: dataset["labels"][name] for name in targets}
    case_id = case_id_from_image(image)
    raw_dir = output / "raw_predictions"
    raw_dir.mkdir(parents=True, exist_ok=True)
    prediction = raw_dir / f"{case_id}{dataset['file_ending']}"

    sys.path.insert(0, str(CODE))
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    os.environ["nnUNet_extTrainer"] = str(CODE / "nnunetv2/custom_code")
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    torch.set_num_threads(1)
    predictor = nnUNetPredictor(device=torch.device("cuda:0"), perform_everything_on_device=True)
    predictor.initialize_from_trained_model_folder(str(MODEL), ["all"], "checkpoint_best.pth")
    # Explicit input/output lists accept ct.nii.gz without renaming or staging the CT.
    predictor.predict_from_files(
        [[str(image)]], [str(raw_dir / case_id)], overwrite=True, save_probabilities=save_probabilities,
        num_processes_preprocessing=1, num_processes_segmentation_export=1,
    )
    del predictor
    torch.cuda.empty_cache()
    masks = export_masks(prediction, output, definitions)
    return {
        "status": "success", "image_path": str(image), "output_dir": str(output),
        "selected_targets": targets, "label_definitions": definitions,
        "prediction_file": str(output / prediction.name), "raw_prediction_file": str(prediction),
        "mask_files": masks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--targets", nargs="+", required=True)
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--save-probabilities", action="store_true")
    args = parser.parse_args()
    result = run(**vars(args))
    result_path = resolve_path(args.output_dir) / "result.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(main())
