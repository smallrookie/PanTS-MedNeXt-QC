# Pancreatic Lesion Segmentation and Image-Grounded Report Quality Control on PanTS

This repository provides a **MedNeXt-L-K3** [1] segmentation model trained with nnU-Net [2] on the PanTS dataset [3], including the trained model checkpoint, standalone inference and evaluation scripts, official PanTS in-distribution test results, and training scripts.

Radiology reports in clinical workflows and large-scale CT-report datasets are susceptible to discrepancies with the underlying imaging, including missed or overcalled pancreatic lesions, inconsistent organ or lesion measurements, and report-CT mispairing. To address these discrepancies, we developed **Report QC**, an image-grounded auditing pipeline built on the same MedNeXt-L-K3 checkpoint for automated radiology report quality control. It verifies Findings and Impression claims against CT-derived organ and lesion measurements and generates visual CT previews for human review. Evaluated across PanTS `ImageTe` by pairing workbook reports with CTs by case ID, Report QC uncovers a one-case offset in which report *n* describes CT *n* + 1 (IDs 9001–9900), matching the offset reported for IDs 2294–8999 in [PanTS issue #16](https://github.com/MrGiovanni/PanTS/issues/16); see [Results on ImageTe](#results-on-imagete) for the quantified effect on tumor presence, organ volume, and attenuation.

## Overview

Evaluating the segmentation model on CT datasets requires only the first three sections below and the segmentation environment.

| Component                    | Section / path                                                  | Summary                                                                                                                                                                                                           |
| :--------------------------- | :-------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Model checkpoint             | [`models/MedNeXtLK3/`](#model-checkpoint)                       | `dataset.json`, `plans.json`, and `fold_all/summary_sens_spec.json` in repo; `.pth` weights hosted on [Google Drive](https://drive.google.com/drive/folders/1nj_-RlyhrpyjoaXmOmBAckYWQOqFYYnI)                    |
| Testing script & inference   | [Testing and inference](#testing-and-inference)                 | `scripts/evaluate_pants.sh` or direct `nnUNetv2_predict_from_modelfolder` on any NIfTI CT directory (`<case-id>_0000.nii.gz`)                                                                                     |
| In-distribution test results | [In-distribution test results](#in-distribution-test-results)   | Official 901-case PanTS test set: **85.4%** P-Sen, **76.2%** T-Sen, **90.0%** Spe, **0.909** AUC, **53.8%** DSC; full JSON in `models/MedNeXtLK3/fold_all/summary_sens_spec.json`                                 |
| Training & data preparation  | [Training and data preparation](#training-and-data-preparation) | End-to-end dataset conversion, preprocessing, and training (`scripts/convert_to_nnunet.py`, `scripts/preprocess_pants.sh`, `scripts/train_pants.sh`)                                                              |
| Report QC                    | [Report QC application](#report-qc-application)                 | Image-grounded radiology report QC and [ImageTe evaluation](#report-qc-evaluation-on-imagete)                                                                                                                     |

---

## Model checkpoint

MedNeXt-L-K3 was trained from scratch on the full PanTS training split (9,000 cases in `ImageTr`, `fold_all`) with `nnUNetTrainerMedNeXtLK3`, PanCrop sampling, and the nnU-Net `3d_fullres` configuration at 1 mm isotropic spacing (patch size `112 × 128 × 160`, 4-GPU DDP, 1,000 epochs). The model predicts 28 anatomical and lesion labels on abdominal CT, where label `28` denotes `pancreatic_lesion` and labels `{17, 18, 19, 20, 21, 28}` form the composite `pancreas` region.

### Download weights from Google Drive

Download the trained `.pth` checkpoints from the [PanTS-MedNeXt-QC Google Drive folder](https://drive.google.com/drive/folders/1nj_-RlyhrpyjoaXmOmBAckYWQOqFYYnI):

| File                   |     Size | Description                                                                 | Download                                                                                                    |
| :--------------------- | -------: | :-------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------: |
| `checkpoint_best.pth`  | 473.7 MB | Best validation checkpoint (used for all reported evaluation and Report QC) | [Google Drive](https://drive.google.com/file/d/1_wNQYCjMxN_rejP3KPKpesnpre4dvTyX/view?usp=drivesdk)         |
| `checkpoint_final.pth` | 473.7 MB | Final epoch checkpoint                                                      | [Google Drive](https://drive.google.com/file/d/1VRXUUorqAaFC38-jYwgcDkjmpdicr_PG/view?usp=drivesdk)         |

Download `checkpoint_best.pth` (and optionally `checkpoint_final.pth`) into `models/MedNeXtLK3/fold_all/` so the directory matches the layout below:

```text
models/MedNeXtLK3/
├── dataset.json
├── plans.json
└── fold_all/
    ├── checkpoint_best.pth        # Download from Google Drive (used for inference)
    ├── checkpoint_final.pth       # Optional final checkpoint from Google Drive
    └── summary_sens_spec.json     # Archived in-distribution test results (901 cases)
```

## Testing and inference

### 1. Install the segmentation environment

From the repository root, install the bundled nnU-Net package with MedNeXt support in a Python 3.10+ environment with CUDA-enabled PyTorch, then verify the MedNeXt import:

```bash
python -m pip install -e 'third_party/nnunet_pants[mednext]'
python scripts/check_mednext.py
```

### 2. Prepare input CTs

Place all input CTs in a single directory as single-channel NIfTI files named `<case-id>_0000.nii.gz`. Orientation is handled automatically by the configured `NibabelIOWithReorient` reader. For each input CT, inference writes a multi-label mask `<case-id>.nii.gz` restored to the original image geometry and spacing, with label `28` identifying `pancreatic_lesion`.

### 3. Run inference and evaluation

#### Using the testing script (recommended)

Use `scripts/evaluate_pants.sh` to run inference on an input CT directory. Pass `--label-dir` when reference masks (`<case-id>.nii.gz`) are available to automatically run PanTS evaluation and print summary metrics:

```bash
# Inference only
bash scripts/evaluate_pants.sh \
  --input-dir /path/to/images \
  --output-dir /path/to/predictions \
  --gpu-id "<gpu-id>"

# Inference and evaluation when reference masks are available
bash scripts/evaluate_pants.sh \
  --input-dir /path/to/images \
  --output-dir /path/to/predictions \
  --label-dir /path/to/labelsTs \
  --gpu-id "<gpu-id>"
```

Run `bash scripts/evaluate_pants.sh --help` for all options (`--model-dir`, `--checkpoint`, `--num-processes`, and `PYTHON_BIN`).

#### Using the nnU-Net CLI directly

To run inference and evaluation directly without the wrapper script:

```bash
MODEL_DIR="models/MedNeXtLK3"
IMAGE_DIR="/path/to/images"
PREDICTION_DIR="/path/to/predictions"

CUDA_VISIBLE_DEVICES="<gpu-id>" nnUNetv2_predict_from_modelfolder \
  -m "$MODEL_DIR" -i "$IMAGE_DIR" -o "$PREDICTION_DIR" \
  -f all -chk checkpoint_best.pth -device cuda
```

When reference masks named `<case-id>.nii.gz` are available in `LABEL_DIR`, compute metrics with the bundled evaluator from [nnUNet-PanTS-regions](https://github.com/edomerli/nnUNet-PanTS-regions):

```bash
LABEL_DIR="/path/to/labelsTs"
python -m nnunetv2.custom_code.evaluate_predictions_sens_spec \
  "$LABEL_DIR" "$PREDICTION_DIR" \
  -djfile "$MODEL_DIR/dataset.json" -pfile "$MODEL_DIR/plans.json" \
  -o "$PREDICTION_DIR/summary_sens_spec.json"

python scripts/print_segmentation_metrics.py "$PREDICTION_DIR/summary_sens_spec.json"
```

## In-distribution test results

The official PanTS in-distribution test set (`ImageTe`) [3] contains 901 cases (151 lesion-positive and 750 lesion-negative). Table 1 compares MedNeXt-L-K3 against published baselines from the [PanTS benchmark](https://github.com/MrGiovanni/PanTS#pants-benchmark-official-in-distribution-test-set).

**Table 1.** Pancreatic lesion detection and segmentation on the official PanTS in-distribution test set (*n* = 901). Bold marks the best result for each metric.

| Model               |   P-Sen   |   T-Sen   |    Spe    |    AUC    |    DSC    |
| :------------------ | :-------: | :-------: | :-------: | :-------: | :-------: |
| nnU-Net             |   83.4%   |   76.2%   |   90.1%   |   0.902   |   50.9%   |
| MedFormer           |   80.8%   |   75.2%   |   90.0%   | **0.924** |   52.9%   |
| R-Super<sup>★</sup> |   80.1%   | **80.1%** | **93.2%** |   0.903   |   53.4%   |
| MedNeXt-L-K3        | **85.4%** |   76.2%   |   90.0%   |   0.909   | **53.8%** |

*Note.* P-Sen is patient-level sensitivity, T-Sen is tumor-level sensitivity, and Spe is patient-level specificity. AUC is the area under the P-Sen–Spe curve, and DSC is the mean Dice similarity coefficient across lesion-positive cases. R-Super<sup>★</sup> used 1.8K additional pancreatic lesion reports during training.

Among the models in Table 1, MedNeXt-L-K3 achieved the highest patient-level sensitivity (85.4% at 90.0% specificity) and highest mean pancreatic lesion DSC (53.8%), with an AUC of 0.909 and tumor-level sensitivity of 76.2% (composite pancreas region mean DSC: 88.4%).

Metric definitions and the evaluation protocol follow [nnUNet-PanTS-regions](https://github.com/edomerli/nnUNet-PanTS-regions). Archived per-case and summary results for `checkpoint_best.pth` are stored in `models/MedNeXtLK3/fold_all/summary_sens_spec.json` and can be printed directly with:

```bash
python scripts/print_segmentation_metrics.py models/MedNeXtLK3/fold_all/summary_sens_spec.json
```

## Training and data preparation

To reproduce dataset conversion, preprocessing, and training from the original PanTS `ImageTr`, `LabelTr`, `ImageTe`, and `LabelTe` directories:

```bash
conda activate seg
python scripts/convert_to_nnunet.py --source /path/to/pants
bash scripts/preprocess_pants.sh --num-processes 4 --verify
bash scripts/train_pants.sh --gpu 0,1,2,3
```

- `scripts/convert_to_nnunet.py` creates `data/nnunet/nnUNet_raw/Dataset003_PanTS_regions/`, symlinking CTs as `PanTS_<id>_0000.nii.gz` in `imagesTr`/`imagesTs` and labels as `PanTS_<id>.nii.gz` in `labelsTr`/`labelsTs`. Use `--dataset-template` to supply a custom template; on reruns, valid links and validated header corrections in `header_overrides/manifest.json` are reused.
- `scripts/preprocess_pants.sh` extracts dataset fingerprints and preprocesses `imagesTr` for `3d_fullres` using `nnUNetPlannerResEncMIso1x1x1`, writing logs to `outputs/preprocessing/`. Override default paths via `nnUNet_raw`, `nnUNet_preprocessed`, and `nnUNet_results`, or pass `--dry-run` / `--no-pbar`.
- `scripts/train_pants.sh` runs `fold_all` training (`PANTS_MODEL` selects `mednext-l-k3` by default or `mednext-l-k5`) and supports `--gpu`, `--batch-per-gpu`, `--workers`, `--resume`, `--prepare-only`, and `--dry-run`.

All shell scripts default to `python` from the active environment (override with `PYTHON_BIN`). Run any script with `--help` for full usage details.

---

## Report QC application

Built on the trained MedNeXt-L-K3 checkpoint, **Report QC** reads the Findings and Impression sections from the PanTS metadata workbook, pairs each report with its CT by case ID, verifies organ and lesion claims against CT-derived measurements, and renders CT previews in a structured case summary. For the full cohort evaluation and linkage analysis on `ImageTe`, see [Results on ImageTe](#results-on-imagete).

### Quick start

Run these commands from the repository root. The setup uses Python 3.11 and three Conda environments: `seg` (segmentation worker), `llm` (vLLM server), and `pants-qc` (QC application).

1. If not already created in [Testing and inference](#testing-and-inference), create the `seg` environment on a CUDA-capable machine and install the bundled nnU-Net package:

   ```bash
   conda create -n seg python=3.11
   conda activate seg
   python -m pip install -e 'third_party/nnunet_pants[mednext]'
   ```
2. With vLLM installed in `llm`, start the model server in a separate terminal (default port `8888`). Replace `<llm-gpu-ids>` with comma-separated GPU IDs and `<llm-gpu-count>` with the corresponding GPU count:

   ```bash
   CUDA_VISIBLE_DEVICES="<llm-gpu-ids>" bash scripts/serve_qwen38_27b.sh \
     --tensor-parallel-size "<llm-gpu-count>"
   ```
3. Install the QC application and run it on a CT case. Set `--image-path` to the CT file and replace `<segmentation-gpu-id>` with the physical GPU ID for segmentation:

   ```bash
   conda create -n pants-qc python=3.11
   conda activate pants-qc
   python -m pip install -e .
   python -m pants_qc \
     --image-path /path/to/PanTS_00009001/ct.nii.gz \
     --gpu-id "<segmentation-gpu-id>"
   ```

The `pants-qc` console command is equivalent to `python -m pants_qc`. Run `pants-qc --help` to see all options.

### Qwen serving modes

The server starts in `QWEN_MODE=instruct` by default. Start it with `QWEN_MODE=thinking` to enable reasoning with `reasoning_effort=medium`. Table 2 lists the Chat Completions sampling settings recommended in the [Qwen3.8-27B model card](https://huggingface.co/Qwen/Qwen3.8-27B#api-usage).

**Table 2.** Sampling parameters for each serving mode.

| Mode       | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` | `repetition_penalty` |
| :--------- | :-----------: | :-----: | :-----: | :-----: | :----------------: | :------------------: |
| `thinking` |      1.0      |  0.95   |   20    |   0.0   |        0.0         |         1.0          |
| `instruct` |      0.7      |  0.80   |   20    |   0.0   |        1.5         |         1.0          |

The QC client uses the server's Qwen3.8 profile by default. Set `PANTS_QC_QWEN_MODE` to `instruct` or `thinking` in the application environment to send that mode's sampling settings and `enable_thinking` with each request. When the client selects `thinking`, it also sends `reasoning_effort=medium` and doubles `max_tokens` to accommodate reasoning tokens. Both profiles are defined in `pants_qc/llm/qwen38_serving.py`.

Single-case and batch report reviews request JSON. Explicit Chat Completions parameters take precedence over profile defaults. The server returns reasoning and JSON content in separate fields using the `qwen3` reasoning parser from the [vLLM Qwen3.8 recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-27B).

### Inputs and options

The CLI derives the case ID from the CT filename by stripping the NIfTI extension and any `_0000` suffix; for a file named `ct.nii.gz`, it uses the parent directory name. It reads `structured report` from the first workbook row matching `PanTS ID`.

**Table 3.** Command-line options.

| Option               | Default                      | Description                                                           |
| :------------------- | :--------------------------- | :-------------------------------------------------------------------- |
| `--metadata`         | `data/reports/metadata.xlsx` | Path to the PanTS report workbook                                     |
| `--sheet`            | `PanTS_metadata`             | Worksheet name in the report workbook                                 |
| `--output-dir`       | `outputs/qc/<case-id>/`      | Output directory for case results and artifacts                       |
| `--llm-engine`       | `vllm-Qwen/Qwen3.8-27B`      | LLM engine (see `.env.template` for OpenAI and Forge settings)        |
| `--gpu-id`           | `4`                          | Physical GPU ID for segmentation                                      |
| `--seg-timeout`      | `3600`                       | Segmentation timeout in seconds                                       |
| `--follow-up-budget` | `1`                          | Maximum rounds of additional evidence (`0` for the initial pass only) |
| `--policy`           | `None`                       | Optional JSON file mapping report slice numbers to CT indices         |

For installations outside the workspace, set `PANTS_QC_ROOT` to the directory containing `data/`, `models/`, and `third_party/`. Tools resolve relative paths from that directory, while the CLI resolves relative input paths and explicit output paths from the current working directory.

### Workflow and outputs

1. **Report review.** The LLM extracts organ and lesion claims with supporting excerpts, checks internal agreement between Findings and Impression, and selects anatomical targets for image verification.
2. **Segmentation and lesion analysis.** The worker exports MedNeXt-L-K3 masks for the selected targets. The analysis measures volume and attenuation, identifies pancreatic lesion candidates, estimates pancreatic subregions, and renders CT previews.
3. **Claim verification.** Verification tools compare reported values with CT measurements and check candidate overlap with mapped report slices, recording the comparison and available evidence for each claim.
4. **QC decision.** The LLM matches reported lesions with candidates and assigns a verdict. Within the follow-up budget, it may request additional masks or CT views to support human review.

Each case directory stores the summary, structured JSON output, and intermediate artifacts. `summary.md` presents the verdict, original Impression, rationale, and review actions alongside supporting excerpts, measurement tables, and CT previews linked to full-resolution PNGs. `result.json` records verification entries, execution trace, and the `qc_decision` payload (rationale, evidence references, lesion matches, and alerts).

#### Verdicts

- `consistent`: Report and segmentation agree on pancreatic lesion presence, including a negative report paired with a completed segmentation yielding zero candidates.
- `needs_review`: Disagreement or an unresolved comparison regarding pancreatic lesion presence.
- `not_assessable`: Error during initial CT evidence collection (`segmentation_failed`, `segmentation_timeout`, `unknown_spatial_unit`, or `mask_grid_mismatch`). `result.json` logs `code`, `stage`, and `reason` under `qc_not_assessable`, and `summary.md` reports the reason, internal report review, and next steps.

A nonempty Impression that omits the pancreas is treated as negative for pancreatic tumor and triggers lesion segmentation; the summary's `Reasons` section records this default, candidate count, and secondary differences in size, location, count, volume, or attenuation. If follow-up evidence is unavailable, the workflow retains the verdict from already gathered evidence and logs the cause in `follow_up_failure`. Other execution errors halt the case.

#### Measurements

The measurement table subtracts each reported value from the corresponding model value. For attenuation, the model reports the mean and population standard deviation in Hounsfield units (HU) over CT voxels in the mask; combined kidney attenuation pools voxels across both kidney masks. Reported `±` values are preserved, and attenuation differences are computed from the means.

### Python API

Use the catalog to inspect tool schemas and instantiate individual tools:

```python
from pants_qc.tools.catalog import create_tool, get_tool_cards

cards = get_tool_cards()
segmentation = create_tool("PanTS_Seg_Tool", timeout=3600)
```

`pants_qc/pipeline/workflow.py` executes the full case workflow.

## Report QC evaluation on ImageTe

### Running the batch

Activate the `pants-qc` environment and start the vLLM server as described in [Quick start](#quick-start). The batch script uses `python` from the active shell by default (`PYTHON_BIN` overrides it) and invokes the same segmentation worker as single-case QC.

Pass `--image-root` for the ImageTe CT directory, `--label-root` to score segmentation masks against `LabelTe`, `--metadata` to override `data/reports/metadata.xlsx`, `--gpu-id` for the segmentation GPU, `--limit` to cap the case count, and `--llm-concurrency` (default `1`) for concurrent case processing:

```bash
bash scripts/evaluate_report_qc.sh \
  --image-root /path/to/pants/ImageTe \
  --gpu-id "<segmentation-gpu-id>" --llm-concurrency 2
```

Each eligible case is processed once, followed by up to three sequential retry rounds for failed cases, with every attempt logged in `qc.log`. Persistent segmentation failures and timeouts are recorded as `not_assessable` after retries. If a case remains in `failed` status, `qc_error.txt` and `cases.csv` record the final error, and the script writes metrics before exiting with status `1` if any case is `failed` or `invalid_result`.

Rerunning the same command reuses completed outputs and retries only failed cases. To rescore saved results without re-running inference (and without needing `--image-root`), pass `--metrics-only` and `--results-dir`:

```bash
bash scripts/evaluate_report_qc.sh --metrics-only \
  --results-dir outputs/qc_imagete/cases --output-dir outputs/qc_imagete
```

The default output directory (`outputs/qc_imagete/`) contains `metrics.json` (cohort metrics), `cases.csv` (case-level comparisons and alerts), `claims.csv` (claim-level measurements), and `cases/<case-id>/` (per-case QC outputs and logs).

### Scoring

The batch runner pairs CTs with reports in `PanTS_metadata` by `PanTS ID`, executes single-case QC, and scores pancreatic tumor presence against the workbook `tumor?` reference field.

- **Report label.** Each report is labeled `positive`, `negative`, or `indeterminate` for pancreatic lesion presence. A nonempty Impression omitting the pancreas counts as `negative`; a missing/empty Impression or unresolved pancreatic statement counts as `indeterminate`.
- **Errors and alerts.** A *missed-tumor* error pairs a negative report with a tumor-positive CT; an *overcalled-tumor* error pairs a positive report with a tumor-negative CT. When segmentation indicates a lesion omitted from the report, the agent emits `presence_omission_alert` with supporting CT previews (scored in the missed-tumor direction).
- **Metrics.** `not_assessable` runs are tallied in `qc_alerts.not_assessable_cases` and excluded from alert scoring. Among cases with both a determinate report label and a reference label, each case contributes at most one alert per direction. Precision (PPV) is the fraction of scored alerts matching a confirmed error in that direction; recall (sensitivity) is the fraction of confirmed errors detected by a matching alert. The report-segmentation disagreement rate is computed across cases with a determinate report label and usable segmentation. Proportions report 95% Wilson score confidence intervals (CIs).

### Results on ImageTe

The ImageTe evaluation used Qwen3.8-27B on vLLM, MedNeXt-L-K3 for segmentation, and a follow-up budget of one round per case. Saved cohort metrics (`metrics.json`) and case audits (`cases.csv`) are located in `outputs/qc_imagete/`.

**Table 4.** Cohort summary.

| Item            | Value                                                    |
| :-------------- | :------------------------------------------------------- |
| Completed cases | 900 of 901 (report unavailable for `PanTS_00009901`)     |
| Report labels   | 737 negative, 148 positive, 15 indeterminate             |
| Verdicts        | 606 `consistent`, 294 `needs_review`, 0 `not_assessable` |

#### Report-CT linkage

The batch QC run paired each report *n* with CT *n* (same-ID pairing, e.g., report 9001 with CT 9001). Because PanTS `ImageTe` reports (IDs 9001–9900) exhibit a one-case ID offset, we also re-paired the saved LLM-extracted report outputs from report *n* with the CT reference labels and MedNeXt-L-K3 measurements from CT *n* + 1 (shifted pairing, e.g., report 9001 with CT 9002) without re-running the LLM. Under shifted pairing, every tumor-positive report aligned with a tumor-positive CT (148/148 vs. 26/148), tumor-presence disagreement dropped from 27.8% to 0.2%, organ volume MAE dropped from 154.16 mL to 12.64 mL, and organ mean attenuation MAE dropped from 42.40 HU to 3.59 HU (Table 5).

**Table 5.** Agreement between LLM-extracted report claims and CT measurements or labels under same-ID and shifted pairing.

| Measure                                                | Same-ID (report *n*, CT *n*) | Shifted (report *n*, CT *n* + 1) |
| :----------------------------------------------------- | ---------------------------: | -------------------------------: |
| Positive reports paired with a tumor-positive CT       |    26/148 (17.6%, 12.3–24.5) |         148/148 (100%, 97.5–100) |
| Report label disagrees with CT tumor status            |   246/885 (27.8%, 24.9–30.8) |            2/885 (0.2%, 0.1–0.8) |
| Organ volume MAE (2,794 paired measurements)           |                    154.16 mL |                         12.64 mL |
| Organ mean attenuation MAE (2,981 paired measurements) |                     42.40 HU |                          3.59 HU |

*Note.* Parentheses report percentages and 95% Wilson CIs. Report labels and organ values were extracted from report text by Qwen3.8-27B. CT tumor status is taken from the workbook `tumor?` field, and CT organ volume and mean attenuation are measured from MedNeXt-L-K3 masks. MAE is mean absolute error.

#### Presence alerts on same-ID pairs

Among 885 scorable same-ID pairs, reference labels identified 124 missed-tumor errors and 122 overcalled-tumor errors. The agent flagged 284 pairs (32.1%, 95% CI 29.1–35.2) and detected 218 of 246 errors in the correct direction (88.6%, 95% CI 84.0–92.0). In this cohort, alerts matched the rule flagging disagreement between the report label and segmentation candidate presence.

**Table 6.** Presence alert performance on same-ID pairs (*n* = 885).

| Alert            |  TP |  FP |  FN | Precision (95% CI) |   Recall (95% CI) |
| :--------------- | --: | --: | --: | -----------------: | ----------------: |
| Missed tumor     | 106 |  62 |  18 |  63.1% (55.6–70.0) | 85.5% (78.2–90.6) |
| Overcalled tumor | 112 |   4 |  10 |  96.6% (91.5–98.7) | 91.8% (85.6–95.5) |

*Note.* TP, FP, and FN denote true positives, false positives, and false negatives, respectively.

#### Linkage analysis using presence and attenuation

Across 869 CTs with determinate report labels under both pairings, the presence rule flagged 276 same-ID pairs (31.8%, 95% CI 28.8–34.9) versus 92 shifted pairs (10.6%, 95% CI 8.7–12.8).

The linkage analysis also scored organ attenuation as the per-CT median absolute difference between reported and segmentation-derived mean attenuation across at least two organs measurable under both pairings. Over 772 CTs, the median score was 36.15 HU for same-ID pairs versus 2.13 HU for shifted pairs. Table 7 reports results on the 745 CTs with determinate report labels under both pairings: at a 10 HU threshold, the attenuation rule flagged 91.7% of same-ID pairs and 1.5% of shifted pairs.

**Table 7.** Pairs flagged by presence and attenuation rules (*n* = 745).

| Rule                                 |          Same-ID pairs |         Shifted pairs |
| :----------------------------------- | ---------------------: | --------------------: |
| Pancreatic lesion presence disagrees | 238 (31.9%, 28.7–35.4) |  81 (10.9%, 8.8–13.3) |
| Attenuation score ≥ 10 HU            | 683 (91.7%, 89.5–93.5) |    11 (1.5%, 0.8–2.6) |
| Either rule                          | 696 (93.4%, 91.4–95.0) | 92 (12.3%, 10.2–14.9) |

*Note.* Values are counts with percentages and 95% Wilson CIs in parentheses.

#### Error attribution

Upstream segmentation errors accounted for nearly all presence-alert errors. Segmentation produced lesion candidates in all 62 tumor-negative CTs that triggered false missed-tumor alerts and zero candidates in all 18 undetected missed-tumor cases in Table 6; across the 900 completed QC cases, segmentation achieved a PPV of 62.7% (128/204, 95% CI 55.9–69.1) and an NPV of 96.8% (674/696, 95% CI 95.3–97.9) against `tumor?`, directly matching the 63.1% missed-tumor alert precision. Likewise, at most two of the 92 presence-rule alerts on shifted pairs could reflect a report–reference disagreement, with the remainder arising from segmentation–reference disagreements.

---

## Project layout

| Path                        | Contents                                                                                            |
| :-------------------------- | :-------------------------------------------------------------------------------------------------- |
| `models/MedNeXtLK3/`        | Trained MedNeXt-L-K3 checkpoint, nnU-Net configuration, and official in-distribution test results   |
| `third_party/nnunet_pants/` | Bundled nnU-Net source with PanTS trainer and evaluation scripts                                    |
| `scripts/`                  | Dataset conversion, preprocessing, training, inference/evaluation, metric summary, and vLLM scripts |
| `pants_qc/pipeline/`        | Case loading, the QC workflow, and Markdown summaries                                               |
| `pants_qc/tools/`           | Report review, segmentation, lesion analysis, claim verification, QC decision, and the tool catalog |
| `pants_qc/*.py`             | Shared defaults, paths, segmentation targets, case statuses, and errors                             |
| `pants_qc/llm/`             | vLLM, OpenAI, and Forge clients                                                                     |
| `pants_qc/workers/`         | Segmentation worker                                                                                 |
| `pants_qc/evaluation/`      | ImageTe batch runner, case audits, metrics, synthetic benchmark, and follow-up ablation             |
| `data/reports/`             | PanTS report workbook                                                                               |
| `outputs/`                  | Saved Report QC batch metrics and case audits                                                       |

## Attribution

The tool cards and LLM clients are adapted from the [OctoTools repository](https://github.com/octotools/octotools) [4].

## References

1. Roy S, Koehler G, Ulrich C, Baumgartner M, Petersen J, Isensee F, Jaeger PF, Maier-Hein KH. MedNeXt: Transformer-driven scaling of ConvNets for medical image segmentation. In: *Medical Image Computing and Computer Assisted Intervention – MICCAI 2023*. Springer; 2023.
2. Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods*. 2021;18:203–211.
3. Li W, Zhou X, Chen Q, Lin T, Bassi PRAS, et al. PanTS: The Pancreatic Tumor Segmentation Dataset. In: *Advances in Neural Information Processing Systems 38 (Datasets and Benchmarks Track)*. 2025.
4. Lu P, Chen B, Liu S, Thapa R, Boen J, Zou J. OctoTools: A Multi-Agent Framework with Extensible Tools for Complex Reasoning. In: *Proceedings of ACL 2026 (Volume 1: Long Papers)*. pp. 1–86.
