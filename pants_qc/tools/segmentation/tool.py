"""Single-CT PanTS adapter and English segmentation target definitions."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

from pants_qc.tools.base import BaseTool
from pants_qc.config import DEFAULT_GPU_ID, DEFAULT_SEG_TIMEOUT, SEG_ENV_NAME
from pants_qc.paths import ROOT, resolve_path
from pants_qc.targets import GROUP_TARGETS, mask_dependencies, normalize_selection  # noqa: F401  (re-exported)

def seg_python():
    """Use seg from the same Conda installation as the caller."""
    prefix = Path(sys.prefix)
    base = prefix.parent.parent if prefix.parent.name == "envs" else prefix
    return str(base / f"envs/{SEG_ENV_NAME}/bin/python")


class PanTS_Seg_Tool(BaseTool):
    """Segment one CT file using the Conda seg environment."""

    def __init__(self, timeout=DEFAULT_SEG_TIMEOUT):
        super().__init__(
            tool_name="PanTS_Seg_Tool",
            tool_version="1.0.0",
            tool_description=(
                "Segment a single local CT NIfTI file using the PanTS MedNeXt-L-K3 checkpoint. "
                "Automatically runs in the Conda seg environment on a CUDA GPU. "
                "Use English targets or groups to select output structures. "
                "Selection filters a full model prediction. Relative paths use the pants workspace root."
            ),
            input_types={
                "image_path": "str - Required path to ONE CT .nii or .nii.gz file; directories are not accepted.",
                "output_dir": "str - Optional output directory; existing files with matching names are overwritten. Defaults to a unique directory under the query cache or outputs/tool_runs.",
                "targets": "str | list[str] - Optional: liver, spleen, kidney_left, kidney_right, pancreas, pancreatic_lesion, pancreas_head, pancreas_body, pancreas_tail. Defaults to all nine.",
                "segmentation_groups": "str | list[str] - Optional: multi_organ, lesion, pancreas_subregions. Combined with targets by union.",
                "gpu_id": "str - Optional physical GPU index; default from config (PANTS_QC_GPU_ID, else '0').",
                "save_probabilities": "bool - Optional; default False. Save full-model probability channels in raw_predictions/.",
            },
            output_type=(
                "dict - status, output_dir, log_path, result_path; success also includes "
                "image_path, selected_targets, label_definitions, prediction_file, raw_prediction_file, "
                "mask_files (target -> binary NIfTI file). "
                "Pancreas is the model's union including subregions, duct and lesion. "
            ),
            demo_commands=[
                {"command": 'execution = tool.execute(image_path="/data/PanTS_00009001/ct.nii.gz", targets=["pancreatic_lesion"])',
                 "description": "Export the pancreatic lesion mask from one CT file."},
                {"command": 'execution = tool.execute(image_path="/data/ct.nii.gz", segmentation_groups=["multi_organ", "pancreas_subregions"])',
                 "description": "Export organs and pancreatic subregions."},
            ],
        )
        self.timeout = timeout

    def execute(self, image_path, output_dir=None, targets=None, segmentation_groups=None,
                gpu_id=DEFAULT_GPU_ID, save_probabilities=False):
        selected = normalize_selection(segmentation_groups, targets)
        image = resolve_path(image_path)
        if output_dir is None:
            parent = resolve_path(self.output_dir or "outputs/tool_runs")
            parent.mkdir(parents=True, exist_ok=True)
            output = Path(tempfile.mkdtemp(prefix="pants_", dir=parent))
        else:
            output = resolve_path(output_dir)
            output.mkdir(parents=True, exist_ok=True)
        log_path, result_path = output / "run.log", output / "result.json"
        command = [
            seg_python(), str(Path(__file__).resolve().parents[2] / "workers/segment.py"),
            "--image-path", str(image), "--output-dir", str(output),
            "--gpu-id", str(gpu_id), "--targets", *selected,
        ]
        if save_probabilities:
            command.append("--save-probabilities")
        with log_path.open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                returncode = process.wait(timeout=self.timeout)
                if returncode:
                    raise subprocess.CalledProcessError(returncode, command)
            except BaseException:
                # A timeout or interruption must also stop nnU-Net's worker processes.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                raise
        return {**json.loads(result_path.read_text()), "log_path": str(log_path), "result_path": str(result_path)}
