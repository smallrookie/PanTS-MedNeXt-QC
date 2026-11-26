"""Defaults shared by the CLI, evaluation scripts and tools. Override via environment variables."""

import os

DEFAULT_LLM_ENGINE = os.environ.get("PANTS_QC_LLM_ENGINE", "vllm-Qwen/Qwen3.8-27B")
DEFAULT_GPU_ID = os.environ.get("PANTS_QC_GPU_ID", "0")
CLI_DEFAULT_GPU_ID = os.environ.get("PANTS_QC_GPU_ID", "4")  # the single-case CLI has always defaulted to GPU 4
DEFAULT_SEG_TIMEOUT = int(os.environ.get("PANTS_QC_SEG_TIMEOUT", "3600"))
SEG_ENV_NAME = os.environ.get("PANTS_QC_SEG_ENV", "seg")


def qwen_mode():
    """Qwen3.8 mode requested by this client (thinking or instruct); None leaves the choice to the server."""
    mode = os.environ.get("PANTS_QC_QWEN_MODE") or None
    if mode not in (None, "thinking", "instruct"):
        raise ValueError("PANTS_QC_QWEN_MODE must be thinking or instruct.")
    return mode
