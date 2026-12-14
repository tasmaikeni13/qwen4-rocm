"""Standalone PyTorch and gfx942 HIP stack for Qwen4-35B-A3B on AMD MI300X."""

from .config import Qwen4Config, Qwen4TextConfig, Qwen4VisionConfig
from .model.qwen4 import Qwen4ForCausalLM, Qwen4ForConditionalGeneration, Qwen4Model

__all__ = [
    "Qwen4Config",
    "Qwen4TextConfig",
    "Qwen4VisionConfig",
    "Qwen4Model",
    "Qwen4ForCausalLM",
    "Qwen4ForConditionalGeneration",
]
