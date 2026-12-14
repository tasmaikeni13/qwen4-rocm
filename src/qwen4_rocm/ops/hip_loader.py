"""JIT and AOT loader for custom gfx942 HIP C++ kernels with graceful fallback."""

from __future__ import annotations

import glob
import os
from functools import lru_cache
from pathlib import Path
from typing import Any


def discover_rocm_paths() -> tuple[str | None, list[str], str | None]:
    """Locate ROCm headers and AMDGCN device bitcode for PyTorch cpp_extension."""
    rocm_root = os.environ.get("ROCM_HOME") or os.environ.get("ROCM_PATH")
    if not rocm_root:
        for cand in ("/opt/rocm/core-10.2", "/opt/rocm"):
            if os.path.isdir(os.path.join(cand, "include", "thrust")):
                rocm_root = cand
                break

    includes: list[str] = []
    bitcode: str | None = None
    if rocm_root and os.path.isdir(os.path.join(rocm_root, "include")):
        includes.append(os.path.join(rocm_root, "include"))
        bc_cand = os.path.join(rocm_root, "amdgcn", "bitcode")
        if os.path.isdir(bc_cand):
            bitcode = bc_cand

    if bitcode is None:
        matches = glob.glob("/opt/**/amdgcn/bitcode", recursive=True)
        if matches:
            bitcode = matches[0]

    return rocm_root, includes, bitcode


@lru_cache(maxsize=1)
def load_hip_kernels(verbose: bool = False) -> Any | None:
    """Return the compiled ``qwen4_rocm._C_hip`` module, JIT-building if needed."""
    if os.environ.get("QWEN4_DISABLE_HIP", "0") == "1":
        return None

    try:
        from qwen4_rocm import _C_hip  # type: ignore

        return _C_hip
    except ImportError:
        pass

    csrc_dir = Path(__file__).resolve().parents[3] / "csrc"
    if not csrc_dir.is_dir():
        return None

    sources = sorted(
        [str(p) for p in csrc_dir.glob("*.cpp") if not p.name.endswith("_hip.cpp")]
        + [str(p) for p in csrc_dir.glob("*.hip") if not p.name.endswith("_hip.hip")]
    )
    if not sources:
        return None

    import torch
    from torch.utils.cpp_extension import load

    if not torch.cuda.is_available():
        return None

    rocm_root, extra_includes, bitcode = discover_rocm_paths()
    if rocm_root:
        os.environ.setdefault("ROCM_HOME", rocm_root)
        os.environ.setdefault("ROCM_PATH", rocm_root)

    arch = os.environ.get("PYTORCH_ROCM_ARCH", "gfx942")
    hip_flags = [f"--offload-arch={arch}", "-O3"]
    if rocm_root:
        hip_flags.append(f"--rocm-path={rocm_root}")
    if bitcode:
        hip_flags.append(f"--rocm-device-lib-path={bitcode}")

    extra_ldflags = []
    if rocm_root and os.path.isdir(os.path.join(rocm_root, "lib")):
        extra_ldflags.append(f"-L{os.path.join(rocm_root, 'lib')}")

    sys_inc_flags = []
    for inc in extra_includes:
        sys_inc_flags.extend(["-isystem", inc])

    return load(
        name="qwen4_rocm_hip_ext",
        sources=sources,
        extra_include_paths=[str(csrc_dir / "include")],
        extra_cflags=["-O3", "-std=c++20", *sys_inc_flags],
        extra_cuda_cflags=[*hip_flags, *sys_inc_flags],
        extra_ldflags=extra_ldflags,
        verbose=verbose,
    )
