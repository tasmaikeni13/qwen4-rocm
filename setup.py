import glob
import os
from pathlib import Path

from setuptools import find_packages, setup


def _discover_rocm_paths():
    """Find ROCm headers and device bitcode across system and pip wheel installs."""
    rocm_root = os.environ.get("ROCM_HOME") or os.environ.get("ROCM_PATH")
    if not rocm_root:
        candidates = ["/opt/rocm/core-10.2", "/opt/rocm"]
        for cand in candidates:
            if os.path.isdir(os.path.join(cand, "include", "thrust")):
                rocm_root = cand
                break

    include_dirs = []
    bitcode_dir = None
    if rocm_root and os.path.isdir(os.path.join(rocm_root, "include")):
        include_dirs.append(os.path.join(rocm_root, "include"))
        bc = os.path.join(rocm_root, "amdgcn", "bitcode")
        if os.path.isdir(bc):
            bitcode_dir = bc

    # ROCm wheel installs can also ship device bitcode inside site-packages/_rocm_sdk_core
    if bitcode_dir is None:
        matches = glob.glob("/opt/**/amdgcn/bitcode", recursive=True)
        if matches:
            bitcode_dir = matches[0]
    return rocm_root, include_dirs, bitcode_dir


def _build_extensions():
    if os.environ.get("QWEN4_ROCM_BUILD_EXT", "0") != "1":
        return []
    import torch
    from torch.utils.cpp_extension import CUDAExtension

    rocm_root, extra_includes, bitcode_dir = _discover_rocm_paths()
    csrc_dir = Path(__file__).parent / "csrc"
    sources = sorted(
        [str(p) for p in csrc_dir.glob("*.cpp") if not p.name.endswith("_hip.cpp")]
        + [str(p) for p in csrc_dir.glob("*.hip") if not p.name.endswith("_hip.hip")]
    )
    if not sources:
        return []

    arch = os.environ.get("PYTORCH_ROCM_ARCH", "gfx942")
    hip_flags = [f"--offload-arch={arch}", "-O3"]
    if rocm_root:
        hip_flags.append(f"--rocm-path={rocm_root}")
    if bitcode_dir:
        hip_flags.append(f"--rocm-device-lib-path={bitcode_dir}")

    lib_dirs = []
    if rocm_root and os.path.isdir(os.path.join(rocm_root, "lib")):
        lib_dirs.append(os.path.join(rocm_root, "lib"))

    sys_inc_flags = []
    for inc in extra_includes:
        sys_inc_flags.extend(["-isystem", inc])

    return [
        CUDAExtension(
            name="qwen4_rocm._C_hip",
            sources=sources,
            include_dirs=[str(csrc_dir / "include")],
            library_dirs=lib_dirs,
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20", *sys_inc_flags],
                "nvcc": [*hip_flags, *sys_inc_flags],
            },
        )
    ]


ext_modules = _build_extensions()
cmdclass = {}
if ext_modules:
    from torch.utils.cpp_extension import BuildExtension

    cmdclass["build_ext"] = BuildExtension

setup(
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
