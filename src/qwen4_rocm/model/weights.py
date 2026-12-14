"""Safetensors weight loader for official BF16 and FP8 Qwen4 checkpoints.

Handles:
- Direct loading of 128-shard Layer-2 Engram/PLE tables directly into CPU host
  storage (when ``ple_offload_to_host=True``) or GPU nn.Embedding without
  duplicating 41 GB temporary buffers.
- Loading 3D BF16 expert tensors (``experts.gate_up_proj``, ``experts.down_proj``)
  and assembling per-expert FP8 tensors (``experts.{e}.{gate,up,down}_proj.weight``
  plus ``weight_scale_inv``) via block-128x128 dequantization on GPU.
- Loading the 1-layer Hyper-Connection MTP head (``mtp.*``) cleanly.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

from ..config import Qwen4Config
from ..ops.quant_ops import dequantize_fp8_block
from .qwen4 import Qwen4ForConditionalGeneration

_SHARD_RE = re.compile(r"^(.*\.ple\.ple_embedding\.ngram_embedding)\.shard_(\d+)\.weight$")
_FP8_EXPERT_RE = re.compile(
    r"^(.+\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$"
)


def resolve_snapshot_dir(model_dir_or_repo: str | Path) -> Path:
    path = Path(model_dir_or_repo)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(str(model_dir_or_repo)))


def load_qwen4_weights(
    model_dir_or_repo: str | Path,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    offload_engram_to_host: bool = True,
    load_mtp: bool = True,
    load_vision: bool = True,
    verbose: bool = True,
) -> Qwen4ForConditionalGeneration:
    """Instantiate ``Qwen4ForConditionalGeneration`` and stream checkpoint shards cleanly."""
    snap_dir = resolve_snapshot_dir(model_dir_or_repo)
    raw_cfg = json.loads((snap_dir / "config.json").read_text())
    quant_cfg = raw_cfg.get("quantization_config") or {}
    is_fp8 = quant_cfg.get("quant_method") == "fp8"
    block_size = tuple(quant_cfg.get("weight_block_size") or (128, 128))

    overrides = {"ple_offload_to_host": offload_engram_to_host}
    if not load_vision:
        overrides["language_model_only"] = True
    if not load_mtp:
        overrides["num_mtp_layers"] = 0
    cfg = Qwen4Config.from_pretrained(snap_dir, **overrides)

    # Construct parameters on meta first so loading 35B weights never double-allocates RAM/VRAM
    with torch.device("meta"):
        model = Qwen4ForConditionalGeneration(cfg)

    # Materialize model buffers and empty non-offloaded GPU parameters directly on target device
    model = _materialize_empty_model(model, cfg, device=device, dtype=dtype)

    index_file = snap_dir / "model.safetensors.index.json"
    if index_file.is_file():
        weight_map = json.loads(index_file.read_text())["weight_map"]
        shard_to_keys: dict[str, list[str]] = defaultdict(list)
        for key, shard in weight_map.items():
            shard_to_keys[shard].append(key)
    else:
        single = "model.safetensors"
        with safe_open(snap_dir / single, framework="pt", device="cpu") as f:
            shard_to_keys = {single: list(f.keys())}

    param_dict = dict(model.named_parameters())
    buffer_dict = dict(model.named_buffers())
    loaded_params: set[str] = set()

    # Pre-compute cumulative row offsets for the 128 Engram shards (and any global FP8 scale)
    ngram_shard_shapes: dict[int, int] = {}
    ngram_scales: dict[str, torch.Tensor] = {}
    ngram_target_key = None
    for shard, keys in shard_to_keys.items():
        shard_ngram_keys = [k for k in keys if _SHARD_RE.match(k)]
        shard_scale_keys = [k for k in keys if k.endswith(".ngram_embedding.weight_scale")]
        if not shard_ngram_keys and not shard_scale_keys:
            continue
        with safe_open(snap_dir / shard, framework="pt", device="cpu") as f:
            for k in shard_ngram_keys:
                m = _SHARD_RE.match(k)
                ngram_target_key = m.group(1)
                ngram_shard_shapes[int(m.group(2))] = f.get_slice(k).get_shape()[0]
            for k in shard_scale_keys:
                mod_prefix = k[: -len(".weight_scale")]
                ngram_scales[mod_prefix] = f.get_tensor(k).to(torch.float32)

    ngram_offsets: dict[int, int] = {}
    running_row = 0
    for shard_idx in sorted(ngram_shard_shapes):
        ngram_offsets[shard_idx] = running_row
        running_row += ngram_shard_shapes[shard_idx]

    # Track FP8 expert and regular scale pairs across shards
    fp8_scales: dict[str, torch.Tensor] = {}
    fp8_weights: dict[str, torch.Tensor] = {}
    expert_staging: dict[tuple[str, int], dict[str, torch.Tensor]] = defaultdict(dict)

    target_dev = torch.device(device)

    for shard_idx_num, (shard_name, keys) in enumerate(sorted(shard_to_keys.items()), start=1):
        if verbose and shard_idx_num % 8 == 1:
            print(f"[weights] streaming shard {shard_idx_num}/{len(shard_to_keys)}: {shard_name}")
        with safe_open(snap_dir / shard_name, framework="pt", device="cpu") as f:
            for key in keys:
                if not load_vision and key.startswith("model.visual."):
                    continue
                if not load_mtp and key.startswith("mtp."):
                    continue

                # 1. Sharded Layer-2 Engram weight -> copy directly into host or GPU slice
                m_shard = _SHARD_RE.match(key)
                if m_shard:
                    mod_prefix, s_idx = m_shard.group(1), int(m_shard.group(2))
                    tensor = f.get_tensor(key)
                    scale = ngram_scales.get(mod_prefix)
                    row_start = ngram_offsets[s_idx]
                    row_end = row_start + tensor.shape[0]
                    if offload_engram_to_host:
                        buf = buffer_dict[f"{mod_prefix.replace('.ple_embedding.ngram_embedding', '.ple_embedding')}.ngram_embedding_host"]
                        if scale is not None:
                            buf[row_start:row_end].copy_((tensor.to(torch.float32) * scale).to(dtype=buf.dtype))
                        else:
                            buf[row_start:row_end].copy_(tensor.to(dtype=buf.dtype))
                    else:
                        param = param_dict[f"{mod_prefix}.weight"]
                        if scale is not None:
                            t_dev = tensor.to(device=target_dev, dtype=torch.float32) * scale.to(target_dev)
                            param.data[row_start:row_end].copy_(t_dev.to(dtype=param.dtype))
                        else:
                            param.data[row_start:row_end].copy_(tensor.to(device=target_dev, dtype=param.dtype))
                    loaded_params.add(f"{mod_prefix}.weight")
                    continue

                # 2. Per-expert FP8 checkpoint weights + scales
                m_exp = _FP8_EXPERT_RE.match(key)
                if is_fp8 and m_exp:
                    exp_prefix, exp_id_str, proj_kind, tensor_kind = m_exp.groups()
                    exp_id = int(exp_id_str)
                    expert_staging[(exp_prefix, exp_id)][f"{proj_kind}.{tensor_kind}"] = f.get_tensor(key)
                    st = expert_staging[(exp_prefix, exp_id)]
                    if "gate_proj.weight" in st and "gate_proj.weight_scale_inv" in st:
                        g_w = dequantize_fp8_block(
                            st.pop("gate_proj.weight").to(target_dev),
                            st.pop("gate_proj.weight_scale_inv").to(target_dev),
                            block_size=block_size,
                            out_dtype=dtype,
                        )
                        param_dict[f"{exp_prefix}.gate_up_proj"].data[exp_id, : g_w.shape[0]].copy_(g_w)
                        loaded_params.add(f"{exp_prefix}.gate_up_proj")
                    if "up_proj.weight" in st and "up_proj.weight_scale_inv" in st:
                        u_w = dequantize_fp8_block(
                            st.pop("up_proj.weight").to(target_dev),
                            st.pop("up_proj.weight_scale_inv").to(target_dev),
                            block_size=block_size,
                            out_dtype=dtype,
                        )
                        param_dict[f"{exp_prefix}.gate_up_proj"].data[exp_id, u_w.shape[0] :].copy_(u_w)
                        loaded_params.add(f"{exp_prefix}.gate_up_proj")
                    if "down_proj.weight" in st and "down_proj.weight_scale_inv" in st:
                        d_w = dequantize_fp8_block(
                            st.pop("down_proj.weight").to(target_dev),
                            st.pop("down_proj.weight_scale_inv").to(target_dev),
                            block_size=block_size,
                            out_dtype=dtype,
                        )
                        param_dict[f"{exp_prefix}.down_proj"].data[exp_id].copy_(d_w)
                        loaded_params.add(f"{exp_prefix}.down_proj")
                    if not st:
                        expert_staging.pop((exp_prefix, exp_id), None)
                    continue

                # 3. Non-expert FP8 quantized linear layers
                if is_fp8 and key.endswith(".weight_scale_inv"):
                    base = key[: -len("_scale_inv")]
                    if base in fp8_weights:
                        w = dequantize_fp8_block(
                            fp8_weights.pop(base).to(target_dev),
                            f.get_tensor(key).to(target_dev),
                            block_size=block_size,
                            out_dtype=dtype,
                        )
                        param_dict[base].data.copy_(w)
                        loaded_params.add(base)
                    else:
                        fp8_scales[base] = f.get_tensor(key)
                    continue

                tensor = f.get_tensor(key)
                if is_fp8 and tensor.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
                    if key in fp8_scales:
                        w = dequantize_fp8_block(
                            tensor.to(target_dev),
                            fp8_scales.pop(key).to(target_dev),
                            block_size=block_size,
                            out_dtype=dtype,
                        )
                        param_dict[key].data.copy_(w)
                        loaded_params.add(key)
                    else:
                        fp8_weights[key] = tensor
                    continue

                # 4. Standard parameter or buffer
                if key in param_dict:
                    param_dict[key].data.copy_(tensor.to(device=target_dev, dtype=param_dict[key].dtype))
                    loaded_params.add(key)
                elif key in buffer_dict:
                    buf = buffer_dict[key]
                    buf.data.copy_(tensor.to(device=buf.device, dtype=buf.dtype))

    missing = [k for k in param_dict if k not in loaded_params]
    if missing:
        raise RuntimeError(f"Checkpoint load missed {len(missing)} parameters, e.g. {missing[:8]}")
    if verbose:
        print(f"[weights] loaded {len(loaded_params)} tensors cleanly onto {target_dev} (host_engram={offload_engram_to_host})")
    return model


def _materialize_empty_model(
    model: Qwen4ForConditionalGeneration,
    cfg: Qwen4Config,
    device: str | torch.device,
    dtype: torch.dtype,
) -> Qwen4ForConditionalGeneration:
    """Allocate GPU parameters/buffers while keeping host Engram tables on CPU."""
    target_dev = torch.device(device)
    for mod in model.modules():
        for pname, param in list(mod._parameters.items()):
            if param is None:
                continue
            mod._parameters[pname] = torch.nn.Parameter(
                torch.empty(param.shape, dtype=dtype, device=target_dev),
                requires_grad=param.requires_grad,
            )
        for bname, buf in list(mod._buffers.items()):
            if buf is None:
                continue
            if bname == "ngram_embedding_host":
                mod._buffers[bname] = torch.empty(buf.shape, dtype=torch.bfloat16, device="cpu")
            else:
                # Recompute non-persistent rotary/hash buffers cleanly after allocation
                mod._buffers[bname] = torch.empty(buf.shape, dtype=buf.dtype, device=target_dev)

    # Re-initialize deterministic rotary inv_freq and prime hash lookup tables
    from .rope import Qwen4TextRotaryEmbedding, Qwen4VisionRotaryEmbedding

    for mod in model.modules():
        if isinstance(mod, Qwen4TextRotaryEmbedding):
            # Compute pow() on CPU in fp32 to match HF's reference inverse-frequency buffer bit-for-bit
            inv = 1.0 / (
                mod.config.rope_theta
                ** (torch.arange(0, mod.rotary_dim, 2, dtype=torch.float32) / mod.rotary_dim)
            )
            mod.inv_freq.copy_(inv.to(target_dev))
        elif isinstance(mod, Qwen4VisionRotaryEmbedding):
            spatial_dim = mod.inv_freq.numel() * 2
            inv = 1.0 / (
                mod.rope_theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim)
            )
            mod.inv_freq.copy_(inv.to(target_dev))

    from .engram import NGramEmbedding, build_layer_multipliers

    for mod in model.modules():
        if isinstance(mod, NGramEmbedding):
            mod.layer_multipliers.copy_(
                build_layer_multipliers(mod.unigram_vocab_size, mod.ngram_size, mod.ple_layer_index, mod.seed).to(target_dev)
            )
            mod.ngram_heads_vocab_sizes.copy_(torch.tensor(mod.head_vocab_sizes, dtype=torch.long, device=target_dev))
            mod.ngram_heads_offsets.copy_(torch.tensor(mod.head_offsets, dtype=torch.long, device=target_dev))

    if cfg.tie_word_embeddings:
        model.lm_head.weight = model.model.language_model.embed_tokens.weight

    return model
