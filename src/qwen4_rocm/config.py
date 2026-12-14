"""Configuration dataclasses for Qwen4-35B-A3B and scaled-down proxy variants.

Every field defaults to the official Qwen/Qwen4-35B-A3B checkpoint values while
exposing clean knobs to alter layer cadence (GDN vs. QSA), Hyper-Connection
stream count, MoE expert counts/routing, QSA sparse budgets, Layer-2 Engram/PLE
table geometry and placement (host-offloaded or GPU-resident), vision depth,
and Multi-Token Prediction (MTP) steps.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Qwen4VisionConfig:
    """Configuration for the 27-layer Qwen4 native-resolution Vision Transformer."""

    depth: int = 27
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_heads: int = 16
    in_channels: int = 3
    patch_size: int = 16
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    out_hidden_size: int = 2048
    num_position_embeddings: int = 2304
    hidden_act: str = "gelu_pytorch_tanh"
    rope_theta: float = 10000.0
    initializer_range: float = 0.02

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"Vision hidden_size ({self.hidden_size}) must be divisible by num_heads ({self.num_heads})."
            )
        side = int(round(self.num_position_embeddings**0.5))
        if side * side != self.num_position_embeddings:
            raise ValueError(
                f"num_position_embeddings ({self.num_position_embeddings}) must be a square grid."
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads


@dataclass
class Qwen4TextConfig:
    """Configuration for the hybrid GDN + QSA + MoE + HC + Engram + MTP decoder."""

    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    full_attention_interval: int = 4
    layer_types: list[str] | None = None

    # Qwen Sparse Attention (QSA) main grouped-query attention + RoPE
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    attention_bias: bool = False
    attention_dropout: float = 0.0
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10000000.0
    mrope_interleaved: bool = True
    mrope_section: list[int] = field(default_factory=lambda: [11, 11, 10])

    # QSA compressed block MQA indexer
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4

    # Gated DeltaNet (GDN) linear attention
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    output_gate_type: str = "sigmoid"
    hidden_act: str = "silu"

    # Mixture-of-Experts (256 routed top-8 + 1 sigmoid-gated shared expert)
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True
    router_aux_loss_coef: float = 0.001

    # 4-stream rank-256 Hyper-Connection gated residuals
    hc_count: int = 4
    hc_lowrank: int = 256

    # Layer-2 Engram / Per-Layer N-gram Embedding (PLE)
    ple_layer_ids: list[int] = field(default_factory=lambda: [2])
    ple_embed_dim: int | None = None
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10000000
    make_ngram_vocab_size_divisible_by: int = 512
    split_ngram_parts: int = 128
    seed: int = 1234
    ple_offload_to_host: bool = False

    # Multi-Token Prediction (MTP)
    num_mtp_layers: int = 1
    mtp_layer_types: list[str] | None = None
    mtp_loss_coef: float = 0.1

    # Norms, tokens, and context window
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    bos_token_id: int = 248044
    eos_token_id: int | list[int] = 248044
    pad_token_id: int | None = None
    max_position_embeddings: int = 1048576
    tie_word_embeddings: bool = False

    def __post_init__(self) -> None:
        # Normalize HF's "full_attention" label into "indexed_attention" so QSA layers
        # follow one canonical layer-type string everywhere in this codebase.
        if self.layer_types is None:
            self.layer_types = [
                "linear_attention" if (i + 1) % self.full_attention_interval else "indexed_attention"
                for i in range(self.num_hidden_layers)
            ]
        else:
            self.layer_types = [
                "indexed_attention" if lt == "full_attention" else lt for lt in self.layer_types
            ]
            if len(self.layer_types) != self.num_hidden_layers:
                raise ValueError(
                    f"len(layer_types)={len(self.layer_types)} does not match num_hidden_layers={self.num_hidden_layers}."
                )

        if self.mtp_layer_types is None:
            self.mtp_layer_types = ["indexed_attention"] * self.num_mtp_layers
        else:
            self.mtp_layer_types = [
                "indexed_attention" if lt == "full_attention" else lt for lt in self.mtp_layer_types
            ]

        self.ple_layer_ids = sorted(set(self.ple_layer_ids or []))
        if self.ple_embed_dim is None:
            self.ple_embed_dim = self.hidden_size

        self.validate()

    def validate(self) -> None:
        if self.hc_count <= 1:
            raise ValueError(f"Hyper-Connections require hc_count > 1, got {self.hc_count}.")
        if self.indexer_kv_heads != 1:
            raise ValueError(f"QSA indexer requires indexer_kv_heads=1, got {self.indexer_kv_heads}.")
        if self.indexer_budget % self.indexer_compress_ratio != 0:
            raise ValueError(
                f"indexer_budget ({self.indexer_budget}) must divide cleanly by "
                f"indexer_compress_ratio ({self.indexer_compress_ratio})."
            )
        if self.rotary_dim > self.indexer_head_dim:
            raise ValueError(
                f"rotary_dim ({self.rotary_dim}) cannot exceed indexer_head_dim ({self.indexer_head_dim})."
            )
        if sum(self.mrope_section) * 2 != self.rotary_dim:
            raise ValueError(
                f"2 * sum(mrope_section) ({2 * sum(self.mrope_section)}) must equal rotary_dim ({self.rotary_dim})."
            )
        if self.linear_num_value_heads % self.linear_num_key_heads != 0:
            raise ValueError("linear_num_value_heads must be a multiple of linear_num_key_heads.")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be a multiple of num_key_value_heads.")
        for layer_id in self.ple_layer_ids:
            if not (1 <= layer_id <= self.num_hidden_layers):
                raise ValueError(f"1-indexed PLE layer id {layer_id} out of range [1, {self.num_hidden_layers}].")
            if self.layer_types[layer_id - 1] != "linear_attention":
                raise ValueError(f"PLE layer {layer_id} must sit on a linear_attention layer.")
        if self.ple_layer_ids:
            ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
            if self.ple_embed_dim % ngram_heads != 0:
                raise ValueError(
                    f"ple_embed_dim ({self.ple_embed_dim}) must be divisible by ngram_heads ({ngram_heads})."
                )

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def canonical_eos_token_id(self) -> int:
        return self.eos_token_id[0] if isinstance(self.eos_token_id, list) else int(self.eos_token_id)

    @property
    def num_ngram_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram


@dataclass
class Qwen4Config:
    """Top-level multimodal Qwen4 configuration."""

    text_config: Qwen4TextConfig = field(default_factory=Qwen4TextConfig)
    vision_config: Qwen4VisionConfig = field(default_factory=Qwen4VisionConfig)
    image_token_id: int = 248056
    video_token_id: int = 248057
    vision_start_token_id: int = 248053
    vision_end_token_id: int = 248054
    language_model_only: bool = False
    tie_word_embeddings: bool = False
    architectures: list[str] = field(default_factory=lambda: ["Qwen4MoeForConditionalGeneration"])

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Qwen4Config":
        """Construct a Qwen4Config from a checkpoint or custom recipe JSON dict."""
        text_raw = dict(data.get("text_config", data))
        # Map nested HF rope_parameters / mtp dicts onto flat dataclass attributes.
        rope = text_raw.pop("rope_parameters", None) or {}
        if "rope_theta" in rope and "rope_theta" not in text_raw:
            text_raw["rope_theta"] = rope["rope_theta"]
        if "partial_rotary_factor" in rope and "partial_rotary_factor" not in text_raw:
            text_raw["partial_rotary_factor"] = rope["partial_rotary_factor"]
        if "mrope_interleaved" in rope and "mrope_interleaved" not in text_raw:
            text_raw["mrope_interleaved"] = rope["mrope_interleaved"]
        if "mrope_section" in rope and "mrope_section" not in text_raw:
            text_raw["mrope_section"] = rope["mrope_section"]

        if "mtp_num_hidden_layers" in text_raw and "num_mtp_layers" not in text_raw:
            text_raw["num_mtp_layers"] = text_raw.pop("mtp_num_hidden_layers")
        mtp_dict = text_raw.pop("mtp", None) or {}
        if "num_hidden_layers" in mtp_dict and "num_mtp_layers" not in text_raw:
            text_raw["num_mtp_layers"] = mtp_dict["num_hidden_layers"]
        if "layer_types" in mtp_dict and "mtp_layer_types" not in text_raw:
            text_raw["mtp_layer_types"] = mtp_dict["layer_types"]

        valid_text_keys = {f.name for f in Qwen4TextConfig.__dataclass_fields__.values()}
        filtered_text = {k: v for k, v in text_raw.items() if k in valid_text_keys}
        text_cfg = Qwen4TextConfig(**filtered_text)

        vis_raw = dict(data.get("vision_config") or {})
        vis_rope = vis_raw.pop("rope_parameters", None) or {}
        if "rope_theta" in vis_rope and "rope_theta" not in vis_raw:
            vis_raw["rope_theta"] = vis_rope["rope_theta"]
        if "out_hidden_size" not in vis_raw:
            vis_raw["out_hidden_size"] = text_cfg.hidden_size
        valid_vis_keys = {f.name for f in Qwen4VisionConfig.__dataclass_fields__.values()}
        filtered_vis = {k: v for k, v in vis_raw.items() if k in valid_vis_keys}
        vis_cfg = Qwen4VisionConfig(**filtered_vis)

        return cls(
            text_config=text_cfg,
            vision_config=vis_cfg,
            image_token_id=data.get("image_token_id", 248056),
            video_token_id=data.get("video_token_id", 248057),
            vision_start_token_id=data.get("vision_start_token_id", 248053),
            vision_end_token_id=data.get("vision_end_token_id", 248054),
            language_model_only=data.get("language_model_only", False),
            tie_word_embeddings=data.get("tie_word_embeddings", text_cfg.tie_word_embeddings),
        )

    @classmethod
    def from_pretrained(cls, model_dir_or_repo: str | Path, **overrides: Any) -> "Qwen4Config":
        """Load config from a local checkpoint directory, JSON file, or Hugging Face repo."""
        path = Path(model_dir_or_repo)
        if path.is_file():
            data = json.loads(path.read_text())
        elif (path / "config.json").is_file():
            data = json.loads((path / "config.json").read_text())
        else:
            from huggingface_hub import hf_hub_download

            cfg_file = hf_hub_download(str(model_dir_or_repo), "config.json")
            data = json.loads(Path(cfg_file).read_text())

        for key, val in overrides.items():
            if key in Qwen4TextConfig.__dataclass_fields__:
                data.setdefault("text_config", {})[key] = val
            elif key in Qwen4VisionConfig.__dataclass_fields__:
                data.setdefault("vision_config", {})[key] = val
            else:
                data[key] = val
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
