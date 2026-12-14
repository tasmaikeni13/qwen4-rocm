"""Official Qwen4 multimodal preprocessing, chat template, and reasoning controls."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer


class Qwen4ProcessorWrapper:
    """Thin ergonomic wrapper over the official Qwen4 Python-rendered processor.

    Preserves Qwen4's segment-based anti-injection chat encoding, supports
    ``reasoning_effort`` (``"xhigh"``, ``"high"``, ``"low"``, ``"off"``) and
    ``preserve_thinking``, and handles dynamic-resolution image batches.
    """

    def __init__(
        self,
        model_dir_or_repo: str | Path = "Qwen/Qwen4-35B-A3B",
        *,
        shortest_edge: int = 65536,
        longest_edge: int = 16777216,
    ) -> None:
        self.model_id = str(model_dir_or_repo)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        self.processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
        if hasattr(self.processor, "image_processor") and self.processor.image_processor is not None:
            self.processor.image_processor.size = {
                "shortest_edge": shortest_edge,
                "longest_edge": longest_edge,
            }

    def prepare_inputs(
        self,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        reasoning_effort: str = "high",
        preserve_thinking: bool = True,
        enable_thinking: bool | None = None,
        device: str | torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        """Render chat messages + images into model-ready tensors."""
        kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": add_generation_prompt,
            "return_dict": True,
            "return_tensors": "pt",
            "reasoning_effort": reasoning_effort,
            "preserve_thinking": preserve_thinking,
        }
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        batch = self.processor.apply_chat_template(messages, **kwargs)
        out = {k: v for k, v in batch.items() if isinstance(v, torch.Tensor)}
        if device is not None:
            out = {k: v.to(device) for k, v in out.items()}
        return out

    def prepare_vqa_training_sample(
        self,
        image: Image.Image,
        question: str,
        answer: str,
        *,
        max_length: int = 1536,
        reasoning_effort: str = "off",
    ) -> dict[str, torch.Tensor] | None:
        """Tokenize a single image-question-answer turn with exact assistant-only labels.

        Returns ``None`` if truncating to ``max_length`` would cut into image tokens.
        """
        prompt_msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question.strip()},
                ],
            }
        ]
        full_msgs = prompt_msgs + [
            {"role": "assistant", "content": answer.strip(), "reasoning_content": ""}
        ]

        prompt_batch = self.prepare_inputs(
            prompt_msgs,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
        full_batch = self.prepare_inputs(
            full_msgs,
            add_generation_prompt=False,
            reasoning_effort=reasoning_effort,
        )
        input_ids = full_batch["input_ids"][0]
        if input_ids.numel() > max_length:
            # Never truncate away image placeholder tokens
            prompt_len = int(prompt_batch["input_ids"].shape[1])
            if prompt_len >= max_length:
                return None
            input_ids = input_ids[:max_length]
            full_batch["input_ids"] = input_ids.unsqueeze(0)
            full_batch["attention_mask"] = full_batch["attention_mask"][:, :max_length]
            if "mm_token_type_ids" in full_batch:
                full_batch["mm_token_type_ids"] = full_batch["mm_token_type_ids"][:, :max_length]

        labels = full_batch["input_ids"].clone()
        prompt_len = int(prompt_batch["input_ids"].shape[1])
        labels[:, :prompt_len] = -100
        full_batch["labels"] = labels
        return full_batch

    def decode(self, token_ids: torch.Tensor | list[int], skip_special_tokens: bool = True) -> str:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)
