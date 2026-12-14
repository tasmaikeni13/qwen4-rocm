"""Document-aware THD sequence packing for zero cross-document leakage."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class PackedTHDBatch:
    """Packed 1D sequence batch (``batch_size=1``) with strict document boundaries."""

    input_ids: torch.Tensor
    labels: torch.Tensor
    cu_seqlens: torch.Tensor
    seq_idx: torch.Tensor
    position_ids: torch.Tensor

    def to(self, device: str | torch.device) -> "PackedTHDBatch":
        return PackedTHDBatch(
            input_ids=self.input_ids.to(device),
            labels=self.labels.to(device),
            cu_seqlens=self.cu_seqlens.to(device),
            seq_idx=self.seq_idx.to(device),
            position_ids=self.position_ids.to(device),
        )


def pack_documents_thd(
    docs_input_ids: list[torch.Tensor | list[int]],
    docs_labels: list[torch.Tensor | list[int]] | None = None,
) -> PackedTHDBatch:
    """Concatenate variable-length documents into one packed THD batch.

    Produces:
    - ``cu_seqlens``: ``[0, len_0, len_0 + len_1, ...]`` (int32)
    - ``seq_idx``: ``[1, total_len]`` document ID per token (``0, 0, ..., 1, 1, ...``)
    - ``position_ids``: ``[3, 1, total_len]`` resetting to ``0`` at each document start
    - ``labels``: ``[1, total_len]`` (with ``-100`` on masked positions; note
      cross-document loss shifting is additionally masked in the model forward).
    """
    if not docs_input_ids:
        raise ValueError("Cannot pack empty document list.")

    id_tensors = [
        x if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=torch.long)
        for x in docs_input_ids
    ]
    if docs_labels is None:
        label_tensors = [t.clone() for t in id_tensors]
    else:
        label_tensors = [
            y if isinstance(y, torch.Tensor) else torch.tensor(y, dtype=torch.long)
            for y in docs_labels
        ]

    lengths = [int(t.numel()) for t in id_tensors]
    cu = [0]
    pos_parts = []
    seq_parts = []
    for doc_i, doc_len in enumerate(lengths):
        cu.append(cu[-1] + doc_len)
        pos_parts.append(torch.arange(doc_len, dtype=torch.long))
        seq_parts.append(torch.full((doc_len,), doc_i, dtype=torch.int32))

    flat_ids = torch.cat(id_tensors, dim=0).unsqueeze(0)
    flat_labels = torch.cat(label_tensors, dim=0).unsqueeze(0)
    pos_1d = torch.cat(pos_parts, dim=0)
    position_ids = pos_1d.view(1, 1, -1).expand(3, 1, -1).contiguous()
    cu_seqlens = torch.tensor(cu, dtype=torch.int32)
    seq_idx = torch.cat(seq_parts, dim=0).unsqueeze(0)

    return PackedTHDBatch(
        input_ids=flat_ids,
        labels=flat_labels,
        cu_seqlens=cu_seqlens,
        seq_idx=seq_idx,
        position_ids=position_ids,
    )
