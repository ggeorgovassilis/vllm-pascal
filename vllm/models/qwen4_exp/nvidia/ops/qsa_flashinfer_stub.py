# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stub replacing upstream ``ops/qsa_flashinfer.py``.

Upstream uses FlashInfer's QToken-KvBlock-Sparse kernel for QSA prefill,
gated to the SM100 family. This fork does not port the FlashInfer QSA glue:
FlashInfer QSA is unavailable on Pascal/sm_61 (no FP8/FlashInfer fast paths),
so every probe reports unsupported and the workspace/entry points are inert.
Signatures match upstream so future ``qsa.py``/``qsa_metadata.py`` ports can
call this module unchanged.
"""

import torch

# Query rows per FlashInfer route, the best on Qwen3.8 prefill shapes.
GROUP_SIZE = 8


def is_flashinfer_qsa_supported(
    kv_dtype: torch.dtype,
    block_size: int,
    block_topk: int,
    head_dim: int,
    num_heads: int,
    num_kv_heads: int,
) -> bool:
    """Whether FlashInfer QSA can plan this geometry on this device.

    Always False: FlashInfer QSA is not ported and requires SM100 upstream
    (no FlashInfer/FP8 support on sm_61).
    """
    return False


def get_workspace_size(
    max_num_tokens: int,
    max_num_reqs: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    max_seq_len_kv: int,
    block_size: int,
    block_topk: int,
    kv_dtype: torch.dtype,
    device: torch.device,
) -> int:
    """Workspace bytes for the largest prefill; none without support."""
    return 0


def qsa_sparse_paged_prefill(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    num_decodes: int,
    seq_lens: torch.Tensor,
    block_indices: torch.Tensor,
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    qo_indptr: torch.Tensor,
    block_size: int,
    max_seq_len_kv: int,
    workspace_size: int,
    scale: float,
    output_gate: torch.Tensor,
    out: torch.Tensor,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> None:
    """Unavailable FlashInfer QSA prefill entry point (see module docstring)."""
    raise RuntimeError(
        "FlashInfer QSA prefill is not available in this build: the FlashInfer "
        "QSA kernels are excluded and unsupported on Pascal/sm_61 (no "
        "FlashInfer/FP8 support)."
    )


__all__ = [
    "GROUP_SIZE",
    "get_workspace_size",
    "is_flashinfer_qsa_supported",
    "qsa_sparse_paged_prefill",
]
