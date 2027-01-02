# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MRV1 PLE/ngram input state for Qwen4-style models (#41 Plan A).

Qwen4's PLE (per-layer embedding / n-gram embedding) layers consume two
per-step model kwargs besides the usual inputs:

* ``query_start_loc``: int32 ``[max_num_reqs + 1]`` — the full persistent
  buffer, with trailing entries padded to the last cumulative token count
  (zero-length trailing requests), matching upstream #62675.
* ``ngram_context``: int32 ``[max_num_reqs, ngram_size - 1]`` — for each
  active request row ``i < num_reqs``, the last ``ngram_size - 1``
  already-computed token ids ending at ``num_computed_tokens_cpu[i]``.
  Negative positions (the first tokens of a request), rows not in use
  (``>= num_reqs``), and prompt-embed rows are filled with ``eos_token_id``.

Both tensors are persistent fixed-shape/fixed-address buffers updated in
place each step so that CUDA graph capture/replay stays valid.

Model hook contract
-------------------
A model opts into PLE/ngram inputs by exposing a no-argument method::

    def get_ple_ngram_config(self) -> tuple[int, int] | None:
        \"\"\"Return ``(ngram_size, eos_token_id)`` or ``None`` if unused.\"\"\"

The runner detects this hook lazily (``CUDAGraphWrapper`` forwards model
attributes via ``__getattr__``). The hook decouples the runner from HF
config field names owned by the config-vendoring ticket (#40); the Qwen4
model port (#39) implements it.

This module is pure Python/numpy; it does not launch any CUDA/Triton kernel.
"""

from __future__ import annotations

import numbers
from collections.abc import Callable, Iterable
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch

from vllm.v1.utils import CpuGpuBuffer

MakeBuffer = Callable[..., CpuGpuBuffer]


@runtime_checkable
class PleNgramConfigProvider(Protocol):
    """Optional model hook for PLE/ngram input preparation."""

    def get_ple_ngram_config(self) -> tuple[int, int] | None: ...


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def validate_ngram_size(ngram_size: object) -> int:
    ngram_size = _validate_int(ngram_size, "ngram_size")
    if ngram_size < 2:
        raise ValueError(f"ngram_size must be an integer >= 2, got {ngram_size}")
    return ngram_size


def validate_eos_token_id(eos_token_id: object) -> int:
    return _validate_int(eos_token_id, "eos_token_id")


def validate_ple_ngram_config(config: object) -> tuple[int, int]:
    if not isinstance(config, (tuple, list)) or len(config) != 2:
        raise ValueError(
            "get_ple_ngram_config() must return (ngram_size, eos_token_id) "
            f"or None, got {config!r}"
        )
    ngram_size, eos_token_id = config
    return (
        validate_ngram_size(ngram_size),
        validate_eos_token_id(eos_token_id),
    )


def get_ple_ngram_config(model: object) -> tuple[int, int] | None:
    """Resolve the optional model PLE hook.

    Returns ``None`` when the model does not implement the hook or reports
    that PLE/ngram inputs are unused. Raises ``ValueError`` on a malformed
    return value.
    """
    hook = getattr(model, "get_ple_ngram_config", None)
    if hook is None or not callable(hook):
        return None
    config = hook()
    if config is None:
        return None
    return validate_ple_ngram_config(config)


def compute_ngram_context(
    *,
    num_reqs: int,
    max_num_reqs: int,
    ngram_context_len: int,
    num_computed_tokens_cpu: np.ndarray,
    token_ids_cpu: np.ndarray,
    eos_token_id: int,
    prompt_embed_rows: Iterable[int] = (),
) -> np.ndarray:
    """Build the per-request ngram context table (pure numpy).

    Row ``i < num_reqs`` holds the last ``ngram_context_len`` already
    computed token ids ending at ``num_computed_tokens_cpu[i]``. Positions
    before token 0, rows ``>= num_reqs``, and prompt-embed rows are filled
    with ``eos_token_id``.
    """
    if num_reqs < 0:
        raise ValueError(f"num_reqs must be non-negative, got {num_reqs}")
    if num_reqs > max_num_reqs:
        raise ValueError(f"num_reqs ({num_reqs}) exceeds max_num_reqs ({max_num_reqs})")
    if ngram_context_len < 1:
        raise ValueError(f"ngram_context_len must be >= 1, got {ngram_context_len}")

    context = np.full((max_num_reqs, ngram_context_len), eos_token_id, dtype=np.int32)
    computed = np.asarray(num_computed_tokens_cpu)
    token_ids = np.asarray(token_ids_cpu)
    embed_rows = set(prompt_embed_rows)
    for i in range(num_reqs):
        if i in embed_rows:
            continue
        end = int(computed[i])
        row = context[i]
        for j in range(ngram_context_len):
            pos = end - ngram_context_len + j
            if pos >= 0:
                row[j] = int(token_ids[i, pos])
    return context


class PleNgramState:
    """Persistent PLE/ngram ``ngram_context`` buffer for ``GPUModelRunner``."""

    def __init__(
        self,
        max_num_reqs: int,
        ngram_size: int,
        eos_token_id: int,
        make_buffer: MakeBuffer,
    ) -> None:
        max_num_reqs = _validate_int(max_num_reqs, "max_num_reqs")
        if max_num_reqs < 1:
            raise ValueError(
                f"max_num_reqs must be an integer >= 1, got {max_num_reqs}"
            )
        ngram_size = validate_ngram_size(ngram_size)
        eos_token_id = validate_eos_token_id(eos_token_id)

        self.max_num_reqs = max_num_reqs
        self.ngram_size = ngram_size
        self.ngram_context_len = ngram_size - 1
        self.eos_token_id = eos_token_id
        # Persistent pinned CPU/GPU buffers (graph-safe fixed shape/address).
        self.ngram_context = make_buffer(
            max_num_reqs, self.ngram_context_len, dtype=torch.int32
        )
        self.ngram_context.np.fill(eos_token_id)

    def fill_from_input_batch(self, input_batch: Any) -> None:
        """Fill ``ngram_context`` from the current input batch's token history."""
        context = compute_ngram_context(
            num_reqs=int(input_batch.num_reqs),
            max_num_reqs=self.max_num_reqs,
            ngram_context_len=self.ngram_context_len,
            num_computed_tokens_cpu=input_batch.num_computed_tokens_cpu,
            token_ids_cpu=input_batch.token_ids_cpu,
            eos_token_id=self.eos_token_id,
            prompt_embed_rows=getattr(input_batch, "req_prompt_embeds", None) or (),
        )
        self.ngram_context.np[...] = context

    def fill_dummy(self) -> None:
        """Fill ``ngram_context`` with ``eos_token_id`` for dummy/capture runs."""
        self.ngram_context.np.fill(self.eos_token_id)

    def copy_to_gpu(self) -> None:
        """Non-blocking H2D copy of the full persistent ``ngram_context`` buffer."""
        self.ngram_context.copy_to_gpu()
