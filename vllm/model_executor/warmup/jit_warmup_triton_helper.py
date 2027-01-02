# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Partial fork stub of upstream `jit_warmup_triton_helper.py`.

Upstream (`vllm-project/vllm#47451`) adds a Triton JIT warmup dispatcher that
compiles kernels without running them. This fork does not port the
kernel-warmup/dispatcher machinery: with `--enforce-eager` no warmup runs are
required. Only the compile-only tensor metadata class `TritonWarmupTensor`
is provided, ported from upstream so retained model code can describe launch
arguments to the warmup machinery.
"""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class TritonWarmupTensor:
    """Compile-only tensor metadata used by Triton warmup.

    `strides=None` represents compact row-major storage. Pass explicit strides
    whenever the runtime tensor can be padded, transposed, or otherwise strided.

    `ptr_range_bytes` is the byte size of the storage behind the runtime
    tensor (its `untyped_storage()`, not the view), most easily derived with
    `triton_ptr_range`. With buffer ops enabled, Triton's ROCm backend gives
    pointers into storage of at most 2 GB a `tt.pointer_range = 32`
    specialization (32-bit buffer offsets), which is part of the compile key.
    The default 0 assumes such a small storage; set it above 2 GB for tensors
    that view a larger pool, such as a KV cache layer, or warmup compiles a
    variant the runtime never uses. CUDA ignores it.
    """

    dtype: Any
    aligned: bool = True
    shape: tuple[int, ...] = (1,)
    strides: tuple[int, ...] | None = None
    init: Any = 0
    ptr_range_bytes: int = 0

    def data_ptr(self) -> int:
        return 0 if self.aligned else 1

    def ptr_range(self) -> int:
        # Read by Triton's ROCm backend in place of untyped_storage().size().
        return self.ptr_range_bytes

    @property
    def device(self) -> Any:
        import torch

        from vllm.platforms import current_platform

        return torch.device(current_platform.device_type)

    def stride(self, dim: int | None = None) -> int | tuple[int, ...]:
        if self.strides is None:
            strides: list[int] = []
            stride = 1
            for size in reversed(self.shape):
                strides.append(stride)
                stride *= size
            result = tuple(reversed(strides))
        else:
            result = self.strides
        return result if dim is None else result[dim]
