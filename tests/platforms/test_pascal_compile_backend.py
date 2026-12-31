# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for the Pascal/sm_61 simple-compile backend fallback.

PyTorch's inductor backend lowers kernels through Triton, whose GPU compiler
rejects compute capability < 7.0 with ``GPUTooOldForTriton``. vLLM's
standalone ``@torch.compile`` helpers (e.g. ``get_masked_input_and_mask`` under
tensor parallelism) still invoke inductor even when ``enforce_eager`` disables
model compilation, so pre-Volta CUDA platforms must use the eager backend.
"""

import pytest

from vllm.platforms.cuda import CudaPlatformBase
from vllm.platforms.interface import DeviceCapability


def _patch_capability(monkeypatch, capability):
    def fake_get_device_capability(cls, device_id: int = 0):
        if capability is None:
            return None
        return DeviceCapability(*capability)

    monkeypatch.setattr(
        CudaPlatformBase,
        "get_device_capability",
        classmethod(fake_get_device_capability),
    )


@pytest.mark.parametrize(
    "capability,expected",
    [
        ((6, 1), "eager"),  # Pascal P104-100 / P40
        ((6, 0), "eager"),  # Pascal P100
        ((7, 0), "inductor"),  # Volta
        ((7, 5), "inductor"),  # Turing
        ((8, 0), "inductor"),  # Ampere
        ((8, 9), "inductor"),  # Ada
        (None, "inductor"),  # capability unknown: keep default
    ],
)
def test_simple_compile_backend_avoids_inductor_pre_volta(
    monkeypatch, capability, expected
):
    _patch_capability(monkeypatch, capability)
    platform = CudaPlatformBase()
    assert platform.simple_compile_backend == expected
    assert CudaPlatformBase.get_compile_backend() == expected
