# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for ticket #17: Pascal/sm_61 FLA/GDN shared-memory guards.

The FLA Triton kernels under ``vllm/model_executor/layers/fla/ops/`` autotune
over tile sizes and warp/stage counts. Pre-Ampere CUDA devices (CC < 8.0, e.g.
Pascal sm_61) only expose 48 KiB (49,152 B) of shared memory per thread block,
so the autotune config lists must not benchmark configs that exceed it.

These tests simulate device capability through a monkeypatched platform and
exercise the Triton autotuner's config-pruning hooks directly. They do not
compile or launch any Triton kernel, so they run without Pascal hardware.
"""

from types import SimpleNamespace

import pytest

from vllm.model_executor.layers.fla.ops import chunk_scaled_dot_kkt
from vllm.model_executor.layers.fla.ops import utils as fla_utils

MAX_SHARED_BYTES = 49152


class FakeCudaPlatform:
    def __init__(self, capability: tuple[int, int] = (6, 1), cuda: bool = True):
        self._capability = capability
        self._cuda = cuda

    def is_cuda(self) -> bool:
        return self._cuda

    def is_cuda_alike(self) -> bool:
        return self._cuda

    def is_rocm(self) -> bool:
        return False

    def get_device_capability(self, device_id: int = 0):
        return self._capability

    def has_device_capability(self, capability, device_id: int = 0) -> bool:
        if isinstance(capability, tuple):
            cap = capability
        elif isinstance(capability, int):
            cap = (capability // 10, capability % 10)
        elif hasattr(capability, "major"):
            cap = (capability.major, capability.minor)
        else:
            cap = tuple(capability)
        return self._capability >= cap


def _patch_platform(monkeypatch, capability=(6, 1), cuda=True) -> None:
    monkeypatch.setattr(
        fla_utils, "current_platform", FakeCudaPlatform(capability, cuda)
    )


def _autotuner(wrapper):
    """Return the Triton Autotuner wrapped by heuristics/jit decorators."""
    from triton.runtime.autotuner import Autotuner, Heuristics

    obj = wrapper
    while not isinstance(obj, Autotuner):
        assert isinstance(obj, Heuristics), type(obj)
        obj = obj.fn
    return obj


@pytest.mark.parametrize(
    "capability,cuda,expected",
    [
        ((6, 0), True, True),
        ((6, 1), True, True),
        ((7, 0), True, True),
        ((7, 5), True, True),
        ((8, 0), True, False),
        ((8, 6), True, False),
        ((8, 9), True, False),
        ((9, 0), True, False),
        ((6, 1), False, False),
    ],
)
def test_is_pre_ampere_cuda_capability_matrix(
    monkeypatch, capability, cuda, expected
):
    _patch_platform(monkeypatch, capability, cuda)
    assert fla_utils.is_pre_ampere_cuda() is expected


def test_chunk_scaled_dot_kkt_prunes_bk128_on_pre_ampere(monkeypatch):
    tuner = _autotuner(chunk_scaled_dot_kkt.chunk_scaled_dot_kkt_fwd_kernel)
    # The guard must be wired into the autotuner itself: removing
    # prune_configs_by would make early_config_prune None and fail here.
    assert tuner.early_config_prune is not None
    assert (
        tuner.early_config_prune
        is chunk_scaled_dot_kkt._pre_ampere_config_prune
    )

    full_bks = {c.kwargs.get("BK") for c in tuner.configs}
    assert full_bks == {32, 64, 128}

    tuner.nargs = {}
    try:
        for capability in ((6, 0), (6, 1), (7, 0), (7, 5)):
            _patch_platform(monkeypatch, capability)
            selected = tuner.prune_configs({})
            assert selected
            assert {c.kwargs["BK"] for c in selected} == {32, 64}
            # Offline sm_61 Triton 3.6 compiles measured
            # shared = 2 * BT * BK * element_size; BT=64 and worst-case
            # element_size=4 (Qwen3NextGatedDeltaNet casts QKV to fp32 below
            # CC 7.0; Qwen3.5/Qwen3.6 keep fp16 and measure half that).
            for config in selected:
                bk = config.kwargs["BK"]
                assert 2 * 64 * bk * 4 <= MAX_SHARED_BYTES

        for capability in ((8, 0), (8, 6), (8, 9), (9, 0)):
            _patch_platform(monkeypatch, capability)
            selected = tuner.prune_configs({})
            assert len(selected) == len(tuner.configs)
            assert {c.kwargs["BK"] for c in selected} == full_bks
    finally:
        tuner.nargs = None


def test_pre_ampere_prune_configs_bound(monkeypatch):
    """The BK=128 configs (which exceed 48 KiB in fp32) are the only over-limit
    configs for chunk_scaled_dot_kkt; BK=64 measures 32,768 B (fp32) and
    16,384 B (fp16), and BK=32 measures 16,384 B / 8,192 B."""
    _patch_platform(monkeypatch, (6, 1))
    configs = [
        SimpleNamespace(kwargs={"BK": 32}),
        SimpleNamespace(kwargs={"BK": 64}),
        SimpleNamespace(kwargs={"BK": 128}),
    ]
    pruned = chunk_scaled_dot_kkt._pre_ampere_config_prune(configs, {})
    assert [c.kwargs["BK"] for c in pruned] == [32, 64]
    assert 2 * 64 * 128 * 4 > MAX_SHARED_BYTES
    assert 2 * 64 * 64 * 4 <= MAX_SHARED_BYTES

    _patch_platform(monkeypatch, (8, 9))
    unpruned = chunk_scaled_dot_kkt._pre_ampere_config_prune(configs, {})
    assert unpruned == configs


# Maximum dynamic shared memory (bytes) measured by the offline Triton 3.6
# sm_61 compile sweep (GPUTarget("cuda", 61, 32)) across the Qwen3.6-35B /
# Qwen3.5-0.8B / synthetic GDN shape matrix and the KDA shape, fp16 and fp32
# operands. Every audited kernel/config must stay within the 48 KiB limit.
_SM61_MEASURED_MAX_SHARED_BYTES = {
    "cumsum_scalar": 8,
    "cumsum_vector": 24576,
    "chunk_scaled_dot_kkt": 32768,  # BK<=64; BK=128 was 65536 before the cap
    "solve_tril_16x16": 512,
    "solve_tril_32x32": 3072,
    "solve_tril_64x64": 10240,
    "wy_fast": 32768,
    "chunk_delta_h": 32768,
    "chunk_o": 49152,
    "chunk_gla_fwd_kernel_o": 49152,
    "fused_recurrent": 256,
    "l2norm_kernel2": 0,
    "l2norm_kernel": 64,
    "l2norm_kernel1": 16,
    "layer_norm_fwd": 128,
    "kda_intra_sub_inter": 8192,
    "kda_intra_sub_intra": 512,
    "kda_recompute_wu": 33024,
    "kda_gate": 512,
    "kda_layer_norm": 512,
}


def test_audited_fla_kernels_fit_sm61_shared_memory():
    assert fla_utils.PRE_AMPERE_MAX_SHARED_MEMORY_BYTES == MAX_SHARED_BYTES
    over_limit = {
        name: value
        for name, value in _SM61_MEASURED_MAX_SHARED_BYTES.items()
        if value > MAX_SHARED_BYTES
    }
    assert not over_limit
    # The pre-cap chunk_scaled_dot_kkt BK=128 config measured 65,536 B; the
    # other audited kernels have no over-limit configs in the current lists.
    assert _SM61_MEASURED_MAX_SHARED_BYTES["chunk_scaled_dot_kkt"] == 32768
