# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for ticket #17: GDN prefill autotune config pruning (#74616).

On a cold Triton autotune cache, spilling GDN prefill autotune configs inflate
the CUDA stack-size reservation and shrink the profiled KV cache. The CUDA-only
prune rules drop those configs before benchmarking. These tests simulate the
platform and exercise the pruning hooks directly without compiling kernels.
"""

from types import SimpleNamespace

import pytest

from vllm.model_executor.layers.fla.ops import chunk_delta_h, chunk_o


class FakePlatform:
    def __init__(self, cuda: bool = True):
        self._cuda = cuda

    def is_cuda(self) -> bool:
        return self._cuda


def _autotuner(wrapper):
    """Return the Triton Autotuner wrapped by heuristics/jit decorators."""
    from triton.runtime.autotuner import Autotuner, Heuristics

    obj = wrapper
    while not isinstance(obj, Autotuner):
        assert isinstance(obj, Heuristics), type(obj)
        obj = obj.fn
    return obj


def _cfg(**kwargs):
    num_warps = kwargs.pop("num_warps", 4)
    return SimpleNamespace(kwargs=kwargs, num_warps=num_warps)


@pytest.fixture
def patch_platform(monkeypatch):
    def _patch(cuda: bool):
        monkeypatch.setattr(chunk_delta_h, "current_platform", FakePlatform(cuda))
        monkeypatch.setattr(chunk_o, "current_platform", FakePlatform(cuda))

    return _patch


def test_chunk_delta_h_prunes_bv64_two_warp_for_k_gt_64(patch_platform):
    tuner = _autotuner(chunk_delta_h.chunk_gated_delta_rule_fwd_kernel_h_blockdim64)
    # The guard must be wired into the autotuner itself.
    assert tuner.early_config_prune is chunk_delta_h._prune_configs

    full_configs = tuner.configs
    assert len(full_configs) == 12  # BV [32, 64] x num_warps [2, 4] x stages [2, 3, 4]
    assert {(c.kwargs["BV"], c.num_warps) for c in full_configs} == {
        (32, 2),
        (32, 4),
        (64, 2),
        (64, 4),
    }

    patch_platform(True)
    tuner.nargs = {}
    try:
        for k in (128, 256):
            kept = tuner.prune_configs({"K": k})
            # Exactly the 3 BV=64, num_warps=2 (stages 2/3/4) configs are dropped.
            assert len(kept) == 9
            assert {(c.kwargs["BV"], c.num_warps) for c in kept} == {
                (32, 2),
                (32, 4),
                (64, 4),
            }
            assert not any(
                c.num_warps == 2 and c.kwargs["BV"] == 64 for c in kept
            )

        # K <= 64 is never pruned, and K passed as a named (positional) arg
        # works the same as a keyword arg.
        assert len(tuner.prune_configs({"K": 64})) == 12
        assert len(tuner.prune_configs({"K": 32})) == 12
        tuner.nargs = {"K": 128}
        assert len(tuner.prune_configs({})) == 9
        tuner.nargs = {}

        # Non-CUDA platforms are untouched.
        patch_platform(False)
        for k in (64, 128, 256):
            assert len(tuner.prune_configs({"K": k})) == 12
    finally:
        tuner.nargs = None


def test_chunk_o_prunes_two_warp_bk128_bv128_on_cuda(patch_platform):
    tuner = _autotuner(chunk_o.chunk_fwd_kernel_o)
    assert tuner.early_config_prune is chunk_o._prune_configs

    configs = [
        _cfg(BK=128, BV=128, num_warps=2),
        _cfg(BK=128, BV=128, num_warps=4),
        _cfg(BK=128, BV=64, num_warps=2),
        _cfg(BK=64, BV=128, num_warps=2),
        _cfg(BK=64, BV=64, num_warps=2),
        _cfg(BK=32, BV=32, num_warps=8),
    ]

    patch_platform(True)
    kept = tuner.early_config_prune(configs, {})
    assert kept == configs[1:]
    assert (128, 128, 2) not in [
        (c.kwargs["BK"], c.kwargs["BV"], c.num_warps) for c in kept
    ]
    # No K condition: the rule only depends on BK/BV/num_warps.
    assert tuner.early_config_prune(configs, {}, K=32) == configs[1:]

    patch_platform(False)
    assert tuner.early_config_prune(configs, {}) == configs

    # On sm_61 BKV_LIST is [32, 64], so the rule is a no-op there.
    patch_platform(True)
    tuner.nargs = {}
    try:
        assert len(tuner.prune_configs({"K": 128})) == len(tuner.configs)
    finally:
        tuner.nargs = None
