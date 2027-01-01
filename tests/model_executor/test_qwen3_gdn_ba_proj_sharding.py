# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for ticket #17: Qwen3-Next/Qwen3.5 in_proj_ba TP sharding (#36242).

Qwen3-Next stores ``in_proj_ba`` as one fused, GQA-interleaved weight
``[b_g0, a_g0, b_g1, a_g1, ...]``; ``MergedColumnParallelLinear`` with two
output shards splits it at the midpoint and scrambles the layout across TP
ranks. Qwen3.5/Qwen3.6 checkpoints have separate ``in_proj_b``/``in_proj_a``
weights and must keep the two-shard layout. The projection is created through
an overridable ``create_ba_proj`` factory.
"""

import inspect
from types import SimpleNamespace

from vllm.model_executor.models import qwen3_5, qwen3_next


def _record_factory(monkeypatch):
    calls = []

    def factory(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(qwen3_next, "MergedColumnParallelLinear", factory)
    monkeypatch.setattr(qwen3_5, "MergedColumnParallelLinear", factory)
    return calls


def test_qwen3_next_ba_proj_uses_single_output_shard(monkeypatch):
    calls = _record_factory(monkeypatch)
    proj = qwen3_next.Qwen3NextGatedDeltaNet.create_ba_proj(
        object(),
        hidden_size=32,
        num_v_heads=4,
        quant_config=None,
        prefix="model.layers.0.linear_attn.in_proj_ba",
    )
    assert calls == [
        {
            "input_size": 32,
            "output_sizes": [8],
            "bias": False,
            "quant_config": None,
            "prefix": "model.layers.0.linear_attn.in_proj_ba",
        }
    ]
    assert proj.output_sizes == [8]


def test_qwen3_5_ba_proj_keeps_separate_b_and_a_shards(monkeypatch):
    calls = _record_factory(monkeypatch)
    assert (
        qwen3_5.Qwen3_5GatedDeltaNet.create_ba_proj
        is not qwen3_next.Qwen3NextGatedDeltaNet.create_ba_proj
    )
    proj = qwen3_5.Qwen3_5GatedDeltaNet.create_ba_proj(
        object(),
        hidden_size=32,
        num_v_heads=4,
        quant_config=None,
        prefix="model.layers.0.linear_attn.in_proj_ba",
    )
    assert calls == [
        {
            "input_size": 32,
            "output_sizes": [4, 4],
            "bias": False,
            "quant_config": None,
            "prefix": "model.layers.0.linear_attn.in_proj_ba",
        }
    ]
    assert proj.output_sizes == [4, 4]


def test_qwen3_next_init_builds_ba_proj_via_factory():
    # Qwen3NextGatedDeltaNet.__init__ must route in_proj_ba through the
    # create_ba_proj factory; otherwise the factory override has no effect.
    src = inspect.getsource(qwen3_next.Qwen3NextGatedDeltaNet.__init__)
    assert "self.in_proj_ba = self.create_ba_proj(" in src
    assert "self.in_proj_ba = MergedColumnParallelLinear(" not in src
