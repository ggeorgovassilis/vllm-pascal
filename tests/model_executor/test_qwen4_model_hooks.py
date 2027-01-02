# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the Qwen4 fork-side model hooks (M19/M21/M22/M23 of #54).

Covers ``Qwen3NextAttention._project_qkv_gate`` + the new ``reduce_results`` and
``mrope_positions_factor`` constructor parameters, the
``qwen3_vl.mrope_positions_factor`` helper, the ``mrope_positions_factor``
plumbing through ``get_rope``/``MRotaryEmbedding`` and the
``triton_mrope(..., is_neox_style)`` API used by the future QSA code.
"""

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.rotary_embedding import mrope as mrope_mod
from vllm.model_executor.layers.rotary_embedding.mrope import (
    MRotaryEmbedding,
    triton_mrope,
)
from vllm.model_executor.models import qwen3_next as qwen3_next_mod
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
from vllm.model_executor.models.qwen3_vl import mrope_positions_factor


@pytest.fixture
def cpu_vllm_config():
    """Set a CPU ``VllmConfig`` so ``CustomOp`` layers can be constructed."""
    with set_current_vllm_config(
        VllmConfig(device_config=DeviceConfig(device="cpu"))
    ):
        yield


# ---------------------------------------------------------------------------
# M19: Qwen3NextAttention._project_qkv_gate and constructor parameters
# ---------------------------------------------------------------------------


class _ScaleNorm(nn.Module):
    """Simple per-element norm that records the shapes it is called with."""

    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale
        self.shapes: list[tuple[int, ...]] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.shapes.append(tuple(x.shape))
        return x * self.scale


class _RecordingRotary:
    def __init__(self):
        self.calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def __call__(self, positions, q, k):
        self.calls.append((positions, q, k))
        return q + 1.0, k + 2.0


class _FakeAttention:
    def __init__(self, output: torch.Tensor):
        self.output = output
        self.calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def __call__(self, q, k, v):
        self.calls.append((q, k, v))
        return self.output


class _FakeOProj:
    def __init__(self, captured: dict):
        self.captured = captured

    def __call__(self, x):
        self.captured["o_proj_input"] = x
        return x * 2.0, None


def _make_attention(
    *,
    attn_output_gate: bool,
    num_heads: int = 2,
    num_kv_heads: int = 1,
    head_dim: int = 4,
) -> Qwen3NextAttention:
    """Build an attention module without running ``__init__``.

    Mirrors a future QSA subclass, which sets these attributes directly without
    calling ``Qwen3NextAttention.__init__``.
    """
    attn = Qwen3NextAttention.__new__(Qwen3NextAttention)
    nn.Module.__init__(attn)
    attn.attn_output_gate = attn_output_gate
    attn.num_heads = num_heads
    attn.num_kv_heads = num_kv_heads
    attn.head_dim = head_dim
    attn.q_size = num_heads * head_dim
    attn.kv_size = num_kv_heads * head_dim
    attn.q_norm = _ScaleNorm(2.0)
    attn.k_norm = _ScaleNorm(3.0)
    attn.rotary_emb = _RecordingRotary()
    return attn


def _expected_split(attn: Qwen3NextAttention, qkv: torch.Tensor):
    tokens = qkv.shape[0]
    if attn.attn_output_gate:
        q_gate, k, v = qkv.split(
            [attn.q_size * 2, attn.kv_size, attn.kv_size], dim=-1
        )
        q_gate = q_gate.view(tokens, attn.num_heads, -1)
        q, gate = torch.chunk(q_gate, 2, dim=-1)
        q = q.reshape(tokens, -1)
        gate = gate.reshape(tokens, -1)
    else:
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        gate = None
    q = (q.view(-1, attn.num_heads, attn.head_dim) * 2.0).view(
        -1, attn.num_heads * attn.head_dim
    )
    k = (k.view(-1, attn.num_kv_heads, attn.head_dim) * 3.0).view(
        -1, attn.num_kv_heads * attn.head_dim
    )
    return q + 1.0, k + 2.0, v, gate


@pytest.mark.parametrize("attn_output_gate", [True, False])
def test_project_qkv_gate_eager_split(attn_output_gate):
    attn = _make_attention(attn_output_gate=attn_output_gate)
    tokens = 2
    width = (
        attn.q_size * 2 + 2 * attn.kv_size
        if attn_output_gate
        else attn.q_size + 2 * attn.kv_size
    )
    qkv = torch.arange(tokens * width, dtype=torch.float32).reshape(tokens, width)
    positions = torch.arange(tokens)

    q, k, v, gate = attn._project_qkv_gate(qkv, positions)
    expected_q, expected_k, expected_v, expected_gate = _expected_split(attn, qkv)

    torch.testing.assert_close(q, expected_q)
    torch.testing.assert_close(k, expected_k)
    torch.testing.assert_close(v, expected_v)
    if attn_output_gate:
        assert gate is not None
        # The gate is returned pre-sigmoid.
        torch.testing.assert_close(gate, expected_gate)
        assert gate.max() > 1.0
    else:
        assert gate is None

    # The norms were applied per head.
    assert attn.q_norm.shapes == [(tokens, attn.num_heads, attn.head_dim)]
    assert attn.k_norm.shapes == [(tokens, attn.num_kv_heads, attn.head_dim)]
    # RoPE was applied to the normalized q/k with the passed positions.
    assert len(attn.rotary_emb.calls) == 1
    call_positions, call_q, call_k = attn.rotary_emb.calls[0]
    assert call_positions is positions
    torch.testing.assert_close(call_q, expected_q - 1.0)
    torch.testing.assert_close(call_k, expected_k - 2.0)


@pytest.mark.parametrize("attn_output_gate", [True, False])
def test_forward_uses_project_qkv_gate(attn_output_gate):
    attn = _make_attention(attn_output_gate=attn_output_gate)
    tokens = 3
    width = (
        attn.q_size * 2 + 2 * attn.kv_size
        if attn_output_gate
        else attn.q_size + 2 * attn.kv_size
    )
    qkv = torch.arange(tokens * width, dtype=torch.float32).reshape(tokens, width)
    positions = torch.arange(tokens)
    expected_q, expected_k, expected_v, expected_gate = _expected_split(attn, qkv)

    attn_output = torch.linspace(
        0.5, 1.5, steps=tokens * attn.q_size
    ).reshape(tokens, attn.q_size)
    fake_attn = _FakeAttention(attn_output)
    captured: dict = {}
    attn.qkv_proj = lambda hidden_states: (qkv, None)
    attn.attn = fake_attn
    attn.o_proj = _FakeOProj(captured)
    output = torch.zeros(tokens, attn.q_size)

    attn(positions, output, torch.zeros(tokens, attn.q_size))

    assert len(fake_attn.calls) == 1
    q, k, v = fake_attn.calls[0]
    torch.testing.assert_close(q, expected_q)
    torch.testing.assert_close(k, expected_k)
    torch.testing.assert_close(v, expected_v)

    if expected_gate is not None:
        expected_attn_output = attn_output * torch.sigmoid(expected_gate)
    else:
        expected_attn_output = attn_output
    torch.testing.assert_close(captured["o_proj_input"], expected_attn_output)
    torch.testing.assert_close(output, expected_attn_output * 2.0)


def test_attention_init_signature_and_parameter_forwarding():
    params = inspect.signature(Qwen3NextAttention.__init__).parameters
    assert params["reduce_results"].default is True
    assert params["mrope_positions_factor"].default == 4

    captured: dict = {}

    class _FakeLinear:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    def _qkv(*args, **kwargs):
        captured["qkv"] = (args, kwargs)
        return _FakeLinear(*args, **kwargs)

    def _o_proj(*args, **kwargs):
        captured["o_proj"] = (args, kwargs)
        return _FakeLinear(*args, **kwargs)

    def _rope(**kwargs):
        captured["rope"] = kwargs
        return "rope"

    def _attn(*args, **kwargs):
        captured["attn"] = (args, kwargs)
        return "attn"

    def _norm(*args, **kwargs):
        return _FakeLinear()

    config = SimpleNamespace(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        rope_parameters={"rope_theta": 10000.0},
        rms_norm_eps=1e-5,
        attn_output_gate=True,
        dual_chunk_attention_config=None,
        qkv_bias=False,
    )
    with (
        patch.object(
            qwen3_next_mod,
            "get_tensor_model_parallel_world_size",
            return_value=1,
        ),
        patch.object(qwen3_next_mod, "QKVParallelLinear", _qkv),
        patch.object(qwen3_next_mod, "RowParallelLinear", _o_proj),
        patch.object(qwen3_next_mod, "get_rope", _rope),
        patch.object(qwen3_next_mod, "Attention", _attn),
        patch.object(qwen3_next_mod, "Qwen3NextRMSNorm", _norm),
    ):
        attn = Qwen3NextAttention(
            config,
            prefix="model.layers.0.self_attn",
            reduce_results=False,
            mrope_positions_factor=1,
        )

    assert captured["o_proj"][1]["reduce_results"] is False
    assert captured["o_proj"][1]["prefix"] == "model.layers.0.self_attn.o_proj"
    assert captured["rope"]["mrope_positions_factor"] == 1
    assert captured["rope"]["dual_chunk_attention_config"] is None
    assert attn.num_heads == 4
    assert attn.q_size == 32


def test_attention_init_defaults_preserve_behavior():
    params = inspect.signature(Qwen3NextAttention.__init__).parameters
    captured: dict = {}

    def _rope(**kwargs):
        captured["rope"] = kwargs
        return "rope"

    def _o_proj(*args, **kwargs):
        captured["o_proj"] = (args, kwargs)
        return SimpleNamespace()

    with (
        patch.object(
            qwen3_next_mod,
            "get_tensor_model_parallel_world_size",
            return_value=1,
        ),
        patch.object(
            qwen3_next_mod,
            "QKVParallelLinear",
            lambda *args, **kwargs: SimpleNamespace(),
        ),
        patch.object(qwen3_next_mod, "RowParallelLinear", _o_proj),
        patch.object(qwen3_next_mod, "get_rope", _rope),
        patch.object(
            qwen3_next_mod,
            "Attention",
            lambda *args, **kwargs: SimpleNamespace(),
        ),
        patch.object(
            qwen3_next_mod,
            "Qwen3NextRMSNorm",
            lambda *args, **kwargs: SimpleNamespace(),
        ),
    ):
        Qwen3NextAttention(
            SimpleNamespace(
                hidden_size=32,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                max_position_embeddings=128,
                rope_parameters={"rope_theta": 10000.0},
                rms_norm_eps=1e-5,
                attn_output_gate=True,
                dual_chunk_attention_config=None,
                qkv_bias=False,
            ),
            prefix="model.layers.0.self_attn",
        )

    assert captured["o_proj"][1]["reduce_results"] is True
    assert captured["rope"]["mrope_positions_factor"] == 4
    assert params["prefix"].default == ""


# ---------------------------------------------------------------------------
# M21: qwen3_vl.mrope_positions_factor
# ---------------------------------------------------------------------------


def _mm_config(pruned: bool):
    return SimpleNamespace(is_multimodal_pruning_enabled=lambda: pruned)


def _model_config(multimodal_config):
    return SimpleNamespace(multimodal_config=multimodal_config)


def _vllm_config(model_config, speculative_config=None):
    return SimpleNamespace(
        model_config=model_config,
        speculative_config=speculative_config,
    )


def test_mrope_positions_factor_no_multimodal_config():
    config = _vllm_config(_model_config(None))
    assert mrope_positions_factor(config) == 1


@pytest.mark.parametrize("pruned,expected", [(True, 4), (False, 1)])
def test_mrope_positions_factor_multimodal_pruning(pruned, expected):
    config = _vllm_config(_model_config(_mm_config(pruned)))
    assert mrope_positions_factor(config) == expected


def test_mrope_positions_factor_follows_speculative_target():
    main = _model_config(_mm_config(False))
    target_pruned = _model_config(_mm_config(True))
    config = _vllm_config(
        main, SimpleNamespace(target_model_config=target_pruned)
    )
    assert mrope_positions_factor(config) == 4

    main_pruned = _model_config(_mm_config(True))
    target_not_pruned = _model_config(_mm_config(False))
    config = _vllm_config(
        main_pruned, SimpleNamespace(target_model_config=target_not_pruned)
    )
    assert mrope_positions_factor(config) == 1


def test_mrope_positions_factor_speculative_without_target():
    config = _vllm_config(
        _model_config(_mm_config(True)),
        SimpleNamespace(target_model_config=None),
    )
    assert mrope_positions_factor(config) == 4


# ---------------------------------------------------------------------------
# M22/M23: get_rope / MRotaryEmbedding positions_factor and triton_mrope API
# ---------------------------------------------------------------------------


def test_get_rope_forwards_mrope_positions_factor(cpu_vllm_config):
    rope_parameters = {"mrope_section": [8, 8, 16], "rope_theta": 10000.0}
    factor_one = get_rope(
        64,
        2048,
        rope_parameters=rope_parameters,
        mrope_positions_factor=1,
    )
    factor_four = get_rope(
        64,
        2048,
        rope_parameters=rope_parameters,
        mrope_positions_factor=4,
    )
    default = get_rope(64, 2048, rope_parameters=rope_parameters)

    assert isinstance(factor_one, MRotaryEmbedding)
    assert isinstance(factor_four, MRotaryEmbedding)
    assert factor_one is not factor_four
    assert factor_one.cache_max_position_num == 2048
    assert factor_four.cache_max_position_num == 2048 * 4
    assert factor_one.cos_sin_cache.shape[0] == 2048
    assert factor_four.cos_sin_cache.shape[0] == 2048 * 4
    # Cache key includes the factor; the default stays factor 4.
    assert default is factor_four
    assert get_rope(
        64, 2048, rope_parameters=rope_parameters, mrope_positions_factor=1
    ) is factor_one


def test_get_rope_yarn_mrope_forwards_positions_factor(cpu_vllm_config):
    rope_parameters = {
        "rope_type": "yarn",
        "factor": 2.0,
        "original_max_position_embeddings": 512,
        "mrope_section": [8, 8, 16],
    }
    factor_one = get_rope(
        64,
        2048,
        rope_parameters=rope_parameters,
        mrope_positions_factor=1,
    )
    factor_four = get_rope(
        64,
        2048,
        rope_parameters=rope_parameters,
        mrope_positions_factor=4,
    )

    assert isinstance(factor_one, MRotaryEmbedding)
    assert isinstance(factor_four, MRotaryEmbedding)
    assert factor_one is not factor_four
    assert factor_one.cache_max_position_num == 512
    assert factor_four.cache_max_position_num == 512 * 4


def test_get_rope_non_mrope_unaffected(cpu_vllm_config):
    rotary = get_rope(
        32,
        1024,
        rope_parameters={"rope_theta": 10000.0},
        mrope_positions_factor=1,
    )
    assert type(rotary).__name__ == "RotaryEmbedding"
    assert rotary.cos_sin_cache.shape[0] == 1024


def test_mrotary_embedding_positions_factor(cpu_vllm_config):
    default = MRotaryEmbedding(
        64,
        64,
        128,
        10000.0,
        True,
        torch.float32,
        mrope_section=[8, 8, 16],
    )
    factor_one = MRotaryEmbedding(
        64,
        64,
        128,
        10000.0,
        True,
        torch.float32,
        mrope_section=[8, 8, 16],
        positions_factor=1,
    )
    assert default.cache_max_position_num == 128 * 4
    assert default.cos_sin_cache.shape[0] == 128 * 4
    assert factor_one.cache_max_position_num == 128
    assert factor_one.cos_sin_cache.shape[0] == 128


def test_triton_mrope_signature_accepts_is_neox_style():
    params = inspect.signature(triton_mrope).parameters
    assert list(params) == [
        "q",
        "k",
        "cos",
        "sin",
        "mrope_section",
        "head_size",
        "rotary_dim",
        "mrope_interleaved",
        "is_neox_style",
    ]
    assert params["is_neox_style"].default is True


@pytest.mark.parametrize("is_neox_style", [True, False])
def test_forward_cuda_forwards_is_neox_style(cpu_vllm_config, is_neox_style):
    emb = MRotaryEmbedding(
        64,
        64,
        128,
        10000.0,
        is_neox_style,
        torch.float32,
        mrope_section=[8, 8, 16],
    )
    calls: list[tuple] = []

    def fake_triton_mrope(*args):
        calls.append(args)
        return args[0], args[1]

    positions = torch.tensor([[0, 1], [0, 1], [0, 1]])
    q = torch.randn(2, 2 * 64)
    k = torch.randn(2, 64)
    with patch.object(mrope_mod, "triton_mrope", fake_triton_mrope):
        q_out, k_out = emb.forward_cuda(positions, q, k)

    assert len(calls) == 1
    args = calls[0]
    assert args[0] is q
    assert args[1] is k
    assert args[4] == [8, 8, 16]
    assert args[5] == 64
    assert args[6] == 64
    assert args[7] is False
    assert args[8] is is_neox_style
    assert q_out.shape == q.shape
    assert k_out.shape == k.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton needs CUDA")
@pytest.mark.parametrize("is_neox_style", [True, False])
@pytest.mark.parametrize("mrope_interleaved", [False, True])
def test_triton_mrope_matches_native_gpu(
    cpu_vllm_config, is_neox_style, mrope_interleaved
):
    device = torch.device("cuda")
    emb = MRotaryEmbedding(
        64,
        64,
        64,
        10000.0,
        is_neox_style,
        torch.float32,
        mrope_section=[8, 8, 16],
        mrope_interleaved=mrope_interleaved,
    ).to(device)
    torch.manual_seed(0)
    positions = torch.randint(0, 64, (3, 5), device=device)
    q = torch.randn(5, 2 * 64, device=device)
    k = torch.randn(5, 64, device=device)

    q_native, k_native = emb.forward_native(positions, q.clone(), k.clone())
    cos_sin = emb.cos_sin_cache[positions]
    cos, sin = cos_sin.chunk(2, dim=-1)
    q_triton, k_triton = triton_mrope(
        q.clone(),
        k.clone(),
        cos,
        sin,
        [8, 8, 16],
        64,
        64,
        mrope_interleaved,
        is_neox_style,
    )
    torch.testing.assert_close(q_triton, q_native, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k_triton, k_native, rtol=1e-5, atol=1e-5)
