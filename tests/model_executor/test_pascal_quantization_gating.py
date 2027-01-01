# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for ticket #15: Pascal/sm_61 quantization gating.

These tests simulate an sm_61 (and other) device via monkeypatched platform
capability checks so they run without requiring Pascal hardware or launching
CUDA kernels:

* AWQ exposes a Pascal-capable floor (60) and routes decode batches through
  ``awq_dequantize`` + fp16 matmul below CC 7.5 while keeping ``awq_gemm`` for
  Turing+ small batches.
* AWQ-backed MoE remains gated on the AWQ Marlin MoE backend floor (75), not
  the dense AWQ floor.
* compressed-tensors allows WNA16 on sm_61 while every concrete scheme
  (dense and MoE) keeps enforcing its own minimum capability.
"""

from types import SimpleNamespace

import pytest
import torch
from compressed_tensors import CompressionFormat

from vllm.model_executor.kernels.linear import (
    MarlinLinearKernel,
    MPLinearLayerConfig,
    choose_mp_linear_kernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.exllama import (
    ExllamaLinearKernel,
)
from vllm.model_executor.layers.quantization.awq import AWQConfig, AWQLinearMethod
from vllm.model_executor.layers.quantization.awq_marlin import AWQMarlinConfig
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
    CompressedTensorsKVCacheMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
    CompressedTensorsMoEMethod,
    CompressedTensorsW4A4Mxfp4MoEMethod,
    CompressedTensorsW4A4Nvfp4MoEMethod,
    CompressedTensorsW4A8Fp8MoEMethod,
    CompressedTensorsW8A8Fp8MoEMethod,
    CompressedTensorsW8A8Int8MoEMethod,
    CompressedTensorsWNA16MarlinMoEMethod,
    CompressedTensorsWNA16MoEMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW4A4Fp4,
    CompressedTensorsW4A8Fp8,
    CompressedTensorsW4A16Fp4,
    CompressedTensorsW4A16Mxfp4,
    CompressedTensorsW8A8Fp8,
    CompressedTensorsW8A8Int8,
    CompressedTensorsWNA16,
)
from vllm.model_executor.layers.quantization.moe_wna16 import MoeWNA16Config
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.scalar_type import scalar_types

_DENSE_LAYER = "model.layers.0.mlp.gate_proj"
_MOE_LAYER = "model.layers.0.mlp.experts"
_MOE_TARGETS = [
    _MOE_LAYER + ".0.gate_proj",
    _MOE_LAYER + ".0.up_proj",
    _MOE_LAYER + ".0.down_proj",
]


def _patch_capability(monkeypatch, capability):
    """Simulate a device capability on the active platform singleton."""
    value = None if capability is None else DeviceCapability(*capability)
    monkeypatch.setattr(
        type(current_platform),
        "get_device_capability",
        classmethod(lambda cls, device_id=0: value),
    )


def _config_dict(kind: str, targets: list[str]) -> dict:
    if kind == "wna16":
        weights = {
            "num_bits": 4,
            "type": "int",
            "symmetric": True,
            "strategy": "group",
            "group_size": 128,
            "dynamic": False,
        }
        input_activations = None
        format_ = CompressionFormat.pack_quantized.value
    elif kind == "fp8_w8a8":
        weights = {
            "num_bits": 8,
            "type": "float",
            "symmetric": True,
            "strategy": "tensor",
            "dynamic": False,
        }
        input_activations = {
            "num_bits": 8,
            "type": "float",
            "symmetric": True,
            "strategy": "tensor",
            "dynamic": False,
        }
        format_ = CompressionFormat.float_quantized.value
    elif kind == "int8_w8a8":
        weights = {
            "num_bits": 8,
            "type": "int",
            "symmetric": True,
            "strategy": "channel",
            "dynamic": False,
        }
        input_activations = {
            "num_bits": 8,
            "type": "int",
            "symmetric": True,
            "strategy": "token",
            "dynamic": True,
        }
        format_ = CompressionFormat.int_quantized.value
    elif kind == "nvfp4_w4a16":
        weights = {
            "num_bits": 4,
            "type": "float",
            "symmetric": True,
            "strategy": "tensor_group",
            "group_size": 16,
            "dynamic": False,
        }
        input_activations = None
        format_ = CompressionFormat.nvfp4_pack_quantized.value
    elif kind == "mxfp4":
        weights = {
            "num_bits": 4,
            "type": "float",
            "symmetric": True,
            "strategy": "group",
            "group_size": 32,
            "dynamic": False,
        }
        input_activations = None
        format_ = CompressionFormat.pack_quantized.value
    elif kind == "w4a8_fp8":
        weights = {
            "num_bits": 4,
            "type": "int",
            "symmetric": True,
            "strategy": "group",
            "group_size": 128,
            "dynamic": False,
        }
        input_activations = {
            "num_bits": 8,
            "type": "float",
            "symmetric": True,
            "strategy": "token",
            "dynamic": True,
        }
        format_ = CompressionFormat.float_quantized.value
    else:
        raise AssertionError(f"unknown config kind: {kind}")

    return {
        "quant_method": "compressed-tensors",
        "format": format_,
        "config_groups": {
            "group_0": {
                "targets": list(targets),
                "weights": weights,
                "input_activations": input_activations,
            }
        },
        "ignore": [],
    }


def _moe_layer() -> SimpleNamespace:
    return SimpleNamespace(
        moe_config=SimpleNamespace(),
        hidden_size=256,
        intermediate_size_per_partition=256,
        apply_router_weight_on_input=False,
    )


# ---------------------------------------------------------------------------
# AWQ
# ---------------------------------------------------------------------------


def test_awq_config_allows_pascal():
    assert AWQConfig.get_min_capability() == 60


@pytest.mark.parametrize(
    "capability,num_tokens,expected_op",
    [
        ((6, 1), 1, "dequantize"),
        ((6, 1), 256, "dequantize"),
        ((7, 5), 1, "gemm"),
        ((7, 5), 256, "dequantize"),
        ((8, 9), 1, "gemm"),
        ((8, 9), 256, "dequantize"),
        (None, 1, "dequantize"),
    ],
)
def test_awq_linear_method_routing(monkeypatch, capability, num_tokens, expected_op):
    calls: list[str] = []

    def fake_dequantize(qweight, scales, zeros, split_k_iters, thx, thy):
        calls.append("dequantize")
        return torch.ones((qweight.shape[0], qweight.shape[1] * 8), dtype=scales.dtype)

    def fake_gemm(reshaped_x, qweight, scales, qzeros, pack_factor):
        calls.append("gemm")
        return torch.zeros(
            (reshaped_x.shape[0], qweight.shape[1] * pack_factor),
            dtype=reshaped_x.dtype,
        )

    from vllm.model_executor.layers.quantization import awq as awq_module

    monkeypatch.setattr(awq_module.ops, "awq_dequantize", fake_dequantize)
    monkeypatch.setattr(awq_module.ops, "awq_gemm", fake_gemm)
    _patch_capability(monkeypatch, capability)

    in_features, out_features, group_size = 16, 8, 16
    layer = SimpleNamespace(
        qweight=torch.zeros((in_features, out_features // 8), dtype=torch.int32),
        scales=torch.ones(
            (in_features // group_size, out_features), dtype=torch.float16
        ),
        qzeros=torch.zeros(
            (in_features // group_size, out_features // 8), dtype=torch.int32
        ),
    )
    method = AWQLinearMethod(
        AWQConfig(weight_bits=4, group_size=group_size, zero_point=True)
    )
    x = torch.zeros((num_tokens, in_features), dtype=torch.float16)

    out = method.apply(layer, x)

    assert calls == [expected_op]
    assert out.shape == (num_tokens, out_features)


def test_awq_moe_rejected_on_sm61(monkeypatch):
    _patch_capability(monkeypatch, (6, 1))

    # Dense AWQ is Pascal-capable; AWQ-backed MoE is Marlin-only.
    assert AWQConfig.get_min_capability() == 60
    assert AWQMarlinConfig.get_min_capability() == 75
    assert MoeWNA16Config.get_min_capability() == 60

    with pytest.raises(ValueError, match="Minimum capability: 75"):
        MoeWNA16Config.from_config(
            {
                "quant_method": "awq",
                "bits": 4,
                "group_size": 128,
                "zero_point": True,
            }
        )

    assert not MoeWNA16Config.is_moe_wna16_compatible(
        {"quant_method": "awq", "bits": 4}
    )


def test_awq_moe_compatible_from_marlin_floor(monkeypatch):
    _patch_capability(monkeypatch, (7, 5))
    assert MoeWNA16Config.is_moe_wna16_compatible({"quant_method": "awq", "bits": 4})


def test_gptq_moe_wna16_still_allowed_on_sm61(monkeypatch):
    _patch_capability(monkeypatch, (6, 1))
    config = MoeWNA16Config.from_config(
        {
            "quant_method": "gptq",
            "bits": 4,
            "group_size": 128,
            "sym": True,
            "desc_act": False,
        }
    )
    assert config.linear_quant_method == "gptq"


def test_awq_fused_moe_layer_rejected_on_sm61(monkeypatch):
    """Shape-unsupported AWQ MoE must not silently fall through to WNA16."""
    from vllm.model_executor.layers.fused_moe.layer import FusedMoE

    class _FakeFusedMoELayer(FusedMoE):
        def __init__(self):
            self.__dict__.update(
                hidden_size=128,
                intermediate_size_per_partition=96,
                apply_router_weight_on_input=False,
            )

    _patch_capability(monkeypatch, (6, 1))
    config = AWQConfig(weight_bits=4, group_size=128, zero_point=True)

    with pytest.raises(ValueError, match="Minimum capability: 75"):
        config.get_quant_method(_FakeFusedMoELayer(), "model.layers.0.mlp.experts")


# ---------------------------------------------------------------------------
# compressed-tensors
# ---------------------------------------------------------------------------


def test_compressed_tensors_config_allows_pascal_wna16():
    assert CompressedTensorsConfig.get_min_capability() == 60
    assert CompressedTensorsWNA16.get_min_capability() == 60


@pytest.mark.parametrize(
    "scheme_cls,expected",
    [
        (CompressedTensorsW4A16Mxfp4, 80),
        (CompressedTensorsW4A16Fp4, 75),
        (CompressedTensorsW4A4Fp4, 75),
        (CompressedTensorsW8A8Fp8, 89),
        (CompressedTensorsW8A8Int8, 75),
        (CompressedTensorsW4A8Fp8, 90),
    ],
)
def test_compressed_tensors_dense_scheme_min_capabilities(scheme_cls, expected):
    assert scheme_cls.get_min_capability() == expected


@pytest.mark.parametrize(
    "method_cls,expected",
    [
        (CompressedTensorsWNA16MoEMethod, 60),
        (CompressedTensorsWNA16MarlinMoEMethod, 75),
        (CompressedTensorsW4A4Mxfp4MoEMethod, 80),
        (CompressedTensorsW4A4Nvfp4MoEMethod, 75),
        (CompressedTensorsW8A8Fp8MoEMethod, 89),
        (CompressedTensorsW8A8Int8MoEMethod, 75),
        (CompressedTensorsW4A8Fp8MoEMethod, 90),
    ],
)
def test_compressed_tensors_moe_min_capabilities(method_cls, expected):
    assert method_cls.get_min_capability() == expected


@pytest.mark.parametrize(
    "kind,capability,expected_scheme,error_match",
    [
        ("wna16", (6, 1), CompressedTensorsWNA16, None),
        ("wna16", (7, 5), CompressedTensorsWNA16, None),
        ("fp8_w8a8", (6, 1), None, "Min capability: 75"),
        ("int8_w8a8", (6, 1), None, "Min capability: 75"),
        ("nvfp4_w4a16", (6, 1), None, "Min capability: 75"),
        ("mxfp4", (6, 1), None, "Min capability: 80"),
        ("w4a8_fp8", (6, 1), None, "Required capability"),
    ],
)
def test_compressed_tensors_dense_scheme_capability(
    monkeypatch, kind, capability, expected_scheme, error_match
):
    _patch_capability(monkeypatch, capability)
    config = CompressedTensorsConfig.from_config(_config_dict(kind, [_DENSE_LAYER]))

    if expected_scheme is None:
        with pytest.raises(RuntimeError, match=error_match):
            config.get_scheme(SimpleNamespace(), _DENSE_LAYER)
    else:
        scheme = config.get_scheme(SimpleNamespace(), _DENSE_LAYER)
        assert isinstance(scheme, expected_scheme)


@pytest.mark.parametrize(
    "kind,capability,expected_method,error_match",
    [
        ("wna16", (6, 1), CompressedTensorsWNA16MoEMethod, None),
        ("wna16", (7, 5), CompressedTensorsWNA16MarlinMoEMethod, None),
        ("mxfp4", (6, 1), None, "Min capability: 80"),
        ("nvfp4_w4a16", (6, 1), None, "Min capability: 75"),
        ("fp8_w8a8", (6, 1), None, "Min capability: 89"),
        ("int8_w8a8", (6, 1), None, "Min capability: 75"),
        ("w4a8_fp8", (6, 1), None, "Required capability"),
    ],
)
def test_compressed_tensors_moe_scheme_capability(
    monkeypatch, kind, capability, expected_method, error_match
):
    _patch_capability(monkeypatch, capability)
    config = CompressedTensorsConfig.from_config(_config_dict(kind, _MOE_TARGETS))
    layer = _moe_layer()

    if expected_method is None:
        with pytest.raises(RuntimeError, match=error_match):
            CompressedTensorsMoEMethod.get_moe_method(config, layer, _MOE_LAYER)
    else:
        method = CompressedTensorsMoEMethod.get_moe_method(config, layer, _MOE_LAYER)
        assert type(method) is expected_method


def test_compressed_tensors_kv_cache_fp8_gated_on_capability(monkeypatch):
    kv_cache_scheme = {
        "type": "float",
        "num_bits": 8,
        "strategy": "tensor",
        "symmetric": True,
    }

    _patch_capability(monkeypatch, (6, 1))
    with pytest.raises(RuntimeError, match="Min capability: 89"):
        CompressedTensorsKVCacheMethod.validate_kv_cache_scheme(kv_cache_scheme)

    _patch_capability(monkeypatch, (8, 9))
    CompressedTensorsKVCacheMethod.validate_kv_cache_scheme(kv_cache_scheme)


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="The mixed-precision kernel table is CUDA-specific.",
)
def test_wna16_dense_selects_exllama_on_sm61():
    assert ExllamaLinearKernel.get_min_capability() == 60
    assert MarlinLinearKernel.get_min_capability() == 75

    config = MPLinearLayerConfig(
        full_weight_shape=(256, 256),
        partition_weight_shape=(256, 256),
        weight_type=scalar_types.uint4b8,
        act_type=torch.float16,
        group_size=128,
        zero_points=False,
        has_g_idx=False,
    )

    assert choose_mp_linear_kernel(config, compute_capability=61) is ExllamaLinearKernel
