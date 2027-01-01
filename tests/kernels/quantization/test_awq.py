# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.kernels.quantization.test_awq_triton import awq_dequantize_torch
from tests.kernels.utils import opcheck
from vllm import _custom_ops as ops  # noqa: F401
from vllm.utils.torch_utils import set_random_seed


@pytest.mark.skipif(
    not hasattr(torch.ops._C, "awq_dequantize"),
    reason="AWQ is not supported on this GPU type.",
)
def test_awq_dequantize_opcheck(monkeypatch: pytest.MonkeyPatch):
    with monkeypatch.context() as m:
        m.setenv("VLLM_USE_TRITON_AWQ", "0")
        qweight = torch.randint(
            -2000000000, 2000000000, (8192, 256), device="cuda", dtype=torch.int32
        )
        scales = torch.rand((64, 2048), device="cuda", dtype=torch.float16)
        zeros = torch.empty((64, 256), device="cuda", dtype=torch.int32)
        split_k_iters = 0
        thx = 0
        thy = 0
        opcheck(
            torch.ops._C.awq_dequantize,
            (qweight, scales, zeros, split_k_iters, thx, thy),
        )


@pytest.mark.skipif(
    not hasattr(torch.ops._C, "awq_dequantize"),
    reason="AWQ is not supported on this GPU type.",
)
@pytest.mark.parametrize("qweight_rows", [128, 3584])
@pytest.mark.parametrize("qweight_cols", [16, 64, 448, 576])
@pytest.mark.parametrize("group_size", [64, 128])
def test_awq_dequantize(qweight_rows, qweight_cols, group_size):
    """The CUDA dequant kernel must match the PyTorch reference element-wise."""
    set_random_seed(0)
    qweight = torch.randint(
        0,
        torch.iinfo(torch.int32).max,
        (qweight_rows, qweight_cols),
        dtype=torch.int32,
        device="cuda",
    )
    scales = torch.rand(
        qweight_rows // group_size,
        qweight_cols * 8,
        dtype=torch.float16,
        device="cuda",
    )
    zeros = torch.randint(
        0,
        torch.iinfo(torch.int32).max,
        (qweight_rows // group_size, qweight_cols),
        dtype=torch.int32,
        device="cuda",
    )

    out = torch.ops._C.awq_dequantize(qweight, scales, zeros, 0, 0, 0)

    torch.testing.assert_close(
        out, awq_dequantize_torch(qweight, scales, zeros, group_size), atol=0, rtol=0
    )


@pytest.mark.skipif(
    not hasattr(torch.ops._C, "awq_dequantize"),
    reason="AWQ is not supported on this GPU type.",
)
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="AWQ CUDA kernels require a CUDA device."
)
def test_awq_linear_method_decode_uses_dequantize_on_sm61(monkeypatch):
    """CC < 7.5 decode must route through awq_dequantize + torch.matmul."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.quantization.awq import (
        AWQConfig,
        AWQLinearMethod,
    )
    from vllm.platforms import current_platform
    from vllm.platforms.interface import DeviceCapability

    monkeypatch.setattr(
        type(current_platform),
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(6, 1)),
    )

    set_random_seed(0)
    in_features, out_features, group_size = 128, 64, 64
    qweight = torch.randint(
        0,
        torch.iinfo(torch.int32).max,
        (in_features, out_features // 8),
        dtype=torch.int32,
        device="cuda",
    )
    scales = torch.rand(
        in_features // group_size,
        out_features,
        dtype=torch.float16,
        device="cuda",
    )
    qzeros = torch.randint(
        0,
        torch.iinfo(torch.int32).max,
        (in_features // group_size, out_features // 8),
        dtype=torch.int32,
        device="cuda",
    )
    x = torch.rand(1, in_features, dtype=torch.float16, device="cuda")
    bias = torch.rand(out_features, dtype=torch.float16, device="cuda")

    layer = SimpleNamespace(qweight=qweight, scales=scales, qzeros=qzeros)
    method = AWQLinearMethod(
        AWQConfig(weight_bits=4, group_size=group_size, zero_point=True)
    )
    out = method.apply(layer, x, bias=bias)

    expected = torch.matmul(x, ops.awq_dequantize(qweight, scales, qzeros, 0, 0, 0))
    expected.add_(bias)
    assert out.shape == (1, out_features)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.skip(reason="Not working; needs investigation.")
@pytest.mark.skipif(
    not hasattr(torch.ops._C, "awq_gemm"),
    reason="AWQ is not supported on this GPU type.",
)
def test_awq_gemm_opcheck(monkeypatch: pytest.MonkeyPatch):
    with monkeypatch.context() as m:
        m.setenv("VLLM_USE_TRITON_AWQ", "0")
        input = torch.rand((2, 8192), device="cuda", dtype=torch.float16)
        qweight = torch.randint(
            -2000000000, 2000000000, (8192, 256), device="cuda", dtype=torch.int32
        )
        scales = torch.empty((64, 2048), device="cuda", dtype=torch.float16)
        qzeros = torch.randint(
            -2000000000, 2000000000, (64, 256), device="cuda", dtype=torch.int32
        )
        split_k_iters = 8
        opcheck(torch.ops._C.awq_gemm, (input, qweight, scales, qzeros, split_k_iters))
