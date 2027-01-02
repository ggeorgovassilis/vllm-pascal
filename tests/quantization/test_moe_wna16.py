# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for moe_wna16 checkpoint exclusions (backport of vllm#67413)."""

import pytest
import torch

from vllm.model_executor.layers.fused_moe import (
    FusedMoE,
    MoEActivation,
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.quantization.moe_wna16 import MoeWNA16Config


def _routed_experts_layer() -> FusedMoE:
    layer = object.__new__(FusedMoE)
    layer.moe_config = FusedMoEConfig(
        num_experts=4,
        experts_per_token=2,
        hidden_dim=128,
        intermediate_size_per_partition=128,
        num_local_experts=4,
        num_logical_experts=4,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device="cpu",
        routing_method=RoutingMethodType.Default,
    )
    return layer


_GPTQ_BASE = {
    "quant_method": "gptq",
    "bits": 4,
    "group_size": 128,
    "desc_act": False,
    "sym": True,
}


def _wna16_config(full_config: dict) -> MoeWNA16Config:
    return MoeWNA16Config(
        linear_quant_method=full_config.get("quant_method", "gptq"),
        weight_bits=4,
        group_size=128,
        has_zp=False,
        lm_head_quantized=False,
        modules_to_not_convert=None,
        full_config=full_config,
    )


_MAIN_EXPERTS = "language_model.model.layers.0.mlp.experts"
_MTP_EXPERTS = "mtp.layers.0.mlp.experts"


@pytest.mark.parametrize(
    "extra, prefix, unquantized",
    [
        # The checkpoint keeps its MTP draft head out of quantization.
        ({"dynamic": {r"-:.*mtp.*": {}}}, _MTP_EXPERTS, True),
        # ... and its main-model experts stay quantized.
        ({"dynamic": {r"-:.*mtp.*": {}}}, _MAIN_EXPERTS, False),
        # A checkpoint that says nothing keeps every layer quantized.
        ({}, _MTP_EXPERTS, False),
        # A positive rule listed before the catch-all wins, as in
        # navispace/Qwen3.6-35B-A3B-W8A16-GPTQ (its MTP experts are int8).
        (
            {"dynamic": {r"+:.*layers\.\d+\.mlp\.experts$": {}, "-:.*": {}}},
            _MTP_EXPERTS,
            False,
        ),
        # The quantized-module list names only the main model's experts.
        (
            {"modules_in_block_to_quantize": [f"{_MAIN_EXPERTS}.0.down_proj"]},
            _MTP_EXPERTS,
            True,
        ),
    ],
)
def test_moe_wna16_experts_follow_the_checkpoint_exclusions(
    extra, prefix, unquantized, default_vllm_config
):
    """Routed experts the checkpoint left unquantized must not get WNA16 kernels.

    `--quantization moe_wna16` only knew `modules_to_not_convert`, so a GPTQ
    checkpoint that declares its exclusions in `dynamic` rules or in
    `modules_in_block_to_quantize` used to allocate `*_qweight` for a layer whose
    weights are plain BF16.
    """
    config = _wna16_config({**_GPTQ_BASE, **extra})

    method = config.get_quant_method(_routed_experts_layer(), prefix)

    assert isinstance(method, UnquantizedFusedMoEMethod) is unquantized
