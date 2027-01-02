# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline tests for the vendored Qwen4 config and its registration."""

import json
from pathlib import Path

import pytest
import torch

from vllm.config.model import _ATTENTION_LAYER_TYPES, ModelConfig
from vllm.transformers_utils import configs as vendored_configs
from vllm.transformers_utils.config import (
    _CONFIG_REGISTRY,
    get_config,
    get_hf_text_config,
)
from vllm.transformers_utils.configs.qwen4_exp import (
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
    Qwen4ExpVisionConfig,
)

ATTENTION_LAYER_TYPE_ALIASES = (
    "full_attention",
    "qwen_sparse_attention",
    "indexed_attention",
)


def _layer_types(attention_type="full_attention", num_hidden_layers=40, interval=4):
    return [
        "linear_attention" if (i + 1) % interval else attention_type
        for i in range(num_hidden_layers)
    ]


def _text_config_dict(**overrides):
    config = {
        "model_type": "qwen4_moe_text",
        "vocab_size": 248320,
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "hidden_act": "silu",
        "max_position_embeddings": 32768,
        "initializer_range": 0.02,
        "rms_norm_eps": 1e-6,
        "use_cache": True,
        "tie_word_embeddings": False,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "partial_rotary_factor": 0.25,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "head_dim": 256,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "num_experts_per_tok": 8,
        "num_experts": 256,
        "output_router_logits": False,
        "router_aux_loss_coef": 0.001,
        "layer_types": _layer_types("full_attention"),
        "pad_token_id": None,
        "bos_token_id": 248044,
        "eos_token_id": 248044,
        "hc_count": 4,
        "hc_lowrank": 256,
        "ple_layer_ids": [2],
        "ple_embed_dim": 2048,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 20_000_000,
        "make_ngram_vocab_size_divisible_by": 128,
        "seed": 1234,
        "split_ngram_parts": 512,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "norm_topk_prob": True,
        "output_gate_type": "sigmoid",
        "full_attention_interval": 4,
        "mamba_ssm_dtype": "float32",
        "mtp": {
            "hybrid": True,
            "layer_types": ["full_attention"],
            "mtp_use_hidden_state_from_layer": None,
            "num_hidden_layers": 1,
            "rope_theta": 10000000,
        },
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "dtype": "bfloat16",
    }
    config.update(overrides)
    return config


def _vision_config_dict(**overrides):
    config = {
        "model_type": "qwen4_moe_vision",
        "depth": 27,
        "hidden_size": 1152,
        "hidden_act": "gelu_pytorch_tanh",
        "intermediate_size": 4304,
        "num_heads": 16,
        "in_channels": 3,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "out_hidden_size": 2048,
        "num_position_embeddings": 2304,
        "initializer_range": 0.02,
        "deepstack_visual_indexes": [8, 16, 24],
    }
    config.update(overrides)
    return config


def _checkpoint_config_dict():
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "language_model_only": False,
        "tie_word_embeddings": False,
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "transformers_version": "5.27.1",
        "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": ["lm_head", "model.layers.0.mlp"],
            "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
        },
        "text_config": _text_config_dict(),
        "vision_config": _vision_config_dict(),
    }


def _write_config(tmp_path: Path, config_dict: dict) -> Path:
    (tmp_path / "config.json").write_text(
        json.dumps(config_dict), encoding="utf-8"
    )
    return tmp_path


def test_get_config_parses_qwen4_moe_checkpoint(tmp_path):
    _write_config(tmp_path, _checkpoint_config_dict())

    config = get_config(str(tmp_path), trust_remote_code=False, config_format="hf")

    assert isinstance(config, Qwen4ExpConfig)
    assert config.model_type == "qwen4_exp"
    assert config.architectures == ["Qwen4MoeForConditionalGeneration"]
    assert config.tie_word_embeddings is False
    assert config.name_or_path == str(tmp_path)
    assert not hasattr(config, "local_files_only")

    text_config = config.text_config
    vision_config = config.vision_config
    assert isinstance(text_config, Qwen4ExpTextConfig)
    assert isinstance(vision_config, Qwen4ExpVisionConfig)
    assert text_config.model_type == "qwen4_exp_text"
    assert vision_config.model_type == "qwen4_exp_vision"
    assert config.get_text_config() is text_config
    assert get_hf_text_config(config) is text_config

    assert len(text_config.layer_types) == 40
    assert text_config.layer_types.count("indexed_attention") == 10
    assert text_config.layer_types.count("linear_attention") == 30
    assert "full_attention" not in text_config.layer_types

    assert text_config.ple_layer_ids == [2]
    assert text_config.ple_embed_dim == 2048
    assert text_config.hc_count == 4
    assert text_config.hc_lowrank == 256
    assert text_config.indexer_n_heads == 4
    assert text_config.indexer_kv_heads == 1
    assert text_config.indexer_head_dim == 128
    assert text_config.indexer_budget == 2048
    assert text_config.indexer_compress_ratio == 4
    assert text_config.index_group_size == 4
    assert text_config.number_of_conv_states == 3
    assert text_config.full_attention_interval == 4
    assert text_config.mamba_ssm_dtype == "float32"
    assert text_config.mtp_num_hidden_layers == 1
    assert text_config.mtp["hybrid"] is True
    assert text_config.mtp_use_dedicated_embeddings is False
    assert text_config.output_gate_type == "sigmoid"
    assert text_config.num_experts == 256
    assert text_config.num_experts_per_tok == 8
    assert text_config.moe_intermediate_size == 512
    assert text_config.shared_expert_intermediate_size == 512
    assert text_config.dtype == torch.bfloat16
    assert text_config.rope_parameters["rope_theta"] == 10000000
    assert text_config.rope_parameters["partial_rotary_factor"] == 0.25
    assert text_config.rope_parameters["mrope_section"] == [11, 11, 10]
    assert text_config.eos_token_id == 248044
    assert text_config.bos_token_id == 248044
    assert text_config.tie_word_embeddings is False

    assert vision_config.depth == 27
    assert vision_config.hidden_size == 1152
    assert vision_config.num_heads == 16
    assert vision_config.out_hidden_size == 2048
    assert vision_config.spatial_merge_size == 2
    assert vision_config.deepstack_visual_indexes == [8, 16, 24]

    assert config.image_token_id == 248056
    assert config.video_token_id == 248057
    assert config.vision_start_token_id == 248053
    assert config.vision_end_token_id == 248054
    assert config.language_model_only is False

    quantization_config = config.quantization_config
    assert quantization_config["quant_method"] == "fp8"
    assert quantization_config["weight_block_size"] == [128, 128]
    assert quantization_config["modules_to_not_convert"] == [
        "lm_head",
        "model.layers.0.mlp",
    ]
    assert quantization_config["modules_to_convert"] == [
        "ple.ple_embedding.ngram_embedding"
    ]


def test_qwen4_config_registered_and_exported():
    assert _CONFIG_REGISTRY["qwen4_exp"] is Qwen4ExpConfig
    expected = {
        "Qwen4ExpConfig",
        "Qwen4ExpTextConfig",
        "Qwen4ExpVisionConfig",
    }
    assert expected.issubset(vendored_configs.__all__)
    for name in expected:
        assert (
            vendored_configs._CLASS_TO_MODULE[name]
            == "vllm.transformers_utils.configs.qwen4_exp"
        )
    assert vendored_configs.Qwen4ExpConfig is Qwen4ExpConfig
    assert vendored_configs.Qwen4ExpTextConfig is Qwen4ExpTextConfig
    assert vendored_configs.Qwen4ExpVisionConfig is Qwen4ExpVisionConfig


def test_qwen4_defaults_and_class_attributes():
    config = Qwen4ExpConfig()

    assert config.model_type == "qwen4_exp"
    assert config.image_token_id == 248056
    assert config.video_token_id == 248057
    assert config.vision_start_token_id == 248053
    assert config.vision_end_token_id == 248054
    assert config.tie_word_embeddings is False
    assert isinstance(config.text_config, Qwen4ExpTextConfig)
    assert isinstance(config.vision_config, Qwen4ExpVisionConfig)
    assert config.text_config.model_type == "qwen4_exp_text"
    assert config.vision_config.model_type == "qwen4_exp_vision"
    assert config.get_text_config() is config.text_config

    text_config = config.text_config
    assert text_config.ple_layer_ids == []
    assert text_config.ple_embed_dim == text_config.hidden_size
    assert text_config.number_of_conv_states == 1
    assert text_config.indexer_n_heads is None
    assert text_config.index_group_size is None
    assert text_config.layer_types.count("indexed_attention") == 10
    assert text_config.layer_types.count("linear_attention") == 30

    assert Qwen4ExpConfig.sub_configs == {
        "vision_config": Qwen4ExpVisionConfig,
        "text_config": Qwen4ExpTextConfig,
    }
    assert Qwen4ExpTextConfig.base_config_key == "text_config"
    assert Qwen4ExpVisionConfig.base_config_key == "vision_config"
    assert Qwen4ExpTextConfig.base_model_pp_plan is None
    assert (
        Qwen4ExpTextConfig.base_model_tp_plan[
            "layers.*.ple.ple_embedding.ngram_embedding"
        ]
        == "embedding_colwise"
    )
    assert (
        Qwen4ExpTextConfig.base_model_ep_plan["layers.*.mlp.experts"]
        == "ep_dispatch_experts"
    )
    assert (
        Qwen4ExpTextConfig.base_model_fsdp_plan["hyper_connection_mixer"]
        == "keep_full_weight"
    )
    assert Qwen4ExpTextConfig.keys_to_ignore_at_inference == ["past_key_values"]
    assert Qwen4ExpTextConfig.ignore_keys_at_rope_validation == {
        "mrope_section",
        "mrope_interleaved",
    }
    assert Qwen4ExpVisionConfig.attribute_map == {
        "num_attention_heads": "num_heads",
        "num_hidden_layers": "depth",
    }
    assert Qwen4ExpVisionConfig.default_rope_type == "axial"


def test_ple_layer_ids_sorted_unique():
    config = Qwen4ExpTextConfig(ple_layer_ids=[2, 1, 2], eos_token_id=248044)

    assert config.ple_layer_ids == [1, 2]
    assert config.number_of_conv_states == 3


@pytest.mark.parametrize("attention_type", ATTENTION_LAYER_TYPE_ALIASES)
def test_attention_layer_type_aliases_normalize(attention_type):
    config = Qwen4ExpTextConfig(layer_types=_layer_types(attention_type))

    assert len(config.layer_types) == 40
    assert config.layer_types.count("indexed_attention") == 10
    assert config.layer_types.count("linear_attention") == 30
    assert set(config.layer_types) == {"linear_attention", "indexed_attention"}


def test_layer_types_derived_from_full_attention_interval():
    config = Qwen4ExpTextConfig(layer_types=None, full_attention_interval=4)

    assert config.full_attention_interval == 4
    assert config.layer_types == _layer_types("indexed_attention")


def test_layer_types_derived_from_non_default_interval():
    config = Qwen4ExpTextConfig(layer_types=None, full_attention_interval=5)

    assert config.layer_types == _layer_types("indexed_attention", interval=5)
    assert config.layer_types.count("indexed_attention") == 8


def test_nested_model_types_forced_when_constructed_directly():
    config = Qwen4ExpConfig(
        text_config={"model_type": "qwen4_moe_text"},
        vision_config={"model_type": "qwen4_exp"},
    )

    assert config.model_type == "qwen4_exp"
    assert isinstance(config.text_config, Qwen4ExpTextConfig)
    assert isinstance(config.vision_config, Qwen4ExpVisionConfig)
    assert config.text_config.model_type == "qwen4_exp_text"
    assert config.vision_config.model_type == "qwen4_exp_vision"

    text_config = Qwen4ExpTextConfig(model_type="qwen4_moe_text")
    vision_config = Qwen4ExpVisionConfig(model_type="qwen4_moe_vision")
    assert text_config.model_type == "qwen4_exp_text"
    assert vision_config.model_type == "qwen4_exp_vision"
    assert Qwen4ExpConfig(model_type="qwen4_moe").model_type == "qwen4_exp"


def test_unsupported_layer_type_raises():
    layer_types = _layer_types("indexed_attention")
    layer_types[0] = "sliding_attention"

    with pytest.raises(ValueError, match="Unsupported Qwen4-Exp layer types"):
        Qwen4ExpTextConfig(layer_types=layer_types)


def test_qsa_missing_field_raises():
    with pytest.raises(ValueError, match="QSA config is missing required fields"):
        Qwen4ExpTextConfig(indexer_n_heads=4)


def test_qsa_requires_single_kv_head():
    with pytest.raises(ValueError, match="indexer_kv_heads=1"):
        Qwen4ExpTextConfig(
            indexer_n_heads=4,
            indexer_kv_heads=2,
            indexer_head_dim=128,
            indexer_budget=2048,
            indexer_compress_ratio=4,
        )


def test_qsa_requires_divisible_budget():
    with pytest.raises(
        ValueError, match="indexer_budget must be divisible by indexer_compress_ratio"
    ):
        Qwen4ExpTextConfig(
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=128,
            indexer_budget=2050,
            indexer_compress_ratio=4,
        )


@pytest.mark.parametrize(
    ("ple_layer_ids", "match"),
    [
        ([0], "one-indexed ids"),
        ([41], "one-indexed ids"),
        ([4], "only supported on linear_attention layers"),
    ],
)
def test_invalid_ple_layer_ids_raise(ple_layer_ids, match):
    with pytest.raises(ValueError, match=match):
        Qwen4ExpTextConfig(
            layer_types=_layer_types("indexed_attention"),
            ple_layer_ids=ple_layer_ids,
            eos_token_id=248044,
        )


def test_ple_requires_eos_token_id():
    with pytest.raises(ValueError, match="eos_token_id must be set"):
        Qwen4ExpTextConfig(
            layer_types=_layer_types("indexed_attention"),
            ple_layer_ids=[2],
            eos_token_id=None,
        )


def test_ple_requires_divisible_embed_dim():
    with pytest.raises(ValueError, match="ple_embed_dim must be divisible"):
        Qwen4ExpTextConfig(
            layer_types=_layer_types("indexed_attention"),
            ple_layer_ids=[2],
            ple_embed_dim=100,
            eos_token_id=248044,
        )


class _StubModelConfig:
    is_hybrid = True
    has_noops = False
    is_attention_free = False

    def __init__(self, hf_config):
        self.hf_config = hf_config
        self.hf_text_config = hf_config.get_text_config()

    def get_layers_start_end_indices(self, parallel_config):
        return 0, 40


def test_attention_layer_accounting_counts_indexed_attention(tmp_path):
    _write_config(tmp_path, _checkpoint_config_dict())
    config = get_config(str(tmp_path), trust_remote_code=False, config_format="hf")
    stub = _StubModelConfig(config)

    assert (
        ModelConfig.get_num_layers_by_block_type(
            stub, parallel_config=None, block_type="attention"
        )
        == 10
    )
    assert (
        ModelConfig.get_num_layers_by_block_type(
            stub, parallel_config=None, block_type="linear_attention"
        )
        == 30
    )
    assert _ATTENTION_LAYER_TYPES == frozenset(
        {"full_attention", "indexed_attention"}
    )
