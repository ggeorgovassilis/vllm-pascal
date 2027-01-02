# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Qwen4-Exp model configuration.

Vendored from transformers v5.27.1 ``configuration_qwen4_exp.py`` and adapted
to the fork's transformers v4 ``PretrainedConfig`` API.
"""

from transformers.configuration_utils import PretrainedConfig

# Qwen4 sparse attention layers use an indexer budget. Checkpoints have used
# several spellings for this layer type; normalize all of them to the canonical
# "indexed_attention" name.
_ATTENTION_LAYER_TYPE_ALIASES = frozenset(
    {"full_attention", "qwen_sparse_attention", "indexed_attention"}
)


class Qwen4ExpTextConfig(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of the Qwen4-Exp
    text model. Instantiating a configuration with the defaults yields a
    configuration similar to ``Qwen/Qwen4-Exp``.

    Args:
        vocab_size (`int`, *optional*, defaults to 248320):
            Vocabulary size of the model.
        hidden_size (`int`, *optional*, defaults to 2048):
            Dimension of the hidden representations.
        num_hidden_layers (`int`, *optional*, defaults to 40):
            Number of hidden layers in the model.
        num_attention_heads (`int`, *optional*, defaults to 16):
            Number of attention heads in each attention layer.
        num_key_value_heads (`int`, *optional*, defaults to 2):
            Number of key/value heads used for grouped-query attention.
        hidden_act (`str`, *optional*, defaults to `"silu"`):
            The non-linear activation function in the decoder.
        max_position_embeddings (`int`, *optional*, defaults to 32768):
            The maximum sequence length the model might be used with.
        initializer_range (`float`, *optional*, defaults to 0.02):
            Standard deviation of the truncated normal initializer.
        rms_norm_eps (`float`, *optional*, defaults to 1e-6):
            Epsilon used by the RMS normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether the model should return the last key/value attentions.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether input and output word embeddings are tied.
        rope_parameters (`dict`, *optional*):
            Dictionary containing the RoPE configuration.
        attention_bias (`bool`, *optional*, defaults to `False`):
            Whether to use bias in the attention projections.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            Dropout ratio for the attention probabilities.
        head_dim (`int`, *optional*, defaults to 256):
            Projection weights dimension in multi-head attention.
        linear_conv_kernel_dim (`int`, *optional*, defaults to 4):
            Kernel size of the convolution used in linear attention layers.
        linear_key_head_dim (`int`, *optional*, defaults to 128):
            Dimension of each key head in linear attention.
        linear_value_head_dim (`int`, *optional*, defaults to 128):
            Dimension of each value head in linear attention.
        linear_num_key_heads (`int`, *optional*, defaults to 16):
            Number of key heads used in linear attention layers.
        linear_num_value_heads (`int`, *optional*, defaults to 32):
            Number of value heads used in linear attention layers.
        hc_count (`int`, *optional*, defaults to 4):
            Number of residual streams used by the hyper-connections.
        hc_lowrank (`int`, *optional*, defaults to 320):
            Rank of the learned hyper-connection input mixer.
        ple_layer_ids (`list[int]`, *optional*):
            One-indexed decoder layer ids that use Per-Layer Embedding (PLE).
        ple_embed_dim (`int`, *optional*):
            Total dimension of the embeddings concatenated from all n-gram heads
            in each PLE module. Defaults to `hidden_size`.
        ple_conv_kernel_size (`int`, *optional*, defaults to 4):
            Kernel size of the dilated depthwise convolution in each PLE module.
        ngram_size (`int`, *optional*, defaults to 3):
            Largest token n-gram represented by PLE.
        heads_per_ngram (`int`, *optional*, defaults to 8):
            Number of independently hashed embedding heads per n-gram order.
        ngram_vocab_size_base (`int`, *optional*, defaults to 20000000):
            Lower bound used to derive a distinct prime vocabulary size for each
            hashed n-gram head.
        make_ngram_vocab_size_divisible_by (`int`, *optional*, defaults to 128):
            Divisor used to pad the combined n-gram embedding vocabulary.
        seed (`int`, *optional*, defaults to 1234):
            Seed used to derive the per-layer n-gram hash multipliers.
        split_ngram_parts (`int`, *optional*, defaults to 512):
            Number of checkpoint shards used for each PLE n-gram embedding
            table.
        indexer_n_heads (`int`, *optional*):
            Number of query heads used by the QSA token indexer. Setting this
            enables QSA on full-attention layers.
        indexer_kv_heads (`int`, *optional*):
            Number of indexer key heads. Qwen4-Exp QSA requires one key head.
        indexer_head_dim (`int`, *optional*):
            Dimension of every QSA indexer query and key head.
        indexer_budget (`int`, *optional*):
            Maximum number of tokens selected from complete compressed blocks
            for each query.
        indexer_compress_ratio (`int`, *optional*):
            Number of consecutive token keys averaged into one QSA index block.
        output_gate_type (`str`, *optional*):
            Activation used by the output gate of linear attention. If unset,
            `hidden_act` is used.
        full_attention_interval (`int`, *optional*, defaults to 4):
            Generate a QSA layer every `full_attention_interval` layers when
            `layer_types` is not provided.
    """

    model_type = "qwen4_exp_text"
    keys_to_ignore_at_inference = ["past_key_values"]
    base_model_tp_plan = {
        "layers.*.mlp.shared_expert.gate_proj": "colwise",
        "layers.*.mlp.shared_expert.up_proj": "colwise",
        "layers.*.mlp.shared_expert.down_proj": "rowwise",
        "layers.*.linear_attn.in_proj_qkv": "colwise_gather_output",
        "layers.*.linear_attn.in_proj_z": "colwise_gather_output",
        "layers.*.linear_attn.in_proj_b": "colwise_gather_output",
        "layers.*.linear_attn.in_proj_a": "colwise_gather_output",
        "layers.*.linear_attn.out_proj": "colwise_gather_output",
        "layers.*.self_attn.indexer.index_qk_proj": "colwise_gather_output",
        "layers.*.attn_hyper_connection.input_mix_weight_down": "rowwise_split_input",
        "layers.*.mlp_hyper_connection.input_mix_weight_down": "rowwise_split_input",
        "hyper_connection_mixer.input_mix_weight_down": "rowwise_split_input",
        # It's extremely important to shard this embedding as its size is
        # ~45B == 90 GiB - we shard on dim 1, as the checkpoints for it are
        # sharded on dim0 (this way Concatenate and tp do not work on the same
        # dim and everything is easy)
        "layers.*.ple.ple_embedding.ngram_embedding": "embedding_colwise",
    }
    base_model_pp_plan = None
    base_model_ep_plan = {
        "layers.*.mlp.experts.gate_up_proj": "grouped_gemm",
        "layers.*.mlp.experts.down_proj": "grouped_gemm",
        "layers.*.mlp.experts": "ep_dispatch_experts",
    }
    base_model_fsdp_plan = {
        "embed_tokens": "free_full_weight",
        "layers.*": "free_full_weight",
        "hyper_connection_mixer": "keep_full_weight",
    }
    base_config_key = "text_config"
    ignore_keys_at_rope_validation = {"mrope_section", "mrope_interleaved"}

    def __init__(
        self,
        vocab_size=248320,
        hidden_size=2048,
        num_hidden_layers=40,
        num_attention_heads=16,
        num_key_value_heads=2,
        hidden_act="silu",
        max_position_embeddings=32768,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=True,
        tie_word_embeddings=False,
        rope_parameters=None,
        attention_bias=False,
        attention_dropout=0.0,
        head_dim=256,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        num_experts_per_tok=10,
        num_experts=512,
        output_router_logits=False,
        router_aux_loss_coef=0.001,
        layer_types=None,
        pad_token_id=None,
        bos_token_id=None,
        eos_token_id=None,
        hc_count=4,
        hc_lowrank=320,
        ple_layer_ids=None,
        ple_embed_dim=None,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=20_000_000,
        make_ngram_vocab_size_divisible_by=128,
        seed=1234,
        split_ngram_parts=512,
        indexer_n_heads=None,
        indexer_kv_heads=None,
        indexer_head_dim=None,
        indexer_budget=None,
        indexer_compress_ratio=None,
        norm_topk_prob=True,
        output_gate_type=None,
        full_attention_interval=4,
        **kwargs,
    ):
        # Always use the class model_type, regardless of what a raw checkpoint
        # or an adapter may have placed in the config dict.
        kwargs.pop("model_type", None)

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_parameters = rope_parameters
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.head_dim = head_dim
        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_value_head_dim = linear_value_head_dim
        self.linear_num_key_heads = linear_num_key_heads
        self.linear_num_value_heads = linear_num_value_heads
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.num_experts_per_tok = num_experts_per_tok
        self.num_experts = num_experts
        self.output_router_logits = output_router_logits
        self.router_aux_loss_coef = router_aux_loss_coef
        self.hc_count = hc_count
        self.hc_lowrank = hc_lowrank
        self.ple_conv_kernel_size = ple_conv_kernel_size
        self.ngram_size = ngram_size
        self.heads_per_ngram = heads_per_ngram
        self.ngram_vocab_size_base = ngram_vocab_size_base
        self.make_ngram_vocab_size_divisible_by = make_ngram_vocab_size_divisible_by
        self.seed = seed
        self.split_ngram_parts = split_ngram_parts
        self.indexer_n_heads = indexer_n_heads
        self.indexer_kv_heads = indexer_kv_heads
        self.indexer_head_dim = indexer_head_dim
        self.indexer_budget = indexer_budget
        self.indexer_compress_ratio = indexer_compress_ratio
        self.norm_topk_prob = norm_topk_prob
        self.output_gate_type = output_gate_type
        self.full_attention_interval = full_attention_interval

        self.ple_layer_ids = (
            [] if ple_layer_ids is None else sorted(set(ple_layer_ids))
        )
        self.ple_embed_dim = hidden_size if ple_embed_dim is None else ple_embed_dim

        # Qwen4-Exp keeps the GatedDeltaNet convolution, PLE convolution and
        # n-gram context in separate cache states. Without PLE, only the
        # GatedDeltaNet state is needed.
        self.number_of_conv_states = 3 if self.ple_layer_ids else 1

        if layer_types is None:
            self.layer_types = [
                "linear_attention"
                if (i + 1) % self.full_attention_interval
                else "indexed_attention"
                for i in range(self.num_hidden_layers)
            ]
        else:
            self.layer_types = [
                "indexed_attention"
                if layer_type in _ATTENTION_LAYER_TYPE_ALIASES
                else layer_type
                for layer_type in layer_types
            ]

        super().__init__(**kwargs)
        # Set these AFTER super().__init__() because transformers v4's
        # PretrainedConfig.__init__ has these as explicit params with different
        # defaults (e.g. tie_word_embeddings=True) that would overwrite our
        # values.
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.tie_word_embeddings = tie_word_embeddings

        self.validate_architecture()

    def validate_architecture(self):
        """Validate Qwen4-Exp architecture invariants."""
        unsupported_layer_types = sorted(
            set(self.layer_types) - {"linear_attention", "indexed_attention"}
        )
        if unsupported_layer_types:
            raise ValueError(
                f"Unsupported Qwen4-Exp layer types: {unsupported_layer_types}."
            )
        output_gate_type = self.output_gate_type or self.hidden_act
        if output_gate_type not in {"sigmoid", "silu"}:
            raise ValueError(
                f"Unsupported Qwen4-Exp output gate activation: {output_gate_type}."
            )
        if self.hc_count <= 1:
            raise ValueError(f"Qwen4-Exp requires hc_count > 1, got {self.hc_count}.")
        if self.num_experts <= 0:
            raise ValueError(f"num_experts must be > 0, got {self.num_experts}.")
        if not 0 < self.num_experts_per_tok <= self.num_experts:
            raise ValueError(
                "num_experts_per_tok must be in [1, num_experts], "
                f"got {self.num_experts_per_tok} and {self.num_experts}."
            )
        if self.moe_intermediate_size <= 0 or self.shared_expert_intermediate_size <= 0:
            raise ValueError(
                "moe_intermediate_size and shared_expert_intermediate_size "
                "must be > 0."
            )
        qsa_fields = (
            "indexer_n_heads",
            "indexer_kv_heads",
            "indexer_head_dim",
            "indexer_budget",
            "indexer_compress_ratio",
        )
        qsa_values = {name: getattr(self, name) for name in qsa_fields}
        if any(value is not None for value in qsa_values.values()):
            missing = [name for name, value in qsa_values.items() if value is None]
            if missing:
                raise ValueError(f"QSA config is missing required fields: {missing}.")
            if any(value <= 0 for value in qsa_values.values()):
                raise ValueError(f"QSA config values must be positive: {qsa_values}.")
            if self.indexer_kv_heads != 1:
                raise ValueError("Qwen4-Exp QSA requires indexer_kv_heads=1.")
            if self.indexer_budget % self.indexer_compress_ratio != 0:
                raise ValueError(
                    "indexer_budget must be divisible by indexer_compress_ratio."
                )
            partial_rotary_factor = (self.rope_parameters or {}).get(
                "partial_rotary_factor", 1.0
            )
            rotary_dim = int(self.head_dim * partial_rotary_factor)
            if rotary_dim > self.indexer_head_dim:
                raise ValueError(
                    "Qwen4-Exp attention RoPE dimensions must fit the QSA index "
                    f"head: rotary_dim={rotary_dim}, "
                    f"indexer_head_dim={self.indexer_head_dim}."
                )

        if self.ple_layer_ids:
            ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
            if (
                ngram_heads <= 0
                or self.ple_embed_dim <= 0
                or self.ple_embed_dim % ngram_heads != 0
            ):
                raise ValueError(
                    "ple_embed_dim and the total number of n-gram heads must be "
                    "positive, and ple_embed_dim must be divisible by the number "
                    f"of heads: {self.ple_embed_dim} % {ngram_heads} != 0."
                )
            invalid_ple_layers = [
                layer_id
                for layer_id in self.ple_layer_ids
                if layer_id < 1 or layer_id > self.num_hidden_layers
            ]
            if invalid_ple_layers:
                raise ValueError(
                    "ple_layer_ids must contain one-indexed ids in "
                    f"[1, {self.num_hidden_layers}], got {invalid_ple_layers}."
                )
            non_linear_ple_layers = [
                layer_id
                for layer_id in self.ple_layer_ids
                if self.layer_types[layer_id - 1] != "linear_attention"
            ]
            if non_linear_ple_layers:
                raise ValueError(
                    "Qwen4-Exp PLE is only supported on linear_attention layers, "
                    f"got PLE on layers {non_linear_ple_layers}."
                )
            if self.eos_token_id is None or (
                isinstance(self.eos_token_id, list) and not self.eos_token_id
            ):
                raise ValueError(
                    "eos_token_id must be set when Qwen4-Exp PLE layers are enabled."
                )

    @property
    def index_group_size(self) -> int:
        return self.indexer_compress_ratio


class Qwen4ExpVisionConfig(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of the Qwen4-Exp
    vision model.

    Args:
        out_hidden_size (`int`, *optional*, defaults to 3584):
            The output hidden size of the vision model.
        num_position_embeddings (`int`, *optional*, defaults to 2304):
            The maximum sequence length that this model might ever be used with.
        depth (`int`, *optional*, defaults to 27):
            Number of layers in the vision transformer.
        hidden_size (`int`, *optional*, defaults to 1152):
            Dimension of the hidden representations.
        hidden_act (`str`, *optional*, defaults to `"gelu_pytorch_tanh"`):
            The non-linear activation function in the vision model.
        intermediate_size (`int`, *optional*, defaults to 4304):
            Dimension of the MLP representations.
        num_heads (`int`, *optional*, defaults to 16):
            Number of attention heads in each vision layer.
        in_channels (`int`, *optional*, defaults to 3):
            Number of input image channels.
        patch_size (`int`, *optional*, defaults to 16):
            Size of each image patch.
        spatial_merge_size (`int`, *optional*, defaults to 2):
            Spatial merge size applied to the vision patches.
        temporal_patch_size (`int`, *optional*, defaults to 2):
            Temporal patch size applied to video inputs.
        initializer_range (`float`, *optional*, defaults to 0.02):
            Standard deviation of the truncated normal initializer.
        rope_parameters (`dict`, *optional*):
            Dictionary containing the vision RoPE configuration.
    """

    model_type = "qwen4_exp_vision"
    base_config_key = "vision_config"
    default_rope_type = "axial"
    attribute_map = {"num_attention_heads": "num_heads", "num_hidden_layers": "depth"}
    base_model_fsdp_plan = None

    def __init__(
        self,
        depth=27,
        hidden_size=1152,
        hidden_act="gelu_pytorch_tanh",
        intermediate_size=4304,
        num_heads=16,
        in_channels=3,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=3584,
        num_position_embeddings=2304,
        initializer_range=0.02,
        rope_parameters=None,
        **kwargs,
    ):
        kwargs.pop("model_type", None)
        super().__init__(**kwargs)

        self.depth = depth
        self.hidden_size = hidden_size
        self.hidden_act = hidden_act
        self.intermediate_size = intermediate_size
        self.num_heads = num_heads
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.temporal_patch_size = temporal_patch_size
        self.out_hidden_size = out_hidden_size
        self.num_position_embeddings = num_position_embeddings
        self.initializer_range = initializer_range
        self.rope_parameters = rope_parameters


class Qwen4ExpConfig(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of the Qwen4-Exp
    multimodal model.

    Example:

    ```python
    >>> from vllm.transformers_utils.configs import Qwen4ExpConfig

    >>> configuration = Qwen4ExpConfig()
    >>> configuration.get_text_config()
    ```
    """

    model_type = "qwen4_exp"
    sub_configs = {
        "vision_config": Qwen4ExpVisionConfig,
        "text_config": Qwen4ExpTextConfig,
    }
    base_model_fsdp_plan = None

    def __init__(
        self,
        text_config=None,
        vision_config=None,
        image_token_id=248056,
        video_token_id=248057,
        vision_start_token_id=248053,
        vision_end_token_id=248054,
        tie_word_embeddings=False,
        **kwargs,
    ):
        kwargs.pop("model_type", None)

        if isinstance(vision_config, dict):
            vision_config = self.sub_configs["vision_config"](**vision_config)
        elif vision_config is None:
            vision_config = self.sub_configs["vision_config"]()

        if isinstance(text_config, dict):
            text_config = self.sub_configs["text_config"](**text_config)
        elif text_config is None:
            text_config = self.sub_configs["text_config"]()

        # Force nested model types so raw checkpoint dicts (with qwen4_moe_text,
        # qwen4_moe_vision or qwen4_exp) cannot leave an incorrect instance
        # model_type.
        vision_config.model_type = "qwen4_exp_vision"
        text_config.model_type = "qwen4_exp_text"
        self.vision_config = vision_config
        self.text_config = text_config

        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id
        super().__init__(**kwargs)
        # Set after super().__init__() to avoid v4 PretrainedConfig overwrite
        self.tie_word_embeddings = tie_word_embeddings


__all__ = ["Qwen4ExpConfig", "Qwen4ExpTextConfig", "Qwen4ExpVisionConfig"]
