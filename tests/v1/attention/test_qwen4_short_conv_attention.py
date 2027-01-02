# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the Qwen4 PLE short-conv backend and attention layer base.

Covers the M13 short-conv/PLE metadata builders (checkpoint + spec-decode
paths) and the M14 ``AttentionLayerBase`` API additions (#54).
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionBackend,
    PleShortConvAttentionMetadata,
    PleShortConvAttentionMetadataBuilder,
    ShortConvAttentionBackend,
    ShortConvAttentionMetadata,
    ShortConvAttentionMetadataBuilder,
)
from vllm.v1.attention.selector import get_mamba_attn_backend
from vllm.v1.kv_cache_interface import MambaSpec

BLOCK_SIZE = 4


def _make_spec(
    *,
    block_size: int = BLOCK_SIZE,
    num_speculative_blocks: int = 0,
    mamba_cache_mode: str = "align",
) -> MambaSpec:
    return MambaSpec(
        shapes=((5, 16),),
        dtypes=(torch.float16,),
        block_size=block_size,
        mamba_type="short_conv",
        mamba_cache_mode=mamba_cache_mode,
        num_speculative_blocks=num_speculative_blocks,
        tp_replicated=True,
    )


class _CheckpointLayer(MambaBase):
    """Minimal Mamba layer used to provide a checkpoint alignment to builders."""

    def __init__(self, alignment: int | None):
        self._alignment = alignment

    @property
    def mamba_type(self) -> str:
        return "short_conv"

    def get_state_shape(self):
        return ((5, 16),)

    def get_state_dtype(self):
        return (torch.float16,)

    def get_cache_checkpoint_alignment(self) -> int | None:
        return self._alignment


def _make_config(
    *,
    enable_prefix_caching: bool = True,
    mamba_cache_mode: str = "align",
    max_num_seqs: int = 8,
    num_speculative_tokens: int = 0,
    cudagraph_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    max_cudagraph_capture_size: int | None = None,
    max_model_len: int = 256,
    checkpoint_alignment: int | None = None,
):
    static_forward_context = {}
    if checkpoint_alignment is not None:
        static_forward_context["layer.0"] = _CheckpointLayer(checkpoint_alignment)
    speculative_config = None
    if num_speculative_tokens > 0:
        speculative_config = SimpleNamespace(
            num_speculative_tokens=num_speculative_tokens,
            parallel_drafting=False,
        )
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            enable_prefix_caching=enable_prefix_caching,
            mamba_cache_mode=mamba_cache_mode,
            mamba_block_size=BLOCK_SIZE,
            mamba_page_size_padded=None,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=cudagraph_mode,
            max_cudagraph_capture_size=max_cudagraph_capture_size,
            static_forward_context=static_forward_context,
        ),
        speculative_config=speculative_config,
        num_speculative_tokens=num_speculative_tokens,
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        model_config=SimpleNamespace(max_model_len=max_model_len),
    )


def _block_table(num_reqs: int, num_cols: int = 8) -> torch.Tensor:
    """Row i, column c holds ``10*i + c + 1`` so gathered slots are distinct."""
    return torch.tensor(
        [[10 * i + c + 1 for c in range(num_cols)] for i in range(num_reqs)],
        dtype=torch.int32,
    )


def _make_common_metadata(
    query_lens: list[int],
    seq_lens: list[int],
    *,
    block_table: torch.Tensor | None = None,
    checkpoints: dict[int, tuple[int, int]] | None = None,
) -> CommonAttentionMetadata:
    query_start_loc = [0]
    for query_len in query_lens:
        query_start_loc.append(query_start_loc[-1] + query_len)
    qsl = torch.tensor(query_start_loc, dtype=torch.int32)
    if block_table is None:
        block_table = _block_table(len(query_lens))
    return CommonAttentionMetadata(
        query_start_loc=qsl,
        query_start_loc_cpu=qsl.clone(),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        num_reqs=len(query_lens),
        num_actual_tokens=query_start_loc[-1],
        max_query_len=max(query_lens),
        max_seq_len=max(seq_lens),
        block_table_tensor=block_table,
        slot_mapping=torch.zeros(query_start_loc[-1], dtype=torch.int64),
        mamba_prefill_checkpoints=checkpoints,
    )


def _make_builder(
    builder_cls: type,
    *,
    config=None,
    spec: MambaSpec | None = None,
    device: torch.device | None = None,
):
    return builder_cls(
        spec or _make_spec(),
        ["layer.0"],
        config or _make_config(),
        device or torch.device("cpu"),
    )


# ---------------------------------------------------------------------------
# Backend names / selection (M13)
# ---------------------------------------------------------------------------


def test_short_conv_and_ple_backend_names_and_builders():
    assert ShortConvAttentionBackend.get_name() == "SHORT_CONV_ATTN"
    assert (
        ShortConvAttentionBackend.get_builder_cls()
        is ShortConvAttentionMetadataBuilder
    )
    assert ShortConvAttentionBackend.is_ssm() is True
    assert ShortConvAttentionBackend.supports_batch_invariance() is True

    assert PleShortConvAttentionBackend.get_name() == "PLE_SHORT_CONV_ATTN"
    assert (
        PleShortConvAttentionBackend.get_builder_cls()
        is PleShortConvAttentionMetadataBuilder
    )
    assert PleShortConvAttentionBackend.is_ssm() is True
    assert PleShortConvAttentionBackend.supports_batch_invariance() is False

    assert get_mamba_attn_backend("short_conv") is ShortConvAttentionBackend
    assert (
        get_mamba_attn_backend(MambaAttentionBackendEnum.SHORT_CONV)
        is ShortConvAttentionBackend
    )


# ---------------------------------------------------------------------------
# ShortConvAttentionMetadataBuilder checkpoint path
# ---------------------------------------------------------------------------


def test_short_conv_builder_builds_checkpoint_for_prefill_rows():
    config = _make_config(enable_prefix_caching=True, checkpoint_alignment=4)
    builder = _make_builder(ShortConvAttentionMetadataBuilder, config=config)
    # Mixed batch: one decode row followed by one prefill row.
    m = _make_common_metadata(
        [1, 3],
        [4, 5],
        checkpoints={1: (2, 7)},
    )

    metadata = builder.build(0, m)

    assert isinstance(metadata, ShortConvAttentionMetadata)
    assert metadata.num_decodes == 1
    assert metadata.num_prefills == 1
    assert metadata.checkpoint is not None
    # Only the trailing prefill row is exported by the base short-conv.
    assert metadata.checkpoint.offsets == [2]
    assert metadata.checkpoint.query_lens == [3]
    assert metadata.checkpoint.checkpoint_offsets.tolist() == [2]
    assert metadata.checkpoint.state_indices.tolist() == [7]


def test_short_conv_builder_no_checkpoint_without_prefix_caching():
    config = _make_config(enable_prefix_caching=False, checkpoint_alignment=4)
    builder = _make_builder(ShortConvAttentionMetadataBuilder, config=config)
    m = _make_common_metadata([1, 3], [4, 5], checkpoints={1: (2, 7)})

    metadata = builder.build(0, m)

    assert metadata.num_prefills == 1
    assert metadata.checkpoint is None


# ---------------------------------------------------------------------------
# PleShortConvAttentionMetadataBuilder non-spec paths
# ---------------------------------------------------------------------------


def test_ple_builder_decode_only():
    builder = _make_builder(
        PleShortConvAttentionMetadataBuilder,
        config=_make_config(checkpoint_alignment=4),
    )
    # seq_lens [4, 8] -> start block indices [0, 1].
    m = _make_common_metadata([1, 1], [4, 8])

    metadata = builder.build(0, m)

    assert isinstance(metadata, PleShortConvAttentionMetadata)
    assert metadata.num_prefills == 0
    assert metadata.num_decodes == 2
    assert metadata.num_decode_tokens == 2
    assert metadata.num_spec_decodes == 0
    assert metadata.num_spec_decode_tokens == 0
    assert metadata.num_actual_tokens == 2
    assert metadata.spec_query_len == 1
    assert metadata.max_prefill_query_len == 0
    assert metadata.state_indices_tensor.tolist() == [1, 12]
    assert metadata.has_initial_states_d.tolist() == [True, True]
    assert metadata.has_initial_states_p is None
    assert metadata.query_start_loc.tolist() == [0, 1, 2]
    assert metadata.non_spec_query_start_loc.tolist() == [0, 1, 2]
    assert metadata.spec_sequence_masks is None
    assert metadata.checkpoint is None


def test_ple_builder_prefill_only_with_checkpoint():
    config = _make_config(enable_prefix_caching=True, checkpoint_alignment=4)
    builder = _make_builder(PleShortConvAttentionMetadataBuilder, config=config)
    # seq_lens [3, 6] -> computed tokens [0, 2]; start block indices [0, 1].
    m = _make_common_metadata(
        [3, 4],
        [3, 6],
        checkpoints={0: (2, 7)},
    )

    metadata = builder.build(0, m)

    assert metadata.num_prefills == 2
    assert metadata.num_prefill_tokens == 7
    assert metadata.num_decodes == 0
    assert metadata.num_decode_tokens == 0
    assert metadata.num_actual_tokens == 7
    assert metadata.max_prefill_query_len == 4
    assert metadata.state_indices_tensor.tolist() == [1, 12]
    assert metadata.has_initial_states_p.tolist() == [False, True]
    assert metadata.has_initial_states_d is None
    assert metadata.query_start_loc.tolist() == [0, 3, 7]
    assert metadata.non_spec_query_start_loc.tolist() == [0, 3, 7]
    # PLE exports over all non-spec rows (no decode rows here).
    assert metadata.checkpoint is not None
    assert metadata.checkpoint.offsets == [2, 0]
    assert metadata.checkpoint.query_lens == [3, 4]
    assert metadata.checkpoint.checkpoint_offsets.tolist() == [2, 0]
    assert metadata.checkpoint.state_indices.tolist() == [7, 0]


@pytest.mark.parametrize(
    "config_kwargs,checkpoints",
    [
        # Prefix caching disabled -> no checkpoint alignment -> no checkpoint.
        (
            {"enable_prefix_caching": False, "checkpoint_alignment": 4},
            {0: (2, 7)},
        ),
        # No registered Mamba layer -> helper returns None.
        (
            {"enable_prefix_caching": True, "checkpoint_alignment": None},
            {0: (2, 7)},
        ),
        # No scheduler-planned checkpoints for this batch.
        (
            {"enable_prefix_caching": True, "checkpoint_alignment": 4},
            None,
        ),
    ],
)
def test_ple_builder_prefill_only_without_checkpoint(config_kwargs, checkpoints):
    builder = _make_builder(
        PleShortConvAttentionMetadataBuilder,
        config=_make_config(**config_kwargs),
    )
    m = _make_common_metadata([3, 4], [3, 6], checkpoints=checkpoints)

    metadata = builder.build(0, m)

    assert metadata.num_prefills == 2
    assert metadata.has_initial_states_p.tolist() == [False, True]
    assert metadata.checkpoint is None


@pytest.mark.parametrize(
    "mamba_cache_mode,expected_state_indices",
    [
        ("align", [1, 12, 23]),
        ("none", [1, 11, 21]),
        ("all", [1, 11, 21]),
    ],
)
def test_ple_builder_mixed_decode_and_prefill(
    mamba_cache_mode, expected_state_indices
):
    config = _make_config(
        enable_prefix_caching=True,
        checkpoint_alignment=4,
        mamba_cache_mode=mamba_cache_mode,
    )
    builder = _make_builder(
        PleShortConvAttentionMetadataBuilder,
        config=config,
        spec=_make_spec(mamba_cache_mode=mamba_cache_mode),
    )
    # Computed tokens [3, 7, 6]; start block indices [0, 1, 2].
    m = _make_common_metadata(
        [1, 1, 4],
        [4, 8, 10],
        checkpoints={2: (3, 9)},
    )

    metadata = builder.build(0, m)

    assert metadata.num_decodes == 2
    assert metadata.num_prefills == 1
    assert metadata.num_decode_tokens == 2
    assert metadata.num_prefill_tokens == 4
    assert metadata.num_actual_tokens == 6
    assert metadata.spec_query_len == 1
    assert metadata.max_prefill_query_len == 4
    # Decode slots followed by prefill slots (first block-table column for
    # "none"/"all", aligned start block for "align").
    assert metadata.state_indices_tensor.tolist() == expected_state_indices
    assert metadata.has_initial_states_d.tolist() == [True, True]
    assert metadata.has_initial_states_p.tolist() == [True]
    assert metadata.query_start_loc.tolist() == [0, 1, 2, 6]
    assert metadata.non_spec_query_start_loc.tolist() == [0, 1, 2, 6]
    assert metadata.checkpoint is not None
    # PLE exports over all non-spec rows: decodes carry zero offsets.
    assert metadata.checkpoint.offsets == [0, 0, 3]
    assert metadata.checkpoint.query_lens == [1, 1, 4]
    assert metadata.checkpoint.checkpoint_offsets.tolist() == [0, 0, 3]
    assert metadata.checkpoint.state_indices.tolist() == [0, 0, 9]


# ---------------------------------------------------------------------------
# PleShortConvAttentionMetadataBuilder full CUDA graph + build_for_cudagraph
# ---------------------------------------------------------------------------


def test_ple_builder_decode_only_full_cudagraph_uses_persistent_buffers():
    config = _make_config(
        cudagraph_mode=CUDAGraphMode.FULL,
        max_num_seqs=4,
        checkpoint_alignment=4,
    )
    builder = _make_builder(PleShortConvAttentionMetadataBuilder, config=config)
    assert builder.use_full_cuda_graph is True
    assert builder.decode_cudagraph_max_bs == 4
    assert builder.decode_cudagraph_max_tokens == 4
    m = _make_common_metadata([1, 1], [4, 8])

    metadata = builder.build(0, m)

    assert metadata.num_decodes == 2
    assert metadata.num_prefills == 0
    assert metadata.state_indices_tensor.tolist() == [1, 12]
    assert metadata.has_initial_states_d.tolist() == [True, True]
    # Both decode state indices and initial-state flags use persistent buffers.
    assert (
        metadata.state_indices_tensor.data_ptr()
        == builder.state_indices_tensor_d.data_ptr()
    )
    assert (
        metadata.has_initial_states_d.data_ptr()
        == builder.has_initial_states_d.data_ptr()
    )


def test_ple_builder_decode_cudagraph_sizes_capped_by_capture_size():
    config = _make_config(
        cudagraph_mode=CUDAGraphMode.FULL,
        max_num_seqs=4,
        num_speculative_tokens=2,
        max_cudagraph_capture_size=5,
        checkpoint_alignment=4,
    )
    builder = _make_builder(
        PleShortConvAttentionMetadataBuilder,
        config=config,
        spec=_make_spec(num_speculative_blocks=2),
    )
    assert builder.num_spec == 2
    assert builder.decode_cudagraph_max_bs == 4
    assert builder.decode_cudagraph_max_tokens == 5


def test_ple_builder_build_for_cudagraph_capture_smoke():
    builder = _make_builder(
        PleShortConvAttentionMetadataBuilder,
        config=_make_config(checkpoint_alignment=4),
    )
    m = _make_common_metadata([1, 1], [4, 8])

    metadata = builder.build_for_cudagraph_capture(m)

    assert metadata.num_decodes == 2
    assert metadata.num_prefills == 0
    assert metadata.state_indices_tensor.tolist() == [1, 12]
    assert metadata.has_initial_states_d.tolist() == [True, True]


# ---------------------------------------------------------------------------
# PleShortConvAttentionMetadataBuilder spec-decode path
# ---------------------------------------------------------------------------


def test_ple_builder_spec_decode_mixed_batch():
    config = _make_config(
        num_speculative_tokens=2,
        max_num_seqs=8,
        enable_prefix_caching=True,
        checkpoint_alignment=4,
    )
    builder = _make_builder(
        PleShortConvAttentionMetadataBuilder,
        config=config,
        spec=_make_spec(num_speculative_blocks=2),
    )
    assert builder.use_spec_decode is True
    # Requests: spec (qlen 3, draft 2), plain decode (qlen 1), prefill (qlen 4),
    # spec (qlen 3, draft 2).
    query_lens = [3, 1, 4, 3]
    seq_lens = [13, 5, 8, 11]
    block_table = _block_table(4)
    num_accepted_tokens = torch.tensor([3, 5, 1, 2], dtype=torch.int32)
    num_decode_draft_tokens_cpu = torch.tensor([2, -1, -1, 2], dtype=torch.int32)
    m = _make_common_metadata(
        query_lens,
        seq_lens,
        block_table=block_table,
        checkpoints={2: (3, 99)},
    )

    metadata = builder.build(
        0,
        m,
        num_accepted_tokens=num_accepted_tokens,
        num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
    )

    assert metadata.num_spec_decodes == 2
    assert metadata.num_spec_decode_tokens == 6
    assert metadata.num_decodes == 1
    assert metadata.num_prefills == 1
    assert metadata.num_decode_tokens == 1
    assert metadata.num_prefill_tokens == 4
    assert metadata.num_actual_tokens == 11
    assert metadata.spec_query_len == 3
    assert metadata.max_prefill_query_len == 4

    # Non-spec state slots are decodes then prefills (rows [1, 2]); spec state
    # slots only cover the spec rows (rows [0, 3]).
    assert metadata.state_indices_tensor.tolist() == [12, 22]
    assert metadata.state_indices_tensor_d.tolist() == [12]
    assert metadata.state_indices_tensor_p.tolist() == [22]
    assert metadata.spec_state_indices_tensor.tolist() == [4, 33]
    assert metadata.spec_sequence_masks.tolist() == [True, False, False, True]
    assert metadata.num_accepted_tokens.tolist() == [3, 2]
    assert metadata.spec_query_start_loc.tolist() == [0, 3, 6]
    assert metadata.non_spec_query_start_loc.tolist() == [0, 1, 5]
    assert metadata.query_start_loc.tolist() == [0, 3, 4, 8, 11]
    assert metadata.query_start_loc_d.tolist() == [0, 1]
    assert metadata.query_start_loc_p.tolist() == [0, 4]
    assert metadata.has_initial_states_d.tolist() == [True]
    assert metadata.has_initial_states_p.tolist() == [True]
    # Token permutation: spec tokens first, then non-spec decode/prefill tokens.
    assert metadata.spec_token_indx.tolist() == [0, 1, 2, 8, 9, 10]
    assert metadata.non_spec_token_indx.tolist() == [3, 4, 5, 6, 7]

    # Checkpoint rows cover non-spec rows [1, 2]; only row 2 has a checkpoint.
    assert metadata.checkpoint is not None
    assert metadata.checkpoint.offsets == [0, 3]
    assert metadata.checkpoint.query_lens == [1, 4]
    assert metadata.checkpoint.checkpoint_offsets.tolist() == [0, 3]
    assert metadata.checkpoint.state_indices.tolist() == [0, 99]


def test_ple_builder_spec_decode_all_spec_full_cudagraph_capture():
    config = _make_config(
        num_speculative_tokens=2,
        cudagraph_mode=CUDAGraphMode.FULL,
        max_num_seqs=4,
        enable_prefix_caching=True,
        checkpoint_alignment=4,
    )
    builder = _make_builder(
        PleShortConvAttentionMetadataBuilder,
        config=config,
        spec=_make_spec(num_speculative_blocks=2),
    )
    # Two spec-decode requests with qlen 3 each (draft tokens = 2).
    m = _make_common_metadata([3, 3], [13, 11])

    metadata = builder.build_for_cudagraph_capture(m)

    assert metadata.num_spec_decodes == 2
    assert metadata.num_spec_decode_tokens == 6
    assert metadata.num_decodes == 0
    assert metadata.num_prefills == 0
    assert metadata.num_actual_tokens == 6
    assert metadata.max_prefill_query_len == 0
    # start block indices [3, 2] -> slots [4, 13].
    assert metadata.state_indices_tensor.tolist() == []
    assert metadata.spec_state_indices_tensor.tolist() == [4, 13]
    assert metadata.spec_sequence_masks.tolist() == [True, True]
    assert metadata.spec_query_start_loc.tolist() == [0, 3, 6]
    assert metadata.num_accepted_tokens.tolist() == [3, 3]
    assert metadata.num_decode_draft_tokens_cpu.tolist() == [2, 2]
    assert metadata.non_spec_query_start_loc is None
    assert metadata.spec_token_indx is None
    assert metadata.non_spec_token_indx is None
    assert metadata.has_initial_states_d is None
    assert metadata.has_initial_states_p is None
    assert metadata.checkpoint is None
    # Full CUDA graph capture reads from the builder's persistent buffers.
    assert (
        metadata.spec_state_indices_tensor.data_ptr()
        == builder.spec_state_indices_tensor.data_ptr()
    )
    assert (
        metadata.spec_sequence_masks.data_ptr()
        == builder.spec_sequence_masks.data_ptr()
    )
    assert (
        metadata.spec_query_start_loc.data_ptr()
        == builder.spec_query_start_loc.data_ptr()
    )
    assert (
        metadata.num_accepted_tokens.data_ptr()
        == builder.num_accepted_tokens.data_ptr()
    )


# ---------------------------------------------------------------------------
# AttentionLayerBase additions (M14)
# ---------------------------------------------------------------------------


class _FakeAttentionLayer(AttentionLayerBase):
    def get_attn_backend(self):
        return ShortConvAttentionBackend

    def get_kv_cache_spec(self, vllm_config):
        return None


def test_attention_layer_base_new_attributes_and_default_bind_kv_cache():
    layer = _FakeAttentionLayer()
    assert layer.supports_dcp is True
    assert layer.parallel_group is None
    assert layer.is_draft_layer is False
    assert layer.kv_sharing_target_layer_name is None

    sentinel = torch.empty(0)
    layer.bind_kv_cache(sentinel)
    assert layer.kv_cache is sentinel

    class _Overrides(_FakeAttentionLayer):
        supports_dcp = False
        is_draft_layer = True
        kv_sharing_target_layer_name = "target.0"

    other = _Overrides()
    assert other.supports_dcp is False
    assert other.is_draft_layer is True
    assert other.kv_sharing_target_layer_name == "target.0"
