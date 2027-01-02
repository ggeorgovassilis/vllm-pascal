# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for the per-type Mamba state plumbing (#47 / #41 Plan B).

Covers ``MambaSpec.tp_replicated``/``UniformTypeKVCacheSpecs.is_uniform_type``,
``MambaBase.is_kv_cache_tp_replicated``, ``IsHybrid.get_mamba_state_copy_funcs``,
the multi-spec ``vllm.v1.worker.mamba_utils`` helpers and the GPUModelRunner
copy-func resolution helper. No GPU, model weights or network access required.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaCopySpec,
    MambaStateCopyFuncCalculator,
    MambaStateCopyFuncsByType,
)
from vllm.model_executor.models.interfaces import IsHybrid
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker import mamba_utils as runner_mamba_utils
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

GDN_TYPE = "gdn_attention"
PLE_TYPE = "short_conv"


def _cpu_make_buffer(
    *size: int, dtype: torch.dtype, numpy: bool = True
) -> CpuGpuBuffer:
    return CpuGpuBuffer(
        *size,
        dtype=dtype,
        device=torch.device("cpu"),
        pin_memory=False,
        with_numpy=numpy,
    )


def _gdn_spec(
    *,
    block_size: int = 4,
    num_speculative_blocks: int = 0,
    mamba_cache_mode: str = "align",
    tp_replicated: bool = False,
) -> MambaSpec:
    return MambaSpec(
        shapes=((4, 4), (2, 8, 8)),
        dtypes=(torch.float16, torch.float16),
        block_size=block_size,
        mamba_type=GDN_TYPE,
        mamba_cache_mode=mamba_cache_mode,
        num_speculative_blocks=num_speculative_blocks,
        tp_replicated=tp_replicated,
    )


def _ple_spec(
    *,
    block_size: int = 4,
    num_speculative_blocks: int = 0,
    mamba_cache_mode: str = "align",
    tp_replicated: bool = True,
) -> MambaSpec:
    return MambaSpec(
        shapes=((5, 16),),
        dtypes=(torch.float16,),
        block_size=block_size,
        mamba_type=PLE_TYPE,
        mamba_cache_mode=mamba_cache_mode,
        num_speculative_blocks=num_speculative_blocks,
        tp_replicated=tp_replicated,
    )


def _make_config(
    groups: list[tuple[list[str], MambaSpec]],
    *,
    with_attention_group: bool = False,
) -> KVCacheConfig:
    kv_cache_groups: list[KVCacheGroupSpec] = []
    if with_attention_group:
        kv_cache_groups.append(
            KVCacheGroupSpec(
                ["attn.0"],
                FullAttentionSpec(
                    block_size=4,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        )
    for layer_names, spec in groups:
        kv_cache_groups.append(KVCacheGroupSpec(layer_names, spec))
    return KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=kv_cache_groups,
    )


def _make_two_group_config(
    *,
    gdn_layers: tuple[str, ...] = ("gdn.0",),
    ple_layers: tuple[str, ...] = ("ple.0",),
) -> KVCacheConfig:
    return _make_config(
        [(list(gdn_layers), _gdn_spec()), (list(ple_layers), _ple_spec())]
    )


def _make_forward_context(
    groups: list[tuple[list[str], MambaSpec]],
) -> tuple[dict[str, object], dict[str, list[torch.Tensor]]]:
    forward_context: dict[str, object] = {}
    states_by_layer: dict[str, list[torch.Tensor]] = {}
    for layer_names, spec in groups:
        for layer_name in layer_names:
            states = [
                torch.zeros((32, 2 + index, 3), dtype=torch.float16)
                for index in range(len(spec.shapes))
            ]
            states_by_layer[layer_name] = states
            forward_context[layer_name] = SimpleNamespace(kv_cache=(states,))
    return forward_context, states_by_layer


def _make_recording_copy_func(
    calls: list[tuple[str, list[int], int, int]],
    tag: str,
    num_elements: int,
):
    def copy_func(state, block_ids, cur_block_idx, num_accepted_tokens):
        calls.append((tag, list(block_ids), cur_block_idx, num_accepted_tokens))
        return MambaCopySpec(
            start_addr=state.data_ptr() + cur_block_idx,
            num_elements=num_elements,
        )

    return copy_func


def _make_scheduler_output(
    num_scheduled_tokens: dict[str, int],
) -> SchedulerOutput:
    cached = CachedRequestData.make_empty()
    cached.resumed_req_ids = set()
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=cached,
        num_scheduled_tokens=num_scheduled_tokens,
        total_num_scheduled_tokens=sum(num_scheduled_tokens.values()),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[],
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        preempted_req_ids=None,
    )


# ---------------------------------------------------------------------------
# MambaSpec.tp_replicated / UniformTypeKVCacheSpecs
# ---------------------------------------------------------------------------


def test_mamba_spec_tp_replicated_default_and_equality():
    spec = _gdn_spec()
    assert spec.tp_replicated is False

    replicated = replace(spec, tp_replicated=True)
    assert replicated.tp_replicated is True
    assert replicated != spec
    assert spec == _gdn_spec()
    assert replicated == _gdn_spec(tp_replicated=True)


def test_mamba_spec_tp_replicated_does_not_change_sizes():
    spec = _gdn_spec()
    replicated = replace(spec, tp_replicated=True)
    expected_page_size = (4 * 4 + 2 * 8 * 8) * 2
    assert spec.page_size_bytes == expected_page_size
    assert replicated.page_size_bytes == expected_page_size

    for mode in ("none", "align", "all"):
        vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(mamba_cache_mode=mode),
            model_config=SimpleNamespace(max_model_len=128),
        )
        mode_spec = replace(spec, mamba_cache_mode=mode)
        mode_replicated = replace(mode_spec, tp_replicated=True)
        assert mode_spec.page_size_bytes == expected_page_size
        assert mode_replicated.page_size_bytes == expected_page_size
        assert mode_spec.max_memory_usage_bytes(
            vllm_config
        ) == mode_replicated.max_memory_usage_bytes(vllm_config)


def test_uniform_type_mamba_spec_requires_identical_specs():
    spec = _gdn_spec()
    identical = {
        "layer.0": spec,
        "layer.1": _gdn_spec(),
    }
    assert UniformTypeKVCacheSpecs.is_uniform_type(identical) is True
    assert isinstance(
        UniformTypeKVCacheSpecs.from_specs(identical), UniformTypeKVCacheSpecs
    )

    # A different tp_replicated flag is a different mamba state grouping.
    assert (
        UniformTypeKVCacheSpecs.is_uniform_type(
            {"layer.0": spec, "layer.1": replace(spec, tp_replicated=True)}
        )
        is False
    )
    # A different mamba_type must never be merged (e.g. GDN vs PLE short-conv).
    assert (
        UniformTypeKVCacheSpecs.is_uniform_type(
            {"layer.0": spec, "layer.1": replace(spec, mamba_type=PLE_TYPE)}
        )
        is False
    )
    # Different state shapes/dtypes are not uniform either.
    assert (
        UniformTypeKVCacheSpecs.is_uniform_type(
            {
                "layer.0": spec,
                "layer.1": replace(spec, shapes=((4, 4), (2, 8, 16))),
            }
        )
        is False
    )
    assert (
        UniformTypeKVCacheSpecs.is_uniform_type(
            {
                "layer.0": spec,
                "layer.1": replace(spec, dtypes=(torch.float32, torch.float32)),
            }
        )
        is False
    )
    assert (
        UniformTypeKVCacheSpecs.from_specs(
            {"layer.0": spec, "layer.1": replace(spec, tp_replicated=True)}
        )
        is None
    )


# ---------------------------------------------------------------------------
# MambaBase.is_kv_cache_tp_replicated
# ---------------------------------------------------------------------------


class _FakeMambaLayer(MambaBase):
    @property
    def mamba_type(self) -> str:
        return PLE_TYPE

    def get_state_shape(self):
        return ((5, 16),)

    def get_state_dtype(self):
        return (torch.float16,)


class _ReplicatedMambaLayer(_FakeMambaLayer):
    @property
    def is_kv_cache_tp_replicated(self) -> bool:
        return True


def _make_mamba_vllm_config() -> SimpleNamespace:
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            mamba_block_size=128,
            mamba_page_size_padded=None,
            mamba_cache_mode="align",
        ),
        speculative_config=None,
    )


def test_mamba_base_tp_replicated_hook():
    layer = _FakeMambaLayer()
    assert layer.is_kv_cache_tp_replicated is False
    spec = layer.get_kv_cache_spec(_make_mamba_vllm_config())
    assert isinstance(spec, MambaSpec)
    assert spec.tp_replicated is False
    assert spec.mamba_type == PLE_TYPE
    assert spec.shapes == ((5, 16),)
    assert spec.dtypes == (torch.float16,)
    assert spec.block_size == 128
    assert spec.mamba_cache_mode == "align"

    replicated_layer = _ReplicatedMambaLayer()
    assert replicated_layer.is_kv_cache_tp_replicated is True
    replicated_spec = replicated_layer.get_kv_cache_spec(_make_mamba_vllm_config())
    assert isinstance(replicated_spec, MambaSpec)
    assert replicated_spec.tp_replicated is True
    assert replicated_spec.mamba_type == PLE_TYPE


# ---------------------------------------------------------------------------
# IsHybrid.get_mamba_state_copy_funcs default
# ---------------------------------------------------------------------------


def _noop_copy_func(state, block_ids, cur_block_idx, num_accepted_tokens):
    return MambaCopySpec(start_addr=0, num_elements=1)


_LEGACY_COPY_FUNCS = (_noop_copy_func,)


class _LegacyHybrid(IsHybrid):
    @classmethod
    def get_mamba_state_copy_func(cls):
        return _LEGACY_COPY_FUNCS


def test_is_hybrid_default_maps_every_type_to_legacy_copy_funcs():
    assert _LegacyHybrid.is_hybrid is True
    result = _LegacyHybrid.get_mamba_state_copy_funcs({GDN_TYPE, PLE_TYPE})
    assert result == {
        GDN_TYPE: _LEGACY_COPY_FUNCS,
        PLE_TYPE: _LEGACY_COPY_FUNCS,
    }
    assert _LegacyHybrid.get_mamba_state_copy_funcs(set()) == {}


# ---------------------------------------------------------------------------
# worker.mamba_utils.get_mamba_groups
# ---------------------------------------------------------------------------


def test_get_mamba_groups_returns_per_group_specs_in_order():
    gdn = _gdn_spec()
    ple = _ple_spec()
    config = _make_config(
        [(["gdn.0", "gdn.1"], gdn), (["ple.0"], ple)],
        with_attention_group=True,
    )
    group_ids, specs = runner_mamba_utils.get_mamba_groups(config)
    assert group_ids == [1, 2]
    assert specs == [gdn, ple]
    assert [spec.mamba_type for spec in specs] == [GDN_TYPE, PLE_TYPE]
    assert specs[1].tp_replicated is True


def test_get_mamba_groups_rejects_mismatched_block_size():
    config = _make_config(
        [
            (["gdn.0"], _gdn_spec(block_size=4)),
            (["ple.0"], _ple_spec(block_size=8)),
        ]
    )
    with pytest.raises(AssertionError, match="block_size"):
        runner_mamba_utils.get_mamba_groups(config)


def test_get_mamba_groups_rejects_mismatched_num_speculative_blocks():
    config = _make_config(
        [
            (["gdn.0"], _gdn_spec(num_speculative_blocks=0)),
            (["ple.0"], _ple_spec(num_speculative_blocks=1)),
        ]
    )
    with pytest.raises(AssertionError, match="num_speculative_blocks"):
        runner_mamba_utils.get_mamba_groups(config)


def test_get_mamba_groups_rejects_mismatched_mamba_cache_mode():
    config = _make_config(
        [
            (["gdn.0"], _gdn_spec(mamba_cache_mode="align")),
            (["ple.0"], _ple_spec(mamba_cache_mode="none")),
        ]
    )
    with pytest.raises(AssertionError, match="mamba_cache_mode"):
        runner_mamba_utils.get_mamba_groups(config)


# ---------------------------------------------------------------------------
# MambaCopyBuffers.create
# ---------------------------------------------------------------------------


def test_mamba_copy_buffers_create_sums_per_type_copy_funcs():
    config = _make_two_group_config(
        gdn_layers=("gdn.0", "gdn.1"),
        ple_layers=("ple.0",),
    )
    mapping: MambaStateCopyFuncsByType = {
        GDN_TYPE: MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func(),
        PLE_TYPE: MambaStateCopyFuncCalculator.short_conv_state_copy_func(),
    }
    bufs = runner_mamba_utils.MambaCopyBuffers.create(
        max_num_reqs=3,
        kv_cache_config=config,
        mamba_state_copy_funcs_by_type=mapping,
        make_buffer=_cpu_make_buffer,
    )
    # entries_per_req = 2 gdn layers * 2 copy funcs + 1 ple layer * 1 copy func.
    assert bufs.src_ptrs.np.shape == (3 * 5,)
    assert bufs.dst_ptrs.np.shape == (3 * 5,)
    assert bufs.sizes.np.shape == (3 * 5,)
    assert bufs.offset == 0


def test_mamba_copy_buffers_create_missing_type_raises():
    config = _make_two_group_config()
    mapping: MambaStateCopyFuncsByType = {
        GDN_TYPE: MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func(),
    }
    with pytest.raises(ValueError, match=PLE_TYPE):
        runner_mamba_utils.MambaCopyBuffers.create(
            max_num_reqs=2,
            kv_cache_config=config,
            mamba_state_copy_funcs_by_type=mapping,
            make_buffer=_cpu_make_buffer,
        )


# ---------------------------------------------------------------------------
# collect_mamba_copy_meta
# ---------------------------------------------------------------------------


def test_collect_mamba_copy_meta_selects_per_type_copy_funcs():
    gdn = _gdn_spec()
    ple = _ple_spec()
    groups = [
        (["gdn.0", "gdn.1"], gdn),
        (["ple.0"], ple),
    ]
    config = _make_config(groups)
    forward_context, states = _make_forward_context(groups)
    calls: list[tuple[str, list[int], int, int]] = []
    mapping: MambaStateCopyFuncsByType = {
        GDN_TYPE: (
            _make_recording_copy_func(calls, "gdn.conv", 7),
            _make_recording_copy_func(calls, "gdn.temporal", 9),
        ),
        PLE_TYPE: (_make_recording_copy_func(calls, "ple.conv", 5),),
    }
    copy_bufs = runner_mamba_utils.MambaCopyBuffers.create(
        max_num_reqs=1,
        kv_cache_config=config,
        mamba_state_copy_funcs_by_type=mapping,
        make_buffer=_cpu_make_buffer,
    )
    req_state = SimpleNamespace(block_ids=([10, 11], [20, 21]))
    runner_mamba_utils.collect_mamba_copy_meta(
        copy_bufs=copy_bufs,
        kv_cache_config=config,
        mamba_state_copy_funcs_by_type=mapping,
        mamba_group_ids=[0, 1],
        src_block_idx=0,
        dest_block_idx=1,
        accept_token_bias=1,
        req_state=req_state,
        forward_context=forward_context,
    )

    assert calls == [
        ("gdn.conv", [10, 11], 0, 2),
        ("gdn.temporal", [10, 11], 0, 2),
        ("gdn.conv", [10, 11], 0, 2),
        ("gdn.temporal", [10, 11], 0, 2),
        ("ple.conv", [20, 21], 0, 2),
    ]
    assert copy_bufs.offset == 5

    # Source pointers come from the recording copy funcs; destination pointers
    # use each group's own block table (dest_block_idx=1).
    expected_src = [0, 0, 0, 0, 0]
    for idx, state in enumerate(states["gdn.0"]):
        expected_src[idx] = state.data_ptr()
    for idx, state in enumerate(states["gdn.1"]):
        expected_src[2 + idx] = state.data_ptr()
    expected_src[4] = states["ple.0"][0].data_ptr()
    # cur_block_idx=0 was added to data_ptr() by the recording copy funcs.
    assert copy_bufs.src_ptrs.np[:5].tolist() == expected_src

    expected_dst = [
        states["gdn.0"][0][11].data_ptr(),
        states["gdn.0"][1][11].data_ptr(),
        states["gdn.1"][0][11].data_ptr(),
        states["gdn.1"][1][11].data_ptr(),
        states["ple.0"][0][21].data_ptr(),
    ]
    assert copy_bufs.dst_ptrs.np[:5].tolist() == expected_dst
    assert copy_bufs.sizes.np[:5].tolist() == [
        7 * 2,
        9 * 2,
        7 * 2,
        9 * 2,
        5 * 2,
    ]


def test_collect_mamba_copy_meta_missing_type_raises():
    gdn = _gdn_spec()
    ple = _ple_spec()
    groups = [(["gdn.0"], gdn), (["ple.0"], ple)]
    config = _make_config(groups)
    forward_context, _ = _make_forward_context(groups)
    mapping: MambaStateCopyFuncsByType = {
        GDN_TYPE: MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func(),
    }
    copy_bufs = runner_mamba_utils.MambaCopyBuffers(
        src_ptrs=_cpu_make_buffer(4, dtype=torch.int64),
        dst_ptrs=_cpu_make_buffer(4, dtype=torch.int64),
        sizes=_cpu_make_buffer(4, dtype=torch.int32),
    )
    req_state = SimpleNamespace(block_ids=([10, 11], [20, 21]))
    with pytest.raises(ValueError, match=PLE_TYPE):
        runner_mamba_utils.collect_mamba_copy_meta(
            copy_bufs=copy_bufs,
            kv_cache_config=config,
            mamba_state_copy_funcs_by_type=mapping,
            mamba_group_ids=[0, 1],
            src_block_idx=0,
            dest_block_idx=1,
            accept_token_bias=1,
            req_state=req_state,
            forward_context=forward_context,
        )


# ---------------------------------------------------------------------------
# preprocess_mamba / postprocess_mamba with two mamba specs
# ---------------------------------------------------------------------------


def _patch_do_copy_block(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    copied_offsets: list[int] = []

    def fake_do_mamba_copy_block(copy_bufs):
        copied_offsets.append(copy_bufs.offset)

    monkeypatch.setattr(
        runner_mamba_utils, "do_mamba_copy_block", fake_do_mamba_copy_block
    )
    return copied_offsets


def test_preprocess_mamba_two_groups_selects_per_type_copy_funcs(
    monkeypatch: pytest.MonkeyPatch,
):
    gdn = _gdn_spec()
    ple = _ple_spec()
    groups = [(["gdn.0"], gdn), (["ple.0"], ple)]
    config = _make_config(groups)
    forward_context, states = _make_forward_context(groups)
    calls: list[tuple[str, list[int], int, int]] = []
    mapping: MambaStateCopyFuncsByType = {
        GDN_TYPE: (
            _make_recording_copy_func(calls, "gdn.conv", 7),
            _make_recording_copy_func(calls, "gdn.temporal", 9),
        ),
        PLE_TYPE: (_make_recording_copy_func(calls, "ple.conv", 5),),
    }
    copy_bufs = runner_mamba_utils.MambaCopyBuffers.create(
        max_num_reqs=1,
        kv_cache_config=config,
        mamba_state_copy_funcs_by_type=mapping,
        make_buffer=_cpu_make_buffer,
    )
    copied_offsets = _patch_do_copy_block(monkeypatch)
    req_state = SimpleNamespace(num_computed_tokens=4, block_ids=([10, 11], [20, 21]))
    mamba_state_idx: dict[str, int] = {}
    input_batch = SimpleNamespace(req_ids=["req"], num_accepted_tokens_cpu=[1])
    scheduler_output = _make_scheduler_output({"req": 1})

    runner_mamba_utils.preprocess_mamba(
        scheduler_output,
        config,
        SimpleNamespace(enable_prefix_caching=True),
        mamba_state_idx,
        input_batch,
        {"req": req_state},
        forward_context,
        mapping,
        copy_bufs,
    )

    assert mamba_state_idx == {"req": 1}
    assert calls == [
        ("gdn.conv", [10, 11], 0, 1),
        ("gdn.temporal", [10, 11], 0, 1),
        ("ple.conv", [20, 21], 0, 1),
    ]
    assert copy_bufs.offset == 3
    assert copied_offsets == [3]
    assert copy_bufs.dst_ptrs.np[:3].tolist() == [
        states["gdn.0"][0][11].data_ptr(),
        states["gdn.0"][1][11].data_ptr(),
        states["ple.0"][0][21].data_ptr(),
    ]
    assert input_batch.num_accepted_tokens_cpu[0] == 1


def test_postprocess_mamba_two_groups_selects_per_type_copy_funcs(
    monkeypatch: pytest.MonkeyPatch,
):
    gdn = _gdn_spec()
    ple = _ple_spec()
    groups = [(["gdn.0"], gdn), (["ple.0"], ple)]
    config = _make_config(groups)
    forward_context, states = _make_forward_context(groups)
    calls: list[tuple[str, list[int], int, int]] = []
    mapping: MambaStateCopyFuncsByType = {
        GDN_TYPE: (
            _make_recording_copy_func(calls, "gdn.conv", 7),
            _make_recording_copy_func(calls, "gdn.temporal", 9),
        ),
        PLE_TYPE: (_make_recording_copy_func(calls, "ple.conv", 5),),
    }
    copy_bufs = runner_mamba_utils.MambaCopyBuffers.create(
        max_num_reqs=1,
        kv_cache_config=config,
        mamba_state_copy_funcs_by_type=mapping,
        make_buffer=_cpu_make_buffer,
    )
    copied_offsets = _patch_do_copy_block(monkeypatch)
    req_state = SimpleNamespace(num_computed_tokens=1, block_ids=([10, 11], [20, 21]))
    mamba_state_idx = {"req": 0}
    input_batch = SimpleNamespace(req_ids=["req"], num_accepted_tokens_cpu=[3])
    scheduler_output = _make_scheduler_output({"req": 2})

    runner_mamba_utils.postprocess_mamba(
        scheduler_output,
        config,
        input_batch,
        {"req": req_state},
        mamba_state_idx,
        forward_context,
        mapping,
        copy_bufs,
    )

    # num_tokens_running_state=3, new_num_computed_tokens=5 -> aligned=4,
    # accept_token_bias=1, source and destination block index are both 0.
    assert calls == [
        ("gdn.conv", [10, 11], 0, 2),
        ("gdn.temporal", [10, 11], 0, 2),
        ("ple.conv", [20, 21], 0, 2),
    ]
    assert copy_bufs.offset == 3
    assert copied_offsets == [3]
    assert copy_bufs.dst_ptrs.np[:3].tolist() == [
        states["gdn.0"][0][10].data_ptr(),
        states["gdn.0"][1][10].data_ptr(),
        states["ple.0"][0][20].data_ptr(),
    ]
    assert input_batch.num_accepted_tokens_cpu[0] == 1


def test_preprocess_and_postprocess_mamba_single_spec_unchanged(
    monkeypatch: pytest.MonkeyPatch,
):
    gdn = _gdn_spec()
    groups = [(["gdn.0"], gdn)]
    config = _make_config(groups)
    forward_context, states = _make_forward_context(groups)
    calls: list[tuple[str, list[int], int, int]] = []
    mapping: MambaStateCopyFuncsByType = {
        GDN_TYPE: (
            _make_recording_copy_func(calls, "gdn.conv", 7),
            _make_recording_copy_func(calls, "gdn.temporal", 9),
        ),
    }
    copy_bufs = runner_mamba_utils.MambaCopyBuffers.create(
        max_num_reqs=1,
        kv_cache_config=config,
        mamba_state_copy_funcs_by_type=mapping,
        make_buffer=_cpu_make_buffer,
    )
    copied_offsets = _patch_do_copy_block(monkeypatch)
    req_state = SimpleNamespace(num_computed_tokens=4, block_ids=([10, 11],))
    mamba_state_idx: dict[str, int] = {}
    input_batch = SimpleNamespace(req_ids=["req"], num_accepted_tokens_cpu=[1])

    runner_mamba_utils.preprocess_mamba(
        _make_scheduler_output({"req": 1}),
        config,
        SimpleNamespace(enable_prefix_caching=True),
        mamba_state_idx,
        input_batch,
        {"req": req_state},
        forward_context,
        mapping,
        copy_bufs,
    )
    assert mamba_state_idx == {"req": 1}
    assert calls == [
        ("gdn.conv", [10, 11], 0, 1),
        ("gdn.temporal", [10, 11], 0, 1),
    ]
    assert copy_bufs.offset == 2
    assert copy_bufs.dst_ptrs.np[:2].tolist() == [
        states["gdn.0"][0][11].data_ptr(),
        states["gdn.0"][1][11].data_ptr(),
    ]

    calls.clear()
    post_req_state = SimpleNamespace(num_computed_tokens=1, block_ids=([10, 11],))
    post_input_batch = SimpleNamespace(req_ids=["req"], num_accepted_tokens_cpu=[3])
    runner_mamba_utils.postprocess_mamba(
        _make_scheduler_output({"req": 2}),
        config,
        post_input_batch,
        {"req": post_req_state},
        {"req": 0},
        forward_context,
        mapping,
        copy_bufs,
    )
    assert calls == [
        ("gdn.conv", [10, 11], 0, 2),
        ("gdn.temporal", [10, 11], 0, 2),
    ]
    assert copy_bufs.offset == 2
    assert copied_offsets == [2, 2]


# ---------------------------------------------------------------------------
# GPUModelRunner per-type copy-func resolution
# ---------------------------------------------------------------------------


class _CustomHookModel:
    def __init__(self, mapping: MambaStateCopyFuncsByType):
        self.mapping = mapping
        self.requested_types: set[str] | None = None

    def get_mamba_state_copy_funcs(self, mamba_types):
        self.requested_types = set(mamba_types)
        return {mamba_type: self.mapping[mamba_type] for mamba_type in mamba_types}


class _LegacyHookModel:
    def __init__(self, copy_funcs):
        self.copy_funcs = copy_funcs
        self.calls = 0

    def get_mamba_state_copy_func(self):
        self.calls += 1
        return self.copy_funcs


class _MissingHookModel:
    def __init__(self, mapping: MambaStateCopyFuncsByType):
        self.mapping = mapping

    def get_mamba_state_copy_funcs(self, mamba_types):
        return {
            mamba_type: self.mapping[mamba_type]
            for mamba_type in mamba_types
            if mamba_type in self.mapping
        }


def _make_bare_runner(model, kv_cache_config: KVCacheConfig) -> GPUModelRunner:
    runner = object.__new__(GPUModelRunner)
    runner.model = model
    runner.kv_cache_config = kv_cache_config
    runner.max_num_reqs = 3
    runner._mamba_copy_bufs = None
    runner._make_buffer = _cpu_make_buffer
    return runner


def test_runner_resolves_custom_per_type_copy_funcs():
    gdn_funcs = MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()
    ple_funcs = MambaStateCopyFuncCalculator.short_conv_state_copy_func()
    mapping: MambaStateCopyFuncsByType = {
        GDN_TYPE: gdn_funcs,
        PLE_TYPE: ple_funcs,
    }
    model = _CustomHookModel(mapping)
    runner = _make_bare_runner(model, _make_two_group_config())

    result = runner._get_mamba_state_copy_funcs()

    assert model.requested_types == {GDN_TYPE, PLE_TYPE}
    assert result == mapping


def test_runner_falls_back_to_legacy_copy_func_hook():
    gdn_funcs = MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()
    model = _LegacyHookModel(gdn_funcs)
    runner = _make_bare_runner(model, _make_two_group_config())

    result = runner._get_mamba_state_copy_funcs()

    assert model.calls == 1
    assert result == {
        GDN_TYPE: gdn_funcs,
        PLE_TYPE: gdn_funcs,
    }


def test_runner_rejects_missing_copy_func_types():
    gdn_funcs = MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()
    model = _MissingHookModel({GDN_TYPE: gdn_funcs})
    runner = _make_bare_runner(model, _make_two_group_config())

    with pytest.raises(ValueError, match=PLE_TYPE):
        runner._get_mamba_state_copy_funcs()


def test_runner_get_mamba_copy_bufs_uses_per_type_mapping():
    gdn_funcs = MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()
    ple_funcs = MambaStateCopyFuncCalculator.short_conv_state_copy_func()
    model = _CustomHookModel({GDN_TYPE: gdn_funcs, PLE_TYPE: ple_funcs})
    config = _make_two_group_config(
        gdn_layers=("gdn.0", "gdn.1"),
        ple_layers=("ple.0",),
    )
    runner = _make_bare_runner(model, config)

    bufs = runner._get_mamba_copy_bufs()

    # max_num_reqs=3 * (2 gdn layers * 2 funcs + 1 ple layer * 1 func) = 15.
    assert bufs.src_ptrs.np.shape == (15,)
    assert runner._mamba_copy_bufs is bufs
    assert runner._get_mamba_copy_bufs() is bufs
