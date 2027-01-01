# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn as nn

import vllm.model_executor.offloader.base as offloader_base
from vllm.model_executor.offloader.prefetch import (
    ParamInfo,
    StaticBufferPool,
    _CpuParamOffloader,
    _get_next_prefetch_index,
    _ModuleOffloader,
)

pytestmark = pytest.mark.skip_global_cleanup


def test_prefetch_custom_ops_are_registered() -> None:
    # Importing prefetch registers the ops through prefetch_ops. A ``-> None``
    # schema regression silently skipped registration, and the first forward
    # then failed with ``AttributeError: ... no attribute 'wait_prefetch'``.
    assert hasattr(torch.ops.vllm, "wait_prefetch")
    assert hasattr(torch.ops.vllm, "start_prefetch")


@pytest.mark.parametrize(
    ("module_count", "prefetch_step", "expected_targets"),
    [
        (3, 1, [1, 2, 0]),
        (3, 2, [2, 1, 0]),
        (4, 2, [2, 3, 0, 1]),
        (5, 2, [2, 3, 4, 1, 0]),
        (3, 3, [0, 1, 2]),
        (3, 4, [1, 2, 0]),
    ],
)
def test_next_prefetch_index_preserves_slot_ownership(
    module_count: int,
    prefetch_step: int,
    expected_targets: list[int],
) -> None:
    targets = [
        _get_next_prefetch_index(index, prefetch_step, module_count)
        for index in range(module_count)
    ]

    assert targets == expected_targets
    if prefetch_step < module_count:
        assert all(
            target % prefetch_step == index % prefetch_step
            for index, target in enumerate(targets)
        )


@pytest.mark.parametrize(
    ("dtype", "element_size"),
    [
        (torch.float16, 2),
        (torch.float32, 4),
        (torch.int8, 1),
        (torch.int32, 4),
        (torch.bool, 1),
    ],
)
def test_param_info_num_bytes_uses_dtype_size(
    dtype: torch.dtype,
    element_size: int,
) -> None:
    info = ParamInfo(name="weight", shape=(3, 5), stride=(5, 1), dtype=dtype)

    assert info.num_bytes == 3 * 5 * element_size


def test_cpu_param_offloader_marks_param_deleted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(offloader_base, "is_pin_memory_available", lambda: True)
    monkeypatch.setenv("VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY", "1")

    module = nn.Module()
    module.register_parameter("k_scale", nn.Parameter(torch.ones(1)))
    param_offloader = _CpuParamOffloader(module=module, param_name="k_scale")

    # Mimic process_weights_after_loading deleting a transient KV-cache
    # scale parameter after folding it into permanent buffers.
    del module.k_scale

    param_offloader.sync_cpu_storage()

    assert param_offloader._param_deleted
    assert param_offloader._cpu_storage is None


def test_module_offloader_prunes_deleted_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(offloader_base, "is_pin_memory_available", lambda: True)
    monkeypatch.setenv("VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY", "1")

    module = nn.Module()
    module.register_parameter("weight", nn.Parameter(torch.ones(4)))
    module.register_parameter("k_scale", nn.Parameter(torch.ones(1)))

    module_offloader = object.__new__(_ModuleOffloader)
    module_offloader._param_offloaders = {
        name: _CpuParamOffloader(module=module, param_name=name)
        for name in ("weight", "k_scale")
    }
    deleted_offloader = module_offloader._param_offloaders["k_scale"]

    del module.k_scale
    module_offloader.sync_cpu_storage()

    assert list(module_offloader._param_offloaders) == ["weight"]
    assert deleted_offloader._param_deleted
    assert module_offloader._param_offloaders["weight"]._cpu_storage is not None


def test_offload_to_cpu_respects_disable_pin_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(offloader_base, "is_pin_memory_available", lambda: True)
    monkeypatch.setenv("VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY", "1")

    module = nn.Linear(4, 4, bias=False)
    param_offloader = _CpuParamOffloader(module=module, param_name="weight")

    assert param_offloader._cpu_storage is not None
    assert not param_offloader._cpu_storage.is_pinned()


def test_sync_cpu_storage_respects_disable_pin_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(offloader_base, "is_pin_memory_available", lambda: True)
    monkeypatch.setenv("VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY", "1")

    module = nn.Linear(4, 4, bias=False)
    param_offloader = _CpuParamOffloader(module=module, param_name="weight")

    # Mimic device_loading_context replacing param.data with a fresh CPU tensor.
    param = module.weight
    assert param is not None
    param.data = param.data.clone()
    param_offloader.sync_cpu_storage()

    assert param_offloader._cpu_storage is not None
    assert not param_offloader._cpu_storage.is_pinned()


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="pinned memory allocation requires a CUDA device",
)
def test_offload_to_cpu_pins_memory_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(offloader_base, "is_pin_memory_available", lambda: True)
    monkeypatch.setenv("VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY", "0")

    module = nn.Linear(4, 4, bias=False).cuda()
    param_offloader = _CpuParamOffloader(module=module, param_name="weight")

    assert param_offloader._cpu_storage is not None
    assert param_offloader._cpu_storage.is_pinned()


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="prefetch static buffers require a CUDA device",
)
def test_start_onload_allows_unpinned_storage_when_pin_memory_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(offloader_base, "is_pin_memory_available", lambda: True)
    monkeypatch.setenv("VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY", "1")

    module = nn.Linear(4, 4, bias=False).cuda()
    module_offloader = _ModuleOffloader(
        mode="cpu",
        module=module,
        copy_stream=torch.cuda.Stream(),
        whitelist_param_names=["weight"],
        layer_idx=0,
    )

    module_offloader.sync_cpu_storage()
    pool = StaticBufferPool(
        param_infos=module_offloader.get_param_infos(),
        slot_capacity=1,
        device=torch.device("cuda"),
    )
    module_offloader.assign_buffer_slot(pool, slot_idx=0)

    param_offloader = module_offloader._param_offloaders["weight"]
    assert param_offloader._cpu_storage is not None
    assert not param_offloader._cpu_storage.is_pinned()

    module_offloader.start_onload_to_static()
    module_offloader.copy_stream.synchronize()

    assert param_offloader._gpu_buffer is not None
    assert torch.equal(param_offloader._gpu_buffer.cpu(), param_offloader._cpu_storage)
