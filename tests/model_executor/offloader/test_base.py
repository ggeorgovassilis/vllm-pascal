# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

import vllm.model_executor.offloader.base as offloader_base
from vllm.model_executor.offloader import should_pin_memory
from vllm.model_executor.offloader.uva import UVAOffloader

pytestmark = pytest.mark.skip_global_cleanup


@pytest.mark.parametrize(
    ("pin_available", "disable_pin_memory", "expected"),
    [
        (True, "0", True),
        (True, "1", False),
        (False, "0", False),
        (False, "1", False),
    ],
)
def test_should_pin_memory(
    monkeypatch: pytest.MonkeyPatch,
    pin_available: bool,
    disable_pin_memory: str,
    expected: bool,
) -> None:
    monkeypatch.setattr(
        offloader_base, "is_pin_memory_available", lambda: pin_available
    )
    monkeypatch.setenv("VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY", disable_pin_memory)

    assert should_pin_memory() is expected


def test_should_pin_memory_is_exported() -> None:
    assert should_pin_memory is offloader_base.should_pin_memory


def test_uva_offloader_respects_disable_pin_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(offloader_base, "is_pin_memory_available", lambda: True)
    monkeypatch.setenv("VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY", "1")

    offloader = UVAOffloader(cpu_offload_max_bytes=0)

    assert offloader.pin_memory is False
