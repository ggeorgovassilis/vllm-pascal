# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import uuid
from typing import Any

import pytest
import torch
from torch.library import Library, infer_schema

import vllm.utils.torch_utils as torch_utils
from vllm.utils.torch_utils import (
    common_broadcastable_dtype,
    current_stream,
    is_lossless_cast,
)


@pytest.mark.parametrize(
    ("src_dtype", "tgt_dtype", "expected_result"),
    [
        # Different precision_levels
        (torch.bool, torch.int8, True),
        (torch.bool, torch.float16, True),
        (torch.bool, torch.complex32, True),
        (torch.int64, torch.bool, False),
        (torch.int64, torch.float16, True),
        (torch.int64, torch.complex32, True),
        (torch.float64, torch.bool, False),
        (torch.float64, torch.int8, False),
        (torch.float64, torch.complex32, True),
        (torch.complex128, torch.bool, False),
        (torch.complex128, torch.int8, False),
        (torch.complex128, torch.float16, False),
        # precision_level=0
        (torch.bool, torch.bool, True),
        # precision_level=1
        (torch.int8, torch.int16, True),
        (torch.int16, torch.int8, False),
        (torch.uint8, torch.int8, False),
        (torch.int8, torch.uint8, False),
        # precision_level=2
        (torch.float16, torch.float32, True),
        (torch.float32, torch.float16, False),
        (torch.bfloat16, torch.float32, True),
        (torch.float32, torch.bfloat16, False),
        # precision_level=3
        (torch.complex32, torch.complex64, True),
        (torch.complex64, torch.complex32, False),
    ],
)
def test_is_lossless_cast(src_dtype, tgt_dtype, expected_result):
    assert is_lossless_cast(src_dtype, tgt_dtype) == expected_result


@pytest.mark.parametrize(
    ("dtypes", "expected_result"),
    [
        ([torch.bool], torch.bool),
        ([torch.bool, torch.int8], torch.int8),
        ([torch.bool, torch.int8, torch.float16], torch.float16),
        ([torch.bool, torch.int8, torch.float16, torch.complex32], torch.complex32),  # noqa: E501
    ],
)
def test_common_broadcastable_dtype(dtypes, expected_result):
    assert common_broadcastable_dtype(dtypes) == expected_result


def test_normalize_op_func_annotations_accepts_none_return():
    # get_type_hints() resolves ``-> None`` to ``NoneType``; infer_schema
    # rejects that and expects plain ``None`` for a ``-> ()`` signature.
    def op(input_tensor: torch.Tensor, layer_idx: int) -> None:
        pass

    torch_utils._normalize_op_func_annotations(op)

    assert op.__annotations__ == {
        "input_tensor": torch.Tensor,
        "layer_idx": int,
        "return": None,
    }
    assert infer_schema(op, mutates_args=["input_tensor"]).endswith(") -> ()")


def test_normalize_op_func_annotations_stringified_none_return():
    # ``from __future__ import annotations`` (used by prefetch_ops.py) stores
    # string annotations that get_type_hints() resolves the same way.
    namespace: dict[str, Any] = {"torch": torch}
    exec(
        "from __future__ import annotations\n"
        "def op(input_tensor: torch.Tensor, layer_idx: int) -> None:\n"
        "    pass\n",
        namespace,
    )
    op = namespace["op"]
    assert op.__annotations__["return"] == "None"

    torch_utils._normalize_op_func_annotations(op)

    assert op.__annotations__ == {
        "input_tensor": torch.Tensor,
        "layer_idx": int,
        "return": None,
    }
    assert infer_schema(op, mutates_args=["input_tensor"]).endswith(") -> ()")


def test_direct_register_custom_op_accepts_none_return():
    # Use a unique private library so the test does not touch torch.ops.vllm
    # and cannot collide with other test runs in the same process.
    namespace = f"vllm_test_none_return_{uuid.uuid4().hex}"
    target_lib = Library(namespace, "FRAGMENT")

    def op(input_tensor: torch.Tensor, layer_idx: int) -> None:
        pass

    torch_utils.direct_register_custom_op(
        op_name="none_return_op",
        op_func=op,
        mutates_args=["input_tensor"],
        target_lib=target_lib,
        dispatch_key="CPU",
    )

    op_packet = getattr(torch.ops, namespace)
    assert hasattr(op_packet, "none_return_op")
    assert str(op_packet.none_return_op.default._schema).endswith(") -> ()")


def test_normalize_fixed_tuple_return_annotation_stays_tuple():
    # Fixed-length tuple returns are supported by infer_schema and must keep
    # their tuple type: converting them to List makes the custom op return a
    # list at runtime (breaks DefaultMoERunner._reduce_output for
    # moe_forward_shared / models with shared experts).
    def op(input_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return input_tensor, input_tensor

    torch_utils._normalize_op_func_annotations(op)

    assert op.__annotations__["return"] == tuple[torch.Tensor, torch.Tensor]
    schema = infer_schema(op, mutates_args=[])
    assert schema.endswith(") -> (Tensor, Tensor)")


def test_normalize_variadic_tuple_and_sequence_return_annotations_become_list():
    # Variadic tuples and Sequence[...] are rejected by infer_schema; those
    # annotations are the reason _normalize_infer_schema_annotation exists.
    def op_tuple(input_tensor: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (input_tensor,)

    def op_sequence(input_tensor: torch.Tensor) -> list[torch.Tensor]:
        return [input_tensor]

    for op in (op_tuple, op_sequence):
        torch_utils._normalize_op_func_annotations(op)
        assert infer_schema(op, mutates_args=[]).endswith(") -> Tensor[]")


def _test_stream_thread(main_expected_stream: torch.cuda.Stream):
    import threading

    child_stream = torch.cuda.Stream()
    thread_stream_ready = threading.Event()
    thread_can_exit = threading.Event()

    def child_thread_func():
        with torch.cuda.stream(child_stream):
            thread_stream_ready.set()
            thread_can_exit.wait(timeout=10)

    child_thread = threading.Thread(target=child_thread_func)
    child_thread.start()

    try:
        assert thread_stream_ready.wait(timeout=5), (
            "Child thread failed to enter stream context in time"
        )

        main_current_stream = current_stream()

        assert main_current_stream != child_stream, (
            "Main thread's current_stream was contaminated by child thread"
        )
        assert main_current_stream == main_expected_stream, (
            f"Main thread's stream changed unexpectedly. "
            f"Expected {main_expected_stream}, got {main_current_stream}"
        )

        thread_can_exit.set()

    finally:
        child_thread.join(timeout=5)
        if child_thread.is_alive():
            pytest.fail("Child thread failed to exit properly")


def test_current_stream_multithread():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    main_dedicated_stream = current_stream()

    assert main_dedicated_stream.cuda_stream != 0, (
        "ROCm/CUDA should create a dedicated stream, not use default stream (0x0)"
    )

    main_stream_again = current_stream()
    assert main_stream_again == main_dedicated_stream, (
        "Multiple calls to current_stream should return the same dedicated stream"
    )

    _test_stream_thread(main_dedicated_stream)
