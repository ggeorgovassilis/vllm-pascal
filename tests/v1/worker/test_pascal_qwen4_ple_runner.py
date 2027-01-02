# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for the MRV1 PLE/ngram runner hooks (#47 / #41 Plan A).

These tests exercise the new PLE/ngram state helper, the GPUModelRunner
hooks (``_get_ple_ngram_state``, ``_ple_model_kwargs``, ``_preprocess``,
``_dummy_run``, ``load_model``) and the async-scheduling policy/guard without
requiring a GPU, model weights or network access.
"""

import contextlib
from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

import vllm.config.vllm as vllm_config_module
from vllm.config import CompilationMode, CUDAGraphMode
from vllm.config.vllm import model_config_uses_ple, resolve_async_scheduling
from vllm.forward_context import BatchDescriptor
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker import gpu_model_runner as runner_module
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.v1.worker.ple_ngram_state import (
    PleNgramState,
    compute_ngram_context,
    get_ple_ngram_config,
)

EOS = 0
NGRAM_SIZE = 3
NGRAM_CONTEXT_LEN = NGRAM_SIZE - 1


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


def _make_state(
    *,
    max_num_reqs: int = 4,
    ngram_size: int = NGRAM_SIZE,
    eos_token_id: int = EOS,
) -> PleNgramState:
    return PleNgramState(
        max_num_reqs=max_num_reqs,
        ngram_size=ngram_size,
        eos_token_id=eos_token_id,
        make_buffer=_cpu_make_buffer,
    )


class _FakeInputBatch:
    """Minimal object exposing the InputBatch attributes the helper reads."""

    def __init__(
        self,
        max_num_reqs: int = 4,
        max_model_len: int = 8,
        *,
        num_reqs: int = 0,
        prompt_embed_rows: Iterable[int] = (),
    ) -> None:
        self._num_reqs = num_reqs
        self.token_ids_cpu = np.zeros((max_num_reqs, max_model_len), dtype=np.int32)
        self.num_computed_tokens_cpu = np.zeros(max_num_reqs, dtype=np.int32)
        self.req_prompt_embeds = {
            row: torch.zeros((1, 1), dtype=torch.float32) for row in prompt_embed_rows
        }

    @property
    def num_reqs(self) -> int:
        return self._num_reqs

    def set_row(self, row: int, tokens: list[int], num_computed: int) -> None:
        self.token_ids_cpu[row, : len(tokens)] = tokens
        self.num_computed_tokens_cpu[row] = num_computed


class _RecordingModel:
    """Fake model capturing forward kwargs; optionally exposes the PLE hook."""

    requires_raw_input_tokens = False

    def __init__(self, ple_config: tuple[int, int] | None, *, has_hook: bool = True):
        self._ple_config = ple_config
        self._has_hook = has_hook
        self.calls: list[dict[str, Any]] = []
        self.hook_calls = 0
        self.hidden_size = 4
        if not has_hook:
            # Make sure getattr() does not see a hook at all.
            self.get_ple_ngram_config = None  # type: ignore[assignment]

    def get_ple_ngram_config(self) -> tuple[int, int] | None:
        self.hook_calls += 1
        return self._ple_config

    def embed_input_ids(self, input_ids=None, **kwargs) -> torch.Tensor:
        num_tokens = input_ids.shape[0]
        return torch.zeros((num_tokens, self.hidden_size), dtype=torch.float32)

    def __call__(
        self,
        input_ids=None,
        positions=None,
        intermediate_tensors=None,
        inputs_embeds=None,
        **model_kwargs,
    ) -> torch.Tensor:
        self.calls.append(
            {
                "input_ids": input_ids,
                "positions": positions,
                "intermediate_tensors": intermediate_tensors,
                "inputs_embeds": inputs_embeds,
                **model_kwargs,
            }
        )
        num_tokens = (
            input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
        )
        return torch.zeros((num_tokens, self.hidden_size), dtype=torch.float32)


def _make_runner(
    model: Any,
    *,
    max_num_reqs: int = 4,
    max_num_tokens: int = 16,
    max_model_len: int = 8,
    enable_prompt_embeds: bool = False,
    supports_mm_inputs: bool = False,
    use_async_scheduling: bool = False,
) -> GPUModelRunner:
    """Build a bare GPUModelRunner on CPU buffers without running __init__."""
    runner = object.__new__(GPUModelRunner)
    model_config = SimpleNamespace(
        model="fake-ple-model",
        multimodal_config=None,
        is_encoder_decoder=False,
    )
    parallel_config = SimpleNamespace(
        data_parallel_size=1,
        num_ubatches=1,
        enable_eplb=False,
        tensor_parallel_size=1,
        use_ubatching=False,
    )
    compilation_config = SimpleNamespace(
        mode=CompilationMode.NONE,
        cudagraph_mode=CUDAGraphMode.NONE,
        pass_config=SimpleNamespace(enable_sp=False),
        cudagraph_capture_sizes=None,
        cudagraph_specialize_lora=False,
    )
    observability_config = SimpleNamespace(enable_layerwise_nvtx_tracing=False)
    vllm_config = SimpleNamespace(
        model_config=model_config,
        parallel_config=parallel_config,
        compilation_config=compilation_config,
        observability_config=observability_config,
    )
    runner.vllm_config = vllm_config
    runner.model_config = model_config
    runner.parallel_config = parallel_config
    runner.compilation_config = compilation_config
    runner.scheduler_config = SimpleNamespace(max_num_seqs=max_num_reqs)
    runner.lora_config = None
    runner.speculative_config = None
    runner.load_config = SimpleNamespace(load_format="auto")
    runner.max_num_reqs = max_num_reqs
    runner.max_num_tokens = max_num_tokens
    runner.max_model_len = max_model_len
    runner.device = torch.device("cpu")
    runner.pin_memory = False
    runner.is_pooling_model = False
    runner.enable_prompt_embeds = enable_prompt_embeds
    runner.supports_mm_inputs = supports_mm_inputs
    runner.uses_mrope = False
    runner.uses_xdrope_dim = 0
    runner.uniform_decode_query_len = 1
    runner.use_async_scheduling = use_async_scheduling
    runner.use_aux_hidden_state_outputs = False
    runner.layerwise_nvtx_hooks_registered = False
    runner.prepare_inputs_event = None
    runner.encoder_cache = {}
    runner.model = model
    runner.arange_np = np.arange(
        max(max_num_reqs + 1, max_model_len, max_num_tokens), dtype=np.int64
    )
    runner._ple_ngram_state = None
    runner._ple_ngram_config_resolved = False
    runner._ple_ngram_config = None
    runner._make_buffer = _cpu_make_buffer
    runner.input_ids = _cpu_make_buffer(max_num_tokens, dtype=torch.int32)
    runner.positions = _cpu_make_buffer(max_num_tokens, dtype=torch.int64)
    runner.query_start_loc = _cpu_make_buffer(max_num_reqs + 1, dtype=torch.int32)
    runner.seq_lens = _cpu_make_buffer(max_num_reqs, dtype=torch.int32)
    runner.inputs_embeds = _cpu_make_buffer(
        max_num_tokens, 4, dtype=torch.float32, numpy=False
    )
    runner.is_token_ids = _cpu_make_buffer(max_num_tokens, dtype=torch.bool)
    return runner


def _patch_pp_and_forward_context(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        runner_module,
        "get_pp_group",
        lambda: SimpleNamespace(
            is_first_rank=True,
            is_last_rank=True,
            ranks=[0],
            world_size=1,
        ),
    )
    monkeypatch.setattr(
        runner_module,
        "set_forward_context",
        lambda *args, **kwargs: contextlib.nullcontext(),
    )


# ---------------------------------------------------------------------------
# PleNgramState helper tests
# ---------------------------------------------------------------------------


def test_ple_ngram_state_buffer_shape_dtype_and_validation():
    state = _make_state(max_num_reqs=4, ngram_size=3, eos_token_id=7)
    assert state.ngram_size == 3
    assert state.ngram_context_len == 2
    assert state.eos_token_id == 7
    assert state.ngram_context.cpu.shape == (4, 2)
    assert state.ngram_context.gpu.shape == (4, 2)
    assert state.ngram_context.cpu.dtype == torch.int32
    assert state.ngram_context.gpu.dtype == torch.int32
    # Starts at eos before any fill.
    assert np.all(state.ngram_context.np == 7)

    for kwargs in (
        {"max_num_reqs": 0},
        {"max_num_reqs": True},
        {"ngram_size": 1},
        {"ngram_size": 0},
        {"ngram_size": -2},
        {"ngram_size": 2.0},
        {"ngram_size": "3"},
        {"ngram_size": True},
        {"eos_token_id": 1.5},
        {"eos_token_id": "0"},
        {"eos_token_id": True},
    ):
        params = {
            "max_num_reqs": 4,
            "ngram_size": 3,
            "eos_token_id": EOS,
            **kwargs,
        }
        with pytest.raises(ValueError):
            PleNgramState(make_buffer=_cpu_make_buffer, **params)


def test_ple_ngram_context_first_tokens_and_unused_rows_are_eos():
    state = _make_state(max_num_reqs=4, ngram_size=3, eos_token_id=EOS)
    batch = _FakeInputBatch(max_num_reqs=4, max_model_len=8, num_reqs=2)
    batch.set_row(0, [101, 102, 103, 104], num_computed=0)
    batch.set_row(1, [201, 202, 203, 204], num_computed=2)
    # Stale rows beyond num_reqs must stay EOS even with populated token ids.
    batch.set_row(2, [301, 302, 303], num_computed=3)
    batch.set_row(3, [401, 402, 403], num_computed=3)

    state.fill_from_input_batch(batch)
    state.copy_to_gpu()

    expected = np.array(
        [
            [EOS, EOS],
            [201, 202],
            [EOS, EOS],
            [EOS, EOS],
        ],
        dtype=np.int32,
    )
    np.testing.assert_array_equal(state.ngram_context.np, expected)
    np.testing.assert_array_equal(state.ngram_context.gpu.numpy(), expected)


@pytest.mark.parametrize("ngram_size", [2, 3, 4])
def test_ple_ngram_context_ngram_size_variants(ngram_size: int):
    context_len = ngram_size - 1
    state = _make_state(max_num_reqs=3, ngram_size=ngram_size, eos_token_id=EOS)
    assert state.ngram_context.cpu.shape == (3, context_len)
    prompt = [10, 11, 12, 13, 14, 15, 16]
    num_computed = 5
    batch = _FakeInputBatch(max_num_reqs=3, max_model_len=8, num_reqs=1)
    batch.set_row(0, prompt, num_computed=num_computed)
    state.fill_from_input_batch(batch)
    expected_row0 = [prompt[num_computed - context_len + j] for j in range(context_len)]
    np.testing.assert_array_equal(
        state.ngram_context.np[0], np.array(expected_row0, dtype=np.int32)
    )
    assert np.all(state.ngram_context.np[1:] == EOS)


def test_ple_ngram_context_chunked_prefill_decode_prefix_cache_resume():
    state = _make_state(max_num_reqs=2, ngram_size=4, eos_token_id=EOS)
    prompt = [5, 6, 7, 8, 9, 10]
    batch = _FakeInputBatch(max_num_reqs=2, max_model_len=8, num_reqs=1)
    batch.set_row(0, prompt, num_computed=0)

    # (num_computed, expected last 3 already-computed tokens)
    cases = [
        (0, [EOS, EOS, EOS]),  # first chunk / first token
        (1, [EOS, EOS, prompt[0]]),  # chunk boundary, partially negative
        (2, [EOS, prompt[0], prompt[1]]),  # chunk boundary
        (4, [prompt[1], prompt[2], prompt[3]]),  # later prefill chunk
        (5, [prompt[2], prompt[3], prompt[4]]),  # decode step
        (3, [prompt[0], prompt[1], prompt[2]]),  # prefix-cache hit (cached len)
        (4, [prompt[1], prompt[2], prompt[3]]),  # resumed/recomputed request
    ]
    for num_computed, expected in cases:
        batch.set_row(0, prompt, num_computed=num_computed)
        state.fill_from_input_batch(batch)
        np.testing.assert_array_equal(
            state.ngram_context.np[0], np.array(expected, dtype=np.int32)
        )
        assert np.all(state.ngram_context.np[1] == EOS)

    # Different requests keep independent histories.
    batch.set_row(0, [11, 12, 13, 14], num_computed=4)
    batch.set_row(1, [21, 22, 23, 24], num_computed=2)
    batch._num_reqs = 2
    state.fill_from_input_batch(batch)
    np.testing.assert_array_equal(
        state.ngram_context.np,
        np.array([[12, 13, 14], [EOS, 21, 22]], dtype=np.int32),
    )


def test_ple_ngram_context_prompt_embed_rows_stay_eos():
    state = _make_state(max_num_reqs=3, ngram_size=3, eos_token_id=EOS)
    batch = _FakeInputBatch(
        max_num_reqs=3, max_model_len=8, num_reqs=2, prompt_embed_rows={0, 1}
    )
    batch.set_row(0, [10, 11, 12, 13], num_computed=3)
    batch.set_row(1, [20, 21, 22, 23], num_computed=2)
    state.fill_from_input_batch(batch)
    assert np.all(state.ngram_context.np == EOS)

    # Only the prompt-embed row is suppressed; a normal row still fills.
    batch = _FakeInputBatch(
        max_num_reqs=3, max_model_len=8, num_reqs=2, prompt_embed_rows={1}
    )
    batch.set_row(0, [10, 11, 12, 13], num_computed=3)
    batch.set_row(1, [20, 21, 22, 23], num_computed=2)
    state.fill_from_input_batch(batch)
    np.testing.assert_array_equal(
        state.ngram_context.np[0], np.array([11, 12], dtype=np.int32)
    )
    assert np.all(state.ngram_context.np[1] == EOS)
    assert np.all(state.ngram_context.np[2] == EOS)


def test_ple_ngram_fill_dummy_and_fixed_buffers():
    state = _make_state(max_num_reqs=4, ngram_size=3, eos_token_id=9)
    batch = _FakeInputBatch(max_num_reqs=4, max_model_len=8, num_reqs=2)
    batch.set_row(0, [1, 2, 3, 4], num_computed=4)
    batch.set_row(1, [5, 6, 7, 8], num_computed=3)
    state.fill_from_input_batch(batch)
    assert not np.all(state.ngram_context.np == 9)

    cpu_ptr = state.ngram_context.cpu.data_ptr()
    gpu_ptr = state.ngram_context.gpu.data_ptr()
    shape = tuple(state.ngram_context.cpu.shape)

    state.fill_dummy()
    state.copy_to_gpu()
    assert np.all(state.ngram_context.np == 9)
    assert np.all(state.ngram_context.gpu.numpy() == 9)
    assert state.ngram_context.cpu.data_ptr() == cpu_ptr
    assert state.ngram_context.gpu.data_ptr() == gpu_ptr
    assert tuple(state.ngram_context.cpu.shape) == shape

    # Refilling in place preserves buffer addresses.
    state.fill_from_input_batch(batch)
    state.copy_to_gpu()
    assert state.ngram_context.cpu.data_ptr() == cpu_ptr
    assert state.ngram_context.gpu.data_ptr() == gpu_ptr
    np.testing.assert_array_equal(
        state.ngram_context.gpu.numpy()[0], np.array([3, 4], dtype=np.int32)
    )


def test_compute_ngram_context_bounds_validation():
    with pytest.raises(ValueError):
        compute_ngram_context(
            num_reqs=5,
            max_num_reqs=4,
            ngram_context_len=2,
            num_computed_tokens_cpu=np.zeros(5, dtype=np.int32),
            token_ids_cpu=np.zeros((5, 8), dtype=np.int32),
            eos_token_id=EOS,
        )
    with pytest.raises(ValueError):
        compute_ngram_context(
            num_reqs=-1,
            max_num_reqs=4,
            ngram_context_len=2,
            num_computed_tokens_cpu=np.zeros(4, dtype=np.int32),
            token_ids_cpu=np.zeros((4, 8), dtype=np.int32),
            eos_token_id=EOS,
        )


def test_get_ple_ngram_config_hook_contract():
    assert get_ple_ngram_config(None) is None
    assert get_ple_ngram_config(object()) is None

    no_hook = _RecordingModel(None, has_hook=False)
    assert get_ple_ngram_config(no_hook) is None

    hook_none = _RecordingModel(None)
    assert get_ple_ngram_config(hook_none) is None

    hook_valid = _RecordingModel((3, 7))
    assert get_ple_ngram_config(hook_valid) == (3, 7)

    for bad_config in ((1, 0), (3,), (3, 0, 1), ("3", 0), (3, 1.5), (True, 0)):
        with pytest.raises(ValueError):
            get_ple_ngram_config(_RecordingModel(bad_config))


# ---------------------------------------------------------------------------
# GPUModelRunner hook tests
# ---------------------------------------------------------------------------


def test_get_ple_ngram_state_non_ple_allocates_nothing():
    for model in (
        _RecordingModel(None, has_hook=False),
        _RecordingModel(None, has_hook=True),
    ):
        runner = _make_runner(model)
        assert runner._get_ple_ngram_config() is None
        assert runner._get_ple_ngram_state() is None
        assert runner._ple_ngram_state is None
        assert runner._ple_model_kwargs(is_dummy=False) == {}
        assert runner._ple_model_kwargs(is_dummy=True) == {}
        assert runner._ple_ngram_state is None
        if model._has_hook:
            # Hook detection is cached across steps.
            assert model.hook_calls == 1


def test_get_ple_ngram_state_detects_hook_and_caches():
    model = _RecordingModel((3, 0))
    runner = _make_runner(model, max_num_reqs=5)
    state = runner._get_ple_ngram_state()
    assert isinstance(state, PleNgramState)
    assert state.max_num_reqs == 5
    assert state.ngram_size == 3
    assert state.eos_token_id == 0
    assert runner._get_ple_ngram_state() is state
    assert model.hook_calls == 1
    # Full runner-style buffer uses the injected make_buffer.
    assert state.ngram_context.cpu.shape == (5, 2)
    assert state.ngram_context.gpu.dtype == torch.int32


def test_get_ple_ngram_config_rejects_invalid_hook_values():
    for bad_config in ((1, 0), (3,), (3, 1.5)):
        runner = _make_runner(_RecordingModel(bad_config))
        with pytest.raises(ValueError):
            runner._get_ple_ngram_config()


def test_ple_model_kwargs_real_batch_and_dummy_batch():
    model = _RecordingModel((3, EOS))
    runner = _make_runner(model, max_num_reqs=4)
    batch = _FakeInputBatch(max_num_reqs=4, max_model_len=8, num_reqs=2)
    batch.set_row(0, [1, 2, 3, 4], num_computed=2)  # [1, 2]
    batch.set_row(1, [5, 6, 7, 8], num_computed=4)  # [7, 8]
    runner.input_batch = batch
    runner.query_start_loc.np[0] = 0
    runner.query_start_loc.np[1:3] = [2, 4]
    runner.query_start_loc.np[3:].fill(4)
    runner.query_start_loc.copy_to_gpu()

    kwargs = runner._ple_model_kwargs(is_dummy=False)
    assert set(kwargs) == {"query_start_loc", "ngram_context"}
    assert kwargs["query_start_loc"] is runner.query_start_loc.gpu
    state = runner._ple_ngram_state
    assert state is not None
    assert kwargs["ngram_context"] is state.ngram_context.gpu
    assert kwargs["query_start_loc"].shape == (5,)
    assert kwargs["query_start_loc"].dtype == torch.int32
    assert kwargs["ngram_context"].shape == (4, 2)
    assert kwargs["ngram_context"].dtype == torch.int32
    np.testing.assert_array_equal(
        kwargs["query_start_loc"].numpy(), np.array([0, 2, 4, 4, 4], dtype=np.int32)
    )
    np.testing.assert_array_equal(
        kwargs["ngram_context"].numpy(),
        np.array([[1, 2], [7, 8], [EOS, EOS], [EOS, EOS]], dtype=np.int32),
    )

    # Dummy mode fills the whole context with EOS (no input_batch read).
    dummy_kwargs = runner._ple_model_kwargs(is_dummy=True)
    assert dummy_kwargs["ngram_context"] is state.ngram_context.gpu
    assert np.all(dummy_kwargs["ngram_context"].numpy() == EOS)


@pytest.mark.parametrize("branch", ["text", "prompt_embeds", "multimodal"])
def test_preprocess_merges_ple_kwargs_for_all_paths(
    branch: str, monkeypatch: pytest.MonkeyPatch
):
    _patch_pp_and_forward_context(monkeypatch)
    model = _RecordingModel((3, EOS))
    runner = _make_runner(
        model,
        max_num_reqs=4,
        enable_prompt_embeds=(branch == "prompt_embeds"),
        supports_mm_inputs=(branch == "multimodal"),
    )
    batch = _FakeInputBatch(max_num_reqs=4, max_model_len=8, num_reqs=2)
    batch.set_row(0, [10, 11, 12, 13], num_computed=2)
    batch.set_row(1, [20, 21, 22, 23], num_computed=1)
    runner.input_batch = batch
    # State _prepare_inputs would have produced.
    runner.query_start_loc.np[0] = 0
    runner.query_start_loc.np[1:3] = [1, 3]
    runner.query_start_loc.np[3:].fill(3)
    runner.query_start_loc.copy_to_gpu()

    if branch == "multimodal":
        runner.maybe_get_ec_connector_output = (
            lambda scheduler_output, encoder_cache=None: contextlib.nullcontext(None)
        )
        runner._execute_mm_encoder = lambda scheduler_output: None
        runner._gather_mm_embeddings = lambda scheduler_output: (None, None)
        runner._extract_mm_kwargs = lambda scheduler_output: {}

    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=3, scheduled_encoder_inputs={}
    )
    (
        input_ids,
        inputs_embeds,
        positions,
        intermediate_tensors,
        model_kwargs,
        ec_connector_output,
    ) = runner._preprocess(scheduler_output, num_input_tokens=3)

    assert set(model_kwargs) == {"query_start_loc", "ngram_context"}
    assert model_kwargs["query_start_loc"] is runner.query_start_loc.gpu
    assert model_kwargs["ngram_context"] is runner._ple_ngram_state.ngram_context.gpu
    np.testing.assert_array_equal(
        model_kwargs["query_start_loc"].numpy(),
        np.array([0, 1, 3, 3, 3], dtype=np.int32),
    )
    np.testing.assert_array_equal(
        model_kwargs["ngram_context"].numpy(),
        np.array([[10, 11], [EOS, 20], [EOS, EOS], [EOS, EOS]], dtype=np.int32),
    )
    assert intermediate_tensors is None
    assert ec_connector_output is None
    if branch == "prompt_embeds":
        assert input_ids is None
        assert inputs_embeds is not None
    elif branch == "multimodal":
        assert inputs_embeds is not None
    else:
        assert input_ids is not None
        assert inputs_embeds is None
    assert positions.shape == (3,)


def test_preprocess_and_ple_kwargs_keep_fixed_buffer_addresses(
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_pp_and_forward_context(monkeypatch)
    model = _RecordingModel((3, EOS))
    runner = _make_runner(model, max_num_reqs=4)
    batch = _FakeInputBatch(max_num_reqs=4, max_model_len=8, num_reqs=1)
    runner.input_batch = batch
    runner.query_start_loc.np[0] = 0
    runner.query_start_loc.np[1:2] = [1]
    runner.query_start_loc.np[2:].fill(1)
    runner.query_start_loc.copy_to_gpu()
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=1, scheduled_encoder_inputs={}
    )

    batch.set_row(0, [10, 11, 12, 13], num_computed=0)
    _, _, _, _, kwargs0, _ = runner._preprocess(scheduler_output, num_input_tokens=1)
    progress_ptr = kwargs0["ngram_context"].data_ptr()
    qsl_ptr = kwargs0["query_start_loc"].data_ptr()
    np.testing.assert_array_equal(kwargs0["ngram_context"].numpy()[0], [EOS, EOS])

    batch.set_row(0, [10, 11, 12, 13], num_computed=3)
    _, _, _, _, kwargs1, _ = runner._preprocess(scheduler_output, num_input_tokens=1)
    assert kwargs1["ngram_context"].data_ptr() == progress_ptr
    assert kwargs1["query_start_loc"].data_ptr() == qsl_ptr
    np.testing.assert_array_equal(kwargs1["ngram_context"].numpy()[0], [11, 12])


def test_preprocess_non_ple_adds_no_kwargs(monkeypatch: pytest.MonkeyPatch):
    _patch_pp_and_forward_context(monkeypatch)
    model = _RecordingModel(None, has_hook=False)
    runner = _make_runner(model, max_num_reqs=4)
    batch = _FakeInputBatch(max_num_reqs=4, max_model_len=8, num_reqs=1)
    batch.set_row(0, [10, 11, 12, 13], num_computed=2)
    runner.input_batch = batch
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=1, scheduled_encoder_inputs={}
    )

    _, _, _, _, model_kwargs, _ = runner._preprocess(
        scheduler_output, num_input_tokens=1
    )
    assert model_kwargs == {}
    assert runner._ple_ngram_state is None


def _patch_dummy_run_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    runner: GPUModelRunner,
    *,
    determine_mode: CUDAGraphMode = CUDAGraphMode.NONE,
) -> None:
    _patch_pp_and_forward_context(monkeypatch)

    def _fake_determine(**kwargs):
        return (
            determine_mode,
            BatchDescriptor(
                num_tokens=kwargs["num_tokens"], num_reqs=kwargs["num_reqs"]
            ),
            False,
            None,
            None,
        )

    runner._determine_batch_execution_and_padding = _fake_determine
    runner._get_slot_mappings = lambda **kwargs: ({}, None)
    runner._build_attention_metadata = lambda **kwargs: ({}, None)


def test_dummy_run_ple_fills_full_query_start_loc_and_eos_context(
    monkeypatch: pytest.MonkeyPatch,
):
    model = _RecordingModel((3, EOS))
    runner = _make_runner(model, max_num_reqs=4)
    _patch_dummy_run_dependencies(monkeypatch, runner)

    # num_tokens=2 < max_num_reqs=4 -> trailing zero-length requests.
    runner._dummy_run(2, cudagraph_runtime_mode=CUDAGraphMode.NONE, skip_eplb=True)
    runner._dummy_run(2, cudagraph_runtime_mode=CUDAGraphMode.NONE, skip_eplb=True)
    assert len(model.calls) == 2
    first, second = model.calls
    assert first["query_start_loc"] is runner.query_start_loc.gpu
    assert first["ngram_context"] is runner._ple_ngram_state.ngram_context.gpu
    assert first["query_start_loc"].shape == (5,)
    assert first["query_start_loc"].dtype == torch.int32
    np.testing.assert_array_equal(
        first["query_start_loc"].numpy(), np.array([0, 1, 2, 2, 2], dtype=np.int32)
    )
    assert first["ngram_context"].shape == (4, 2)
    assert first["ngram_context"].dtype == torch.int32
    assert np.all(first["ngram_context"].numpy() == EOS)
    # Persistent fixed addresses across dummy steps.
    assert second["query_start_loc"].data_ptr() == first["query_start_loc"].data_ptr()
    assert second["ngram_context"].data_ptr() == first["ngram_context"].data_ptr()
    assert np.all(second["ngram_context"].numpy() == EOS)
    assert model.hook_calls == 1

    # Different dummy batch size updates the full buffer incl. trailing padding.
    runner._dummy_run(3, cudagraph_runtime_mode=CUDAGraphMode.NONE, skip_eplb=True)
    third = model.calls[2]
    np.testing.assert_array_equal(
        third["query_start_loc"].numpy(), np.array([0, 1, 2, 3, 3], dtype=np.int32)
    )
    assert third["query_start_loc"].data_ptr() == first["query_start_loc"].data_ptr()
    assert third["ngram_context"].data_ptr() == first["ngram_context"].data_ptr()


@pytest.mark.parametrize(
    ("mode", "force_attention"),
    [
        (CUDAGraphMode.NONE, True),
        (CUDAGraphMode.FULL, False),
        (CUDAGraphMode.FULL, True),
    ],
)
def test_dummy_run_ple_with_attention_metadata_branch(
    monkeypatch: pytest.MonkeyPatch,
    mode: CUDAGraphMode,
    force_attention: bool,
):
    model = _RecordingModel((4, 5))
    runner = _make_runner(model, max_num_reqs=4)
    _patch_dummy_run_dependencies(monkeypatch, runner, determine_mode=mode)

    runner._dummy_run(
        2,
        cudagraph_runtime_mode=mode,
        force_attention=force_attention,
        skip_eplb=True,
    )
    call = model.calls[0]
    # ngram_size=4 -> 3 context columns, all eos_token_id=5.
    assert call["ngram_context"].shape == (4, 3)
    assert np.all(call["ngram_context"].numpy() == 5)
    np.testing.assert_array_equal(
        call["query_start_loc"].numpy(), np.array([0, 1, 2, 2, 2], dtype=np.int32)
    )


def test_dummy_run_non_ple_adds_no_kwargs_and_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
):
    model = _RecordingModel(None, has_hook=False)
    runner = _make_runner(model, max_num_reqs=4)
    _patch_dummy_run_dependencies(monkeypatch, runner)
    runner.query_start_loc.np[:] = 77

    runner._dummy_run(2, cudagraph_runtime_mode=CUDAGraphMode.NONE, skip_eplb=True)
    call = model.calls[0]
    assert "query_start_loc" not in call
    assert "ngram_context" not in call
    assert runner._ple_ngram_state is None
    assert runner._get_ple_ngram_state() is None
    # Non-PLE dummy run does not touch query_start_loc when attention is skipped.
    assert np.all(runner.query_start_loc.np == 77)


def _patch_load_model_dependencies(monkeypatch: pytest.MonkeyPatch, model: Any) -> None:
    @contextlib.contextmanager
    def _fake_profiler(*args, **kwargs):
        yield SimpleNamespace(consumed_memory=0)

    monkeypatch.setattr(runner_module, "DeviceMemoryProfiler", _fake_profiler)
    monkeypatch.setattr(
        runner_module,
        "get_model_loader",
        lambda load_config: SimpleNamespace(load_model=lambda **kwargs: model),
    )
    monkeypatch.setattr(
        runner_module, "prepare_communication_buffer_for_model", lambda model: None
    )
    monkeypatch.setattr(
        runner_module, "supports_multimodal_pruning", lambda model: False
    )
    monkeypatch.setattr(runner_module, "is_mixture_of_experts", lambda model: False)
    monkeypatch.setattr(
        runner_module,
        "get_offloader",
        lambda: SimpleNamespace(post_init=lambda: None),
    )


def test_load_model_guard_raises_for_ple_with_async_scheduling(
    monkeypatch: pytest.MonkeyPatch,
):
    model = _RecordingModel((3, EOS))
    runner = _make_runner(model, use_async_scheduling=True)
    _patch_load_model_dependencies(monkeypatch, model)
    # Simulate a config-time detection miss (no hf_text_config/ple_layer_ids):
    # the runner-level model hook guard must still catch the conflict.
    assert model_config_uses_ple(runner.model_config) is False

    with pytest.raises(ValueError, match="--no-async-scheduling"):
        runner.load_model()
    assert runner.model is model


def test_load_model_guard_allows_ple_with_sync_scheduling(
    monkeypatch: pytest.MonkeyPatch,
):
    model = _RecordingModel((3, EOS))
    runner = _make_runner(model, use_async_scheduling=False)
    _patch_load_model_dependencies(monkeypatch, model)
    runner.load_model()
    assert runner.model is model
    assert runner._get_ple_ngram_config() == (3, EOS)
    assert model.hook_calls == 1
    assert runner._ple_ngram_state is None  # still lazily allocated


def test_load_model_guard_does_not_trigger_for_non_ple(
    monkeypatch: pytest.MonkeyPatch,
):
    model = _RecordingModel(None, has_hook=False)
    runner = _make_runner(model, use_async_scheduling=True)
    _patch_load_model_dependencies(monkeypatch, model)
    runner.load_model()
    assert runner.model is model
    assert runner._get_ple_ngram_config() is None
    assert runner._ple_ngram_state is None


# ---------------------------------------------------------------------------
# Async scheduling config policy tests
# ---------------------------------------------------------------------------


def test_model_config_uses_ple_detection():
    assert model_config_uses_ple(None) is False
    assert model_config_uses_ple(SimpleNamespace()) is False
    assert (
        model_config_uses_ple(
            SimpleNamespace(hf_text_config=SimpleNamespace(ple_layer_ids=None))
        )
        is False
    )
    assert (
        model_config_uses_ple(
            SimpleNamespace(hf_text_config=SimpleNamespace(ple_layer_ids=[]))
        )
        is False
    )
    assert (
        model_config_uses_ple(
            SimpleNamespace(hf_text_config=SimpleNamespace(ple_layer_ids=[2]))
        )
        is True
    )


def _scheduler(async_scheduling):
    return SimpleNamespace(async_scheduling=async_scheduling)


def _capture_warnings(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    warnings: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        vllm_config_module.logger,
        "warning_once",
        lambda message, *args, **kwargs: warnings.append((message, args, kwargs)),
    )
    return warnings


def test_resolve_async_ple_auto_disables_with_warning(
    monkeypatch: pytest.MonkeyPatch,
):
    warnings = _capture_warnings(monkeypatch)
    scheduler = _scheduler(None)
    resolve_async_scheduling(scheduler, None, "mp", uses_ple=True)
    assert scheduler.async_scheduling is False
    assert len(warnings) == 1
    assert "PLE/ngram" in warnings[0][0]
    assert "--no-async-scheduling" in warnings[0][0]


def test_resolve_async_ple_explicit_true_raises():
    scheduler = _scheduler(True)
    with pytest.raises(ValueError) as exc_info:
        resolve_async_scheduling(scheduler, None, "mp", uses_ple=True)
    message = str(exc_info.value)
    assert "PLE/ngram" in message
    assert "--no-async-scheduling" in message
    # Value left untouched before the hard failure.
    assert scheduler.async_scheduling is True


def test_resolve_async_ple_explicit_false_passes(
    monkeypatch: pytest.MonkeyPatch,
):
    warnings = _capture_warnings(monkeypatch)
    scheduler = _scheduler(False)
    resolve_async_scheduling(scheduler, None, "mp", uses_ple=True)
    assert scheduler.async_scheduling is False
    assert warnings == []


def test_resolve_async_non_ple_unchanged(monkeypatch: pytest.MonkeyPatch):
    warnings = _capture_warnings(monkeypatch)

    # Auto default enables async for supported backends without speculation.
    scheduler = _scheduler(None)
    resolve_async_scheduling(scheduler, None, "mp", uses_ple=False)
    assert scheduler.async_scheduling is True
    assert warnings == []

    # Explicit --no-async-scheduling stays disabled.
    scheduler = _scheduler(False)
    resolve_async_scheduling(scheduler, None, "uni", uses_ple=False)
    assert scheduler.async_scheduling is False
    assert warnings == []

    # Explicit --async-scheduling with valid settings passes.
    scheduler = _scheduler(True)
    resolve_async_scheduling(scheduler, None, "uni", uses_ple=False)
    assert scheduler.async_scheduling is True
    assert warnings == []

    # Unsupported executor auto-disables with the existing warning.
    scheduler = _scheduler(None)
    resolve_async_scheduling(scheduler, None, "ray", uses_ple=False)
    assert scheduler.async_scheduling is False
    assert len(warnings) == 1
    assert "distributed executor backend" in warnings[0][0]

    # Unsupported speculative method auto-disables with the existing warning.
    warnings.clear()
    scheduler = _scheduler(None)
    spec_config = SimpleNamespace(method="medusa", disable_padded_drafter_batch=False)
    resolve_async_scheduling(scheduler, spec_config, "mp", uses_ple=False)
    assert scheduler.async_scheduling is False
    assert len(warnings) == 1
    assert "speculative decoding" in warnings[0][0]

    # Explicit --async-scheduling with unsupported speculative method still
    # raises the pre-existing compatibility error.
    scheduler = _scheduler(True)
    with pytest.raises(ValueError, match="async scheduling is only supported"):
        resolve_async_scheduling(scheduler, spec_config, "mp", uses_ple=False)
