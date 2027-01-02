# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the Qwen4 PLE embedding hooks (M24 of #54).

Covers the optional ``disable_tp``/``reduce_results``/``quant_method``/
``parallel_group`` arguments of ``VocabParallelEmbedding``, the preselected
quant method and embedding-layer classification, the ``parallel_group``
all-reduce in ``forward_native`` and a PLE-like subclass that registers its own
weight and accepts ``checkpoint_start`` in ``weight_loader``.
"""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch.nn import Parameter

from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers import vocab_parallel_embedding as vpe_mod
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.utils import set_weight_attrs


@pytest.fixture
def cpu_vllm_config():
    """Set a CPU ``VllmConfig`` so ``CustomOp`` layers can be constructed."""
    with set_current_vllm_config(
        VllmConfig(device_config=DeviceConfig(device="cpu"))
    ):
        yield


class _FakeGroup:
    def __init__(self, rank: int, world_size: int, delta: float = 100.0):
        self.rank_in_group = rank
        self.world_size = world_size
        self.delta = delta
        self.calls: list[torch.Tensor] = []

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        self.calls.append(x)
        return x + self.delta


class _RecordingEmbeddingMethod(QuantizeMethodBase):
    """Minimal PLE-style embedding method driven by ``register_embedding_weight``."""

    def __init__(self):
        self.create_weights_calls: list[tuple] = []
        self.embedding_calls: list[torch.Tensor] = []

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        self.create_weights_calls.append(
            (
                input_size_per_partition,
                list(output_partition_sizes),
                input_size,
                output_size,
                params_dtype,
                extra_weight_attrs.get("weight_loader"),
            )
        )
        weight = Parameter(
            torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        if hasattr(layer, "register_embedding_weight"):
            layer.register_embedding_weight("weight", weight, None)
        else:
            layer.register_parameter("weight", weight)

    def apply(self, layer, *args, **kwargs):
        raise NotImplementedError

    def embedding(self, layer, input_: torch.Tensor) -> torch.Tensor:
        self.embedding_calls.append(input_)
        return F.embedding(input_, layer.weight)


class _PLELikeEmbedding(VocabParallelEmbedding):
    """Mirrors the upstream PLE weight registration/loader contract."""

    def __init__(self, *args, **kwargs):
        self.registered: list[tuple[str, object]] = []
        super().__init__(*args, **kwargs)

    def register_embedding_weight(self, name, param, source):
        self.registered.append((name, source))
        self.register_parameter(name, param)

    def weight_loader(self, param, loaded_weight, checkpoint_start=None):
        if checkpoint_start is None:
            return super().weight_loader(param, loaded_weight)
        tp_start = self.shard_indices.org_vocab_start_index
        tp_end = self.shard_indices.org_vocab_end_index
        checkpoint_end = checkpoint_start + loaded_weight.shape[0]
        overlap_start = max(checkpoint_start, tp_start)
        overlap_end = min(checkpoint_end, tp_end)
        if overlap_start >= overlap_end:
            return
        rows = overlap_end - overlap_start
        source = loaded_weight.narrow(0, overlap_start - checkpoint_start, rows)
        destination = param.narrow(0, overlap_start - tp_start, rows)
        with torch.no_grad():
            destination.copy_(source)


class _NoEmbeddingMethod(QuantizeMethodBase):
    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        weight = Parameter(
            torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("weight", weight)

    def apply(self, layer, *args, **kwargs):
        raise NotImplementedError


class _QuantConfig:
    def __init__(self, method):
        self.method = method
        self.calls: list[str] = []

    def get_quant_method(self, layer, prefix: str):
        self.calls.append(prefix)
        return self.method


def _patched_tp(rank: int, size: int, all_reduce=None):
    if all_reduce is None:

        def all_reduce(x):
            return x

    return (
        patch.object(
            vpe_mod, "get_tensor_model_parallel_rank", return_value=rank
        ),
        patch.object(
            vpe_mod, "get_tensor_model_parallel_world_size", return_value=size
        ),
        patch.object(
            vpe_mod, "tensor_model_parallel_all_reduce", side_effect=all_reduce
        ),
    )


def test_default_path_unchanged(cpu_vllm_config):
    reduced: list[torch.Tensor] = []

    def all_reduce(x):
        reduced.append(x)
        return x + 1.0

    rank_patch, size_patch, reduce_patch = _patched_tp(0, 2, all_reduce)
    with rank_patch, size_patch, reduce_patch:
        layer = VocabParallelEmbedding(100, 4, prefix="test.embed")
        assert layer.tp_size == 2
        assert layer.tp_rank == 0
        assert layer.disable_tp is False
        assert layer.parallel_group is None
        assert layer.reduce_results is True
        assert layer.prefix == "test.embed"
        assert layer.input_size == 4
        assert layer.input_size_per_partition == 4
        assert layer.output_size == layer.num_embeddings_padded == 128
        assert layer.output_size_per_partition == 64
        assert layer.output_partition_sizes == [64]
        assert layer.weight.shape == (64, 4)

        with torch.no_grad():
            layer.weight.copy_(
                torch.arange(64 * 4, dtype=torch.float32).reshape(64, 4)
            )
        expected_local = torch.zeros(2, 4)
        expected_local[0] = layer.weight[0]
        # Token 64 is owned by rank 1, so rank 0 masks it to zero.
        out = layer.forward_native(torch.tensor([0, 64]))
        assert len(reduced) == 1
        torch.testing.assert_close(reduced[0], expected_local)
        torch.testing.assert_close(out, expected_local + 1.0)


def test_reduce_results_false_skips_reduce(cpu_vllm_config):
    rank_patch, size_patch, reduce_patch = _patched_tp(0, 2)
    with rank_patch, size_patch, reduce_patch:
        layer = VocabParallelEmbedding(100, 4, reduce_results=False)
        with torch.no_grad():
            layer.weight.fill_(3.0)
        out = layer.forward_native(torch.tensor([0]))
        torch.testing.assert_close(out, torch.full((1, 4), 3.0))


def test_disable_tp_ignores_global_tp(cpu_vllm_config):
    reduced: list[torch.Tensor] = []

    def all_reduce(x):
        reduced.append(x)
        return x

    rank_patch, size_patch, reduce_patch = _patched_tp(3, 4, all_reduce)
    with rank_patch, size_patch, reduce_patch:
        layer = VocabParallelEmbedding(100, 4, disable_tp=True)
        assert layer.tp_size == 1
        assert layer.tp_rank == 0
        assert layer.num_embeddings_per_partition == 128
        with torch.no_grad():
            layer.weight.copy_(
                torch.arange(128 * 4, dtype=torch.float32).reshape(128, 4)
            )
        out = layer.forward_native(torch.tensor([0, 5, 99]))
        expected = torch.stack(
            [layer.weight[0], layer.weight[5], layer.weight[99]]
        )
        torch.testing.assert_close(out, expected)
        assert len(reduced) == 1


def test_preselected_quant_method_skips_quant_config(cpu_vllm_config):
    method = _RecordingEmbeddingMethod()
    quant_config = _QuantConfig(method)
    rank_patch, size_patch, reduce_patch = _patched_tp(0, 1)
    with rank_patch, size_patch, reduce_patch:
        layer = VocabParallelEmbedding(
            100,
            8,
            quant_config=quant_config,
            quant_method=method,
            prefix="ple",
        )
        assert quant_config.calls == []
        assert layer.quant_method is method
        # The fork's create_weights positional contract is preserved.
        call = method.create_weights_calls[0]
        assert call[0] == 8
        assert call[1] == [layer.num_embeddings_per_partition]
        assert call[2] == 8
        assert call[3] == layer.num_embeddings_padded
        assert call[4] is torch.float32
        assert call[5] == layer.weight_loader
        assert layer.weight.shape == (layer.num_embeddings_per_partition, 8)


def test_quant_config_dispatch_when_no_preselected_method(cpu_vllm_config):
    method = _RecordingEmbeddingMethod()
    quant_config = _QuantConfig(method)
    rank_patch, size_patch, reduce_patch = _patched_tp(0, 1)
    with rank_patch, size_patch, reduce_patch:
        layer = VocabParallelEmbedding(
            100, 8, quant_config=quant_config, prefix="cfg"
        )
        assert quant_config.calls == ["cfg"]
        assert layer.quant_method is method
        assert len(method.create_weights_calls) == 1


def test_embedding_layer_classification(cpu_vllm_config):
    rank_patch, size_patch, reduce_patch = _patched_tp(0, 1)
    with rank_patch, size_patch, reduce_patch:
        with pytest.raises(
            NotImplementedError, match="must implement the 'embedding' method"
        ):
            VocabParallelEmbedding(100, 4, quant_method=_NoEmbeddingMethod())

        # ParallelLMHead keeps skipping the embedding-method requirement.
        quant_config = _QuantConfig(_NoEmbeddingMethod())
        head = ParallelLMHead(100, 4, quant_config=quant_config)
        assert head.weight.shape == (128, 4)
        assert quant_config.calls == [""]


def test_ple_like_subclass_registration_and_loader(cpu_vllm_config):
    method = _RecordingEmbeddingMethod()
    group = _FakeGroup(rank=1, world_size=2)
    layer = _PLELikeEmbedding(
        100, 8, quant_method=method, parallel_group=group, prefix="ple"
    )
    assert layer.tp_rank == 1
    assert layer.tp_size == 2
    assert layer.parallel_group is group
    assert layer.tp_rank == group.rank_in_group
    assert layer.registered == [("weight", None)]
    assert layer.weight.shape == (64, 8)
    assert method.create_weights_calls[0][1] == [64]

    with torch.no_grad():
        layer.weight.zero_()
    loaded = torch.arange(40 * 8, dtype=torch.float32).reshape(40, 8)
    # Checkpoint rows 50..89 overlap this rank's rows 64..99 by 26 rows.
    layer.weight_loader(layer.weight, loaded, checkpoint_start=50)
    torch.testing.assert_close(layer.weight[:26], loaded[14:40])
    torch.testing.assert_close(
        layer.weight[26:], torch.zeros(64 - 26, 8)
    )

    # checkpoint_start=None keeps the base weight loader behavior.
    with torch.no_grad():
        layer.weight.zero_()
    full = torch.arange(100 * 8, dtype=torch.float32).reshape(100, 8)
    layer.weight_loader(layer.weight, full)
    torch.testing.assert_close(layer.weight[:36], full[64:100])
    torch.testing.assert_close(layer.weight[36:], torch.zeros(64 - 36, 8))


def test_forward_prefers_parallel_group_and_reduces(cpu_vllm_config):
    method = _RecordingEmbeddingMethod()
    group = _FakeGroup(rank=0, world_size=2, delta=100.0)
    # No global TP patching: parallel_group supplies rank/world size.
    layer = _PLELikeEmbedding(100, 4, quant_method=method, parallel_group=group)
    assert layer.tp_size == 2
    assert layer.tp_rank == 0
    with torch.no_grad():
        layer.weight.copy_(
            torch.arange(64 * 4, dtype=torch.float32).reshape(64, 4)
        )

    out = layer.forward_native(torch.tensor([0, 5, 64]))
    expected_local = torch.zeros(3, 4)
    expected_local[0] = layer.weight[0]
    expected_local[1] = layer.weight[5]
    assert len(group.calls) == 1
    torch.testing.assert_close(group.calls[0], expected_local)
    torch.testing.assert_close(out, expected_local + 100.0)


def test_forward_via_custom_op_dispatch(cpu_vllm_config):
    method = _RecordingEmbeddingMethod()
    group = _FakeGroup(rank=0, world_size=2, delta=1.0)
    layer = _PLELikeEmbedding(
        100, 4, quant_method=method, parallel_group=group
    )
    with torch.no_grad():
        layer.weight.fill_(2.0)
    out = layer(torch.tensor([0]))
    torch.testing.assert_close(out, torch.full((1, 4), 3.0))
    assert len(group.calls) == 1


def test_parallel_group_skips_reduce_when_disabled(cpu_vllm_config):
    method = _RecordingEmbeddingMethod()
    group = _FakeGroup(rank=0, world_size=2, delta=100.0)
    layer = _PLELikeEmbedding(
        100,
        4,
        quant_method=method,
        parallel_group=group,
        reduce_results=False,
    )
    with torch.no_grad():
        layer.weight.fill_(5.0)
    out = layer.forward_native(torch.tensor([0]))
    torch.testing.assert_close(out, torch.full((1, 4), 5.0))
    assert group.calls == []
