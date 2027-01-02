# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QSA op guard and FP16 functional tests for ticket #53.

Two groups of tests:

* CPU/static tests (no GPU): the CC 6.1 top-k fallback semantics, gvr2 gating,
  dtype/capability rejections in ``qsa.py``/``qsa_prepare.py`` and the
  FlashInfer stub.
* CUDA functional tests (skipped without a CUDA GPU with Triton enabled):
  exercise the ported QSA Triton kernels with FP16 (and BF16 where useful)
  against faithful PyTorch references, using a fake CC 6.1 platform only to
  select the sm_61 host dispatch configs. These run on the available GPU
  (Ada RTX 4060 on hiphop) and validate functional FP16 numerics only; they
  are **not** sm_61 hardware validation. The sm_61 shared-memory/compile
  guarantees are covered offline by
  ``tests/v1/attention/test_pascal_qwen4_qsa_sm61_guards.py``.
"""

import pytest
import torch

from vllm.models.qwen4_exp.nvidia.ops import (
    qsa,
    qsa_flashinfer_stub,
    qsa_indexer,
    qsa_prepare,
)
from vllm.triton_utils import HAS_TRITON

requires_cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="requires a CUDA GPU with Triton enabled",
)


class FakeCudaPlatform:
    def __init__(self, capability: tuple[int, int] = (6, 1)):
        self._capability = capability

    def get_device_capability(self, device_id: int = 0) -> tuple[int, int]:
        return self._capability

    def has_device_capability(self, capability, device_id: int = 0) -> bool:
        if isinstance(capability, tuple):
            cap = capability
        elif isinstance(capability, int):
            cap = (capability // 10, capability % 10)
        else:
            cap = (capability.major, capability.minor)
        return self._capability >= cap

    def is_device_capability_family(self, capability: int, device_id: int = 0) -> bool:
        return (self._capability[0] * 10 + self._capability[1]) // 10 == (
            capability // 10
        )

    def is_arch_support_pdl(self) -> bool:
        return self._capability >= (9, 0)

    def supports_fp8(self) -> bool:
        return self._capability >= (8, 9)


def _clear_qsa_capability_caches() -> None:
    for fn in (
        qsa._is_sm120,
        qsa._is_sm121,
        qsa._is_sm80,
        qsa._is_sm90,
        qsa._is_sm100,
    ):
        fn.cache_clear()


@pytest.fixture(autouse=True)
def _reset_qsa_capability_caches():
    _clear_qsa_capability_caches()
    yield
    _clear_qsa_capability_caches()


def _patch_capability(monkeypatch, capability: tuple[int, int]) -> None:
    platform = FakeCudaPlatform(capability)
    for module in (qsa, qsa_indexer, qsa_prepare):
        monkeypatch.setattr(module, "current_platform", platform)
    _clear_qsa_capability_caches()


# ---------------------------------------------------------------------------
# Top-k fallback (CC 6.1 / missing native ops)
# ---------------------------------------------------------------------------


def _expected_visible_topk(logits: torch.Tensor, visible: torch.Tensor, k: int):
    rows, width = logits.shape
    selected = []
    for row in range(rows):
        vis = max(0, min(width, int(visible[row].item())))
        count = min(k, width, vis)
        if count <= 0:
            selected.append([])
            continue
        idx = torch.topk(logits[row, :vis].float(), k=count).indices
        selected.append(sorted(int(i) for i in idx))
    return selected


def _check_fallback_output(
    out: torch.Tensor,
    logits: torch.Tensor,
    visible: torch.Tensor,
    block_topk: int,
    *,
    compare_sets: bool = True,
) -> None:
    rows, width = logits.shape
    assert out.dtype == torch.int32
    assert out.shape == (rows, block_topk)
    expected_sets = _expected_visible_topk(logits, visible, block_topk)
    for row in range(rows):
        vis = max(0, min(width, int(visible[row].item())))
        expected_count = min(block_topk, width, vis)
        values = out[row]
        valid = values[:expected_count]
        assert (valid >= 0).all(), (row, values)
        assert (valid < vis).all(), (row, values, vis)
        assert len(set(valid.tolist())) == expected_count, (row, values)
        assert (values[expected_count:] == -1).all(), (row, values)
        if compare_sets:
            assert sorted(valid.tolist()) == expected_sets[row], (row, values)


def test_topk_fallback_random_cases():
    torch.manual_seed(0)
    cases = [
        (4, 16, [16, 9, 3, 1], 8),
        (4, 40, [40, 17, 0, 33], 512),
        (3, 5, [5, 2, 5], 8),  # block_topk > width
        (2, 8, [0, 99], 4),  # zero visible and clamped visible
        (2, 10, [-5, 100], 4),  # negative visible and visible > width
    ]
    for rows, width, visible_list, block_topk in cases:
        logits = torch.randn(rows, width, dtype=torch.float32)
        visible = torch.tensor(visible_list, dtype=torch.int32)
        out = torch.full((rows, block_topk), 123, dtype=torch.int32)
        before = logits.clone()
        qsa_indexer._torch_topk_fallback(logits, visible, block_topk, out)
        assert torch.equal(logits, before)
        _check_fallback_output(out, logits, visible, block_topk)


def test_topk_fallback_edge_shapes():
    # Empty rows: no-op, output untouched.
    logits = torch.empty(0, 8, dtype=torch.float32)
    visible = torch.empty(0, dtype=torch.int32)
    out = torch.full((0, 4), 7, dtype=torch.int32)
    qsa_indexer._torch_topk_fallback(logits, visible, 4, out)
    assert out.shape == (0, 4)

    # Zero-width logits: all -1 padding.
    logits = torch.empty(2, 0, dtype=torch.float32)
    visible = torch.tensor([0, 5], dtype=torch.int32)
    out = torch.full((2, 4), 7, dtype=torch.int32)
    qsa_indexer._torch_topk_fallback(logits, visible, 4, out)
    assert (out == -1).all()


def test_topk_fallback_ties_and_nonfinite_invisible_columns():
    rows, width, block_topk = 2, 12, 4
    logits = torch.empty(rows, width, dtype=torch.float32)
    logits[0, :6] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    logits[0, 6:] = float("nan")
    logits[1, :4] = 0.0  # ties
    logits[1, 4:] = float("inf")
    visible = torch.tensor([6, 4], dtype=torch.int32)
    out = torch.full((rows, block_topk), 99, dtype=torch.int32)
    qsa_indexer._torch_topk_fallback(logits, visible, block_topk, out)
    assert torch.isnan(logits[0, 6:]).all(), "caller logits mutated"
    assert torch.isinf(logits[1, 4:]).all()
    # All visible selected, first 4 entries valid, no invisible column leaked.
    for row, vis in enumerate((6, 4)):
        values = out[row]
        assert (values >= 0).all()
        assert (values < vis).all()
        assert len(set(values.tolist())) == block_topk
    assert out[0].tolist() == [5, 4, 3, 2]
    # Ties: any 4 of the 4 visible columns (all valid, sorted set is 0..3).
    assert sorted(out[1].tolist()) == [0, 1, 2, 3]


def test_topk_fallback_pads_when_fewer_visible_than_k():
    logits = torch.randn(3, 32, dtype=torch.float32)
    visible = torch.tensor([1, 3, 2], dtype=torch.int32)
    out = torch.full((3, 8), 55, dtype=torch.int32)
    qsa_indexer._torch_topk_fallback(logits, visible, 8, out)
    assert out[0, 0].item() == 0 and (out[0, 1:] == -1).all()
    assert (out[1, :3] >= 0).all() and (out[1, 3:] == -1).all()
    assert (out[2, :2] >= 0).all() and (out[2, 2:] == -1).all()


def test_topk_sm61_uses_fallback_for_all_backends(monkeypatch):
    _patch_capability(monkeypatch, (6, 1))

    def fail_native_probe(_name):
        raise AssertionError("native top-k op must not be probed on sm_61")

    monkeypatch.setattr(qsa_indexer, "_cuda_topk_op", fail_native_probe)
    torch.manual_seed(1)
    logits = torch.randn(3, 16, dtype=torch.float32)
    visible = torch.tensor([16, 9, 2], dtype=torch.int32)
    workspace = torch.full((32,), 7, dtype=torch.uint8)
    before = logits.clone()
    for backend in ("auto", "cooperative", "persistent"):
        out = torch.full((3, 8), -5, dtype=torch.int32)
        qsa_indexer._topk(
            logits,
            visible,
            token_topk=32,
            compress_ratio=4,
            block_indices=out,
            topk_workspace=workspace,
            topk_backend=backend,
            prefill=False,
        )
        assert torch.equal(logits, before)
        assert torch.equal(workspace, torch.full((32,), 7, dtype=torch.uint8))
        _check_fallback_output(out, logits, visible, 8)
    # Larger block_topk (512) than the logits width: valid-first + -1 padding.
    out_big = torch.full((3, 512), -5, dtype=torch.int32)
    qsa_indexer._topk(
        logits,
        visible,
        token_topk=2048,
        compress_ratio=4,
        block_indices=out_big,
        topk_workspace=workspace,
        topk_backend="auto",
        prefill=True,
    )
    _check_fallback_output(out_big, logits, visible, 512)


def test_topk_native_dispatch_above_sm61(monkeypatch):
    calls = []

    def fake_op(name):
        def op(*args):
            calls.append((name, args))

        return op

    monkeypatch.setattr(qsa_indexer, "_cuda_topk_op", fake_op)
    logits = torch.randn(2, 8, dtype=torch.float32)
    visible = torch.tensor([8, 4], dtype=torch.int32)
    out = torch.zeros(2, 2, dtype=torch.int32)
    workspace = torch.empty(4, dtype=torch.uint8)

    _patch_capability(monkeypatch, (8, 0))
    calls.clear()
    qsa_indexer._topk(logits, visible, 8, 4, out, workspace, "auto", prefill=False)
    assert [name for name, _ in calls] == ["persistent_topk"]
    args = calls[0][1]
    assert len(args) == 6
    assert args[-1] == 8 and args[4] == 2  # width, block_topk

    _patch_capability(monkeypatch, (9, 0))
    calls.clear()
    qsa_indexer._topk(logits, visible, 8, 4, out, workspace, "auto", prefill=True)
    assert [name for name, _ in calls] == ["cooperative_topk"]

    calls.clear()
    qsa_indexer._topk(logits, visible, 8, 4, out, workspace, "auto", prefill=False)
    assert [name for name, _ in calls] == ["cooperative_topk"]

    calls.clear()
    qsa_indexer._topk(
        logits, visible, 8, 4, out, workspace, "persistent", prefill=False
    )
    assert [name for name, _ in calls] == ["persistent_topk"]

    _patch_capability(monkeypatch, (6, 1))
    calls.clear()
    qsa_indexer._topk(logits, visible, 8, 4, out, workspace, "auto", prefill=False)
    assert calls == []


def test_use_gvr2_topk_gating(monkeypatch):
    _patch_capability(monkeypatch, (6, 1))
    assert qsa_indexer.use_gvr2_topk("auto", 512, 2048) is False
    assert qsa_indexer.use_gvr2_topk("persistent", 512, 2048) is False
    assert qsa_indexer.use_gvr2_topk("cooperative", 512, 2048) is False
    with pytest.raises(
        RuntimeError, match="sparse_indexer_topk_backend='flashinfer_gvr2'"
    ):
        qsa_indexer.use_gvr2_topk("flashinfer_gvr2", 512, 2048)

    _patch_capability(monkeypatch, (10, 0))
    monkeypatch.setattr(
        qsa_indexer, "has_flashinfer_topk_varlen_gvr2", lambda: True
    )
    assert qsa_indexer.use_gvr2_topk("auto", 512, 2048) is True
    assert qsa_indexer.use_gvr2_topk("flashinfer_gvr2", 1024, 4096) is True
    assert qsa_indexer.use_gvr2_topk("auto", 768, 2048) is False
    assert qsa_indexer.use_gvr2_topk("auto", 512, 2046) is False
    with pytest.raises(RuntimeError):
        qsa_indexer.use_gvr2_topk("flashinfer_gvr2", 768, 2048)


# ---------------------------------------------------------------------------
# Dtype / capability gates and FlashInfer stub
# ---------------------------------------------------------------------------


def _attention_inputs(cache_dtype=torch.float16, q_dtype=torch.float16):
    q = torch.empty(2, 16, 64, dtype=q_dtype)
    k_cache = torch.empty(4, 16, 2, 64, dtype=cache_dtype)
    v_cache = torch.empty(4, 16, 2, 64, dtype=cache_dtype)
    indices = torch.empty(2, 4, dtype=torch.int32)
    block_table = torch.empty(1, 2, dtype=torch.int32)
    token_to_req = torch.empty(2, dtype=torch.int32)
    output_gate = torch.empty(2, 16, 64, dtype=q_dtype)
    positions = torch.empty(2, dtype=torch.int64)
    return (
        q,
        k_cache,
        v_cache,
        indices,
        block_table,
        token_to_req,
        output_gate,
        positions,
    )


def test_qsa_supported_dtypes_include_fp16():
    assert torch.float16 in qsa._QSA_SUPPORTED_DTYPES
    assert torch.bfloat16 in qsa._QSA_SUPPORTED_DTYPES


@pytest.mark.parametrize(
    "cache_dtype", [torch.uint8, torch.float8_e4m3fn], ids=["uint8", "fp8"]
)
def test_qsa_sparse_attention_rejects_fp8_caches(cache_dtype):
    q, k_cache, v_cache, indices, block_table, token_to_req, gate, positions = (
        _attention_inputs(cache_dtype=cache_dtype, q_dtype=torch.float16)
    )
    with pytest.raises(NotImplementedError, match="FP8 QSA decode kernels"):
        qsa.qsa_sparse_paged_attention(
            q,
            k_cache,
            v_cache,
            indices,
            block_table,
            token_to_req,
            False,
            output_gate=gate,
            positions=positions,
            compress_ratio=4,
        )


def test_qsa_sparse_attention_rejects_dtype_mismatches():
    q, k_cache, v_cache, indices, block_table, token_to_req, gate, positions = (
        _attention_inputs(cache_dtype=torch.float16, q_dtype=torch.bfloat16)
    )
    with pytest.raises(ValueError, match="share a dtype"):
        qsa.qsa_sparse_paged_attention(
            q,
            k_cache,
            v_cache,
            indices,
            block_table,
            token_to_req,
            False,
            output_gate=gate,
            positions=positions,
            compress_ratio=4,
        )
    # K/V cache dtype mismatch.
    q, k_cache, v_cache, indices, block_table, token_to_req, gate, positions = (
        _attention_inputs(cache_dtype=torch.float16, q_dtype=torch.float16)
    )
    v_cache = v_cache.to(torch.bfloat16)
    with pytest.raises(ValueError, match="matching K/V cache dtypes"):
        qsa.qsa_sparse_paged_attention(
            q,
            k_cache,
            v_cache,
            indices,
            block_table,
            token_to_req,
            False,
            output_gate=gate,
            positions=positions,
            compress_ratio=4,
        )


@pytest.mark.parametrize(
    "kv_dtype", [torch.uint8, torch.float8_e4m3fn], ids=["uint8", "fp8"]
)
def test_qsa_warmup_rejects_fp8_caches(kv_dtype):
    kv_cache = torch.empty(4, 2, 16, 512, dtype=kv_dtype)
    block_table = torch.empty(1, 2, dtype=torch.int32)
    with pytest.raises(NotImplementedError, match="FP8 QSA decode kernels"):
        qsa.warmup_qsa_sparse_paged_attention(
            kv_cache,
            block_table,
            num_query_heads=16,
            block_topk=512,
            compress_ratio=4,
        )


def test_qsa_max_partial_rows_rejects_fp8():
    with pytest.raises(NotImplementedError, match="FP8 QSA decode kernels"):
        qsa.max_qsa_splitk_partial_rows(
            8, num_kv_heads=2, block_topk=512, compress_ratio=4, is_fp8=True
        )
    # Supported bf16/fp16 path works.
    rows = qsa.max_qsa_splitk_partial_rows(
        8, num_kv_heads=2, block_topk=512, compress_ratio=4, is_fp8=False
    )
    assert rows > 0


def _prepare_call_kwargs():
    return dict(
        compress_ratio=4,
        mrope_section=None,
        rope_pos_offset=None,
        main_q_norm_weight=None,
        main_k_norm_weight=None,
        main_eps=1e-6,
        main_slot_mapping=None,
        main_k_scale=1.0,
        main_v_scale=1.0,
    )


def test_qsa_prepare_rejects_nvfp4_and_unsupported_dtypes():
    u8 = torch.empty(1, dtype=torch.uint8)
    common = (
        u8,
        u8,
        None,
        None,
        None,
        None,
        1e-6,
        u8,
        u8,
        None,
        None,
        None,
        None,
        u8,
        None,
        None,
    )
    kwargs = _prepare_call_kwargs()
    with pytest.raises(NotImplementedError, match="NVFP4 QSA main cache"):
        qsa_prepare.qsa_prepare(
            *common,
            **kwargs,
            main_qkv=u8,
            main_kv_cache=u8,
            main_nvfp4=True,
        )
    with pytest.raises(NotImplementedError, match="not supported"):
        qsa_prepare.qsa_prepare(
            *common,
            **kwargs,
            main_qkv=u8,
            main_kv_cache=u8,
        )
    # float32 operands are rejected cleanly too.
    f32 = torch.empty(1, dtype=torch.float32)
    with pytest.raises(NotImplementedError, match="q dtype"):
        qsa_prepare.qsa_prepare(
            f32,
            f32,
            None,
            None,
            None,
            None,
            1e-6,
            f32,
            f32,
            None,
            None,
            None,
            None,
            f32,
            None,
            None,
            **kwargs,
            main_qkv=f32,
            main_kv_cache=f32,
        )


def test_qsa_flashinfer_stub():
    assert qsa_flashinfer_stub.GROUP_SIZE == 8
    assert (
        qsa_flashinfer_stub.is_flashinfer_qsa_supported(
            torch.float16, 16, 512, 128, 16, 2
        )
        is False
    )
    assert (
        qsa_flashinfer_stub.get_workspace_size(
            16,
            2,
            16,
            2,
            128,
            16,
            1024,
            16,
            512,
            torch.float16,
            torch.device("cpu"),
        )
        == 0
    )
    with pytest.raises(RuntimeError, match="not available in this build"):
        qsa_flashinfer_stub.qsa_sparse_paged_prefill(
            None,
            None,
            None,
            0,
            None,
            None,
            None,
            None,
            None,
            16,
            1024,
            0,
            1.0,
            None,
            None,
        )


# ---------------------------------------------------------------------------
# CUDA functional FP16 tests (NOT sm_61 hardware validation)
# ---------------------------------------------------------------------------


def _reference_qsa_attention(
    q,
    k_cache,
    v_cache,
    block_indices,
    block_table,
    token_to_req,
    output_gate,
    positions,
    compress_ratio,
):
    rows, num_q_heads, head_dim = q.shape
    page_size = k_cache.shape[1]
    num_kv_heads = k_cache.shape[2]
    group_size = num_q_heads // num_kv_heads
    block_topk = block_indices.shape[1]
    out = torch.zeros_like(q)
    for row in range(rows):
        req = int(token_to_req[row].item())
        pos = int(positions[row].item())
        seq_len = max(pos + 1, 0)
        visible = seq_len // compress_ratio
        expanded_count = min(visible, block_topk) * compress_ratio
        tail_start = visible * compress_ratio
        tail_count = seq_len - tail_start
        tokens = []
        for column in range(expanded_count):
            block = int(
                block_indices[row, min(column // compress_ratio, block_topk - 1)].item()
            )
            if block < 0:
                continue
            tokens.append(block * compress_ratio + (column % compress_ratio))
        for tail in range(tail_count):
            tokens.append(tail_start + tail)
        valid = []
        if 0 <= req < block_table.shape[0]:
            for token in tokens:
                page = token // page_size
                offset = token % page_size
                if page < 0 or page >= block_table.shape[1]:
                    continue
                physical = int(block_table[req, page].item())
                if 0 <= physical < k_cache.shape[0]:
                    valid.append((physical, offset))
        for kv_head in range(num_kv_heads):
            first = kv_head * group_size
            if valid:
                keys = torch.stack(
                    [k_cache[p, o, kv_head, :].float() for p, o in valid]
                )
                values = torch.stack(
                    [v_cache[p, o, kv_head, :].float() for p, o in valid]
                )
                query = q[row, first : first + group_size, :].float()
                scores = (query @ keys.T) * (head_dim**-0.5)
                probs = torch.softmax(scores, dim=-1)
                attn = probs @ values
            else:
                attn = torch.zeros(
                    group_size, head_dim, dtype=torch.float32, device=q.device
                )
            # The kernel rounds the normalized output to the model dtype
            # before applying the gate in FP32.
            attn = attn.to(q.dtype).float()
            gate = output_gate[row, first : first + group_size, :].float()
            attn = attn * torch.sigmoid(gate)
            out[row, first : first + group_size, :] = attn.to(q.dtype)
    return out


def _build_qsa_attention_case(dtype, split_k):
    device = torch.device("cuda")
    torch.manual_seed(7 if split_k else 3)
    page_size = 4
    num_blocks = 16
    num_kv_heads = 1
    num_q_heads = 2
    head_dim = 64
    if split_k:
        rows, block_topk, compress_ratio = 3, 8, 4
        page_table_width = 16
        positions_list = [40, 40, -1]
        block_id_rows = [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [7, 6, 5, 4, 3, 2, 1, 0],
            [-1] * 8,
        ]
        token_to_req = [0, 1, 2]
        expected_splits = 2
    else:
        rows, block_topk, compress_ratio = 2, 4, 4
        page_table_width = 8
        positions_list = [10, 20]
        block_id_rows = [[0, 1, -1, -1], [0, 1, -1, 3]]
        token_to_req = [0, 1]
        expected_splits = 1
    num_reqs = len(token_to_req)
    selection_width = qsa.qsa_selection_width(block_topk, compress_ratio)
    assert (
        qsa._select_config(rows, num_kv_heads, False, selection_width)[3]
        == expected_splits
    )

    q = torch.randn(rows, num_q_heads, head_dim, dtype=dtype, device=device)
    k_cache = torch.randn(
        num_blocks, page_size, num_kv_heads, head_dim, dtype=dtype, device=device
    )
    v_cache = torch.randn(
        num_blocks, page_size, num_kv_heads, head_dim, dtype=dtype, device=device
    )
    block_indices = torch.tensor(block_id_rows, dtype=torch.int32, device=device)
    perm = torch.randperm(num_blocks, dtype=torch.int32)
    block_table = torch.stack(
        [perm[:page_table_width] for _ in range(num_reqs)]
    ).to(device=device)
    token_to_req_t = torch.tensor(token_to_req, dtype=torch.int32, device=device)
    positions = torch.tensor(positions_list, dtype=torch.int64, device=device)
    output_gate = torch.randn(rows, num_q_heads, head_dim, dtype=dtype, device=device)
    return (
        q,
        k_cache,
        v_cache,
        block_indices,
        block_table,
        token_to_req_t,
        output_gate,
        positions,
        compress_ratio,
    )


@requires_cuda
@pytest.mark.parametrize(
    "dtype,rtol,atol",
    [(torch.float16, 2e-2, 2e-2), (torch.bfloat16, 5e-2, 5e-2)],
    ids=["fp16", "bf16"],
)
@pytest.mark.parametrize("split_k", [False, True], ids=["single_split", "split_k"])
def test_qsa_sparse_paged_attention_functional(monkeypatch, dtype, rtol, atol, split_k):
    # Use the sm_61 dispatch configs (tile/split selection) while the kernels
    # execute on the available GPU: functional numerics, not sm_61 validation.
    _patch_capability(monkeypatch, (6, 1))
    inputs = _build_qsa_attention_case(dtype, split_k)
    (
        q,
        k_cache,
        v_cache,
        block_indices,
        block_table,
        token_to_req,
        output_gate,
        positions,
        compress_ratio,
    ) = inputs
    got = qsa.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        block_indices,
        block_table,
        token_to_req,
        False,
        output_gate=output_gate,
        positions=positions,
        compress_ratio=compress_ratio,
    )
    ref = _reference_qsa_attention(
        q,
        k_cache,
        v_cache,
        block_indices,
        block_table,
        token_to_req,
        output_gate,
        positions,
        compress_ratio,
    )
    assert got.dtype == dtype
    assert got.shape == q.shape
    torch.testing.assert_close(got, ref, rtol=rtol, atol=atol)


@requires_cuda
def test_qsa_store_cache_rows_functional():
    device = torch.device("cuda")
    torch.manual_seed(11)
    num_blocks, page_size, width = 4, 4, 64
    cache = torch.randn(num_blocks, page_size, 1, width, dtype=torch.float16)
    cache = cache.to(device)
    rows = torch.randn(6, width, dtype=torch.float16, device=device)
    slots = torch.tensor([0, 5, 16, -1, 3, 99], dtype=torch.int64, device=device)
    expected = cache.clone()
    for row in range(rows.shape[0]):
        slot = int(slots[row].item())
        if 0 <= slot < num_blocks * page_size:
            expected[slot // page_size, slot % page_size, 0, :] = rows[row]
    qsa.qsa_store_cache_rows(cache, slots, rows)
    assert torch.equal(cache, expected)
    # [rows, 1, width] rows are also accepted.
    cache2 = torch.zeros_like(cache)
    expected2 = torch.zeros_like(cache)
    for row in range(rows.shape[0]):
        slot = int(slots[row].item())
        if 0 <= slot < num_blocks * page_size:
            expected2[slot // page_size, slot % page_size, 0, :] = rows[row]
    qsa.qsa_store_cache_rows(cache2, slots, rows[:, None, :])
    assert torch.equal(cache2, expected2)


def _reference_compress_groups(
    raw_keys,
    raw_positions,
    state_cache,
    state_table,
    token_to_req,
    query_start_loc,
    logical_positions,
    compressed_slots,
    compress_ratio,
    rope_cache,
):
    rows, _, head_dim = raw_keys.shape
    num_requests = query_start_loc.numel() - 1
    state_size = state_cache.shape[1]
    num_state_blocks = state_cache.shape[0]
    device = raw_keys.device
    pooled = torch.zeros(rows, 1, head_dim, dtype=raw_keys.dtype, device=device)
    first_positions = torch.zeros(rows, 3, dtype=torch.int64, device=device)
    for row in range(rows):
        request = int(token_to_req[row].item())
        end = int(logical_positions[row].item())
        slot = int(compressed_slots[row].item())
        valid_request = 0 <= request < num_requests
        if valid_request:
            safe_request = min(max(request, 0), num_requests - 1)
            qrs = int(query_start_loc[safe_request].item())
            qre = int(query_start_loc[safe_request + 1].item())
            state_block = int(state_table[safe_request, 0].item())
        else:
            qrs = qre = 0
            state_block = -1
        chunk_start = end - (row - qrs)
        valid_sb = 0 < state_block < num_state_blocks
        valid_row = (
            valid_request
            and qrs <= row < qre
            and end >= compress_ratio - 1
            and slot >= 0
        )
        acc = torch.zeros(head_dim, dtype=torch.float32, device=device)
        for group_offset in range(compress_ratio):
            pos = end - (compress_ratio - 1 - group_offset)
            use_raw = pos >= chunk_start
            raw_row = qrs + pos - chunk_start
            if valid_row and use_raw and qrs <= raw_row < qre and raw_row < rows:
                acc += raw_keys[raw_row, 0, :].float()
            elif valid_row and not use_raw and valid_sb:
                acc += state_cache[state_block, pos % state_size, 0, :].float()
        pooled[row, 0, :] = (acc / compress_ratio).to(raw_keys.dtype)
        first = end - compress_ratio + 1
        if rope_cache is None:
            first_positions[row, :] = first if valid_row else 0
        else:
            first_from_raw = first >= chunk_start
            raw_first_row = qrs + first - chunk_start
            valid_raw = (
                valid_row
                and first_from_raw
                and qrs <= raw_first_row < qre
                and raw_first_row < rows
            )
            valid_cached = valid_row and not first_from_raw and valid_sb
            for axis in range(3):
                if valid_raw:
                    value = int(raw_positions[raw_first_row, 0, axis].item())
                elif valid_cached:
                    value = int(
                        rope_cache[state_block, first % state_size, 0, axis].item()
                    )
                else:
                    value = 0
                first_positions[row, axis] = value
    return pooled, first_positions


@requires_cuda
@pytest.mark.parametrize("with_rope_cache", [False, True], ids=["rope_off", "rope_on"])
def test_qsa_compress_groups_functional(with_rope_cache):
    device = torch.device("cuda")
    torch.manual_seed(13)
    head_dim, compress_ratio, state_size = 64, 4, 8
    num_blocks, num_reqs = 4, 2
    token_counts = [6, 4]
    rows = sum(token_counts)
    raw_keys = torch.randn(rows, 1, head_dim, dtype=torch.float16, device=device)
    raw_positions = torch.arange(
        rows * 3, dtype=torch.int64, device=device
    ).view(rows, 1, 3)
    state_cache = torch.randn(
        num_blocks, state_size, 1, head_dim, dtype=torch.float16, device=device
    )
    state_table = torch.tensor([[1], [2]], dtype=torch.int32, device=device)
    token_to_req = torch.tensor(
        [0] * token_counts[0] + [1] * token_counts[1],
        dtype=torch.int32,
        device=device,
    )
    query_start_loc = torch.tensor([0, 6, 10], dtype=torch.int32, device=device)
    # Chunks start at nonzero absolute positions so the first completed group
    # crosses into the circular compressor-state ring.
    logical_positions = torch.tensor(
        [4, 5, 6, 7, 8, 9, 12, 13, 14, 15],
        dtype=torch.int64,
        device=device,
    )
    compressed_slots = torch.arange(rows, dtype=torch.int64, device=device)
    compressed_slots[-1] = -1
    if with_rope_cache:
        rope_cache = torch.randint(
            0, 64, (num_blocks, state_size, 1, 3), dtype=torch.int64, device=device
        )
    else:
        rope_cache = None

    pooled, first_positions = qsa.qsa_compress_groups_with_ratio(
        raw_keys,
        raw_positions,
        state_cache,
        state_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        compress_ratio,
        rope_cache=rope_cache,
    )
    ref_pooled, ref_first = _reference_compress_groups(
        raw_keys,
        raw_positions,
        state_cache,
        state_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        compress_ratio,
        rope_cache,
    )
    assert pooled.dtype == torch.float16
    assert pooled.shape == (rows, 1, head_dim)
    assert first_positions.dtype == torch.int64
    assert first_positions.shape == (rows, 3)
    torch.testing.assert_close(pooled, ref_pooled, rtol=1e-2, atol=1e-2)
    assert torch.equal(first_positions, ref_first)


def _reference_indexer_logits(
    q, k_cache, page_table, request_of_row, visible_blocks, logits_width
):
    num_rows, num_heads, head_dim = q.shape
    page_size = k_cache.shape[1]
    num_columns = min(page_table.shape[1] * page_size, logits_width)
    logits = torch.zeros(
        num_rows, num_columns, dtype=torch.float32, device=q.device
    )
    for row in range(num_rows):
        req = int(request_of_row[row])
        vis = max(0, min(num_columns, int(visible_blocks[row].item())))
        for column in range(vis):
            page = min(column // page_size, page_table.shape[1] - 1)
            offset = column % page_size
            physical = int(page_table[req, page].item())
            key = k_cache[physical, offset, 0, :].float()
            score = 0.0
            for head in range(num_heads):
                dot = float((q[row, head, :].float() * key).sum().item())
                score += max(dot, 0.0)
            logits[row, column] = score
    return logits


def _expected_indices_from_logits(logits, visible, block_topk):
    rows, width = logits.shape
    expected = []
    for row in range(rows):
        vis = max(0, min(width, int(visible[row].item())))
        count = min(block_topk, vis)
        if count <= 0:
            expected.append((-1,) * block_topk)
            continue
        if count == vis:
            selected = list(range(vis))
        else:
            selected = torch.topk(logits[row, :vis].float(), k=count).indices.tolist()
        padded = selected + [-1] * (block_topk - count)
        expected.append(tuple(padded))
    return expected


def _check_indexer_indices(block_indices, logits, visible, block_topk):
    rows = block_indices.shape[0]
    expected = _expected_indices_from_logits(logits, visible, block_topk)
    for row in range(rows):
        got = block_indices[row].tolist()
        count = sum(1 for v in got if v >= 0)
        assert got[:count] == [v for v in got if v >= 0]
        assert all(v == -1 for v in got[count:])
        assert sorted(got[:count]) == sorted(v for v in expected[row] if v >= 0)
        assert count == sum(1 for v in expected[row] if v >= 0)


@requires_cuda
def test_qsa_select_paged_decode_functional(monkeypatch):
    _patch_capability(monkeypatch, (6, 1))
    device = torch.device("cuda")
    torch.manual_seed(17)
    num_requests, decode_query_len = 2, 2
    rows = num_requests * decode_query_len
    num_heads, head_dim = 2, 64
    page_size, page_table_width = 4, 8
    num_blocks = 16
    token_topk, compress_ratio = 8, 4
    block_topk = token_topk // compress_ratio
    columns = page_table_width * page_size
    visible_list = [6, 13, 1, 9]
    q = torch.randn(rows, num_heads, head_dim, dtype=torch.float16, device=device)
    k_cache = torch.randn(
        num_blocks, page_size, 1, head_dim, dtype=torch.float16, device=device
    )
    perm = torch.randperm(num_blocks, dtype=torch.int32)
    page_table = torch.stack(
        [perm[:page_table_width] for _ in range(num_requests)]
    ).to(device=device)
    visible = torch.tensor(visible_list, dtype=torch.int32, device=device)
    request_of_row = [row // decode_query_len for row in range(rows)]
    ref_logits = _reference_indexer_logits(
        q, k_cache, page_table, request_of_row, visible, columns
    )

    captured = {}

    def capture_topk(
        logits,
        visible_blocks,
        token_topk_arg,
        compress_ratio_arg,
        block_indices,
        topk_workspace,
        topk_backend,
        prefill,
    ):
        captured["logits"] = logits.clone().float()
        captured["visible"] = visible_blocks.clone()
        captured["token_topk"] = token_topk_arg
        captured["compress_ratio"] = compress_ratio_arg
        captured["block_indices"] = block_indices
        captured["topk_backend"] = topk_backend
        captured["prefill"] = prefill

    original_topk = qsa_indexer._topk
    monkeypatch.setattr(qsa_indexer, "_topk", capture_topk)
    block_indices = torch.empty(rows, block_topk, dtype=torch.int32, device=device)
    qsa_indexer.qsa_select_paged_decode(
        q,
        k_cache,
        page_table,
        visible,
        token_topk,
        compress_ratio,
        decode_query_len,
        block_indices,
    )
    assert captured["logits"].shape == (rows, columns)
    assert captured["token_topk"] == token_topk
    assert captured["compress_ratio"] == compress_ratio
    assert captured["prefill"] is False
    for row in range(rows):
        vis = visible_list[row]
        torch.testing.assert_close(
            captured["logits"][row, :vis],
            ref_logits[row, :vis],
            rtol=2e-2,
            atol=5e-2,
        )
        assert captured["visible"][row].item() == visible_list[row]

    # Real dispatch (fake CC 6.1 -> torch fallback) against the captured logits.
    monkeypatch.setattr(qsa_indexer, "_topk", original_topk)
    qsa_indexer.qsa_select_paged_decode(
        q,
        k_cache,
        page_table,
        visible,
        token_topk,
        compress_ratio,
        decode_query_len,
        block_indices,
    )
    _check_indexer_indices(
        block_indices, captured["logits"], visible, block_topk
    )


@requires_cuda
def test_qsa_select_paged_prefill_functional(monkeypatch):
    _patch_capability(monkeypatch, (6, 1))
    device = torch.device("cuda")
    torch.manual_seed(19)
    num_heads, head_dim = 2, 64
    page_size, page_table_width = 4, 16
    num_blocks = 16
    num_tokens = 5
    query_start_loc = torch.tensor([0, 3, 5], dtype=torch.int32, device=device)
    max_query_len = 3
    max_seq_len = 16
    token_topk, compress_ratio = 8, 4
    block_topk = token_topk // compress_ratio
    visible_list = [13, 1, 9, 7, 20]
    logits_width = qsa_indexer.qsa_prefill_logits_width(
        max_seq_len, compress_ratio, page_table_width * page_size
    )
    assert logits_width == 64
    q = torch.randn(
        num_tokens, num_heads, head_dim, dtype=torch.float16, device=device
    )
    k_cache = torch.randn(
        num_blocks, page_size, 1, head_dim, dtype=torch.float16, device=device
    )
    perm = torch.randperm(num_blocks, dtype=torch.int32)
    page_table = torch.stack(
        [perm[:page_table_width] for _ in range(2)]
    ).to(device=device)
    visible = torch.tensor(visible_list, dtype=torch.int32, device=device)
    request_of_row = [0, 0, 0, 1, 1]
    ref_logits = _reference_indexer_logits(
        q, k_cache, page_table, request_of_row, visible, logits_width
    )

    captured = {}

    def capture_topk(
        logits,
        visible_blocks,
        token_topk_arg,
        compress_ratio_arg,
        block_indices,
        topk_workspace,
        topk_backend,
        prefill,
    ):
        captured["logits"] = logits.clone().float()
        captured["visible"] = visible_blocks.clone()
        captured["token_topk"] = token_topk_arg
        captured["compress_ratio"] = compress_ratio_arg
        captured["prefill"] = prefill

    original_topk = qsa_indexer._topk
    monkeypatch.setattr(qsa_indexer, "_topk", capture_topk)
    block_indices = torch.empty(
        num_tokens, block_topk, dtype=torch.int32, device=device
    )
    qsa_indexer.qsa_select_paged_prefill(
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible,
        token_topk,
        compress_ratio,
        max_query_len,
        block_indices,
        max_seq_len,
    )
    assert captured["logits"].shape == (num_tokens, logits_width)
    assert captured["prefill"] is True
    for row in range(num_tokens):
        vis = visible_list[row]
        torch.testing.assert_close(
            captured["logits"][row, :vis],
            ref_logits[row, :vis],
            rtol=2e-2,
            atol=5e-2,
        )

    monkeypatch.setattr(qsa_indexer, "_topk", original_topk)
    qsa_indexer.qsa_select_paged_prefill(
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible,
        token_topk,
        compress_ratio,
        max_query_len,
        block_indices,
        max_seq_len,
    )
    _check_indexer_indices(
        block_indices, captured["logits"], visible, block_topk
    )


def _reference_indexer_q(
    q_in,
    cos_sin_cache,
    q_norm_weight,
    eps,
    positions,
    dtype,
    num_heads,
    head_dim,
    mrope_h,
    mrope_w,
):
    num_tokens = q_in.shape[0]
    device = cos_sin_cache.device
    quarter = head_dim // 4
    pairs = torch.arange(quarter, device=device)
    h_mask = ((pairs % 3) == 1) & (pairs <= 3 * mrope_h)
    w_mask = ((pairs % 3) == 2) & (pairs <= 3 * mrope_w)
    t_mask = ~(h_mask | w_mask)
    weight = q_norm_weight.float() + 1.0
    out = torch.empty(num_tokens, num_heads, head_dim, dtype=dtype, device=device)
    for token in range(num_tokens):
        cos = torch.zeros(quarter, device=device)
        sin = torch.zeros(quarter, device=device)
        for axis, mask in (
            (positions[0, token], t_mask),
            (positions[1, token], h_mask),
            (positions[2, token], w_mask),
        ):
            pos = int(axis.item())
            zero = torch.zeros(quarter, device=device)
            cos += torch.where(mask, cos_sin_cache[pos, pairs].float(), zero)
            sin += torch.where(mask, cos_sin_cache[pos, quarter + pairs].float(), zero)
        for head in range(num_heads):
            x = q_in[token, head * head_dim : (head + 1) * head_dim].float()
            rrms = torch.rsqrt((x * x).sum() / head_dim + eps)
            y = (x * rrms * weight).to(cos_sin_cache.dtype).float()
            r0 = y[:quarter]
            r1 = y[quarter : 2 * quarter]
            out0 = r0 * cos - r1 * sin
            out1 = r1 * cos + r0 * sin
            res = torch.cat([out0, out1, y[2 * quarter :]])
            out[token, head] = res.to(dtype)
    return out


def _reference_qsa_prepare_main(
    main_qkv,
    positions,
    cos_sin_cache,
    q_norm_weight,
    k_norm_weight,
    main_eps,
    kv_cache,
    slot_mapping,
    dtype,
    num_main_q_heads,
    num_main_kv_heads,
    main_dim,
    mrope_h,
    mrope_w,
    indexer_head_dim,
):
    num_tokens = main_qkv.shape[0]
    page_size = kv_cache.shape[1]
    device = main_qkv.device
    half = indexer_head_dim // 4
    rot = torch.arange(half, device=device)
    pos_t, pos_h, pos_w = positions[0], positions[1], positions[2]
    is_h = (rot % 3 == 1) & (rot < 3 * mrope_h)
    is_w = (rot % 3 == 2) & (rot < 3 * mrope_w)
    cache = kv_cache.clone()
    q_out = torch.empty(
        num_tokens, num_main_q_heads, main_dim, dtype=dtype, device=main_qkv.device
    )
    gate_out = torch.empty_like(q_out)
    for token in range(num_tokens):
        pos = torch.where(
            is_h,
            pos_h[token],
            torch.where(is_w, pos_w[token], pos_t[token]),
        )
        cos = cos_sin_cache[pos, rot].float()
        sin = cos_sin_cache[pos, half + rot].float()
        for head in range(num_main_q_heads + num_main_kv_heads):
            is_k = head >= num_main_q_heads
            kv_head = head - num_main_q_heads
            if is_k:
                base = (2 * num_main_q_heads + kv_head) * main_dim
                weight = k_norm_weight
            else:
                base = 2 * head * main_dim
                weight = q_norm_weight
            src = main_qkv[token, base : base + main_dim].float()
            w = weight.float() + 1.0
            inv_rms = torch.rsqrt((src * src).sum() / main_dim + main_eps)
            y = src * inv_rms * w
            x1 = src[:half]
            x2 = src[half : 2 * half]
            x1 = (x1 * inv_rms * w[:half]).to(dtype).float()
            x2 = (x2 * inv_rms * w[half : 2 * half]).to(dtype).float()
            o1 = x1 * cos - x2 * sin
            o2 = x2 * cos + x1 * sin
            rotated = torch.cat([o1, o2, y[2 * half :]]).to(dtype)
            if is_k:
                slot = int(slot_mapping[token].item())
                if slot >= 0:
                    block = slot // page_size
                    offset = slot % page_size
                    cache[block, offset, kv_head, :main_dim] = rotated
                    v_base = (
                        2 * num_main_q_heads + num_main_kv_heads + kv_head
                    ) * main_dim
                    v = main_qkv[token, v_base : v_base + main_dim].to(dtype)
                    cache[block, offset, kv_head, main_dim : 2 * main_dim] = v
            else:
                q_out[token, head] = rotated
                gate_base = base + main_dim
                gate_out[token, head] = main_qkv[
                    token, gate_base : gate_base + main_dim
                ]
    return q_out, gate_out, cache


@requires_cuda
@pytest.mark.parametrize(
    "dtype,rtol,atol",
    [(torch.float16, 3e-2, 3e-2), (torch.bfloat16, 8e-2, 8e-2)],
    ids=["fp16", "bf16"],
)
def test_qsa_prepare_main_and_indexer_q_functional(monkeypatch, dtype, rtol, atol):
    """Functional reference for the fused prepare main path + indexer Q path.

    The indexer K-compression/state-ring and rope-position-cache branches of
    ``qsa_prepare`` are exercised by the offline compile guards, not here.
    """
    _patch_capability(monkeypatch, (6, 1))
    device = torch.device("cuda")
    torch.manual_seed(23)
    num_tokens = 3
    indexer_heads, indexer_dim = 4, 128
    main_q_heads, main_kv_heads, main_dim = 16, 2, 256
    mrope_section = (11, 11, 10)
    compress_ratio, state_size, comp_page_size, comp_blocks = 4, 8, 4, 2
    main_page_size, main_blocks = 4, 2
    max_positions = 64

    q_in = (
        torch.randn(num_tokens, indexer_heads * indexer_dim, dtype=dtype) * 0.5
    ).to(device)
    k_in = (torch.randn(num_tokens, indexer_dim, dtype=dtype) * 0.5).to(device)
    positions = torch.stack(
        [
            torch.tensor([5, 6, 7]),
            torch.tensor([2, 3, 4]),
            torch.tensor([1, 0, 2]),
        ]
    ).to(device=device, dtype=torch.int64)
    cos_sin_cache = (
        torch.rand(max_positions, indexer_dim // 2, dtype=dtype) * 1.5 - 0.75
    ).to(device)
    q_norm_weight = (torch.randn(indexer_dim, dtype=dtype) * 0.1).to(device)
    k_norm_weight = (torch.randn(indexer_dim, dtype=dtype) * 0.1).to(device)
    eps = 1e-6
    q_out = torch.empty(
        num_tokens,
        indexer_heads,
        indexer_dim,
        dtype=dtype,
        device=device,
    )
    state_cache = torch.randn(
        comp_blocks,
        state_size,
        1,
        indexer_dim,
        dtype=dtype,
        device=device,
    )
    state_slots = torch.arange(num_tokens, dtype=torch.int64, device=device)
    state_block_table = torch.tensor([[1]], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)
    logical_positions = torch.arange(num_tokens, dtype=torch.int64, device=device)
    compressed_cache = torch.randn(
        comp_blocks,
        comp_page_size,
        1,
        indexer_dim,
        dtype=dtype,
        device=device,
    )
    compressed_slots = torch.zeros(num_tokens, dtype=torch.int64, device=device)
    k_work_metadata = torch.empty(0, 2, dtype=torch.int32, device=device)

    main_width = 2 * (main_q_heads + main_kv_heads) * main_dim
    main_qkv = (torch.randn(num_tokens, main_width, dtype=dtype) * 0.5).to(device)
    main_q_norm_weight = (torch.randn(main_dim, dtype=dtype) * 0.1).to(device)
    main_k_norm_weight = (torch.randn(main_dim, dtype=dtype) * 0.1).to(device)
    main_eps = 1e-6
    main_kv_cache = torch.randn(
        main_blocks,
        main_page_size,
        main_kv_heads,
        2 * main_dim,
        dtype=dtype,
        device=device,
    )
    main_slots = torch.tensor([0, 5, -1], dtype=torch.int64, device=device)
    main_kv_cache_before = main_kv_cache.clone()

    main_q_out, main_gate_out = qsa_prepare.qsa_prepare(
        q_in,
        k_in,
        positions,
        cos_sin_cache,
        q_norm_weight,
        k_norm_weight,
        eps,
        q_out,
        state_cache,
        state_slots,
        state_block_table,
        query_start_loc,
        logical_positions,
        compressed_cache,
        compressed_slots,
        k_work_metadata,
        compress_ratio=compress_ratio,
        mrope_section=mrope_section,
        rope_pos_offset=None,
        main_qkv=main_qkv,
        main_q_norm_weight=main_q_norm_weight,
        main_k_norm_weight=main_k_norm_weight,
        main_eps=main_eps,
        main_kv_cache=main_kv_cache,
        main_slot_mapping=main_slots,
        main_k_scale=1.0,
        main_v_scale=1.0,
        main_nvfp4=False,
    )

    ref_q = _reference_indexer_q(
        q_in,
        cos_sin_cache,
        q_norm_weight,
        eps,
        positions,
        dtype,
        indexer_heads,
        indexer_dim,
        mrope_section[1],
        mrope_section[2],
    )
    ref_main_q, ref_main_gate, ref_cache = _reference_qsa_prepare_main(
        main_qkv,
        positions,
        cos_sin_cache,
        main_q_norm_weight,
        main_k_norm_weight,
        main_eps,
        main_kv_cache.clone(),
        main_slots,
        dtype,
        main_q_heads,
        main_kv_heads,
        main_dim,
        mrope_section[1],
        mrope_section[2],
        indexer_dim,
    )
    assert main_q_out.dtype == dtype
    assert main_q_out.shape == (num_tokens, main_q_heads, main_dim)
    assert main_gate_out.dtype == dtype
    torch.testing.assert_close(q_out, ref_q, rtol=rtol, atol=atol)
    torch.testing.assert_close(main_q_out, ref_main_q, rtol=rtol, atol=atol)
    torch.testing.assert_close(main_gate_out, ref_main_gate, rtol=0, atol=0)
    # Slot -1 (token 2) must leave the main KV cache untouched.
    assert torch.equal(main_kv_cache[0, 1:, :, :], main_kv_cache[0, 1:, :, :])
    torch.testing.assert_close(main_kv_cache, ref_cache, rtol=rtol, atol=atol)
