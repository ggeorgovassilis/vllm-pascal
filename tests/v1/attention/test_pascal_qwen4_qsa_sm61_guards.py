# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline sm_61 Triton compile and dispatch guards for the Qwen4 QSA ops (#53).

These tests compile the retained Qwen4 QSA Triton kernels with an explicit
``GPUTarget("cuda", 61, 32)`` (Triton 3.6 offline ``ASTSource`` pattern) and
assert every compiled object fits the 48 KiB sm_61 shared-memory limit and
targets sm_61 without ``evict_first``. They never launch a kernel and do not
execute on sm_61 hardware; capability-dependent host dispatch is exercised
through a fake platform.

The compile tests need Triton enabled (it is disabled when no driver is
active), so they skip if ``vllm.triton_utils.HAS_TRITON`` is false.
"""

import inspect

import pytest
import torch
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile
from triton.runtime.jit import JITFunction

from vllm.models.qwen4_exp.nvidia.ops import qsa, qsa_indexer, qsa_prepare
from vllm.triton_utils import HAS_TRITON

MAX_SHARED_BYTES = 49152
TARGET = GPUTarget("cuda", 61, 32)

requires_triton = pytest.mark.skipif(
    not HAS_TRITON,
    reason="Triton disabled (no active driver); sm_61 compile checks need Triton",
)

_TORCH_TO_SIG = {
    torch.float16: "fp16",
    torch.bfloat16: "bf16",
    torch.float32: "fp32",
    torch.int32: "i32",
    torch.int64: "i64",
    torch.uint8: "u8",
}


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


def _clear_capability_caches() -> None:
    for fn in (
        qsa._is_sm120,
        qsa._is_sm121,
        qsa._is_sm80,
        qsa._is_sm90,
        qsa._is_sm100,
    ):
        fn.cache_clear()


@pytest.fixture(autouse=True)
def _reset_capability_caches():
    _clear_capability_caches()
    yield
    _clear_capability_caches()


def _patch_capability(monkeypatch, capability: tuple[int, int]) -> None:
    platform = FakeCudaPlatform(capability)
    for module in (qsa, qsa_indexer, qsa_prepare):
        monkeypatch.setattr(module, "current_platform", platform)
    _clear_capability_caches()


def _jit_kernel(kernel):
    """Resolve the underlying Triton JITFunction (unwrapping decorators)."""
    obj = kernel
    for _ in range(8):
        if isinstance(obj, JITFunction):
            return obj
        if hasattr(obj, "arg_names") and hasattr(obj, "params"):
            return obj
        obj = getattr(obj, "fn", None)
        if obj is None:
            break
    raise AssertionError(f"cannot resolve Triton JITFunction from {kernel!r}")


def _compile_sm61(
    label: str,
    kernel,
    pointers: dict,
    scalars: dict,
    constexprs: dict,
    *,
    num_warps: int,
    num_stages: int = 2,
):
    fn = _jit_kernel(kernel)
    types = {}
    for name, dtype in pointers.items():
        if isinstance(dtype, torch.dtype):
            types[name] = "*" + _TORCH_TO_SIG[dtype]
        else:
            types[name] = dtype
    types.update(scalars)
    signature = {}
    for name in fn.arg_names:
        if name in constexprs:
            signature[name] = "constexpr"
        else:
            assert name in types, (label, "missing type", name)
            signature[name] = types[name]
    extra = set(types) - set(fn.arg_names)
    assert not extra, (label, "unknown args", extra)

    src = ASTSource(fn, signature, constexprs, attrs={})
    compiled = triton_compile(
        src,
        target=TARGET,
        options={"num_warps": num_warps, "num_stages": num_stages},
    )
    ptx = compiled.asm["ptx"]
    shared = compiled.metadata.shared
    assert shared <= MAX_SHARED_BYTES, (label, "shared", shared)
    assert ".target sm_61" in ptx, (label, "missing sm_61 target")
    assert "evict_first" not in ptx, (label, "evict_first in PTX")
    return compiled


# ---------------------------------------------------------------------------
# Indexer dispatch and compile guards
# ---------------------------------------------------------------------------


def test_indexer_prefill_and_decode_dispatch_sm61(monkeypatch):
    _patch_capability(monkeypatch, (6, 1))
    assert qsa_indexer._prefill_config(torch.float16) == (8, 2, 8, 64)
    assert qsa_indexer._prefill_config(torch.bfloat16) == (8, 2, 8, 64)
    assert qsa_indexer._decode_num_warps(torch.float16) == 4
    assert qsa_indexer._decode_num_warps(torch.bfloat16) == 4


@pytest.mark.parametrize(
    "capability,prefill_dtype,expected_prefill,decode_dtype,expected_warps",
    [
        ((8, 9), torch.float16, (32, 2, 8, 64), torch.float16, 2),
        ((8, 9), torch.float16, (32, 2, 8, 64), torch.float8_e4m3fn, 1),
        ((9, 0), torch.bfloat16, (32, 2, 8, 64), torch.bfloat16, 2),
        ((10, 0), torch.bfloat16, (64, 2, 4, 64), torch.float16, 2),
        ((10, 0), torch.float8_e4m3fn, (32, 2, 8, 64), torch.float8_e4m3fn, 1),
    ],
)
def test_indexer_dispatch_preserved_above_sm61(
    monkeypatch,
    capability,
    prefill_dtype,
    expected_prefill,
    decode_dtype,
    expected_warps,
):
    _patch_capability(monkeypatch, capability)
    assert qsa_indexer._prefill_config(prefill_dtype) == expected_prefill
    assert qsa_indexer._decode_num_warps(decode_dtype) == expected_warps


def test_qsa_indexer_source_has_no_evict_first():
    source = inspect.getsource(qsa_indexer)
    assert "evict_first" not in source


@requires_triton
@pytest.mark.parametrize("decode_query_len", [1, 4])
def test_indexer_decode_kernel_compiles_at_sm61(monkeypatch, decode_query_len):
    _patch_capability(monkeypatch, (6, 1))
    num_warps = qsa_indexer._decode_num_warps(torch.float16)
    assert num_warps == 4
    _compile_sm61(
        f"indexer_decode_dql{decode_query_len}",
        qsa_indexer._qsa_mqa_paged_uniform_kernel,
        pointers={
            "q_ptr": torch.float16,
            "k_cache_ptr": torch.float16,
            "page_table_ptr": torch.int32,
            "visible_blocks_ptr": torch.int32,
            "logits_ptr": torch.float32,
        },
        scalars={
            "stride_q_row": "i32",
            "stride_q_head": "i32",
            "stride_cache_block": "i32",
            "stride_cache_token": "i32",
            "stride_table_req": "i32",
            "stride_logits_row": "i32",
        },
        constexprs=dict(
            PAGE_SIZE=16,
            PAGE_TABLE_WIDTH=32,
            NUM_HEADS=4,
            HEAD_DIM=128,
            DECODE_QUERY_LEN=decode_query_len,
            BLOCK_N=64,
            TILES_PER_PROG=1,
            STAGES=2,
            launch_pdl=False,
        ),
        num_warps=num_warps,
        num_stages=2,
    )


@requires_triton
@pytest.mark.parametrize(
    "cache_dtype,label",
    [(torch.float16, "fp16"), (torch.bfloat16, "bf16")],
)
def test_indexer_prefill_kernel_compiles_at_sm61(monkeypatch, cache_dtype, label):
    _patch_capability(monkeypatch, (6, 1))
    tile_r, stages, num_warps, block_n = qsa_indexer._prefill_config(cache_dtype)
    assert (tile_r, stages, num_warps, block_n) == (8, 2, 8, 64)
    _compile_sm61(
        f"indexer_prefill_{label}",
        qsa_indexer._qsa_mqa_paged_prefill_kernel,
        pointers={
            "q_ptr": cache_dtype,
            "k_cache_ptr": cache_dtype,
            "page_table_ptr": torch.int32,
            "query_start_loc_ptr": torch.int32,
            "visible_blocks_ptr": torch.int32,
            "logits_ptr": torch.float32,
        },
        scalars={
            "stride_q_row": "i32",
            "stride_q_head": "i32",
            "stride_cache_block": "i32",
            "stride_cache_token": "i32",
            "stride_table_req": "i32",
            "stride_logits_row": "i32",
            "num_rows": "i32",
            "query_offset": "i32",
            "page_table_width": "i32",
        },
        constexprs=dict(
            PAGE_SIZE=16,
            NUM_HEADS=4,
            HEAD_DIM=128,
            TILE_R=tile_r,
            BLOCK_N=block_n,
            K_TILES=16,
            STAGES=stages,
        ),
        num_warps=num_warps,
        num_stages=2,
    )


# ---------------------------------------------------------------------------
# Main split-K dispatch and compile guards
# ---------------------------------------------------------------------------


def test_select_config_sm61_caps_tiles_before_splits(monkeypatch):
    _patch_capability(monkeypatch, (6, 1))
    width = qsa.qsa_selection_width(512, 4)
    assert width == 2051
    for kv_heads in (1, 2):
        for rows in (
            1,
            2,
            8,
            24,
            32,
            64,
            128,
            256,
            512,
            1024,
            2048,
            4096,
            8192,
        ):
            for prefill in (False, True):
                block_n, warps, num_tiles, num_splits = qsa._select_config(
                    rows, kv_heads, prefill, width
                )
                assert block_n <= 32, (rows, kv_heads, prefill, block_n)
                assert warps >= 4, (rows, kv_heads, prefill, warps)
                assert num_tiles == -(-width // block_n)
                assert 1 <= num_splits <= num_tiles
    # With a narrower selection width the capped BLOCK_N=32 yields 4 tiles,
    # so the table's target_splits=4 is not clamped (uncapped BLOCK_N=64
    # would give 2 tiles and only 2 splits).
    assert qsa._select_config(256, 2, False, 128) == (32, 4, 4, 4)


@pytest.mark.parametrize(
    "capability,rows,kv_heads,prefill,expected",
    [
        # Upstream default table (CC >= 8.0, not sm90/sm100/sm120/121).
        ((8, 9), 1, 2, False, (32, 4, 65, 64)),
        ((8, 9), 64, 2, False, (32, 1, 65, 4)),
        ((8, 9), 256, 2, False, (64, 2, 33, 4)),
        ((8, 9), 1024, 2, False, (64, 2, 33, 1)),
        ((8, 9), 2048, 2, True, (32, 1, 65, 1)),
        ((8, 0), 256, 2, False, (64, 2, 33, 4)),
        # sm_90 table.
        ((9, 0), 1, 2, False, (64, 2, 33, 33)),
        ((9, 0), 128, 2, False, (32, 1, 65, 8)),
        # sm_100 table.
        ((10, 0), 1, 2, False, (64, 2, 33, 33)),
        ((10, 0), 32, 2, False, (32, 1, 65, 8)),
    ],
)
def test_select_config_above_sm61_table_unchanged(
    monkeypatch, capability, rows, kv_heads, prefill, expected
):
    _patch_capability(monkeypatch, capability)
    width = qsa.qsa_selection_width(512, 4)
    assert qsa._select_config(rows, kv_heads, prefill, width) == expected


def test_select_config_sm61_and_above_have_same_capped_splits(monkeypatch):
    _patch_capability(monkeypatch, (6, 1))
    sm61_cfg = qsa._select_config(256, 2, False, 128)
    _patch_capability(monkeypatch, (8, 9))
    sm89_cfg = qsa._select_config(256, 2, False, 128)
    assert sm61_cfg == (32, 4, 4, 4)
    assert sm89_cfg == (64, 2, 2, 2)


@requires_triton
def test_main_splitk_and_merge_kernels_compile_at_sm61(monkeypatch):
    _patch_capability(monkeypatch, (6, 1))
    width = qsa.qsa_selection_width(512, 4)
    assert width == 2051
    configs = set()
    for rows in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096):
        for prefill in (False, True):
            configs.add(qsa._select_config(rows, 2, prefill, width))
    assert len(configs) >= 2
    assert any(cfg[3] == 1 for cfg in configs)
    assert any(cfg[3] > 1 for cfg in configs)

    splitk_scalars = {
        "softmax_scale": "fp32",
        "output_scale": "fp32",
        "stride_q_row": "i32",
        "stride_q_head": "i32",
        "stride_k_block": "i32",
        "stride_k_token": "i32",
        "stride_k_head": "i32",
        "stride_v_block": "i32",
        "stride_v_token": "i32",
        "stride_v_head": "i32",
        "stride_indices_row": "i32",
        "stride_table_req": "i32",
        "stride_output_row": "i32",
        "stride_output_head": "i32",
        "stride_output_gate_row": "i32",
        "stride_output_gate_head": "i32",
        "num_rows": "i32",
        "num_cache_blocks": "i32",
        "num_requests": "i32",
    }
    for block_n, warps, num_tiles, num_splits in sorted(configs):
        partial_dtype = torch.float16 if num_splits == 1 else torch.float32
        _compile_sm61(
            f"splitk_bn{block_n}_w{warps}_t{num_tiles}_s{num_splits}",
            qsa._qsa_sparse_paged_gqa_splitk_kernel,
            pointers={
                "q_ptr": torch.float16,
                "k_cache_ptr": torch.float16,
                "v_cache_ptr": torch.float16,
                "indices_ptr": torch.int32,
                "positions_ptr": torch.int64,
                "block_table_ptr": torch.int32,
                "token_to_req_ptr": torch.int32,
                "partial_output_ptr": partial_dtype,
                "partial_lse_ptr": partial_dtype,
                "output_ptr": torch.float16,
                "output_gate_ptr": torch.float16,
            },
            scalars=splitk_scalars,
            constexprs=dict(
                TOPK=width,
                BLOCK_TOPK=512,
                COMPRESS_RATIO=4,
                PAGE_SIZE=16,
                PAGE_TABLE_WIDTH=32,
                GROUP_SIZE=8,
                HEAD_DIM=256,
                NUM_QUERY_HEADS=16,
                NUM_SPLITS=num_splits,
                NUM_TILES=num_tiles,
                BLOCK_M=8,
                BLOCK_N=block_n,
                launch_pdl=False,
            ),
            num_warps=warps,
            num_stages=2,
        )
        if num_splits > 1:
            _compile_sm61(
                f"merge_D256_s{num_splits}",
                qsa._qsa_merge_splitk_kernel,
                pointers={
                    "partial_output_ptr": torch.float32,
                    "partial_lse_ptr": torch.float32,
                    "output_ptr": torch.float16,
                    "output_gate_ptr": torch.float16,
                },
                scalars={
                    "stride_output_row": "i32",
                    "stride_output_head": "i32",
                    "stride_output_gate_row": "i32",
                    "stride_output_gate_head": "i32",
                    "num_rows": "i32",
                },
                constexprs=dict(
                    HEAD_DIM=256,
                    NUM_QUERY_HEADS=16,
                    NUM_SPLITS=num_splits,
                    BLOCK_SPLITS=1 << (num_splits - 1).bit_length(),
                    launch_pdl=False,
                ),
                num_warps=2,
                num_stages=1,
            )


# ---------------------------------------------------------------------------
# qsa_prepare and auxiliary kernel compile guards
# ---------------------------------------------------------------------------


@requires_triton
@pytest.mark.parametrize(
    "dtype,label", [(torch.float16, "fp16"), (torch.bfloat16, "bf16")]
)
def test_prepare_kernel_compiles_at_sm61(dtype, label):
    is_bf16 = dtype == torch.bfloat16
    _compile_sm61(
        f"qsa_prepare_{label}",
        qsa_prepare._qsa_prepare_kernel,
        pointers={
            "q_ptr": dtype,
            "k_ptr": dtype,
            "pos_ptr": torch.int64,
            "cos_sin_ptr": dtype,
            "q_norm_weight_ptr": dtype,
            "k_norm_weight_ptr": dtype,
            "q_out_ptr": dtype,
            "state_cache_ptr": dtype,
            "state_slots_ptr": torch.int64,
            "state_table_ptr": torch.int32,
            "query_start_loc_ptr": torch.int32,
            "logical_positions_ptr": torch.int64,
            "compressed_slots_ptr": torch.int64,
            "k_work_metadata_ptr": torch.int32,
            "compressed_cache_ptr": dtype,
            "main_qkv_ptr": dtype,
            "main_q_norm_weight_ptr": dtype,
            "main_k_norm_weight_ptr": dtype,
            "main_q_out_ptr": dtype,
            "main_gate_out_ptr": dtype,
            "main_cache_ptr": dtype,
            "main_slots_ptr": torch.int64,
        },
        scalars={
            "q_stride_token": "i32",
            "k_stride_token": "i32",
            "pos_stride_axis": "i32",
            "pos_stride_token": "i32",
            "eps": "fp32",
            "q_out_stride_token": "i32",
            "q_out_stride_head": "i32",
            "state_cache_stride_block": "i32",
            "state_cache_stride_token": "i32",
            "state_table_stride_req": "i32",
            "compressed_cache_stride_block": "i32",
            "compressed_cache_stride_token": "i32",
            "num_tokens": "i32",
            "num_state_blocks": "i32",
            "num_compressed_blocks": "i32",
            "num_k_work": "i32",
            "main_qkv_stride_token": "i32",
            "main_eps": "fp32",
            "main_cache_stride_block": "i32",
            "main_cache_stride_token": "i32",
            "main_cache_stride_head": "i32",
            "main_k_scale": "fp32",
            "main_v_scale": "fp32",
        },
        constexprs=dict(
            HQ=4,
            D=128,
            TILE_T_Q=2,
            TILE_H_Q=2,
            COMPRESS_RATIO=4,
            STATE_SIZE=8,
            COMP_PAGE_SIZE=16,
            IS_2D_POSITIONS=True,
            IS_K_MROPE=True,
            CACHE_HAS_ROPE_POS=True,
            MROPE_H=11,
            MROPE_W=10,
            MAIN_HQ=16,
            MAIN_HK=2,
            MAIN_D=256,
            MAIN_PAGE_SIZE=16,
            MAIN_IS_BF16=is_bf16,
            KV_IS_BF16=is_bf16,
            launch_pdl=False,
        ),
        num_warps=1,
        num_stages=3,
    )


@requires_triton
def test_store_cache_rows_kernel_compiles_at_sm61():
    _compile_sm61(
        "store_qsa_rows_fp16",
        qsa._store_qsa_rows_kernel,
        pointers={
            "cache_ptr": torch.float16,
            "slots_ptr": torch.int64,
            "rows_ptr": torch.float16,
        },
        scalars={
            "stride_cache_block": "i32",
            "stride_cache_token": "i32",
            "stride_cache_dim": "i32",
            "stride_rows_row": "i32",
            "stride_rows_dim": "i32",
            "num_rows": "i32",
            "num_blocks": "i32",
        },
        constexprs=dict(PAGE_SIZE=16, WIDTH=128, BLOCK_D=128),
        num_warps=4,
    )


@requires_triton
@pytest.mark.parametrize(
    "load_rope_positions,rope_dtype,label",
    [
        (False, torch.float16, "rope_positions_off"),
        (True, torch.int64, "rope_positions_on"),
    ],
)
def test_compress_groups_kernel_compiles_at_sm61(
    load_rope_positions,
    rope_dtype,
    label,
):
    _compile_sm61(
        f"compress_qsa_groups_fp16_{label}",
        qsa._compress_qsa_groups_kernel,
        pointers={
            "raw_keys_ptr": torch.float16,
            "raw_positions_ptr": torch.int64,
            "compressor_state_cache_ptr": torch.float16,
            "rope_cache_ptr": rope_dtype,
            "compressor_state_table_ptr": torch.int32,
            "token_to_req_ptr": torch.int32,
            "query_start_loc_ptr": torch.int32,
            "logical_positions_ptr": torch.int64,
            "compressed_slots_ptr": torch.int64,
            "pooled_ptr": torch.float16,
            "first_positions_ptr": torch.int64,
        },
        scalars={
            "stride_raw_row": "i32",
            "stride_raw_dim": "i32",
            "stride_raw_positions_row": "i32",
            "stride_raw_positions_dim": "i32",
            "stride_compressor_state_block": "i32",
            "stride_compressor_state_token": "i32",
            "stride_compressor_state_dim": "i32",
            "stride_rope_block": "i32",
            "stride_rope_token": "i32",
            "stride_rope_dim": "i32",
            "stride_compressor_state_table_req": "i32",
            "stride_pooled_row": "i32",
            "stride_pooled_dim": "i32",
            "stride_positions_row": "i32",
            "stride_positions_dim": "i32",
            "num_rows": "i32",
            "num_compressor_state_blocks": "i32",
            "num_requests": "i32",
        },
        constexprs=dict(
            COMPRESSOR_STATE_SIZE=8,
            COMPRESS_RATIO=4,
            HEAD_DIM=128,
            BLOCK_D=128,
            LOAD_ROPE_POSITIONS=load_rope_positions,
        ),
        num_warps=4,
    )
