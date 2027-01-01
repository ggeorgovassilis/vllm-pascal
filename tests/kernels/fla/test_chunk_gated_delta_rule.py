# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.model_executor.layers.fla.ops.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="requires CUDA")
@torch.inference_mode()
def test_chunk_delta_h_many_sequences():
    """Sequences x heads can exceed the 65535 limit of one CUDA grid dimension."""
    set_random_seed(0)
    num_seqs, heads, dim, seq_len = 1024, 64, 16, 2
    tokens = num_seqs * seq_len
    # Scope the default device to this test so it does not leak to later tests.
    with torch.device(current_platform.device_type):
        k, w, u = (torch.randn(1, tokens, heads, dim) * 0.1 for _ in range(3))
        g = torch.full((1, tokens, heads), -0.05)
        h0 = torch.randn(num_seqs, heads, dim, dim) * 0.1

        def final_state(start, end):
            span = slice(start * seq_len, end * seq_len)
            return chunk_gated_delta_rule_fwd_h(
                k[:, span].contiguous(),
                w[:, span].contiguous(),
                u[:, span].contiguous(),
                g=g[:, span].contiguous(),
                initial_state=h0[start:end].contiguous(),
                output_final_state=True,
                cu_seqlens=torch.arange(end - start + 1, dtype=torch.int32) * seq_len,
            )[2]

        half = num_seqs // 2
        torch.testing.assert_close(
            final_state(0, num_seqs),
            torch.cat([final_state(0, half), final_state(half, num_seqs)]),
        )
