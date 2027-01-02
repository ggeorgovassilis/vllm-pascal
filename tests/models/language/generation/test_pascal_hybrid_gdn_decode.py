# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in sm_61 end-to-end regression test for hybrid GDN decode (#16).

Reproduces the pre-existing ``CUDA_PAGED_ATTN`` decode defect for
Qwen3.5-family hybrid GDN models and verifies the stride-aware KV-cache write
fix: under the default ``CUDA_PAGED_ATTN`` backend the first decode step read
the wrong KV blocks, while ``TRITON_ATTN`` was correct. Both backends must now
produce identical greedy tokens and matching first/second-token logprobs.

The test is skipped unless a real Pascal sm_61 GPU is present and
``VLLM_TEST_PASCAL_HYBRID_GDN_MODEL`` points at a local small hybrid GDN model
(e.g. ``/data/models/qwen3.5-0.8b`` on frankenrig):

    VLLM_TEST_PASCAL_HYBRID_GDN_MODEL=/data/models/qwen3.5-0.8b \
        pytest -q tests/models/language/generation/test_pascal_hybrid_gdn_decode.py

Each backend runs in a fresh subprocess so GPU memory and the process-global
attention-backend selection are cleanly reset between runs. The helper CLI
(``python <this file> --backend ... --out ...``) can also be invoked directly to
collect the raw logprobs.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

MODEL_DIR = os.environ.get("VLLM_TEST_PASCAL_HYBRID_GDN_MODEL")
BACKENDS = ("CUDA_PAGED_ATTN", "TRITON_ATTN")
MAX_TOKENS = 5
FIRST_TOKEN_LOGPROB_TOL = 0.01
SECOND_TOKEN_LOGPROB_TOL = 0.05

# (tag, kind, text): chat prompts match the #16/#17 diagnosis; the raw prompt
# exercises a plain completion request.
PROMPTS = [
    ("chat_hello", "chat", "Hello"),
    (
        "chat_sky",
        "chat",
        "Explain in two sentences why the sky is blue.",
    ),
    (
        "chat_france",
        "chat",
        "What is the capital of France? Answer in one short sentence.",
    ),
    ("raw_france", "raw", "The capital of France is"),
]


def _is_real_sm61_gpu() -> bool:
    if not torch.cuda.is_available():
        return False
    return tuple(torch.cuda.get_device_capability()) == (6, 1)


def _e2e_available() -> bool:
    return (
        _is_real_sm61_gpu()
        and bool(MODEL_DIR)
        and os.path.isdir(MODEL_DIR or "")
    )


requires_hybrid_gdn_e2e = pytest.mark.skipif(
    not _e2e_available(),
    reason=(
        "set VLLM_TEST_PASCAL_HYBRID_GDN_MODEL to a local hybrid GDN model "
        "(e.g. /data/models/qwen3.5-0.8b) and run on a real Pascal sm_61 GPU"
    ),
)


def _top1(logprob_dict) -> tuple[int, float]:
    token_id, logprob = max(
        logprob_dict.items(), key=lambda item: item[1].logprob
    )
    return int(token_id), float(logprob.logprob)


def _collect_backend_results(model_dir: str, backend: str) -> list[dict]:
    """Load the model under one backend and greedily generate the prompts."""
    from vllm import LLM, SamplingParams
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    llm = LLM(
        model=model_dir,
        dtype="half",
        tensor_parallel_size=1,
        enforce_eager=True,
        max_model_len=2048,
        gpu_memory_utilization=0.8,
        language_model_only=True,
        enable_prefix_caching=False,
        max_num_seqs=1,
        seed=0,
        attention_config={"backend": AttentionBackendEnum[backend]},
    )
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=MAX_TOKENS,
        logprobs=5,
        ignore_eos=True,
    )
    results: list[dict] = []
    try:
        for tag, kind, text in PROMPTS:
            if kind == "chat":
                request_outputs = llm.chat(
                    [{"role": "user", "content": text}],
                    sampling_params,
                    use_tqdm=False,
                    chat_template_kwargs={"enable_thinking": False},
                )
            else:
                request_outputs = llm.generate(
                    [text], sampling_params, use_tqdm=False
                )
            output = request_outputs[0].outputs[0]
            assert output.logprobs is not None, f"{tag}: missing logprobs"
            token_ids = [int(token_id) for token_id in output.token_ids]
            top_tokens: list[int] = []
            top_logprobs: list[float] = []
            for position in range(len(token_ids)):
                token_id, logprob = _top1(output.logprobs[position])
                top_tokens.append(token_id)
                top_logprobs.append(logprob)
            results.append(
                {
                    "tag": tag,
                    "kind": kind,
                    "token_ids": token_ids,
                    "top_tokens": top_tokens,
                    "top_logprobs": top_logprobs,
                }
            )
    finally:
        del llm
    return results


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", required=True, choices=BACKENDS)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    payload = {
        "backend": args.backend,
        "results": _collect_backend_results(args.model, args.backend),
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))


@requires_hybrid_gdn_e2e
def test_hybrid_gdn_decode_matches_triton_attn(tmp_path):
    """Both backends must agree on greedy tokens and decode logprobs."""
    results: dict[str, dict[str, dict]] = {}
    for backend in BACKENDS:
        out_path = tmp_path / f"{backend}.json"
        env = dict(os.environ)
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        env.setdefault("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "2400")
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--model",
                MODEL_DIR,
                "--backend",
                backend,
                "--out",
                str(out_path),
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=2400,
        )
        assert proc.returncode == 0, (
            f"{backend} run failed (rc={proc.returncode}):\n"
            f"--- stdout (tail) ---\n{proc.stdout[-4000:]}\n"
            f"--- stderr (tail) ---\n{proc.stderr[-4000:]}"
        )
        payload = json.loads(out_path.read_text())
        results[backend] = {r["tag"]: r for r in payload["results"]}

    paged = results["CUDA_PAGED_ATTN"]
    triton = results["TRITON_ATTN"]
    assert set(paged) == set(triton)
    for tag in [p[0] for p in PROMPTS]:
        p = paged[tag]
        t = triton[tag]
        assert len(p["token_ids"]) >= MAX_TOKENS, (tag, p)
        assert len(t["token_ids"]) >= MAX_TOKENS, (tag, t)

        p_tokens = p["token_ids"][:MAX_TOKENS]
        t_tokens = t["token_ids"][:MAX_TOKENS]
        assert p_tokens == t_tokens, (
            f"{tag}: first {MAX_TOKENS} tokens differ between backends: "
            f"CUDA_PAGED_ATTN={p_tokens} TRITON_ATTN={t_tokens}"
        )

        assert p["top_tokens"][1] == t["top_tokens"][1], (
            f"{tag}: second-token top-1 differs: "
            f"CUDA_PAGED_ATTN={p['top_tokens'][1]} "
            f"TRITON_ATTN={t['top_tokens'][1]}"
        )

        first_diff = abs(p["top_logprobs"][0] - t["top_logprobs"][0])
        assert first_diff <= FIRST_TOKEN_LOGPROB_TOL, (
            f"{tag}: first-token logprobs differ by {first_diff:.4f}: "
            f"CUDA_PAGED_ATTN={p['top_logprobs'][0]:.4f} "
            f"TRITON_ATTN={t['top_logprobs'][0]:.4f}"
        )

        second_diff = abs(p["top_logprobs"][1] - t["top_logprobs"][1])
        assert second_diff <= SECOND_TOKEN_LOGPROB_TOL, (
            f"{tag}: second-token logprobs differ by {second_diff:.4f}: "
            f"CUDA_PAGED_ATTN={p['top_logprobs'][1]:.4f} "
            f"TRITON_ATTN={t['top_logprobs'][1]:.4f}"
        )


if __name__ == "__main__":
    _main()
