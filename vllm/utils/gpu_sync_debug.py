# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Minimal fork stub of upstream `vllm/utils/gpu_sync_debug.py`.

Upstream (`vllm-project/vllm#44800`) detects unintended GPU<->CPU syncs in
the hot path and polices them via `VLLM_GPU_SYNC_CHECK` ("warn" or "error").
This fork does not implement GPU<->CPU sync policing: the environment variable
is not registered, `enable_gpu_sync_check()` is a no-op, and
`gpu_sync_allowed()` is always a no-op context manager.
"""

from contextlib import AbstractContextManager, nullcontext


def enable_gpu_sync_check() -> None:
    """No-op: this fork does not police GPU<->CPU syncs."""


def gpu_sync_allowed(first_only: bool = False) -> AbstractContextManager[None]:
    """No-op context manager; GPU<->CPU syncs are always allowed.

    `first_only` is accepted for upstream API compatibility and ignored.
    """
    return nullcontext()
