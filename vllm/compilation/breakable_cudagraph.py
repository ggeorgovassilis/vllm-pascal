# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Minimal fork stub of upstream `vllm/compilation/breakable_cudagraph.py`.

Upstream (`vllm-project/vllm#42304`) implements breakable CUDA-graph capture
and replay: runtime stream-capture breaks at attention / KV-cache custom ops.
This fork runs the Pascal recipes with `--enforce-eager` and has no breakable
cudagraph capture, so this module only keeps the API surface that retained
model code imports:

- `eager_break_during_capture` is a transparent decorator: the decorated
  function runs eagerly with the same arguments and return value.
- `is_breakable_cudagraph_enabled` always returns `False`.
"""

import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar, cast

if TYPE_CHECKING:
    from vllm.config import CompilationConfig

F = TypeVar("F", bound=Callable[..., Any])


def is_breakable_cudagraph_enabled(
    compilation_config: "CompilationConfig | None" = None,
) -> bool:
    """Whether breakable cudagraph capture is enabled (never in this fork)."""
    return False


def eager_break_during_capture(fn: F) -> F:
    """Transparent no-op replacement for upstream's capture break decorator.

    Upstream ends the current cudagraph segment and records the decorated
    custom op for eager replay. This fork never captures breakable cudagraphs,
    so the function simply runs eagerly with the same arguments and result.
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return fn(*args, **kwargs)

    return cast(F, wrapper)
