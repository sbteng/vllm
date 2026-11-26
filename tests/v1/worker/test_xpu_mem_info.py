# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tests for the degenerate-query fallback in
`vllm.platforms.xpu.get_mem_info_wrapper`.

Where the Level Zero usable-memory extension is unavailable (e.g. in WSL2,
where GPU paravirtualization does not expose it), the underlying query
degenerates to free == total instead of failing. Memory profiling then
measures zero consumption and KV cache sizing over-allocates, so the wrapper
must fall back to estimating free memory from the caching allocator's
reserved size.
"""

import pytest

# vllm.platforms.xpu imports vllm_xpu_kernels extensions at module level
# (requirements/xpu.txt), so the whole file is skipped where they are not
# installed. The tests themselves are fully mocked and need no XPU hardware.
pytest.importorskip("vllm_xpu_kernels", reason="XPU kernels are required")

import torch  # noqa: E402

from tests.utils import fork_new_process_for_each_test  # noqa: E402
from vllm.platforms.xpu import get_mem_info_wrapper  # noqa: E402

_TOTAL = 17_659_715_584  # 16.45 GiB, typical iGPU shared-memory pool


def _mock_query(monkeypatch: pytest.MonkeyPatch, free: int, total: int) -> None:
    monkeypatch.setattr(torch.xpu, "device_count", lambda: 1)
    # raising=False: the op is only registered once the XPU extensions load,
    # so the attribute may not exist on hosts without XPU support.
    monkeypatch.setattr(
        torch.ops._C_cache_ops,
        "getMemoryInfo",
        lambda device: (free, total),
        raising=False,
    )


@fork_new_process_for_each_test
def test_healthy_query_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    """A healthy query (free < total) must pass through unchanged."""
    free_in, total_in = _TOTAL - 2**31, _TOTAL
    _mock_query(monkeypatch, free_in, total_in)
    free, total = get_mem_info_wrapper(0)
    assert free == free_in
    assert total == total_in


@fork_new_process_for_each_test
def test_degenerate_query_falls_back_to_reserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Free == total (Sysman unavailable) falls back to total - reserved."""
    _mock_query(monkeypatch, _TOTAL, _TOTAL)
    reserved = 2 * 2**30
    monkeypatch.setattr(torch.xpu, "memory_reserved", lambda device=None: reserved)
    free, total = get_mem_info_wrapper(0)
    assert total == _TOTAL
    assert free == _TOTAL - reserved


@fork_new_process_for_each_test
def test_degenerate_query_free_clamped_at_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fallback estimate must never go below zero."""
    _mock_query(monkeypatch, _TOTAL, _TOTAL)
    monkeypatch.setattr(torch.xpu, "memory_reserved", lambda device=None: _TOTAL + 1)
    free, _ = get_mem_info_wrapper(0)
    assert free == 0
