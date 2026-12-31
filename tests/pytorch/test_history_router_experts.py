# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np

from lmdeploy.pytorch.messages import HistoryRouterExperts


def test_incremental_route_growth() -> None:
    """Long decodes should not copy the full history every 64 tokens."""
    prompt = 8192
    routes: np.ndarray = np.arange((prompt + 513) * 6, dtype=np.uint16).reshape(-1, 3, 2)
    history = HistoryRouterExperts()
    history.append(routes[:prompt])
    history.append(routes[prompt:prompt + 1])
    first = history.get_real()
    for token in range(prompt + 1, prompt + 512):
        history.append(routes[token:token + 1])

    assert np.shares_memory(first, history.get_real())
    history.append(routes[prompt + 512:])
    assert not np.shares_memory(first, history.get_real())
    np.testing.assert_array_equal(history.get_real(), routes)
    assert not np.shares_memory(routes, history.get_real())


def test_route_rewind_detaches_before_replay() -> None:
    """Reusing a truncated history must not overwrite an earlier result."""
    routes: np.ndarray = np.ones((1025, 3, 2), dtype=np.uint16)
    history = HistoryRouterExperts(routes[:1024])
    history.append(routes[1024:])
    original = history.get_real()
    history.resize(1024)
    assert history._data is not None and len(history._data) == 1024
    assert not np.shares_memory(original, history.get_real())
    history.append(np.zeros_like(routes[1024:]))
    np.testing.assert_array_equal(original, routes)
    np.testing.assert_array_equal(history.get_real()[:-1], routes[:-1])
    np.testing.assert_array_equal(history.get_real()[-1], 0)


def test_route_chunk_larger_than_growth_target() -> None:
    """A large chunk must fit even when the previous buffer has spare rows."""
    routes: np.ndarray = np.arange(5121 * 6, dtype=np.uint16).reshape(-1, 3, 2)
    history = HistoryRouterExperts(routes[:4096])
    history.append(routes[4096:4097])
    history.append(routes[4097:])
    np.testing.assert_array_equal(history.get_real(), routes)
