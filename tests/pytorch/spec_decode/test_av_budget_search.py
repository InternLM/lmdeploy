# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
import pytest

from lmdeploy.pytorch.spec_decode.packed_verification import _unpadded_budgets


def reference(expected, batch, draft, target, native, local):
    costs = target[batch:batch + len(expected)].copy()
    if local is not None:
        costs += local
    if native is not None:
        costs[-1] = native
    rates = expected / (draft[batch:, None] + costs)
    return [0] * (batch - 1) + rates.argmax(axis=1).tolist()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('native', [False, True])
def test_pruned_budgets_match_exhaustive_caps_and_native(dtype, native):
    rng = np.random.default_rng(20261225)
    for case in range(100):
        batch = int(rng.integers(1, 70))
        count = int(rng.integers(1, 7 * batch + 2))
        expected = (batch + np.cumsum(rng.uniform(0, 1, count))).astype(dtype)
        expected -= expected[0] - batch
        draft = rng.uniform(.01, 3, int(rng.integers(512, 1025)) + batch).astype(dtype)
        target = rng.uniform(.1, 8, batch + count).astype(dtype)
        local = rng.uniform(0, .5, count).astype(dtype) if case % 2 else None
        if case % 5 == 0:
            expected[:] = batch
        head = float(rng.uniform(.01, 12)) if native else None
        before = target.copy()
        want = reference(expected, batch, draft, target, head, local)
        got = _unpadded_budgets(expected, batch, draft, target, head, local_ms=local)
        assert got == want
        np.testing.assert_array_equal(target, before)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_large_budget_ties_and_near_ties_keep_first_index(dtype):
    batch = 128
    expected = np.arange(batch, batch * 8 + 1, dtype=dtype)
    draft = np.ones(1025, dtype=dtype)
    target = np.arange(batch * 8 + 1, dtype=dtype) - 1
    for delta in (0, np.finfo(dtype).eps, 8 * np.finfo(dtype).eps, -8 * np.finfo(dtype).eps):
        draft[batch:] = 1 + delta
        assert _unpadded_budgets(expected, batch, draft, target) == reference(
            expected, batch, draft, target, None, None)


def test_equal_endpoint_winner_avoids_full_matrix(monkeypatch):
    batch = 128
    expected = np.full(7 * batch + 1, batch, dtype=float)
    draft = np.linspace(1, 10, 1025)
    target = np.arange(batch * 8 + 1, dtype=float)
    divide = np.divide
    widths = []

    def observe(a, b, **kwargs):
        widths.append(b.shape)
        return divide(a, b, **kwargs)

    monkeypatch.setattr(np, 'divide', observe)
    assert _unpadded_budgets(expected, batch, draft, target) == [0] * 1024
    assert widths == []
