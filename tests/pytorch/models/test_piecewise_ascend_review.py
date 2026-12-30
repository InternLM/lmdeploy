# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend piecewise prefill fail-soft / descriptor / padding regressions."""
import contextlib
import copy

from dataclasses import dataclass

import pytest
import torch

from lmdeploy.pytorch.models.ncp import prefill_graph_ascend as pg


class _FakeStack:
    stage = 'decoder'

    def __init__(self):
        self.calls = 0
        self.layers = ()
        self.cross_route_groups = ()
        self.concept_routes = None
        self.prefix = 'fake'

    def __call__(self, *args, **kwargs):
        self.calls += 1
        n = len(args[0])
        return torch.zeros((n, 4)), (torch.zeros((n, 4)), )


class _FakeManager:

    def __init__(self, *, has_plan=True, replay_error=None, prepare_error=None):
        self._has_plan = has_plan
        self._replay_error = replay_error
        self._prepare_error = prepare_error
        self.resets = 0
        self.replays = 0
        self.prepares = 0

    def has_plan(self, descriptor):
        return self._has_plan

    def replay(self, descriptor, args):
        self.replays += 1
        if self._replay_error is not None:
            raise self._replay_error
        return torch.zeros((len(args['inputs'][0]), 4)), (torch.zeros((len(args['inputs'][0]), 4)), )

    def prepare(self, descriptor, args):
        self.prepares += 1
        if self._prepare_error is not None:
            raise self._prepare_error
        return torch.zeros((len(args['inputs'][0]), 4)), (torch.zeros((len(args['inputs'][0]), 4)), )

    def reset(self):
        self.resets += 1


def _make_stage(manager):
    stage = object.__new__(pg.AscendNCPStageGraph)
    stage.stack = _FakeStack()
    stage.routes = None
    stage.max_tokens = 1024
    stage.buckets = [1024]
    stage.manager = manager
    stage._dead_descriptors = set()
    return stage


@dataclass
class _Layout:
    num_rows: int = 0


def _args(inputs, n, indexed=False):
    return dict(rows=torch.zeros((n, 4)), routes=None, layout=_Layout(0), gdn=None, mla=None,
                states=None, blocks=None, workspace=None, banks=(), aligned=None,
                concept_rows=torch.zeros(n) if indexed else None)


def test_piecewise_replay_failure_does_not_retry_eager_or_reset(monkeypatch):
    monkeypatch.setattr(pg, 'piecewise_graph_execution',
                        lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(pg, 'is_preparing_prefill', lambda: True)
    manager = _FakeManager(has_plan=True, replay_error=RuntimeError('replay failed'))
    stage = _make_stage(manager)
    with pytest.raises(RuntimeError, match='replay failed'):
        stage(**_args([], 4))
    # No eager retry (would double-advance GDN/MLA state), no healthy reset.
    assert stage.stack.calls == 0
    assert manager.resets == 0


def test_piecewise_capture_failure_poisons_only_variant_descriptor(monkeypatch):
    monkeypatch.setattr(pg, 'piecewise_graph_execution',
                        lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(pg, 'is_preparing_prefill', lambda: True)
    manager = _FakeManager(has_plan=False, prepare_error=RuntimeError('capture failed'))
    stage = _make_stage(manager)
    out = stage(**_args([], 4, indexed=False))
    assert out is not None and stage.stack.calls == 1
    assert (1024, False) in stage._dead_descriptors
    assert (1024, True) not in stage._dead_descriptors
    assert manager.resets == 0


def test_piecewise_bind_zeroes_padding_rows():
    stage = _make_stage(_FakeManager())
    dst = torch.ones(8, 4)
    seen = {}

    class FakeGraph:
        def replay_with_input_binder(self, bind, frame_inputs=None):
            bind((dst,))
            seen['dst'] = dst
            return 'ok'

    src = torch.full((3, 4), 7.0)
    result = stage.replay(FakeGraph(), dict(inputs=(src,), capacities=[8], indexed=False, frame={}))
    assert result == 'ok'
    assert torch.equal(seen['dst'][:3], src)
    assert torch.equal(seen['dst'][3:], torch.zeros(5, 4))
