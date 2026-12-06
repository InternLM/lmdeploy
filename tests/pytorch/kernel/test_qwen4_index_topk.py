# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.kernels.cuda import qwen4_index_topk as selector


def test_qwen4_topk_setup_accepts_aot_without_toolchain(monkeypatch):
    monkeypatch.setenv('FLASHINFER_DISABLE_JIT', '1')
    monkeypatch.setattr(selector.shutil, 'which', lambda tool: None)
    assert selector._has_local_topk(SimpleNamespace(is_aot=True))
    assert not selector._has_local_topk(SimpleNamespace(is_aot=False, is_compiled=True))


def test_qwen4_topk_setup_requires_existing_jit_and_compilers(monkeypatch):
    monkeypatch.delenv('FLASHINFER_DISABLE_JIT', raising=False)
    monkeypatch.setattr(selector.shutil, 'which', lambda tool: f'/bin/{tool}')
    assert selector._has_local_topk(SimpleNamespace(is_aot=False, is_compiled=True))
    assert not selector._has_local_topk(SimpleNamespace(is_aot=False, is_compiled=False))
    monkeypatch.setattr(selector.shutil, 'which', lambda tool: None)
    assert not selector._has_local_topk(SimpleNamespace(is_aot=False, is_compiled=True))


def test_qwen4_topk_other_geometry_skips_vendor_setup(monkeypatch):
    def fail(*args):
        pytest.fail('An ineligible selector allocated optional FlashInfer resources')

    monkeypatch.setattr(selector, '_prepare_flashinfer_topk', fail)
    scores = torch.empty((2, 16384))
    visible = torch.zeros(2, dtype=torch.int32)
    assert selector._try_flashinfer_qwen4_topk(scores, visible, 512) is None
    with pytest.raises(ValueError, match='one int32 visible count'):
        selector.qwen4_finite_prefill_index_topk(scores, visible[:1], 512)
