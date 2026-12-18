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


def test_qwen4_sampled_selector_absent_binary_uses_published_selector(monkeypatch):
    from lmdeploy.pytorch.kernels.cuda import qwen4_sampled_topk

    monkeypatch.setattr(qwen4_sampled_topk.Path, 'is_file', lambda path: False)
    scores = torch.empty((1, 9))
    visible = torch.ones(1, dtype=torch.int32)
    expected = torch.zeros((1, 512), dtype=torch.int32)
    monkeypatch.setattr(selector, '_try_flashinfer_qwen4_topk', lambda *args: expected)
    assert qwen4_sampled_topk.load_qwen4_sampled_topk() is None
    assert selector.qwen4_finite_prefill_index_topk(scores, visible, 512) is expected


def test_qwen4_sampled_selector_rejects_incompatible_abi(monkeypatch):
    from types import SimpleNamespace

    from lmdeploy.pytorch.kernels.cuda import qwen4_sampled_topk

    monkeypatch.setattr(qwen4_sampled_topk.Path, 'is_file', lambda path: True)
    monkeypatch.setattr(qwen4_sampled_topk.ctypes, 'CDLL',
                        lambda _: SimpleNamespace(lmdeploy_qwen4_sampled_topk_abi=lambda: 999))
    assert qwen4_sampled_topk.load_qwen4_sampled_topk() is None
