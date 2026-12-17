# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import torch

import lmdeploy.pytorch.config as pytorch_config
from lmdeploy.pytorch.config import _update_torch_dtype


def _pin_bf16(monkeypatch, supported: bool):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: supported)
    monkeypatch.setattr(pytorch_config, 'is_bf16_supported', lambda device_type='auto': supported)


def test_auto_dtype_defaults_to_fp16_except_mxfp4(monkeypatch):
    _pin_bf16(monkeypatch, True)
    plain = SimpleNamespace(hf_config=SimpleNamespace(), dtype=None)
    assert _update_torch_dtype(plain, 'auto').dtype == torch.float16

    fp8 = SimpleNamespace(hf_config=SimpleNamespace(quantization_config={'quant_method': 'fp8'}), dtype=None)
    assert _update_torch_dtype(fp8, 'auto').dtype == torch.float16

    mxfp4 = SimpleNamespace(hf_config=SimpleNamespace(quantization_config={'quant_method': 'mxfp4'}), dtype=None)
    assert _update_torch_dtype(mxfp4, 'auto').dtype == torch.bfloat16

    mxfp4_explicit = SimpleNamespace(
        hf_config=SimpleNamespace(quantization_config={'quant_method': 'mxfp4'}), dtype=None)
    assert _update_torch_dtype(mxfp4_explicit, 'float16').dtype == torch.float16

    _pin_bf16(monkeypatch, False)
    mxfp4_no_bf16 = SimpleNamespace(
        hf_config=SimpleNamespace(quantization_config={'quant_method': 'mxfp4'}), dtype=None)
    assert _update_torch_dtype(mxfp4_no_bf16, 'auto').dtype == torch.float16
