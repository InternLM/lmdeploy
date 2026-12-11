"""CPU opt-in projector contract checks; KDA CUDA math remains a GPU gate."""
import importlib

import pytest
import torch


@pytest.mark.parametrize('enabled',[False,True])
def test_projector_precision_and_epsilon_are_explicit(monkeypatch,enabled):
    cuda_was_initialized = torch.cuda.is_initialized()
    m=importlib.import_module('lmdeploy.pytorch.models._glm53_vision_projector_ln_chengqinxiu')
    monkeypatch.setattr(m,'ENABLED',enabled)
    norm=m.build_vision_projector_norm(torch.nn.LayerNorm,4096,dtype=torch.bfloat16,device='cpu')
    assert norm.weight.dtype==(torch.bfloat16 if enabled else torch.float32)
    assert norm.eps==(1e-5 if enabled else 1e-6)
    value=torch.linspace(-2,2,8192,dtype=torch.bfloat16).reshape(2,4096)
    actual=norm(m.vision_projector_norm_input(value))
    expected=torch.nn.functional.layer_norm(value if enabled else value.float(),(4096,),norm.weight,norm.bias,norm.eps)
    assert torch.equal(actual,expected)
    assert torch.cuda.is_initialized() == cuda_was_initialized


def test_private_projector_option_rejects_wrong_geometry(monkeypatch):
    m=importlib.import_module('lmdeploy.pytorch.models._glm53_vision_projector_ln_chengqinxiu')
    monkeypatch.setattr(m,'ENABLED',True)
    with pytest.raises(ValueError,match='D4096'):
        m.build_vision_projector_norm(torch.nn.LayerNorm,128,dtype=torch.bfloat16,device='cpu')
