# Copyright (c) OpenMMLab. All rights reserved.
import pickle
import sys

import pytest
import torch
from transformers import LlamaConfig

from lmdeploy import PytorchEngineConfig
from lmdeploy.pytorch.engine.config_builder import ConfigBuilder
from lmdeploy.pytorch.engine.executor import build_executor, uni_executor
from lmdeploy.pytorch.models import patch


class CustomModel(torch.nn.Module):

    def __init__(self, config, ctx_mgr, **kwargs):
        super().__init__()


def _model_config(tmp_path, monkeypatch, mapping, **kwargs):
    """Exercise the TP1 config path without starting CUDA workers."""
    LlamaConfig(architectures=['LlamaForCausalLM'], **kwargs).save_pretrained(tmp_path)
    engine = PytorchEngineConfig(custom_module_map=mapping, max_batch_size=1)
    monkeypatch.setattr(uni_executor, 'UniExecutor', lambda **kw: kw['model_config'])
    return build_executor(str(tmp_path),
                          cache_config=ConfigBuilder.build_cache_config(engine),
                          backend_config=ConfigBuilder.build_backend_config(engine),
                          dist_config=ConfigBuilder.build_dist_config(engine),
                          misc_config=ConfigBuilder.build_misc_config(engine),
                          distributed_executor_backend='uni',
                          dtype='bfloat16')


@pytest.mark.parametrize('key', ['MODULE_MAP', 'CUSTOM_MODULE_MAP'])
def test_custom_module_file_auto_map(tmp_path, monkeypatch, key):
    folder = tmp_path / 'plugin'
    folder.mkdir()
    path = folder / 'model.py'
    path.write_text(f"""from {__name__} import CustomModel

class ExternalModel(CustomModel):
    pass

{key} = {{'ExternalForCausalLM': 'ExternalModel'}}
""")
    monkeypatch.chdir(tmp_path)
    config = _model_config(tmp_path, monkeypatch, 'plugin/model.py',
                           auto_map={'AutoModelForCausalLM': 'modeling.ExternalForCausalLM'})
    # The worker can have a different working directory.
    monkeypatch.chdir(tmp_path.parent)
    config = pickle.loads(pickle.dumps(config))
    assert config.custom_module_map == str(path)
    assert 'ExternalForCausalLM' not in patch._get_module_map()
    model = patch.build_patched_model(config, device=torch.device('meta'))
    assert type(model).__name__ == 'ExternalModel'
    assert isinstance(model, CustomModel)
    assert str(folder) not in sys.path
    assert 'ExternalForCausalLM' not in patch._get_module_map()


def test_engine_override_is_local_to_model_build(tmp_path, monkeypatch):
    mapping = {'LlamaForCausalLM': f'{__name__}.CustomModel'}
    config = _model_config(tmp_path, monkeypatch, mapping)
    original = patch._get_module_map()['LlamaForCausalLM']
    mapping.clear()
    assert type(patch.build_patched_model(config, device=torch.device('meta'))) is CustomModel
    assert patch._get_module_map()['LlamaForCausalLM'] == original

    config.custom_module_map = {'LlamaForCausalLM': 'torch.MissingClass'}
    with pytest.raises(AttributeError, match='MissingClass'):
        patch.build_patched_model(config, device=torch.device('meta'))
    assert patch._get_module_map()['LlamaForCausalLM'] == original


def test_manual_registration_remains_available(tmp_path, monkeypatch):
    monkeypatch.setattr(patch, 'CUSTOM_MODULE_MAP', {})
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    path = tmp_path / 'manual.py'
    path.write_text(f"MODULE_MAP = {{'LlamaForCausalLM': '{__name__}.CustomModel'}}\n")
    patch.update_custom_module_map(str(path))
    config = _model_config(tmp_path, monkeypatch, None)
    assert type(patch.build_patched_model(config, device=torch.device('meta'))) is CustomModel
