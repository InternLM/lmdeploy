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


def _agent_for_model_build(model_config):
    from types import SimpleNamespace

    from lmdeploy.pytorch.config import BackendConfig
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.model_path = 'unused'
    agent.adapters = None
    agent.device = torch.device('meta')
    agent.rank = 0
    agent.backend_config = BackendConfig()
    agent.model_config = model_config
    agent.misc_config = SimpleNamespace(
        enable_return_routed_experts=False,
        language_model_only=False,
        dllm_config=None,
        empty_init=True,
    )
    agent.need_output = False
    agent.cache_config = SimpleNamespace(max_batches=4, kv_transfer_config=None, max_prefill_token_num=2048)
    agent.spec_agent = SimpleNamespace(num_spec_tokens=0, build_model_context=lambda: None)
    agent.strategy_factory = None
    return agent


@pytest.mark.parametrize('use_path', [False, True])
def test_agent_build_custom_module_map_scoped_and_single_execution(tmp_path, monkeypatch, use_path):
    """BaseModelAgent._build_model must apply custom_module_map once per build
    without leaking into the process or executing the plugin file twice."""
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    counter = tmp_path / 'exec_count.txt'
    if use_path:
        folder = tmp_path / 'plugin'
        folder.mkdir()
        plugin = folder / 'model.py'
        plugin.write_text(f"""from pathlib import Path
p = Path({str(counter)!r})
p.write_text(str(int(p.read_text()) + 1) if p.exists() else '1')
from {__name__} import CustomModel

class ExternalModel(CustomModel):
    pass

MODULE_MAP = {{'LlamaForCausalLM': 'ExternalModel'}}
""")
        custom_map = str(plugin)
        folder_str = str(folder)
    else:
        custom_map = {'LlamaForCausalLM': f'{__name__}.CustomModel'}
        folder_str = None

    config = _model_config(tmp_path, monkeypatch, custom_map)
    original = patch._get_module_map()['LlamaForCausalLM']
    agent = _agent_for_model_build(config)
    agent._build_model()
    if use_path:
        assert type(agent.patched_model).__name__ == 'ExternalModel'
    else:
        assert type(agent.patched_model) is CustomModel
    assert patch._get_module_map()['LlamaForCausalLM'] == original
    if use_path:
        assert counter.read_text() == '1'
        assert folder_str not in sys.path
    else:
        # dict replaces/updates only the active build; ensure dict input does
        # not raise TypeError from an abspath() global registration.
        assert config.custom_module_map

    # A later build without an override must not inherit the previous map or
    # re-execute the plugin file.
    config.custom_module_map = None
    agent2 = _agent_for_model_build(config)
    agent2._build_model()
    assert type(agent2.patched_model).__name__ != 'CustomModel'
    assert patch._get_module_map()['LlamaForCausalLM'] == original
    if use_path:
        assert counter.read_text() == '1'
        assert folder_str not in sys.path
