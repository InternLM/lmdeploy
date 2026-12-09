# Copyright (c) OpenMMLab. All rights reserved.
import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest


def load_module(name, relative):
    path = Path(__file__).resolve().parents[3] / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


module = load_module('v41_config', 'lmdeploy/pytorch/models/deepseek_v41/config.py')


@pytest.fixture
def checkpoint():
    return json.loads((Path(__file__).parent / 'fixtures/config_1017.json').read_text())


def test_real_checkpoint_source_ownership(checkpoint):
    layout = module.DeepseekV41Topology.from_config(checkpoint)
    assert len(layout.layers) == 40
    assert [x.layer_id for x in layout.layers if x.owns_kv] == [2, 8, 14, 20]
    assert [x.layer_id for x in layout.layers if x.owns_index] == [2, 8, 14, 20, 24, 28, 32, 36]
    assert layout.layers[19].kv_source == 14
    assert layout.layers[39].kv_source == 20
    assert layout.layers[39].index_source == 36
    assert layout.layers[39].candidate_source == 20
    assert layout.layers[20].compress_ratio == 1
    assert layout.layers[1].kv_source is None
    assert layout.draft_ratios == (0, 0, 0)
    assert layout.num_draft_layers == 3
    assert layout.draft_block_size == 5
    assert layout.draft_target_layer_ids == (37, 38, 39)


def test_normalization_preserves_outer_quantization_without_mutation(checkpoint):
    original = copy.deepcopy(checkpoint)
    normalized = module.normalize_text_config(checkpoint)
    assert normalized.quantization_config['weight_block_size'] == [32, 32]
    assert normalized.quantization_config['expert_dtype'] == 'fp4'
    assert normalized.eos_token_id == 1
    normalized.quantization_config['weight_block_size'][0] = 128
    assert checkpoint == original


def test_transformers_generic_to_dict_keeps_instance_model_type(checkpoint):
    class GenericConfig:

        def __init__(self, fields):
            self.__dict__.update(fields)

        def to_dict(self):
            return {**self.__dict__, 'model_type': ''}

    config = GenericConfig(checkpoint)
    assert module.DeepseekV41Topology.from_config(config).num_draft_layers == 3


@pytest.mark.parametrize(('field', 'value'), [
    ('kv_source_layer_ids', [8, 14, 20]),
    ('kv_source_layer_ids', [2, 14, 8, 20]),
    ('index_source_layer_ids', [2, 8, 14, 20, 24, 28, 32, 40]),
    ('candidate_source_layer_id', 21),
    ('engram_num_embeddings', [1]),
    ('dspark_target_layer_ids', [37, 37, 39]),
    ('dspark_block_size', True),
])
def test_invalid_topology_fails_before_allocation(checkpoint, field, value):
    checkpoint['text_config'][field] = value
    with pytest.raises(ValueError):
        module.DeepseekV41Topology.from_config(checkpoint)


def test_v4_ratio_is_not_silently_reinterpreted(checkpoint):
    checkpoint['text_config']['compress_ratios'][2] = 4
    with pytest.raises(ValueError, match='V4.0'):
        module.DeepseekV41Topology.from_config(checkpoint)


def test_cache_cannot_be_reused_across_ratio_change(checkpoint):
    checkpoint['text_config']['kv_source_layer_ids'].remove(20)
    with pytest.raises(ValueError, match='different compression ratio'):
        module.DeepseekV41Topology.from_config(checkpoint)


def test_omitted_draft_ratios_are_sliding_only(checkpoint):
    checkpoint['text_config']['compress_ratios'] = checkpoint['text_config']['compress_ratios'][:40]
    assert module.DeepseekV41Topology.from_config(checkpoint).draft_ratios == (0, 0, 0)


@pytest.mark.parametrize(('name', 'role'), [
    ('mtp.0.main_proj.weight', 'draft'),
    ('mtp.2.confidence_head.proj.weight', 'draft'),
    ('layers.0.attn.wkv.weight', 'target'),
    ('engram.embed.weight', 'target'),
    ('vision.blocks.0.attn.weight', 'vision'),
    ('aligner.proj.weight', 'vision'),
    ('image_newline', 'vision'),
])
def test_checkpoint_tensor_routing(name, role):
    assert module.checkpoint_weight_role(name) == role
