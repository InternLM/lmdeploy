# Copyright (c) OpenMMLab. All rights reserved.
"""Local checkpoint selection for a bundled DSpark draft."""

import json

import pytest
import torch
from safetensors.torch import save_file

from lmdeploy.pytorch.weight_loader.model_weight_loader import ModelWeightLoader


class Draft(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.loaded = {}

    @staticmethod
    def is_unused_checkpoint_weight(name):
        return not name.startswith('mtp.')

    def load_weights(self, weights):
        self.loaded.update(weights)


def test_sharded_local_checkpoint_skips_target_file(tmp_path):
    """The target shard can be unavailable when only the draft is needed."""
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({
        'weight_map': {
            'model.layers.0.weight': 'absent-target.safetensors',
            'mtp.layers.0.weight': 'draft.safetensors',
        }
    }))
    save_file({'mtp.layers.0.weight': torch.ones(2)}, tmp_path / 'draft.safetensors')

    draft = Draft()
    ModelWeightLoader(str(tmp_path)).load_model_weights(draft)
    assert set(draft.loaded) == {'mtp.layers.0.weight'}


def test_empty_draft_selection_fails_before_reading_shards(tmp_path):
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({
        'weight_map': {'model.layers.0.weight': 'absent-target.safetensors'}
    }))
    with pytest.raises(ValueError, match='no required tensors'):
        ModelWeightLoader(str(tmp_path)).load_model_weights(Draft())


def test_unsharded_checkpoint_filters_before_loading_tensor(tmp_path, monkeypatch):
    save_file({
        'model.layers.0.weight': torch.zeros(2),
        'mtp.layers.0.weight': torch.ones(2),
    }, tmp_path / 'model.safetensors')

    from lmdeploy.pytorch.weight_loader import model_weight_loader

    real_safe_open = model_weight_loader.safe_open
    opened = []

    class TrackingOpen:

        def __init__(self, path, framework):
            self.inner = real_safe_open(path, framework=framework)

        def __enter__(self):
            self.file = self.inner.__enter__()
            return self

        def __exit__(self, *args):
            return self.inner.__exit__(*args)

        def keys(self):
            return self.file.keys()

        def get_tensor(self, name):
            opened.append(name)
            return self.file.get_tensor(name)

    monkeypatch.setattr(model_weight_loader, 'safe_open', TrackingOpen)
    draft = Draft()
    ModelWeightLoader(str(tmp_path)).load_model_weights(draft)
    assert opened == ['mtp.layers.0.weight']
    assert set(draft.loaded) == {'mtp.layers.0.weight'}


def test_pt_iterator_preserves_prefix_and_optional_filter(tmp_path):
    from lmdeploy.pytorch.weight_loader.model_weight_loader import _get_pt_weights_iterator

    path = tmp_path / 'weights.pt'
    torch.save({'model.weight': torch.zeros(2), 'mtp.weight': torch.ones(2)}, path)
    full = dict(_get_pt_weights_iterator(str(path), 'prefix.'))
    selected = dict(_get_pt_weights_iterator(
        str(path), 'prefix.', lambda name: not name.startswith('mtp.')))
    assert set(full) == {'prefix.model.weight', 'prefix.mtp.weight'}
    assert set(selected) == {'prefix.mtp.weight'}
    torch.testing.assert_close(selected['prefix.mtp.weight'], torch.ones(2))


def test_non_streamed_large_shard_keeps_standard_reader(tmp_path, monkeypatch):
    from lmdeploy.pytorch.weight_loader import model_weight_loader

    path = tmp_path / 'model.safetensors'
    save_file({'small': torch.ones(2)}, path)
    monkeypatch.setattr(model_weight_loader.os.path, 'getsize', lambda _: 64 << 30)
    monkeypatch.setattr(model_weight_loader, 'read_header',
                        lambda _: pytest.fail('Non-streamed models must keep safe_open.'))
    weights = dict(model_weight_loader._get_safetensors_weights_iterator(str(path), None))
    torch.testing.assert_close(weights['small'], torch.ones(2))
