# Copyright (c) OpenMMLab. All rights reserved.
"""Checkpoint topology for DeepSeek-V4.1, independent of execution backend.

V4.1 has shared compressed caches and a different compressor/indexer from V4.0. In particular, ratio one is a global
cache, not sliding attention.
"""

from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace


def checkpoint_weight_role(name: str) -> str:
    """Route an official V4.1 checkpoint tensor without loading its payload.

    The draft is bundled under ``mtp.*``.  It must not be mistaken for the
    separate, classic MTP model or loaded a second time with the target.
    """
    if not isinstance(name, str) or not name:
        raise ValueError('Checkpoint tensor name must be a nonempty string.')
    if name.startswith('mtp.'):
        return 'draft'
    if name.startswith(('vision.', 'aligner.', 'image_')):
        return 'vision'
    return 'target'


def _mapping(config):
    if isinstance(config, dict):
        return deepcopy(config)
    if hasattr(config, 'to_dict'):
        # Generic Transformers PreTrainedConfig.to_dict() overwrites the
        # instance's model_type with its empty class default for unknown
        # architectures. The official V4.1 snapshot uses such a config.
        values = deepcopy(config.to_dict())
        values.update({key: deepcopy(value) for key, value in vars(config).items()
                       if not key.startswith('_')})
        return values
    return deepcopy(vars(config))


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{name} must be a positive integer, got {value!r}.')
    return value


def _layer_ids(values, name, depth):
    if not isinstance(values, (list, tuple)):
        raise ValueError(f'{name} must be a list of layer IDs.')
    result = tuple(values)
    if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < depth for v in result):
        raise ValueError(f'{name} must contain layer IDs in [0, {depth}).')
    if tuple(sorted(set(result))) != result:
        raise ValueError(f'{name} must be strictly increasing without duplicates.')
    return result


@dataclass(frozen=True)
class LayerTopology:
    layer_id: int
    compress_ratio: int
    kv_source: int | None
    index_source: int | None
    candidate_source: int | None

    @property
    def owns_kv(self):
        return self.kv_source == self.layer_id

    @property
    def owns_index(self):
        return self.index_source == self.layer_id


@dataclass(frozen=True)
class DeepseekV41Topology:
    layers: tuple[LayerTopology, ...]
    draft_ratios: tuple[int, ...]
    engram_layer_ids: tuple[int, ...]
    draft_target_layer_ids: tuple[int, ...]
    num_draft_layers: int
    draft_block_size: int

    @classmethod
    def from_config(cls, config):
        cfg = normalize_text_config(config)
        depth = _positive_int(cfg.num_hidden_layers, 'num_hidden_layers')
        draft_depth = getattr(cfg, 'num_nextn_predict_layers', 0)
        if isinstance(draft_depth, bool) or not isinstance(draft_depth, int) or draft_depth < 0:
            raise ValueError('num_nextn_predict_layers must be a nonnegative integer.')
        ratios = tuple(cfg.compress_ratios)
        if len(ratios) not in (depth, depth + draft_depth):
            raise ValueError('compress_ratios must describe all target layers and optionally all draft layers.')
        if any(isinstance(r, bool) or not isinstance(r, int) or r not in (0, 1, 2) for r in ratios):
            raise ValueError('V4.1 compression ratios must be 0, 1 or 2; V4.0 ratios are incompatible.')
        kv = _layer_ids(cfg.kv_source_layer_ids, 'kv_source_layer_ids', depth)
        index = _layer_ids(cfg.index_source_layer_ids, 'index_source_layer_ids', depth)
        if not set(kv).issubset(index):
            raise ValueError('Each KV source must own an index-key projection.')
        if any(ratios[i] == 0 for i in set(kv) | set(index)):
            raise ValueError('Sliding-only layers cannot own compressed caches or indexers.')
        candidate = getattr(cfg, 'candidate_source_layer_id', -1)
        if isinstance(candidate, bool) or not isinstance(candidate, int) or candidate < -1:
            raise ValueError('candidate_source_layer_id must be -1 or an index-source layer ID.')
        if candidate >= 0:
            if candidate not in index:
                raise ValueError('candidate_source_layer_id must own an indexer.')
            _positive_int(cfg.candidate_topk_blocks, 'candidate_topk_blocks')
            _positive_int(cfg.candidate_block_size, 'candidate_block_size')
        layers = []
        for i, ratio in enumerate(ratios[:depth]):
            if ratio == 0:
                layers.append(LayerTopology(i, ratio, None, None, None))
                continue
            sources = [s for s in kv if s <= i]
            indexers = [s for s in index if s <= i]
            if not sources or not indexers:
                raise ValueError(f'Compressed layer {i} has no preceding KV or index source.')
            source, indexer = sources[-1], indexers[-1]
            if ratios[source] != ratio or ratios[indexer] != ratio:
                raise ValueError(f'Layer {i} cannot reuse a cache/indexer with a different compression ratio.')
            if indexer < source:
                raise ValueError(f'Layer {i} reuses indices referring to a different KV source.')
            layers.append(LayerTopology(i, ratio, source, indexer,
                                        candidate if 0 <= candidate <= i else None))
        engram = _layer_ids(getattr(cfg, 'engram_layer_ids', ()), 'engram_layer_ids', depth)
        if len(engram) != len(getattr(cfg, 'engram_num_embeddings', ())):
            raise ValueError('Engram layer IDs and table sizes must have equal lengths.')
        for size in getattr(cfg, 'engram_num_embeddings', ()):
            _positive_int(size, 'engram_num_embeddings')
        target = _layer_ids(getattr(cfg, 'dspark_target_layer_ids', ()), 'dspark_target_layer_ids', depth)
        block_size = getattr(cfg, 'dspark_block_size', 0)
        if draft_depth:
            _positive_int(block_size, 'dspark_block_size')
            if not target:
                raise ValueError('Bundled DSpark requires target feature layer IDs.')
        draft_ratios = ratios[depth:] or (0,) * draft_depth
        if any(draft_ratios):
            raise ValueError('V4.1 bundled DSpark currently requires sliding-only draft layers.')
        return cls(tuple(layers), draft_ratios, engram, target, draft_depth, block_size)


def normalize_text_config(config):
    """Return a private flat view; preserve outer quantization and token IDs.

    Never mutate the caller's nested configuration. The original outer config remains available to the multimodal
    wrapper.
    """
    outer = _mapping(config)
    if outer.get('model_type') not in ('deepseek_v41', 'deepseek_v41_text'):
        raise ValueError('Expected a DeepSeek-V4.1 checkpoint configuration.')
    text = outer.get('text_config')
    flat = _mapping(text) if text is not None else deepcopy(outer)
    if flat.get('model_type') not in ('deepseek_v41', 'deepseek_v41_text'):
        raise ValueError('Expected deepseek_v41_text inside text_config.')
    for key in ('quantization_config', 'dtype', 'torch_dtype', 'bos_token_id',
                'eos_token_id', 'pad_token_id', 'image_token_id'):
        if key in outer:
            flat[key] = deepcopy(outer[key])
    flat['model_type'] = 'deepseek_v41_text'
    return SimpleNamespace(**flat)
