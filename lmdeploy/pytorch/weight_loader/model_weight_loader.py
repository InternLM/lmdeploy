# Copyright (c) OpenMMLab. All rights reserved.

import json
import os
import os.path as osp
import threading
from collections import defaultdict
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
from safetensors.torch import safe_open
from tqdm.auto import tqdm
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME, WEIGHTS_INDEX_NAME, WEIGHTS_NAME

from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.distributed import get_world_rank
from lmdeploy.utils import get_logger, get_runai_model_uri, get_runai_s3_credentials

logger = get_logger('lmdeploy')
_runai_env_lock = threading.RLock()
_active_load_tracker = threading.local()


class _WeightLoadTracker:
    """Track whole-parameter and shard-level writes during weight loading."""

    def __init__(self):
        self.whole_params: set[int] = set()
        self.loaded_shards: dict[int, set[Any]] = defaultdict(set)
        self.loaded_moe_shards: dict[int, set[tuple[int, Any]]] = defaultdict(set)

    def record(self, param: torch.nn.Parameter, **kwargs):
        param_id = id(param)
        if 'expert_id' in kwargs and 'shard_id' in kwargs:
            self.loaded_moe_shards[param_id].add((int(kwargs['expert_id']), kwargs['shard_id']))
        elif 'shard_id' in kwargs:
            self.loaded_shards[param_id].add(kwargs['shard_id'])
        else:
            self.whole_params.add(param_id)


@contextmanager
def _track_loaded_weights():
    """Install a thread-local tracker around a model weight loading pass."""
    previous = getattr(_active_load_tracker, 'current', None)
    tracker = _WeightLoadTracker()
    _active_load_tracker.current = tracker
    try:
        yield tracker
    finally:
        _active_load_tracker.current = previous


def record_loaded_weight(param: torch.nn.Parameter, **kwargs):
    """Record that ``param`` (or one of its shards) was initialized."""
    if not isinstance(param, torch.nn.Parameter):
        return
    tracker: _WeightLoadTracker | None = getattr(_active_load_tracker, 'current', None)
    if tracker is not None:
        tracker.record(param, **kwargs)


def _config_ties_word_embeddings(config: Any) -> bool:
    """Return whether ``config`` or its nested text config ties embeddings."""
    if config is None:
        return False
    if bool(getattr(config, 'tie_word_embeddings', False)):
        return True
    for sub_attr in ('text_config', 'llm_config'):
        sub_cfg = getattr(config, sub_attr, None)
        if sub_cfg is not None and bool(getattr(sub_cfg, 'tie_word_embeddings', False)):
            return True
    return False


def _is_tied_output_parameter(modules_dict: dict[str, torch.nn.Module], param_name: str) -> bool:
    """Check whether an LM head parameter is tied to input embeddings."""
    is_lm_head = param_name == 'lm_head.weight' or param_name.endswith('.lm_head.weight')
    is_output_layer = param_name == 'output_layer.weight' or param_name.endswith('.output_layer.weight')
    if not (is_lm_head or is_output_layer):
        return False

    parts = param_name.split('.')[:-2]
    prefixes = ['']
    cur = ''
    for part in parts:
        cur = f'{cur}.{part}' if cur else part
        prefixes.append(cur)

    for prefix in prefixes:
        anc = modules_dict.get(prefix)
        if anc is None:
            continue
        if is_lm_head and type(anc).__name__.startswith('Gemma'):
            return True
        if _config_ties_word_embeddings(getattr(anc, 'config', None)):
            return True
    return False


def _is_optional_or_derived_parameter(
    model: torch.nn.Module,
    modules_dict: dict[str, torch.nn.Module],
    param_name: str,
    mod_name: str,
    attr_name: str,
    owner: torch.nn.Module | None,
) -> bool:
    """Return True for parameters legitimately absent from checkpoints."""
    if attr_name in ('lora_A', 'lora_B') or type(owner).__name__ == 'LoRA':
        return True

    # MLA BMM buffers (kc.weight / vc.weight) derived from kv_b_proj in process_weights_after_loading.
    if type(owner).__name__ == 'DeepseekV2BMM':
        parent_name, _, _ = mod_name.rpartition('.')
        parent_mod = modules_dict.get(parent_name)
        if parent_mod is not None and hasattr(parent_mod, 'kv_b_proj'):
            return True

    if _is_tied_output_parameter(modules_dict, param_name):
        return True

    # DFlash draft models optionally carry mask_embedding.weight; otherwise zeros are unused.
    if param_name == 'mask_embedding' and hasattr(model, 'has_separate_mask_embedding'):
        return True

    # DSpark draft models share full-vocab output_head from target when omitted;
    # reduced-vocab DSpark validates its own required weights in process_weights_after_loading.
    if hasattr(model, '_loaded_dspark_weights'):
        if param_name == 'output_head.weight' and getattr(model, 'has_own_output_head', False) is False:
            cfg_vocab = getattr(getattr(model, 'config', None), 'vocab_size', None)
            if cfg_vocab is not None and getattr(model, 'draft_vocab_size', None) == int(cfg_vocab):
                return True

    # EAGLE3 draft models share embed_tokens with target and fall back to identity d2t when full-vocab.
    if getattr(model, 'include_embed_tokens', True) is False:
        if param_name == 'embed_tokens.weight' or param_name.endswith('.embed_tokens.weight'):
            return True
        if param_name == 'draft_id_to_target_id':
            cfg = getattr(model, 'config', None)
            draft_vocab = getattr(model, 'draft_vocab_size', getattr(cfg, 'draft_vocab_size', None))
            full_vocab = getattr(cfg, 'vocab_size', None)
            if draft_vocab is None or full_vocab is None or int(draft_vocab) == int(full_vocab):
                return True

    return False


def _format_missing_linear_shard(
    model: torch.nn.Module,
    param_name: str,
    mod_name: str,
    attr_name: str,
    owner: torch.nn.Module,
    shard_id: Any,
) -> str:
    """Map a missing fused-linear shard back to its checkpoint tensor name."""
    parent_prefix, dot, leaf_mod = mod_name.rpartition('.')
    packed_mapping = getattr(model, 'packed_modules_mapping', None) or {}
    out_names_map = getattr(owner, 'out_names_map', None)
    if isinstance(out_names_map, dict) and leaf_mod in packed_mapping and shard_id in out_names_map:
        shard_idx = out_names_map[shard_id]
        sub_names = packed_mapping[leaf_mod]
        if 0 <= shard_idx < len(sub_names):
            unpacked_mod = f'{parent_prefix}.{sub_names[shard_idx]}' if dot else sub_names[shard_idx]
            return f'{unpacked_mod}.{attr_name}'
    if leaf_mod == 'wk_weights_proj' and shard_id in ('wk', 'weights_proj'):
        unpacked_mod = f'{parent_prefix}.{shard_id}' if dot else str(shard_id)
        return f'{unpacked_mod}.{attr_name}'
    return f'{param_name}[shard={shard_id!r}]'


def _expected_moe_expert_ids(
    owner: torch.nn.Module,
    parent_mod: torch.nn.Module | None,
    param: torch.nn.Parameter,
) -> list[int]:
    """Return the logical expert IDs owned by ``owner`` on the current rank."""
    expert_list = getattr(owner, 'expert_list', None)
    if expert_list is not None:
        return [int(eid) for eid in expert_list]
    if hasattr(owner, 'num_local_experts') and hasattr(owner, 'expert_offset'):
        start = int(owner.expert_offset)
        return list(range(start, start + int(owner.num_local_experts)))
    if getattr(owner, 'expert_id_mapper', None) is not None and getattr(parent_mod, 'num_experts', None) is not None:
        return list(range(int(parent_mod.num_experts)))
    num_experts = getattr(owner, 'num_experts', None)
    if num_experts is not None:
        return list(range(int(num_experts)))
    return list(range(int(param.shape[0])))


def _find_missing_model_weights(
    model: torch.nn.Module,
    tracker: _WeightLoadTracker,
    dummy_prefix: list[str] | tuple[str, ...] = (),
) -> list[str]:
    """Return sorted missing parameter / shard identifiers after loading."""
    modules_dict = dict(model.named_modules())
    missing: list[str] = []

    for param_name, param in model.named_parameters():
        if param.numel() == 0:
            continue
        if any(param_name.startswith(prefix) for prefix in dummy_prefix):
            continue

        mod_name, _, attr_name = param_name.rpartition('.')
        owner = modules_dict.get(mod_name)
        if _is_optional_or_derived_parameter(model, modules_dict, param_name, mod_name, attr_name, owner):
            continue

        param_id = id(param)
        if param_id in tracker.whole_params:
            continue

        custom_shards = getattr(param, '_expected_shards', None)
        if custom_shards is not None:
            loaded = tracker.loaded_shards.get(param_id, set())
            for shard_id in custom_shards:
                if shard_id not in loaded:
                    missing.append(_format_missing_linear_shard(model, param_name, mod_name, attr_name, owner,
                                                                shard_id))
            continue

        out_names_map = getattr(owner, 'out_names_map', None)
        if isinstance(out_names_map, dict) and hasattr(param, 'weight_spliter'):
            loaded = tracker.loaded_shards.get(param_id, set())
            for shard_id in out_names_map:
                if shard_id not in loaded:
                    missing.append(_format_missing_linear_shard(model, param_name, mod_name, attr_name, owner,
                                                                shard_id))
            continue

        weight_type = getattr(owner, 'weight_type', None)
        if weight_type in ('gate_up', 'down') and param.dim() >= 1:
            parent_name, _, _ = mod_name.rpartition('.')
            parent_mod = modules_dict.get(parent_name)
            expert_ids = _expected_moe_expert_ids(owner, parent_mod, param)
            expected_shards = ('gate', 'up') if weight_type == 'gate_up' else ('down', )
            loaded_moe = tracker.loaded_moe_shards.get(param_id, set())
            if attr_name == 'input_scale':
                for eid in expert_ids:
                    if not any((eid, sid) in loaded_moe for sid in expected_shards):
                        missing.append(f'{param_name}[expert={eid}]')
            else:
                for eid in expert_ids:
                    for sid in expected_shards:
                        if (eid, sid) not in loaded_moe:
                            missing.append(f'{param_name}[expert={eid},shard={sid}]')
            continue

        if param_id not in tracker.loaded_shards and param_id not in tracker.loaded_moe_shards:
            missing.append(param_name)

    return sorted(dict.fromkeys(missing))


def _verify_loaded_model_weights(
    model: torch.nn.Module,
    tracker: _WeightLoadTracker,
    dummy_prefix: list[str] | tuple[str, ...] = (),
    strict: bool = True,
):
    """Raise or warn if any required model weights were left uninitialized."""
    missing = _find_missing_model_weights(model, tracker, dummy_prefix=dummy_prefix)
    if not missing:
        return
    preview = ', '.join(missing[:16])
    if len(missing) > 16:
        preview = f'{preview}, ... (+{len(missing) - 16} more)'
    msg = f'Following weights were not initialized from checkpoint ({len(missing)}): [{preview}]'
    if strict:
        raise ValueError(msg)
    logger.warning(msg)


@contextmanager
def _runai_option_environment(config):
    """Apply per-engine Run:ai options only while its streamer is active."""
    keys = {'concurrency': 'RUNAI_STREAMER_CONCURRENCY', 'memory_limit': 'RUNAI_STREAMER_MEMORY_LIMIT'}
    with _runai_env_lock:
        previous = {env_key: os.environ.get(env_key) for key, env_key in keys.items() if key in config}
        try:
            for key, env_key in keys.items():
                if key in config:
                    os.environ[env_key] = str(config[key])
            yield
        finally:
            for env_key, value in previous.items():
                if value is None:
                    os.environ.pop(env_key, None)
                else:
                    os.environ[env_key] = value


def load_weight(param: torch.nn.Parameter, loaded_weight: torch.Tensor, **kwargs):
    """Load weight."""
    if hasattr(param, 'weight_loader'):
        param.weight_loader(param, loaded_weight, **kwargs)
    else:
        assert len(kwargs) == 0
        default_weight_loader(param, loaded_weight)
    record_loaded_weight(param, **kwargs)


def default_weight_loader(param: torch.nn.Parameter, loaded_weight: torch.Tensor):
    """Default weight loader."""
    if param.numel() == 1 and loaded_weight.numel() == 1:
        param.data.fill_(loaded_weight.item())
    else:
        assert param.size() == loaded_weight.size(), (f'Attempted to load weight ({loaded_weight.size()}) '
                                                      f'into parameter ({param.size()})')
        param.data.copy_(loaded_weight)
    record_loaded_weight(param)


def _get_weight_type(model_path: str, use_safetensors: bool = None):
    """Get weight type."""
    weight_type = None
    is_sharded = False
    if use_safetensors is not False and osp.isfile(osp.join(model_path, SAFE_WEIGHTS_NAME)):
        # Load from a safetensors checkpoint
        weight_type = 'safetensors'
    elif use_safetensors is not False and osp.isfile(osp.join(model_path, SAFE_WEIGHTS_INDEX_NAME)):
        # Load from a sharded safetensors checkpoint
        weight_type = 'safetensors'
        is_sharded = True
    elif osp.isfile(osp.join(model_path, WEIGHTS_NAME)):
        # Load from a PyTorch checkpoint
        weight_type = 'pytorch'
    elif osp.isfile(osp.join(model_path, WEIGHTS_INDEX_NAME)):
        # Load from a sharded PyTorch checkpoint
        weight_type = 'pytorch'
        is_sharded = True
    else:
        raise RuntimeError('Unknown weight type.')

    return (weight_type, is_sharded)


def _get_weight_map(model_path: str, weight_type: str):
    """Get weight index."""
    if weight_type == 'safetensors':
        load_index = osp.join(model_path, SAFE_WEIGHTS_INDEX_NAME)
    elif weight_type == 'pytorch':
        load_index = osp.join(model_path, WEIGHTS_INDEX_NAME)
    else:
        raise RuntimeError(f'Unsupported weight type: {weight_type}.')

    with open(load_index, encoding='utf-8') as f:
        index = json.load(f)

    weight_map = index['weight_map']
    return weight_map


def _get_weight_path(model_path: str, weight_type: str):
    """Get weight path."""
    if weight_type == 'safetensors':
        weight_name = SAFE_WEIGHTS_NAME
    elif weight_type == 'pytorch':
        weight_name = WEIGHTS_NAME
    else:
        raise RuntimeError('Unknown weight type.')

    weight_path = osp.join(model_path, weight_name)
    return weight_path, weight_name


def _get_safetensors_weights_iterator(file: str, prefix: str):
    """Get safeternsors weights iterator."""
    with safe_open(file, framework='pt') as f:
        for name in f.keys():
            param = f.get_tensor(name)
            if prefix is not None:
                name = f'{prefix}{name}'
            yield name, param


def _get_pt_weights_iterator(file: str, prefix: str):
    """Get pt weights iterator."""
    state = torch.load(file, weights_only=True, map_location='cpu')
    try:
        if prefix is None:
            yield from state.items()
        else:
            for k, v in state.items():
                yield f'{prefix}{k}', v
    finally:
        del state
        torch.cuda.empty_cache()


class ModelWeightLoader:
    """Model weight loader for sharded weights."""

    def __init__(self, model_path: str, prefix: str = None):
        self.model_path = model_path
        self._runai_uri = get_runai_model_uri(model_path)
        if self._runai_uri is not None:
            self._weight_type = 'safetensors'
            self._is_sharded = osp.isfile(osp.join(model_path, SAFE_WEIGHTS_INDEX_NAME))
            self._prefix = prefix
            self._shard_paths = ()
            return
        weight_type, is_sharded = _get_weight_type(model_path)

        self._weight_type = weight_type
        self._is_sharded = is_sharded
        self._prefix = prefix
        self._shard_paths = self._get_shard_paths(model_path, is_sharded, weight_type)

    @staticmethod
    def _get_shard_paths(model_path: str, is_sharded: bool, weight_type: str):
        """Get shard paths."""
        if is_sharded:
            weight_map = _get_weight_map(model_path, weight_type)
            paths = set(weight_map.values())
            paths = tuple(f'{model_path}/{path}' for path in paths)
            return paths
        else:
            path, _ = _get_weight_path(model_path, weight_type)
            return (path, )

    def _get_weights_iterator(self, path: str):
        """Get weights iterator."""
        if self._weight_type == 'safetensors':
            weights_iterator = _get_safetensors_weights_iterator(path, self._prefix)
        else:
            weights_iterator = _get_pt_weights_iterator(path, self._prefix)
        return weights_iterator

    @staticmethod
    def _skip_dummy_iterator(iterator, dummy_prefix: list):
        """Wrap iterator to skip dummy weights."""
        for name, param in iterator:
            if not any(name.startswith(prefix) for prefix in dummy_prefix):
                yield name, param

    @staticmethod
    def _rename_weights_iterator(iterator, model: torch.nn.Module):
        """Wrap iterator to rename weights."""
        rename_func = getattr(model, 'rename_weight', lambda x: x)
        for name, param in iterator:
            new_name = rename_func(name)
            yield new_name, param

    def load_model_weights(
        self,
        model: torch.nn.Module,
        device: torch.device = None,
        runai_config: dict | None = None,
        strict: bool = True,
    ):
        """Load model weights implementation."""
        assert hasattr(model, 'load_weights')
        if self._runai_uri is not None:
            # Recheck the cache binding if the caller changed endpoints after creating the loader.
            if get_runai_model_uri(self.model_path) != self._runai_uri:
                raise ValueError(f'Run:ai metadata cache source changed: {self.model_path}')
            self._load_runai_weights(model, device, runai_config or {}, strict=strict)
            return
        paths = self._shard_paths
        _, rank = get_world_rank()
        disable_tqdm = rank != 0

        # get dummy prefix
        dummy_prefix = []
        for name, mod in model.named_modules():
            if getattr(mod, '_is_dummy_mod', False):
                dummy_prefix.append(f'{name}.')

        paths = sorted(paths)
        if _envs.random_load_weight:
            np.random.shuffle(paths)
        with _track_loaded_weights() as tracker:
            for path in tqdm(paths, desc='Loading weights from safetensors', disable=disable_tqdm):
                weights_iterator = self._get_weights_iterator(path)
                weights_iterator = self._rename_weights_iterator(weights_iterator, model)
                if len(dummy_prefix) > 0:
                    weights_iterator = self._skip_dummy_iterator(weights_iterator, dummy_prefix)
                model.load_weights(weights_iterator)
        _verify_loaded_model_weights(model, tracker, dummy_prefix=dummy_prefix, strict=strict)
        if device is not None:
            model.to(device)

    def _load_runai_weights(self,
                            model: torch.nn.Module,
                            device: torch.device = None,
                            runai_config: dict | None = None,
                            strict: bool = True):
        """Stream S3 weights with the unmodified Run:ai 0.17 API."""
        try:
            from runai_model_streamer import SafetensorsStreamer
        except ImportError as exc:
            raise ImportError('S3 weight loading requires runai-model-streamer[s3]==0.17.0.') from exc

        tensor_names = None
        if self._is_sharded:
            weight_map = _get_weight_map(self.model_path, 'safetensors')
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError('Invalid safetensors index: weight_map is empty.')
            shard_names = weight_map.values()
            if any(not isinstance(name, str) or not name.endswith('.safetensors') or '\\' in name
                   or any(part in ('', '.', '..') for part in name.split('/')) for name in shard_names):
                raise ValueError('Invalid safetensors index: unsafe shard name.')
            shard_names = set(shard_names)

            is_unused = getattr(model, 'is_unused_checkpoint_weight', None)
            if is_unused is not None:
                tensor_names = {name for name in weight_map if not is_unused(name)}
                if not tensor_names:
                    raise ValueError('Draft checkpoint selection found no required tensors.')
                shard_names = {weight_map[name] for name in tensor_names}
                logger.info('Run:ai selected %d/%d checkpoint tensors.', len(tensor_names), len(weight_map))
            files = [f'{self._runai_uri.rstrip("/")}/{name}' for name in sorted(shard_names)]
        else:
            # Match the local single-file loader: ignore other files in the prefix.
            files = [f'{self._runai_uri.rstrip("/")}/{SAFE_WEIGHTS_NAME}']

        runai_config = runai_config or {}
        distributed = runai_config.get('distributed', False)
        if distributed and (device is None or torch.device(device).type != 'cuda'):
            raise ValueError('Run:ai distributed loading requires a CUDA model device.')
        dummy_prefix = [f'{name}.' for name, mod in model.named_modules() if getattr(mod, '_is_dummy_mod', False)]
        # Collective reads require every rank to submit files in the same order.
        if _envs.random_load_weight and not distributed:
            np.random.shuffle(files)
        with _track_loaded_weights() as tracker:
            with _runai_option_environment(runai_config), SafetensorsStreamer() as streamer:
                logger.info('Run:ai loading %d S3 files (distributed=%s, concurrency=%s, memory_limit=%s).', len(files),
                            distributed,
                            os.getenv('RUNAI_STREAMER_CONCURRENCY', 'default'),
                            os.getenv('RUNAI_STREAMER_MEMORY_LIMIT', 'default'))
                try:
                    streamer.stream_files(files,
                                          device=str(device) if distributed else 'cpu',
                                          is_distributed=distributed,
                                          # Model loaders may retain or modify tensors. Run:ai 0.17.0
                                          # transfers ownership with owned=True on CPU and clones
                                          # distributed GPU buffers before yielding them.
                                          owned=True,
                                          s3_credentials=get_runai_s3_credentials(),
                                          tensor_names=sorted(tensor_names) if tensor_names is not None else None)
                    weights_iterator = streamer.get_tensors()
                    if self._prefix is not None:
                        weights_iterator = ((f'{self._prefix}{name}', param) for name, param in weights_iterator)
                    weights_iterator = self._rename_weights_iterator(weights_iterator, model)
                    if dummy_prefix:
                        weights_iterator = self._skip_dummy_iterator(weights_iterator, dummy_prefix)
                    model.load_weights(weights_iterator)
                except Exception as exc:
                    if self._is_sharded:
                        detail = 'check that the safetensors index matches the shard objects and model weights'
                    else:
                        detail = f'expected {files[0]} to exist and contain the model weights'
                    raise RuntimeError(f'Failed to load S3 safetensors for {self._runai_uri}; {detail}.') from exc
                logger.info('Run:ai processed %d checkpoint bytes from %d files.', streamer.total_size, len(files))
        _verify_loaded_model_weights(model, tracker, dummy_prefix=dummy_prefix, strict=strict)
        if device is not None:
            model.to(device)


@torch.inference_mode()
def process_weights_after_loading(model: torch.nn.Module):
    """Run module weight updates followed by dependent post-load hooks."""
    for _, mod in model.named_modules():
        if not hasattr(mod, 'update_weights'):
            continue
        mod.update_weights()

    # Keep this as a second pass. Standard loading creates online-FP8 weights
    # and scales, then update_weights() finalizes their backend representation.
    # MLA can only absorb kv_b_proj into kc/vc after both steps are complete.
    for _, mod in model.named_modules():
        if not hasattr(mod, 'process_weights_after_loading'):
            continue
        mod.process_weights_after_loading()


@torch.inference_mode()
def load_model_weights(model: torch.nn.Module,
                       checkpoint_path: str,
                       prefix: str = None,
                       device: torch.device = None,
                       runai_config: dict | None = None,
                       strict: bool = True):
    """Loading model weights."""
    loader = ModelWeightLoader(checkpoint_path, prefix=prefix)
    loader.load_model_weights(model, device=device, runai_config=runai_config, strict=strict)
    model.eval()
    process_weights_after_loading(model)
