# Copyright (c) OpenMMLab. All rights reserved.

import json
import os
import os.path as osp
import threading
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import torch
from safetensors.torch import safe_open
from tqdm.auto import tqdm
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME, WEIGHTS_INDEX_NAME, WEIGHTS_NAME

from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.distributed import get_world_rank
from lmdeploy.utils import get_logger, get_runai_model_source, get_runai_model_uri, get_runai_s3_credentials

logger = get_logger('lmdeploy')

QUANT_SAFE_WEIGHTS_NAME = 'quant_model_weights.safetensors'
QUANT_SAFE_WEIGHTS_INDEX_NAME = 'quant_model_weights.safetensors.index.json'
_runai_env_lock = threading.RLock()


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


_active_coverage = ContextVar('weight_coverage', default=None)


class WeightCoverage:
    """Track local shards across buckets of one empty-model refresh."""

    def __init__(self, main: torch.nn.Module, draft: torch.nn.Module | None = None):
        self._pending = {}
        for tag, model in [('main', main), ('draft', draft)]:
            # Only loaders that route every required write through load_weight opt in.
            if model is None:
                continue
            exclusions = getattr(model, 'weight_coverage_exclusions', None)
            if exclusions is None or (excluded := exclusions()) is None:
                logger.debug('Skipping weight coverage for %s (%s)', tag, type(model).__name__)
                continue
            skip = {id(param) for param in excluded}
            for name, param in model.named_parameters():
                if id(param) in skip or id(param) in self._pending:
                    continue
                owner = model.get_submodule(name.rpartition('.')[0])
                shards = owner.weight_shards() if hasattr(owner, 'weight_shards') else (None, )
                self._pending[id(param)] = (f'{tag}.{name}', dict.fromkeys(shards))

    @contextmanager
    def track(self):
        token = _active_coverage.set(self)
        try:
            yield
        finally:
            _active_coverage.reset(token)

    def record(self, param, shard_id=None, expert_id=None):
        entry = self._pending.get(id(param))
        if entry is not None:
            key = shard_id if expert_id is None else (expert_id, shard_id)
            entry[1].pop(key, None)

    def error(self) -> str | None:
        """Describe the local shards an update left unwritten, or None."""
        missing = []
        for name, shards in self._pending.values():
            if shards:
                missing.append(name if None in shards else f'{name}{list(shards)[:10]}')
        if not missing:
            return None
        return f'update left {len(missing)} parameters unwritten: {missing[:20]}'

    def check(self, rank: int):
        if (error := self.error()) is not None:
            raise RuntimeError(f'rank {rank}: {error}')


def load_weight(param: torch.nn.Parameter, loaded_weight: torch.Tensor, **kwargs):
    """Load weight."""
    if getattr(param, 'require_matching_dtype', False) and loaded_weight.dtype != param.dtype:
        raise TypeError(f'Expected {param.dtype} checkpoint weight, got {loaded_weight.dtype}.')
    if hasattr(param, 'weight_loader'):
        param.weight_loader(param, loaded_weight, **kwargs)
    else:
        assert len(kwargs) == 0
        default_weight_loader(param, loaded_weight)
    if (coverage := _active_coverage.get()) is not None:
        coverage.record(param, kwargs.get('shard_id'), kwargs.get('expert_id'))


def default_weight_loader(param: torch.nn.Parameter, loaded_weight: torch.Tensor):
    """Default weight loader."""
    if param.numel() == 1 and loaded_weight.numel() == 1:
        param.data.fill_(loaded_weight.item())
    else:
        assert param.size() == loaded_weight.size(), (f'Attempted to load weight ({loaded_weight.size()}) '
                                                      f'into parameter ({param.size()})')
        param.data.copy_(loaded_weight)


def _safetensors_names(model_path: str, *, quant_method: str | None = None, remote: bool = False):
    """Resolve the file and its index together, using only metadata for S3."""
    def exists(name):
        return osp.isfile(osp.join(model_path, name))

    quant = (QUANT_SAFE_WEIGHTS_NAME, QUANT_SAFE_WEIGHTS_INDEX_NAME)
    standard = (SAFE_WEIGHTS_NAME, SAFE_WEIGHTS_INDEX_NAME)
    if remote and quant_method == 'modelslim':
        if exists(quant[1]):
            return quant
        # A standard BF16 index can coexist with a single ModelSlim file.
        if exists(standard[1]):
            weight_map = _get_weight_map(model_path, 'safetensors', standard[1])
            if any(name.endswith(('.weight_scale', '.deq_scale')) for name in weight_map):
                return standard
            return quant
        # Older metadata caches did not record unsharded filenames.
        files = (get_runai_model_source(model_path) or {}).get('single_files', ())
        return standard if standard[0] in files and quant[0] not in files else quant
    if remote:
        if exists(quant[1]) and not exists(standard[1]):
            raise ValueError('Ambiguous Run:ai checkpoint: found a ModelSlim index without ModelSlim configuration.')
        return standard
    if quant_method == 'modelslim':
        if any(map(exists, quant)):
            return quant
        if any(map(exists, standard)):
            return standard
        raise ValueError('ModelSlim requires a safetensors checkpoint or its index.')
    if not any(map(exists, (*standard, WEIGHTS_NAME, WEIGHTS_INDEX_NAME))) and any(map(exists, quant)):
        return quant
    return standard


def _get_weight_type(model_path: str, use_safetensors: bool = None, *, names=None):
    """Get weight type."""
    weight_name, index_name = names or _safetensors_names(model_path)
    if use_safetensors is not False and osp.isfile(osp.join(model_path, weight_name)):
        return 'safetensors', False
    if use_safetensors is not False and osp.isfile(osp.join(model_path, index_name)):
        return 'safetensors', True
    is_sharded = False
    if osp.isfile(osp.join(model_path, WEIGHTS_NAME)):
        # Load from a PyTorch checkpoint
        weight_type = 'pytorch'
    elif osp.isfile(osp.join(model_path, WEIGHTS_INDEX_NAME)):
        # Load from a sharded PyTorch checkpoint
        weight_type = 'pytorch'
        is_sharded = True
    else:
        raise RuntimeError('Unknown weight type.')

    return (weight_type, is_sharded)


def _get_weight_map(model_path: str, weight_type: str, index_name: str | None = None):
    """Get weight index."""
    if weight_type == 'safetensors':
        load_index = osp.join(model_path, index_name or _safetensors_names(model_path)[1])
    elif weight_type == 'pytorch':
        load_index = osp.join(model_path, WEIGHTS_INDEX_NAME)
    else:
        raise RuntimeError(f'Unsupported weight type: {weight_type}.')

    with open(load_index, encoding='utf-8') as f:
        index = json.load(f)

    weight_map = index['weight_map']
    return weight_map


def _get_weight_path(model_path: str, weight_type: str, weight_name: str | None = None):
    """Get weight path."""
    if weight_type == 'safetensors':
        weight_name = weight_name or _safetensors_names(model_path)[0]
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

    def __init__(self, model_path: str, prefix: str = None, *, quant_method: str | None = None):
        self.model_path = model_path
        self._runai_uri = get_runai_model_uri(model_path)
        names = _safetensors_names(model_path, quant_method=quant_method, remote=self._runai_uri is not None)
        if self._runai_uri is not None:
            self._weight_type = 'safetensors'
            self._runai_weight, self._runai_index = names
            self._is_sharded = osp.isfile(osp.join(model_path, self._runai_index))
            self._prefix = prefix
            self._shard_paths = ()
            return
        weight_type, is_sharded = _get_weight_type(model_path, names=names)

        self._weight_type = weight_type
        self._is_sharded = is_sharded
        self._prefix = prefix
        self._shard_paths = self._get_shard_paths(model_path, is_sharded, weight_type, names)

    @staticmethod
    def _get_shard_paths(model_path: str, is_sharded: bool, weight_type: str, names):
        """Get shard paths."""
        if is_sharded:
            weight_map = _get_weight_map(model_path, weight_type, names[1])
            paths = set(weight_map.values())
            paths = tuple(f'{model_path}/{path}' for path in paths)
            return paths
        else:
            path, _ = _get_weight_path(model_path, weight_type, names[0])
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
    ):
        """Load model weights implementation."""
        assert hasattr(model, 'load_weights')
        if self._runai_uri is not None:
            # Recheck the cache binding if the caller changed endpoints after creating the loader.
            if get_runai_model_uri(self.model_path) != self._runai_uri:
                raise ValueError(f'Run:ai metadata cache source changed: {self.model_path}')
            self._load_runai_weights(model, device, runai_config or {})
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
        for path in tqdm(paths, desc='Loading weights from safetensors', disable=disable_tqdm):
            weights_iterator = self._get_weights_iterator(path)
            weights_iterator = self._rename_weights_iterator(weights_iterator, model)
            if len(dummy_prefix) > 0:
                weights_iterator = self._skip_dummy_iterator(weights_iterator, dummy_prefix)
            model.load_weights(weights_iterator)
        if device is not None:
            model.to(device)

    def _load_runai_weights(self,
                            model: torch.nn.Module,
                            device: torch.device = None,
                            runai_config: dict | None = None):
        """Stream S3 weights with the unmodified Run:ai 0.17 API."""
        try:
            from runai_model_streamer import SafetensorsStreamer
        except ImportError as exc:
            raise ImportError('S3 weight loading requires runai-model-streamer[s3]==0.17.0.') from exc

        tensor_names = None
        if self._is_sharded:
            weight_map = _get_weight_map(self.model_path, 'safetensors', self._runai_index)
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
            files = [f'{self._runai_uri.rstrip("/")}/{self._runai_weight}']

        runai_config = runai_config or {}
        distributed = runai_config.get('distributed', False)
        if distributed and (device is None or torch.device(device).type != 'cuda'):
            raise ValueError('Run:ai distributed loading requires a CUDA model device.')
        dummy_prefix = [f'{name}.' for name, mod in model.named_modules() if getattr(mod, '_is_dummy_mod', False)]
        # Collective reads require every rank to submit files in the same order.
        if _envs.random_load_weight and not distributed:
            np.random.shuffle(files)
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
                       runai_config: dict | None = None):
    """Loading model weights."""
    quant_config = getattr(model, 'quantization_config', None)
    if quant_config is None:
        quant_config = getattr(getattr(model, 'config', None), 'quantization_config', None)
    loader = ModelWeightLoader(checkpoint_path, prefix=prefix, quant_method=(quant_config or {}).get('quant_method'))
    loader.load_model_weights(model, device=device, runai_config=runai_config)
    model.eval()
    process_weights_after_loading(model)
