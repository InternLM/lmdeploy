# Copyright (c) OpenMMLab. All rights reserved.

import json
import os
import os.path as osp
import threading
from contextlib import contextmanager

import numpy as np
import torch
from safetensors.torch import safe_open
from tqdm.auto import tqdm
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME, WEIGHTS_INDEX_NAME, WEIGHTS_NAME

from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.distributed import get_world_rank
from lmdeploy.pytorch.weight_loader.safetensors_rows import read_header, read_tensor
from lmdeploy.utils import get_logger, get_runai_model_uri, get_runai_s3_credentials

logger = get_logger('lmdeploy')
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


def load_weight(param: torch.nn.Parameter, loaded_weight: torch.Tensor, **kwargs):
    """Load weight."""
    if hasattr(param, 'weight_loader'):
        param.weight_loader(param, loaded_weight, **kwargs)
    else:
        assert len(kwargs) == 0
        default_weight_loader(param, loaded_weight)


def default_weight_loader(param: torch.nn.Parameter, loaded_weight: torch.Tensor):
    """Default weight loader."""
    if param.numel() == 1 and loaded_weight.numel() == 1:
        param.data.fill_(loaded_weight.item())
    else:
        assert param.size() == loaded_weight.size(), (f'Attempted to load weight ({loaded_weight.size()}) '
                                                      f'into parameter ({param.size()})')
        param.data.copy_(loaded_weight)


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


def _get_safetensors_weights_iterator(file: str, prefix: str, is_unused=None,
                                      use_bounded_reader: bool = False):
    """Get safeternsors weights iterator."""
    # A V4.1 Engram table can make one shard larger than the process virtual
    # address budget. Once a model streams the table rows, read its remaining
    # small tensors by pread instead of safe_open's whole-shard mmap.
    if use_bounded_reader and os.path.getsize(file) >= 64 << 30:
        header, _ = read_header(file)
        for name in header:
            if name == '__metadata__' or (is_unused is not None and is_unused(name)):
                continue
            param = read_tensor(file, name)
            yield (f'{prefix}{name}' if prefix is not None else name), param
        return
    with safe_open(file, framework='pt') as f:
        for name in f.keys():
            if is_unused is not None and is_unused(name):
                continue
            param = f.get_tensor(name)
            if prefix is not None:
                name = f'{prefix}{name}'
            yield name, param


def _get_pt_weights_iterator(file: str, prefix: str, is_unused=None):
    """Get pt weights iterator."""
    state = torch.load(file, weights_only=True, map_location='cpu')
    try:
        if prefix is None:
            for name, param in state.items():
                if is_unused is None or not is_unused(name):
                    yield name, param
        else:
            for k, v in state.items():
                if is_unused is None or not is_unused(k):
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

    def _get_weights_iterator(self, path: str, is_unused=None,
                              use_bounded_reader: bool = False):
        """Get weights iterator."""
        if self._weight_type == 'safetensors':
            weights_iterator = _get_safetensors_weights_iterator(
                path, self._prefix, is_unused, use_bounded_reader)
        else:
            weights_iterator = _get_pt_weights_iterator(path, self._prefix, is_unused)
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
        is_unused = getattr(model, 'is_unused_checkpoint_weight', None)
        streamed_names = set()
        streamed_shards = set()
        weight_map = None
        if self._is_sharded and self._weight_type == 'safetensors':
            weight_map = _get_weight_map(self.model_path, self._weight_type)
            stream = getattr(model, 'load_streamed_checkpoint_weights', None)
            if stream is not None:
                streamed_names = set(stream(self.model_path, weight_map))
                if not streamed_names.issubset(weight_map):
                    raise ValueError('Streamed checkpoint hook returned unknown tensor names.')
                if is_unused is not None and any(is_unused(name) for name in streamed_names):
                    raise ValueError('Streamed checkpoint hook loaded a filtered tensor.')
                streamed_shards = {weight_map[name] for name in streamed_names}
                logger.info('Streamed %d large checkpoint tensors directly into parameters.', len(streamed_names))
        def should_skip(name):
            return name in streamed_names or (is_unused is not None and is_unused(name))
        if is_unused is not None and self._is_sharded:
            if weight_map is None:
                weight_map = _get_weight_map(self.model_path, self._weight_type)
            selected_paths = {weight_map[name] for name in weight_map if not should_skip(name)}
            if not selected_paths and not streamed_names:
                raise ValueError('Checkpoint selection found no required tensors.')
            paths = tuple(f'{self.model_path}/{name}' for name in selected_paths)
        elif streamed_names and weight_map is not None:
            paths = tuple(f'{self.model_path}/{name}' for name in
                          {weight_map[key] for key in weight_map if not should_skip(key)})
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
            weights_iterator = self._get_weights_iterator(
                path, should_skip, os.path.basename(path) in streamed_shards)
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
    loader = ModelWeightLoader(checkpoint_path, prefix=prefix)
    loader.load_model_weights(model, device=device, runai_config=runai_config)
    model.eval()
    process_weights_after_loading(model)
