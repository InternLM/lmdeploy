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
from lmdeploy.utils import get_logger, get_runai_model_source, get_runai_model_uri, get_runai_s3_credentials

logger = get_logger('lmdeploy')

QUANT_SAFE_WEIGHTS_NAME = 'quant_model_weights.safetensors'
QUANT_SAFE_WEIGHTS_INDEX_NAME = 'quant_model_weights.safetensors.index.json'
_runai_env_lock = threading.RLock()
_LOAD_WEIGHT_CALLS = 0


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


def get_load_weight_calls() -> int:
    """Count parameter loads dispatched by this worker."""
    return _LOAD_WEIGHT_CALLS


def load_weight(param: torch.nn.Parameter, loaded_weight: torch.Tensor, **kwargs):
    """Load weight."""
    global _LOAD_WEIGHT_CALLS
    if getattr(param, 'require_matching_dtype', False) and loaded_weight.dtype != param.dtype:
        raise TypeError(f'Expected {param.dtype} checkpoint weight, got {loaded_weight.dtype}.')
    _LOAD_WEIGHT_CALLS += 1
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


def _has_suffix(name: str, suffix: str) -> bool:
    """Return whether ``name`` equals ``suffix`` or ends with ``.<suffix>``."""
    return name == suffix or name.endswith(f'.{suffix}')


# compressed-tensors pack-quantized checkpoint suffixes mapped to the
# canonical AutoAWQ names the AWQ linear family consumes.
_CT_TO_AWQ_SUFFIX = {
    'weight_packed': 'qweight',
    'weight_scale': 'scales',
    'weight_zero_point': 'qzeros',
}


def new_ct_normalize_state() -> dict:
    """Create staging state that lets one linear's tensors split across
    streams.

    Pass the returned dict to consecutive ``normalize_ct_weights`` calls so a
    module whose ``weight_packed``/``weight_scale`` land in different
    safetensors shards (or update buckets) still stage together. Finish the
    sequence with ``finalize_ct_weights``; a state passed this way does NOT
    validate leftovers at the end of a single stream.
    """
    return {'staged': {}, 'converted': {}}


def finalize_ct_weights(state: dict):
    """Reject staged leftovers once every stream of a state was consumed."""
    if state['staged']:
        raise ValueError('Incomplete compressed-tensors shards for: '
                         f'{sorted(state["staged"])}; check the checkpoint integrity.')


def _validate_weight_shape_expected(prefix: str, shape_tensor: torch.Tensor, expected: tuple):
    """Check a ``weight_shape`` record against the unpacked geometry."""
    try:
        dims = (int(shape_tensor[0]), int(shape_tensor[1]))
    except (IndexError, TypeError, ValueError) as e:
        raise ValueError(f'{prefix.rstrip(".")}.weight_shape must hold the unpacked [k, n] geometry') from e
    out_features, k_total = expected
    if dims not in ((k_total, out_features), (out_features, k_total)):
        raise ValueError(f'{prefix.rstrip(".")}: weight_shape {dims} does not match packed weights {expected}')


def _validate_weight_shape(prefix: str, shape_tensor: torch.Tensor, packed: torch.Tensor):
    """Reject a ``weight_shape`` record inconsistent with the packed tensor.

    ct exports carry the unpacked weight geometry as ``weight_shape``; its
    orientation varies by exporter, so either dimension order may match the
    packed int32 layout ``[out_features, in_features // 8]``.
    """
    out_features, words = packed.shape
    _validate_weight_shape_expected(prefix, shape_tensor, (out_features, words * 8))


def normalize_ct_weights(iterator, state: dict | None = None, clone_staged: bool | None = None):
    """Normalize compressed-tensors W4A16 tensors to the canonical AWQ layout.

    Detection works on checkpoint key suffixes, so checkpoints that carry no
    ct keys pass through untouched. Tensors of one linear are staged until the
    mandatory ``weight_packed``/``weight_scale`` pair is complete, then
    converted in one ``convert_shard`` call. Peak staging memory stays at the
    single-module bound documented in ``ct_repack``.

    Per-linear ``weight_shape`` metadata is validated and consumed: the AWQ
    modules have no such parameter, and forwarding it would fail the load.

    A ``weight_zero_point`` that arrives after its module converted must
    carry the symmetric constant; anything else means an asymmetric scheme
    the conversion does not support. Staging leftovers at the end mean a
    corrupt checkpoint and raise — with a locally owned state. Pass a shared
    ``state`` (see ``new_ct_normalize_state``) to keep staging alive across
    calls; the caller then owns validation through ``finalize_ct_weights``.
    Set ``clone_staged=False`` when staged tensors already own their storage
    (e.g. disk safetensors shards) to avoid redundant copies; leave ``None``
    or pass ``True`` for shared-state IPC hot-update buckets that may alias
    reused buffers.
    """
    if state is None:
        state = new_ct_normalize_state()
        owns_state = True
    else:
        owns_state = False
    should_clone = (not owns_state) if clone_staged is None else clone_staged
    staged = state['staged']
    converted = state['converted']
    # Import stays local: this module loads early during engine startup, and
    # the ct path needs the conversion library only.
    from lmdeploy.turbomind import ct_repack

    for name, tensor in iterator:
        suffix = next((s for s in _CT_TO_AWQ_SUFFIX if _has_suffix(name, s)), None)
        if suffix is None:
            if _has_suffix(name, 'weight_shape'):
                prefix = name[:-len('weight_shape')]
                if prefix in converted:
                    # Metadata trailing a converted module must still match
                    # the geometry recorded at conversion time.
                    _validate_weight_shape_expected(prefix, tensor, converted[prefix])
                    continue
                if should_clone:
                    tensor = tensor.clone()
                shard = staged.setdefault(prefix, {})
                packed = shard.get('weight_packed')
                if packed is not None:
                    _validate_weight_shape(prefix, tensor, packed)
                shard['weight_shape'] = tensor
                continue
            yield name, tensor
            continue
        prefix = name[:-len(suffix)]
        if prefix in converted:
            # The module already converted. The symmetric constant zero
            # point carries no extra information, so it may still arrive.
            if suffix == 'weight_zero_point' and ct_repack.is_symmetric_zero_point(tensor):
                continue
            raise ValueError(f'Duplicate compressed-tensors key {name!r} after {prefix} converted.')
        shard = staged.setdefault(prefix, {})
        if suffix in shard:
            # A well-formed checkpoint delivers each quant key once; a
            # repeated key means a corrupt weight index — refuse instead of
            # silently letting the last writer win.
            raise ValueError(f'Duplicate compressed-tensors key {name!r} staged for {prefix!r}.')
        if should_clone:
            tensor = tensor.clone()
        if suffix == 'weight_packed' and 'weight_shape' in shard:
            _validate_weight_shape(prefix, shard['weight_shape'], tensor)
        shard[suffix] = tensor
        if 'weight_packed' not in shard or 'weight_scale' not in shard:
            continue

        shard.pop('weight_shape', None)
        out_shard, _ = ct_repack.convert_shard(shard)
        staged.pop(prefix)
        out_features, words = shard['weight_packed'].shape
        converted[prefix] = (out_features, words * 8)
        for awq_name, awq_tensor in out_shard.items():
            yield f'{prefix}{awq_name}', awq_tensor
    if owns_state and staged:
        raise ValueError('Incomplete compressed-tensors shards for: '
                         f'{sorted(staged)}; check the checkpoint integrity.')


_GPTQ_SUFFIXES = ('qweight', 'scales', 'qzeros')


def new_gptq_normalize_state() -> dict:
    """Create staging state that lets one linear's tensors split across
    streams.

    Pass the returned dict to consecutive ``normalize_gptq_weights`` calls so
    a module whose quant tensors land in different safetensors shards still
    stages together. Finish the sequence with ``finalize_gptq_weights``; a
    state passed this way does NOT flush or validate at the end of a single
    stream.
    """
    return {'staged': {}, 'converted': set(), 'g_idx_runs': {}, 'group_counts': {}}


def _gptq_convert_one(prefix, shard, checkpoint_format='gptq', sym=True, g_idx_run: int | None = None):
    """Decide the layout of one module and emit canonical AWQ tensors."""
    from lmdeploy.turbomind import gptq_repack

    qw, sc = shard['qweight'], shard['scales']
    is_gptq = qw.shape[-1] == sc.shape[-1]
    is_awq = qw.shape[-1] * 8 == sc.shape[-1]
    if not is_gptq and not is_awq:
        raise ValueError(
            f'Cannot classify quant tensors at prefix {prefix!r}: qweight {tuple(qw.shape)} vs scales '
            f'{tuple(sc.shape)}; neither the GPTQ nor the AWQ pack geometry matches.')
    if is_gptq and g_idx_run is not None:
        # The checkpoint shipped its identity group index. A run length that
        # disagrees with the scale-row count would repack with the wrong
        # grouping — the same silent-corruption class as a missing qzeros.
        k = qw.shape[0] * 8
        g = sc.shape[0]
        if k // g_idx_run != g:
            raise ValueError(
                f'{prefix}: g_idx run length {g_idx_run} implies {k // g_idx_run} groups, '
                f'but scales carry {g} rows; the checkpoint grouping is inconsistent.')
    if is_awq:
        for s in _GPTQ_SUFFIXES:
            if s in shard:
                yield f'{prefix}{s}', shard[s]
        return
    out_shard, _ = gptq_repack.convert_shard(shard, checkpoint_format=checkpoint_format, sym=sym)
    for s, t in out_shard.items():
        yield f'{prefix}{s}', t


def _gptq_flush_staged(staged, converted, keep, checkpoint_format='gptq', sym=True,
                       g_idx_runs: dict | None = None):
    """Flush every staged module except ``keep``; raise on strays."""
    for prefix, shard in list(staged.items()):
        if prefix == keep:
            continue
        missing = [key for key in ('qweight', 'scales') if key not in shard]
        if missing:
            raise ValueError(f'Quant shard for {prefix!r} is missing {", ".join(missing)}; '
                             'check the checkpoint integrity.')
        staged.pop(prefix)
        converted.add(prefix)
        run_len = g_idx_runs.pop(prefix, None) if g_idx_runs is not None else None
        yield from _gptq_convert_one(prefix, shard, checkpoint_format, sym, run_len)
    if keep is None and g_idx_runs:
        # End-of-stream/finalize: every recorded run length belongs to a
        # module that converted or cross-checked above. A leftover here
        # points at a module whose quant tensors never shipped — silently
        # dropping it would skip the grouping coherence check entirely.
        orphan = ', '.join(sorted(g_idx_runs))
        raise ValueError(f'g_idx tensors for modules that never shipped quant tensors: {orphan}; '
                         'check the checkpoint integrity.')


def finalize_gptq_weights(state: dict, checkpoint_format: str = 'gptq', sym: bool = True):
    """Flush staged modules once every stream of the state was consumed.

    Mirrors the end-of-stream behavior of a locally owned normalizer:
    modules missing ``qzeros`` flush with the synthesized symmetric pad,
    strays without ``scales`` raise. The flushed tensors must still be
    loaded, so this is a generator; consume it fully — consuming is also
    what triggers the stray validation.
    """
    yield from _gptq_flush_staged(state['staged'], state['converted'], keep=None,
                                  checkpoint_format=checkpoint_format, sym=sym,
                                  g_idx_runs=state.setdefault('g_idx_runs', {}))


def normalize_gptq_weights(iterator,
                           state: dict | None = None,
                           checkpoint_format: str = 'gptq',
                           sym: bool = True):
    """Normalize GPTQ W4A16 tensors to the canonical AWQ layout.

    GPTQ and AWQ checkpoints share the ``qweight``/``scales``/``qzeros``
    suffixes but pack differently: GPTQ packs along K with sequential
    nibbles and a ``zero_point - 1`` offset, AWQ packs along N with the
    ``[0, 4, 1, 5, 2, 6, 3, 7]`` nibble order. The discriminator is the
    qwidth/scales relation, which is decisive for any non-empty layer:
    GPTQ ``qweight.shape[-1] == scales.shape[-1]``, AWQ
    ``qweight.shape[-1] * 8 == scales.shape[-1]``.

    Tensors of one linear are staged until the full triple arrives, then
    GPTQ modules convert in one ``gptq_to_awq`` call; AWQ modules pass
    through in arrival order. A module that never ships ``qzeros`` flushes
    with a synthesized symmetric zero word at the end of the complete
    stream — exporters only drop qzeros for symmetric groups, where the
    AWQ symmetric pad is the exact value. Staging never synthesizes early:
    a module whose tensors straddle shard or bucket boundaries stays staged
    until its components arrive. Peak staging memory stays at the
    interleaving bound of the stream.

    With a locally owned state the stream end flushes and validates.
    Pass a shared ``state`` (see ``new_gptq_normalize_state``) to keep
    staging alive across calls; the caller then flushes the leftovers
    through ``finalize_gptq_weights``.
    """
    if state is None:
        state = new_gptq_normalize_state()
        owns_state = True
    else:
        owns_state = False
    staged = state['staged']
    converted = state['converted']
    g_idx_runs = state.setdefault('g_idx_runs', {})
    group_counts = state.setdefault('group_counts', {})
    from lmdeploy.turbomind import gptq_repack
    from lmdeploy.turbomind.gptq_repack import sequential_g_idx_run_len

    for name, tensor in iterator:
        if name.endswith('g_idx'):
            # AutoGPTQ ships an identity group-index buffer even without
            # act-order; consume it. A reordered mapping is real act-order
            # and cannot be served by the AWQ layout.
            run_len = sequential_g_idx_run_len(tensor)
            if run_len is None:
                raise ValueError(f'{name}: desc_act (act-order) GPTQ checkpoints are not supported; '
                                 're-quantize the checkpoint without desc_act.')
            prefix = name[:-len('g_idx')]
            recorded = group_counts.get(prefix)
            if recorded is not None:
                # The module converted before its g_idx arrived; the staged
                # tensors are already wrong, so fail instead of half-loading.
                # Consume the entry either way: a consistent late g_idx must
                # not linger as an orphan at finalize.
                if recorded[0] // run_len != recorded[1]:
                    raise ValueError(
                        f'{name}: g_idx run length {run_len} implies {recorded[0] // run_len} groups, '
                        f'but scales carry {recorded[1]} rows; the checkpoint grouping is inconsistent.')
            else:
                # The module has not converted yet: keep the run length for
                # the conversion-time cross-check.
                g_idx_runs[prefix] = run_len
            continue
        suffix = next((s for s in _GPTQ_SUFFIXES if name.endswith(s)), None)
        if suffix is None:
            yield name, tensor
            continue
        prefix = name[:-len(suffix)]
        if prefix in converted:
            # The module already converted. A symmetric GPTQ checkpoint
            # stores a constant zero point the synthesized pad already
            # represents: v1 keeps the +1 offset (stored 7 = zero point 8
            # minus one), v2 stores the raw value (8).
            tolerance = 8 if checkpoint_format == 'gptq_v2' else 7
            if suffix == 'qzeros' and bool((gptq_repack.unpack_u4_lsb(tensor) == tolerance).all()):
                continue
            raise ValueError(f'Duplicate quant key {name!r} after {prefix} converted.')
        shard = staged.setdefault(prefix, {})
        if not owns_state:
            # Update buckets deliver views into reused IPC buffers; a module
            # whose scales land in a later bucket would convert from a stale
            # view. The ct normalizer makes the same defensive copy.
            tensor = tensor.clone()
        if suffix in shard:
            raise ValueError(f'Duplicate quant key {name!r} staged for {prefix!r}.')
        shard[suffix] = tensor
        if len(shard) == len(_GPTQ_SUFFIXES):
            staged.pop(prefix)
            converted.add(prefix)
            # Remember the geometry so a later g_idx can be cross-checked.
            # GPTQ packs along K (qweight rows are packed words); AWQ
            # passthrough packs along N, so its qweight row count is the
            # true k. Recording the same formula for both inflated AWQ k
            # eightfold and made a later g_idx fail spuriously.
            is_gptq = shard['qweight'].shape[-1] == shard['scales'].shape[-1]
            k = shard['qweight'].shape[0] * 8 if is_gptq else shard['qweight'].shape[0]
            group_counts[prefix] = (k, shard['scales'].shape[0])
            run_len = g_idx_runs.pop(prefix, None)
            yield from _gptq_convert_one(prefix, shard, checkpoint_format, sym, run_len)
    if owns_state:
        yield from _gptq_flush_staged(staged, converted, keep=None,
                                      checkpoint_format=checkpoint_format, sym=sym,
                                      g_idx_runs=g_idx_runs)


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


def _get_safetensors_weights_iterator(file: str, prefix: str, is_unused=None):
    """Get safeternsors weights iterator."""
    with safe_open(file, framework='pt') as f:
        for name in f.keys():
            if is_unused is not None and is_unused(name):
                continue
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

    def _get_weights_iterator(self, path: str, is_unused=None):
        """Get weights iterator."""
        if self._weight_type == 'safetensors':
            weights_iterator = _get_safetensors_weights_iterator(path, self._prefix, is_unused=is_unused)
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
        normalize_ct: bool = False,
        normalize_quant: bool = False,
        checkpoint_format: str = 'gptq',
        sym: bool = True,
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

        is_unused = getattr(model, 'is_unused_checkpoint_weight', None)
        if is_unused is not None and self._is_sharded and self._weight_type == 'safetensors':
            weight_map = _get_weight_map(self.model_path, 'safetensors')
            used_shards = {weight_map[name] for name in weight_map if not is_unused(name)}
            paths = tuple(f'{self.model_path}/{name}' for name in used_shards)

        paths = sorted(paths)
        if _envs.random_load_weight:
            np.random.shuffle(paths)
        # One staging state per normalizer spans all shard files: a linear's
        # quant tensors may split across shard boundaries.
        ct_state = new_ct_normalize_state()
        gptq_state = new_gptq_normalize_state()
        for path in tqdm(paths, desc='Loading weights from safetensors', disable=disable_tqdm):
            weights_iterator = self._get_weights_iterator(path, is_unused=is_unused)
            if normalize_ct:
                weights_iterator = normalize_ct_weights(weights_iterator, ct_state)
            if normalize_quant:
                weights_iterator = normalize_gptq_weights(weights_iterator, gptq_state, checkpoint_format, sym)
            weights_iterator = self._rename_weights_iterator(weights_iterator, model)
            if len(dummy_prefix) > 0:
                weights_iterator = self._skip_dummy_iterator(weights_iterator, dummy_prefix)
            model.load_weights(weights_iterator)
        if normalize_quant:
            # Strays raise here; flushed leftovers still feed the model
            # through the same rename/dummy pipeline as the shard streams.
            leftover = list(finalize_gptq_weights(gptq_state, checkpoint_format, sym))
            if leftover:
                leftover = self._rename_weights_iterator(iter(leftover), model)
                if len(dummy_prefix) > 0:
                    leftover = self._skip_dummy_iterator(leftover, dummy_prefix)
                model.load_weights(leftover)
            finalize_ct_weights(ct_state)
        load_ext = getattr(model, 'load_external_weights', None)
        if load_ext is not None:
            load_ext(self.model_path, runai_uri=self._runai_uri, device=device, runai_config=runai_config)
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
        load_ext = getattr(model, 'load_external_weights', None)
        if load_ext is not None:
            load_ext(self.model_path, runai_uri=self._runai_uri, device=device, runai_config=runai_config)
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
                       normalize_ct: bool = False,
                       normalize_quant: bool = False,
                       checkpoint_format: str = 'gptq',
                       sym: bool = True):
    """Loading model weights."""
    quant_config = getattr(model, 'quantization_config', None)
    if quant_config is None:
        quant_config = getattr(getattr(model, 'config', None), 'quantization_config', None)
    loader = ModelWeightLoader(checkpoint_path,
                               prefix=prefix,
                               quant_method=(quant_config or {}).get('quant_method'))
    loader.load_model_weights(model,
                              device=device,
                              runai_config=runai_config,
                              normalize_ct=normalize_ct,
                              normalize_quant=normalize_quant,
                              checkpoint_format=checkpoint_format,
                              sym=sym)
    model.eval()
    process_weights_after_loading(model)
