# Copyright (c) OpenMMLab. All rights reserved.

import itertools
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


def _resolve_cuda_repack_device(device) -> torch.device | None:
    """Return a concrete CUDA device for transient weight repacking, or None."""
    if device is None:
        return None
    dev = torch.device(device)
    if dev.type != 'cuda' or not torch.cuda.is_available():
        return None
    if dev.index is None:
        return torch.device('cuda', torch.cuda.current_device())
    return dev


def _is_unused_weight(name: str, is_unused, rename_func) -> bool:
    """Return True when a checkpoint weight is unused in raw and renamed form."""
    if not is_unused(name):
        return False
    if callable(rename_func):
        return bool(is_unused(rename_func(name)))
    return True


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


def normalize_ct_weights(iterator,
                         state: dict | None = None,
                         clone_staged: bool | None = None,
                         *,
                         symmetric: bool = True):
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
            # The module already converted. For symmetric checkpoints, a
            # trailing constant zero point carries no extra information.
            if symmetric and suffix == 'weight_zero_point' and ct_repack.is_symmetric_zero_point(tensor):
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
        if not symmetric and 'weight_zero_point' not in shard:
            continue

        shard.pop('weight_shape', None)
        packed = shard['weight_packed']
        out_features, words = packed.shape
        repack_dev = state.get('repack_device')
        if repack_dev is not None and packed.device != repack_dev:
            # Repack on the target CUDA device (bit-exact, ~11x faster than CPU
            # on 27B dense checkpoints) and return tensors to their original
            # device so downstream loaders preserve host/device placement.
            orig_dev = packed.device
            dev_shard = None
            try:
                dev_shard = {k: v.to(repack_dev) for k, v in shard.items()}
                out_shard, _ = ct_repack.convert_shard(dev_shard, symmetric=symmetric)
                del dev_shard
                dev_shard = None
                out_shard = {k: v.to(orig_dev) for k, v in out_shard.items()}
            except torch.cuda.OutOfMemoryError:
                del dev_shard
                torch.cuda.empty_cache()
                state['repack_device'] = None
                out_shard, _ = ct_repack.convert_shard(shard, symmetric=symmetric)
        else:
            out_shard, _ = ct_repack.convert_shard(shard, symmetric=symmetric)
        staged.pop(prefix)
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
    return {
        'staged': {},
        'converted': set(),
        'converted_with_qzeros': set(),
        'g_idx_runs': {},
        'group_counts': {},
    }


def _gptq_convert_one(prefix,
                      shard,
                      checkpoint_format='gptq',
                      sym=True,
                      g_idx_run: int | None = None,
                      g_idx_numel: int | None = None):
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
        # The checkpoint shipped its identity group index. A length or run
        # length that disagrees with the packed geometry would repack with the
        # wrong grouping — the same silent-corruption class as a missing qzeros.
        gptq_repack.validate_g_idx_grouping(prefix, g_idx_run, g_idx_numel, qw.shape[0] * 8, sc.shape[0])
    if is_awq:
        for s in _GPTQ_SUFFIXES:
            if s in shard:
                yield f'{prefix}{s}', shard[s]
        return
    out_shard, _ = gptq_repack.convert_shard(shard, checkpoint_format=checkpoint_format, sym=sym)
    for s, t in out_shard.items():
        yield f'{prefix}{s}', t


def _gptq_flush_staged(staged,
                       converted,
                       keep,
                       checkpoint_format='gptq',
                       sym=True,
                       g_idx_runs: dict | None = None,
                       converted_with_qzeros: set | None = None,
                       group_counts: dict | None = None):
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
        if converted_with_qzeros is not None and 'qzeros' in shard:
            converted_with_qzeros.add(prefix)
        if group_counts is not None:
            is_gptq = shard['qweight'].shape[-1] == shard['scales'].shape[-1]
            k = shard['qweight'].shape[0] * 8 if is_gptq else shard['qweight'].shape[0]
            group_counts[prefix] = (k, shard['scales'].shape[0])
        g_idx_entry = g_idx_runs.pop(prefix, None) if g_idx_runs is not None else None
        run_len, g_idx_numel = g_idx_entry if g_idx_entry is not None else (None, None)
        yield from _gptq_convert_one(prefix, shard, checkpoint_format, sym, run_len, g_idx_numel)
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
    yield from _gptq_flush_staged(state['staged'],
                                  state['converted'],
                                  keep=None,
                                  checkpoint_format=checkpoint_format,
                                  sym=sym,
                                  g_idx_runs=state.setdefault('g_idx_runs', {}),
                                  converted_with_qzeros=state.setdefault('converted_with_qzeros', set()),
                                  group_counts=state.setdefault('group_counts', {}))


def normalize_gptq_weights(iterator,
                           state: dict | None = None,
                           checkpoint_format: str = 'gptq',
                           sym: bool = True,
                           clone_staged: bool | None = None,
                           known_qzeros_prefixes: set[str] | frozenset[str] | None = None):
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
    through in arrival order. When ``sym=True`` and ``known_qzeros_prefixes``
    is supplied (for example from a checkpoint ``weight_map``), a module whose
    prefix is absent from that set flushes as soon as ``qweight`` and
    ``scales`` arrive instead of remaining staged until EOF. Otherwise
    staging waits for all three tensors (flushing missing symmetric ``qzeros``
    at end of stream / finalize).

    Set ``clone_staged=False`` when staged tensors already own their storage
    (e.g. disk safetensors shards) to avoid redundant copies; leave ``None``
    or pass ``True`` for shared-state IPC hot-update buckets that may alias
    reused buffers.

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
    should_clone = (not owns_state) if clone_staged is None else clone_staged
    staged = state['staged']
    converted = state['converted']
    converted_with_qzeros = state.setdefault('converted_with_qzeros', set())
    g_idx_runs = state.setdefault('g_idx_runs', {})
    group_counts = state.setdefault('group_counts', {})
    from lmdeploy.turbomind import gptq_repack
    from lmdeploy.turbomind.gptq_repack import sequential_g_idx_run_len

    for name, tensor in iterator:
        if _has_suffix(name, 'g_idx'):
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
                # The module converted before its g_idx arrived; validate both
                # length and grouping against the recorded geometry and consume
                # so a consistent late g_idx does not linger as an orphan.
                gptq_repack.validate_g_idx_grouping(name, run_len, tensor.numel(), recorded[0], recorded[1])
            else:
                # The module has not converted yet: keep (run_len, numel) for
                # the conversion-time cross-check.
                g_idx_runs[prefix] = (run_len, tensor.numel())
            continue
        suffix = next((s for s in _GPTQ_SUFFIXES if _has_suffix(name, s)), None)
        if suffix is None:
            yield name, tensor
            continue
        prefix = name[:-len(suffix)]
        if prefix in converted:
            # Accept a trailing symmetric qzeros only when the module flushed
            # early without one (synthesized symmetric pad): v1 stores 7
            # (zero point 8 minus one), v2 stores 8 directly. Once a qzeros
            # has already been collected for this prefix, reject duplicates.
            tolerance = 8 if checkpoint_format == 'gptq_v2' else 7
            if (suffix == 'qzeros' and prefix not in converted_with_qzeros and sym
                    and bool((gptq_repack.unpack_u4_lsb(tensor) == tolerance).all())):
                converted_with_qzeros.add(prefix)
                continue
            raise ValueError(f'Duplicate quant key {name!r} after {prefix} converted.')
        shard = staged.setdefault(prefix, {})
        if suffix in shard:
            raise ValueError(f'Duplicate quant key {name!r} staged for {prefix!r}.')
        if should_clone:
            # Update buckets deliver views into reused IPC buffers; a module
            # whose scales land in a later bucket would convert from a stale
            # view. The ct normalizer makes the same defensive copy.
            tensor = tensor.clone()
        shard[suffix] = tensor
        expect_qzeros = (not sym or known_qzeros_prefixes is None or prefix in known_qzeros_prefixes)
        ready = (len(shard) == len(_GPTQ_SUFFIXES) if expect_qzeros else ('qweight' in shard and 'scales' in shard))
        if ready:
            staged.pop(prefix)
            converted.add(prefix)
            if 'qzeros' in shard:
                converted_with_qzeros.add(prefix)
            # Remember the geometry so a later g_idx can be cross-checked.
            # GPTQ packs along K (qweight rows are packed words); AWQ
            # passthrough packs along N, so its qweight row count is the
            # true k. Recording the same formula for both inflated AWQ k
            # eightfold and made a later g_idx fail spuriously.
            is_gptq = shard['qweight'].shape[-1] == shard['scales'].shape[-1]
            k = shard['qweight'].shape[0] * 8 if is_gptq else shard['qweight'].shape[0]
            group_counts[prefix] = (k, shard['scales'].shape[0])
            g_idx_entry = g_idx_runs.pop(prefix, None)
            run_len, g_idx_numel = g_idx_entry if g_idx_entry is not None else (None, None)
            yield from _gptq_convert_one(prefix, shard, checkpoint_format, sym, run_len, g_idx_numel)
    if owns_state:
        yield from _gptq_flush_staged(staged,
                                      converted,
                                      keep=None,
                                      checkpoint_format=checkpoint_format,
                                      sym=sym,
                                      g_idx_runs=g_idx_runs,
                                      converted_with_qzeros=converted_with_qzeros,
                                      group_counts=group_counts)


def _index_shards_present(model_path: str, index_name: str) -> bool:
    """Return True when an index file maps a non-empty set of existing shards."""
    index_path = osp.join(model_path, index_name)
    try:
        with open(index_path, encoding='utf-8') as f:
            weight_map = json.load(f).get('weight_map')
    except (OSError, ValueError, TypeError, AttributeError):
        return False
    if not isinstance(weight_map, dict) or not weight_map:
        return False
    return all(isinstance(fname, str) and osp.isfile(osp.join(model_path, fname)) for fname in set(weight_map.values()))


def _get_weight_type(model_path: str, use_safetensors: bool = None):
    """Get weight type, preferring valid shard index files over single files.

    Some checkpoints (e.g. ``RedHatAI/Qwen3.8-27B-INT4``) ship both
    ``model.safetensors`` and a companion shard such as
    ``model_mtp.safetensors`` listed together in
    ``model.safetensors.index.json``. Checking the index first matches
    ``sleep_utils`` and the Run:ai streaming path so companion shards are not
    silently ignored. When both a single file and an index exist, a stale index
    referencing missing shards falls back to the single file.
    """
    weight_type = None
    is_sharded = False
    has_safe_file = use_safetensors is not False and osp.isfile(osp.join(model_path, SAFE_WEIGHTS_NAME))
    has_safe_index = use_safetensors is not False and osp.isfile(osp.join(model_path, SAFE_WEIGHTS_INDEX_NAME))
    has_pt_file = osp.isfile(osp.join(model_path, WEIGHTS_NAME))
    has_pt_index = osp.isfile(osp.join(model_path, WEIGHTS_INDEX_NAME))
    if has_safe_index and (not has_safe_file or _index_shards_present(model_path, SAFE_WEIGHTS_INDEX_NAME)):
        # Load from a sharded safetensors checkpoint
        weight_type = 'safetensors'
        is_sharded = True
    elif has_safe_file:
        # Load from a safetensors checkpoint
        weight_type = 'safetensors'
    elif has_pt_index and (not has_pt_file or _index_shards_present(model_path, WEIGHTS_INDEX_NAME)):
        # Load from a sharded PyTorch checkpoint
        weight_type = 'pytorch'
        is_sharded = True
    elif has_pt_file:
        # Load from a PyTorch checkpoint
        weight_type = 'pytorch'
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
            self._weight_map = None
            self._shard_paths = ()
            return
        weight_type, is_sharded = _get_weight_type(model_path)

        self._weight_type = weight_type
        self._is_sharded = is_sharded
        self._prefix = prefix
        if is_sharded:
            self._weight_map = _get_weight_map(model_path, weight_type)
            self._shard_paths = tuple(f'{model_path}/{path}' for path in set(self._weight_map.values()))
        else:
            self._weight_map = None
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

    def _get_qzeros_prefixes(self, paths) -> frozenset[str] | None:
        """Return module prefixes known to ship a ``qzeros`` tensor, or None."""
        prefix = self._prefix or ''
        weight_map = getattr(self, '_weight_map', None)
        if weight_map is not None:
            keys = weight_map.keys()
        elif self._weight_type == 'safetensors' and len(paths) == 1 and osp.isfile(paths[0]):
            with safe_open(paths[0], framework='pt') as f:
                keys = list(f.keys())
        else:
            return None
        return frozenset(
            f'{prefix}{name}'[:-len('qzeros')]
            for name in keys
            if _has_suffix(f'{prefix}{name}', 'qzeros')
        )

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
        """Load model weights implementation.

        ``normalize_ct`` activates compressed-tensors W4A16 normalization
        exclusively (so CT-g128 AWQ outputs are not staged a second time
        through ``normalize_gptq_weights`` even when callers also pass
        ``normalize_quant=True``). ``normalize_quant`` without
        ``normalize_ct`` activates GPTQ normalization.
        """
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
        is_unused = getattr(model, 'is_unused_checkpoint_weight', None)
        rename_func = getattr(model, 'rename_weight', None)
        weight_map = getattr(self, '_weight_map', None)
        if callable(is_unused) and weight_map is not None:
            # Mirror _load_runai_weights: skip entire shards that only hold
            # unused weights (e.g. target-model layers when loading a bundled
            # MTP draft from the same checkpoint).
            key_prefix = getattr(self, '_prefix', None) or ''
            model_root = getattr(self, 'model_path', None)
            needed_files = {
                fname
                for key, fname in weight_map.items()
                if not _is_unused_weight(f'{key_prefix}{key}', is_unused, rename_func)
            }
            if needed_files:
                needed_paths = {f'{model_root}/{fname}' if model_root is not None else fname for fname in needed_files}
                filtered_paths = [p for p in paths if p in needed_paths]
                if filtered_paths:
                    paths = filtered_paths
        if _envs.random_load_weight:
            np.random.shuffle(paths)
        # Dispatch strictly to one normalizer: CT-g128 emits canonical AWQ and
        # must not pass through normalize_gptq_weights for a second stage.
        run_ct = bool(normalize_ct)
        run_gptq = bool(normalize_quant) and not run_ct
        # One staging state spans all shard files: a linear's quant tensors may
        # split across shard boundaries. Disk shards own their tensor storages,
        # so clone_staged=False avoids copying every staged tensor.
        ct_state = new_ct_normalize_state() if run_ct else None
        if ct_state is not None:
            repack_dev = _resolve_cuda_repack_device(device)
            if repack_dev is not None:
                # Attach via state rather than a new kwarg so narrow
                # ``normalize_ct_weights`` test doubles keep matching.
                ct_state['repack_device'] = repack_dev
        gptq_state = new_gptq_normalize_state() if run_gptq else None
        known_qzeros_prefixes = self._get_qzeros_prefixes(paths) if (run_gptq and sym) else None
        named_params_fn = getattr(model, 'named_parameters', None) if run_ct else None
        named_buffers_fn = getattr(model, 'named_buffers', None) if run_ct else None
        if callable(named_params_fn) or callable(named_buffers_fn):
            ct_declared_names = set()
            if callable(named_params_fn):
                ct_declared_names.update(n for n, _ in named_params_fn())
            if callable(named_buffers_fn):
                ct_declared_names.update(n for n, _ in named_buffers_fn())
        else:
            ct_declared_names = None
        skipped_kv_scales = 0

        def _skip_unused_ct_kv_scales(iterator):
            nonlocal skipped_kv_scales
            for name, tensor in iterator:
                if (name.endswith(('.k_scale', '.v_scale')) and isinstance(tensor, torch.Tensor)
                        and tensor.numel() == 1 and name not in ct_declared_names):
                    skipped_kv_scales += 1
                    continue
                yield name, tensor
        for path in tqdm(paths, desc='Loading weights from safetensors', disable=disable_tqdm):
            weights_iterator = self._get_weights_iterator(path)
            if callable(is_unused):
                weights_iterator = ((name, tensor) for name, tensor in weights_iterator
                                    if not _is_unused_weight(name, is_unused, rename_func))
            if run_ct:
                # Omit the ``symmetric`` kwarg on the default symmetric path so
                # narrow ``normalize_ct_weights`` test doubles keep matching.
                if sym:
                    weights_iterator = normalize_ct_weights(weights_iterator, ct_state, clone_staged=False)
                else:
                    weights_iterator = normalize_ct_weights(weights_iterator,
                                                            ct_state,
                                                            clone_staged=False,
                                                            symmetric=False)
            elif run_gptq:
                weights_iterator = normalize_gptq_weights(
                    weights_iterator,
                    gptq_state,
                    checkpoint_format,
                    sym,
                    clone_staged=False,
                    known_qzeros_prefixes=known_qzeros_prefixes)
            weights_iterator = self._rename_weights_iterator(weights_iterator, model)
            if ct_declared_names is not None:
                weights_iterator = _skip_unused_ct_kv_scales(weights_iterator)
            if len(dummy_prefix) > 0:
                weights_iterator = self._skip_dummy_iterator(weights_iterator, dummy_prefix)
            model.load_weights(weights_iterator)
        if run_gptq:
            # Strays and orphan g_idx raise while consuming; stream leftovers
            # directly through the rename/dummy pipeline without materializing
            # the full model into a list.
            leftover = finalize_gptq_weights(gptq_state, checkpoint_format, sym)
            first = next(leftover, None)
            if first is not None:
                leftover = itertools.chain((first, ), leftover)
                leftover = self._rename_weights_iterator(leftover, model)
                if len(dummy_prefix) > 0:
                    leftover = self._skip_dummy_iterator(leftover, dummy_prefix)
                model.load_weights(leftover)
        if run_ct:
            finalize_ct_weights(ct_state)
            if skipped_kv_scales > 0 and rank == 0:
                logger.warning(
                    'Ignored %d compressed-tensors scalar KV-cache scale tensor(s) '
                    '(k_scale/v_scale) not declared as model parameters; PyTorch Engine '
                    'keeps KV cache unquantized by default and uses fixed 1.0 scales when '
                    'FP8 KV cache is enabled.', skipped_kv_scales)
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
                       runai_config: dict | None = None,
                       normalize_ct: bool = False,
                       normalize_quant: bool = False,
                       checkpoint_format: str = 'gptq',
                       sym: bool = True):
    """Loading model weights."""
    loader = ModelWeightLoader(checkpoint_path, prefix=prefix)
    loader.load_model_weights(model,
                              device=device,
                              runai_config=runai_config,
                              normalize_ct=normalize_ct,
                              normalize_quant=normalize_quant,
                              checkpoint_format=checkpoint_format,
                              sym=sym)
    model.eval()
    process_weights_after_loading(model)
