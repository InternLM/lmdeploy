# Copyright (c) OpenMMLab. All rights reserved.

import contextlib
import hashlib
import importlib
import importlib.util
import inspect
import os.path as osp
import re
import sys
from contextvars import ContextVar
from typing import Any

import torch
from transformers.configuration_utils import PretrainedConfig

from lmdeploy.pytorch.model_inputs import BuildModelContext, StepContextManager
from lmdeploy.utils import get_logger

from ..config import ModelConfig
from ..devices import get_device_manager
from .module_map import CUSTOM_MODULE_MAP, DEVICE_SPECIAL_MODULE_MAP, MODULE_MAP, REMOVED_MODEL_MAP

logger = get_logger('lmdeploy')

# Nested model builds (e.g. a multimodal model's language backbone) inherit only the active engine's overrides.
_active_module_map: ContextVar[dict[str, str] | None] = ContextVar('active_module_map', default=None)


def _get_rewrite_qualname(origin_qualname: str, module_map: dict[str, str]) -> str:
    """Get rewrite module from origin module name.

    Args:
        origin_qualname (str): The origin qualname of the module.

    Returns:
        str: The rewrite qualname.
    """
    if origin_qualname in module_map:
        return module_map[origin_qualname]
    for key, value in module_map.items():
        if re.search(key, origin_qualname):
            return value
    return None


def _class_from_qualname(qualname: str) -> Any:
    """Import class with qualname.

    Args:
        qualname (str): Qualname of the class

    Returns:
        Any: class or builder of the class
    """
    last_dot = qualname.rfind('.')
    modname = qualname[:last_dot]
    clsname = qualname[last_dot + 1:]

    # get class at runtime
    mod = importlib.import_module(modname)
    assert mod is not None, f'failed to import module: {modname}'
    cls_type = getattr(mod, clsname)
    return cls_type


def _find_rewrite_module_qualname(model, module_map: dict[str, str]):
    """Find rewrite module."""
    module_name = inspect.getmodule(model).__name__
    class_name = model.__class__.__name__

    def _find_fullname():
        origin_qualname = f'{module_name}.{class_name}'
        rewrite_qualname = _get_rewrite_qualname(origin_qualname, module_map)
        return rewrite_qualname

    def _find_classname():
        origin_qualname = class_name
        rewrite_qualname = _get_rewrite_qualname(origin_qualname, module_map)
        return rewrite_qualname

    def _find_submodulename():
        # name with first module
        mod_name = module_name[module_name.rfind('.') + 1:]
        origin_qualname = f'{mod_name}.{class_name}'
        rewrite_qualname = _get_rewrite_qualname(origin_qualname, module_map)
        return rewrite_qualname

    rewrite_qualname = _find_fullname()
    if rewrite_qualname is None:
        rewrite_qualname = _find_classname()
    if rewrite_qualname is None:
        rewrite_qualname = _find_submodulename()

    origin_qualname = f'{module_name}.{class_name}'
    if rewrite_qualname is not None:
        logger.debug('Find rewrite of module\n'
                     f'{origin_qualname} <=> {rewrite_qualname}')
    return rewrite_qualname


def get_rewrite_cls(model: torch.nn.Module, module_map: dict[str, str] = None):
    """Get rewrite cls."""
    if module_map is None:
        module_map = _get_module_map()
    rewrite_qualname = _find_rewrite_module_qualname(model, module_map=module_map)
    if rewrite_qualname is None:
        return None
    return _class_from_qualname(rewrite_qualname)


def _get_module_map():
    """Get module map."""
    module_map = MODULE_MAP.copy()
    device_type = get_device_manager().current_context().device_type
    if device_type != 'cuda':
        device_map = DEVICE_SPECIAL_MODULE_MAP.get(device_type, dict())
        module_map.update(device_map)
    # add custom module map
    module_map.update(CUSTOM_MODULE_MAP)
    if overrides := _active_module_map.get():
        module_map.update(overrides)
    return module_map


def _load_module_map(path: str) -> dict[str, str]:
    """Import a trusted registration file and qualify classes defined in it."""
    from lmdeploy.pytorch.models.module_map import LMDEPLOY_PYTORCH_MODEL_PATH

    # Different files may define classes with identical names in the same worker.
    suffix = hashlib.sha256(path.encode()).hexdigest()
    name = f'{LMDEPLOY_PYTORCH_MODEL_PATH}._custom_mod_{suffix}'
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load custom module map from {path!r}.')
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        mappings = {}
        for key in ('MODULE_MAP', 'CUSTOM_MODULE_MAP'):
            if hasattr(module, key):
                entries = getattr(module, key)
                if not isinstance(entries, dict):
                    raise TypeError(f'{key} in {path!r} must be a dictionary.')
                mappings.update(entries)
        if not any(hasattr(module, key) for key in ('MODULE_MAP', 'CUSTOM_MODULE_MAP')):
            raise RuntimeError(f'Found no map in "{path}".')
        return {k: v if '.' in v else f'{name}.{v}' for k, v in mappings.items()}
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise


def update_custom_module_map(module_map_path: str):
    """Explicitly register a module map for the entire process."""
    path = osp.abspath(module_map_path)
    folder = osp.dirname(path)
    if folder not in sys.path:
        sys.path.append(folder)
    CUSTOM_MODULE_MAP.update(_load_module_map(path))


@contextlib.contextmanager
def _model_module_map(custom_module_map: str | dict[str, str] | None):
    """Keep engine-specific overrides local to this model build."""
    if custom_module_map is None:
        yield
        return

    folder = None
    try:
        if isinstance(custom_module_map, dict):
            overrides = custom_module_map
            if any(not isinstance(v, str) or '.' not in v for v in overrides.values()):
                raise ValueError('custom_module_map requires fully qualified class names in a dictionary.')
        else:
            path = osp.abspath(custom_module_map)
            if osp.dirname(path) not in sys.path:
                folder = osp.dirname(path)
                sys.path.append(folder)
            overrides = _load_module_map(path)
        token = _active_module_map.set(overrides)
        try:
            yield
        finally:
            _active_module_map.reset(token)
    finally:
        if folder is not None:
            sys.path.remove(folder)


def _raise_if_removed_model(arch: str):
    """Raise a clear error for intentionally removed model families."""
    family = REMOVED_MODEL_MAP.get(arch)
    if family is None:
        return
    raise RuntimeError(f'{family} ({arch}) support has been removed from LMDeploy. '
                       'Please use an older LMDeploy release or migrate to a newer supported model family.')


def _get_model_class(config, module_map):
    """Get model class."""
    auto_map = getattr(config, 'auto_map', dict())
    if 'AutoModelForCausalLM' in auto_map:
        mapname = auto_map['AutoModelForCausalLM']
        if '.' in mapname:
            mapname = mapname.split('.')[-1]
        _raise_if_removed_model(mapname)
        if mapname in module_map:
            qualname = module_map[mapname]
            module_cls = _class_from_qualname(qualname)
            return module_cls
        raise RuntimeError(f'Can not found rewrite for auto_map: {mapname}')

    architectures = getattr(config, 'architectures', [])

    if architectures is None:
        # only for deepseek-vl2, which has different config formats
        # https://huggingface.co/deepseek-ai/deepseek-vl2/blob/main/config.json
        assert getattr(config.language_config, 'architectures', []) is not None
        qualname = module_map['DeepseekVLV2ForCausalLM']
        module_cls = _class_from_qualname(qualname)
        return module_cls

    for arch in architectures:
        _raise_if_removed_model(arch)
        if arch in module_map:
            qualname = module_map[arch]
            module_cls = _class_from_qualname(qualname)
            return module_cls

    raise RuntimeError(f'Can not found rewrite for architectures: {architectures}')


def build_model_from_hf_config(model_config: PretrainedConfig,
                               dtype: torch.dtype = None,
                               device: torch.device = None,
                               ctx_mgr: StepContextManager = None,
                               build_model_ctx: 'BuildModelContext' = None):
    """Build model from hf config."""
    if ctx_mgr is None:
        ctx_mgr = StepContextManager(build_model_ctx)
    module_map = _get_module_map()
    if device is None:
        device = torch.device('cuda')
    model_cls = _get_model_class(model_config, module_map)
    if getattr(model_config, '_lmdeploy_task', None) == 'intern-decision':
        from .intern_decision import InternDecisionForConditionalGeneration
        from .qwen3_5 import Qwen3_5ForConditionalGeneration

        # Check the resolved class, including auto_map and custom module maps.
        if model_cls is not Qwen3_5ForConditionalGeneration:
            raise ValueError('Intern-Decision FP32 norms require the dense Qwen3.5 model implementation.')
        model_cls = InternDecisionForConditionalGeneration
    # update quant config
    if build_model_ctx is not None and hasattr(model_cls, 'update_quant_config'):
        build_model_ctx.quant_config = model_cls.update_quant_config(build_model_ctx.quant_config)

    with build_model_context(build_model_ctx):
        model = model_cls(model_config, ctx_mgr, dtype=dtype, device=device)
    return model.eval()


@torch.inference_mode()
def build_patched_model(config: ModelConfig, device: torch.device = None, build_model_ctx: 'BuildModelContext' = None):
    """Build patched model."""
    from lmdeploy.pytorch.backends import get_backend

    model_config = config.hf_config
    dtype = config.dtype
    ctx_mgr = StepContextManager(build_model_ctx)
    with _model_module_map(config.custom_module_map), get_backend().model_build_context(ctx_mgr):
        return build_model_from_hf_config(
            model_config,
            dtype=dtype,
            device=device,
            ctx_mgr=ctx_mgr,
            build_model_ctx=build_model_ctx,
        )


@torch.inference_mode()
def add_adapters(model: torch.nn.Module,
                 adapters: dict[str, str],
                 dtype: torch.dtype = torch.float16,
                 device: torch.device = None):
    """Add adapters."""
    target = model.get_model() if hasattr(model, 'get_model') else model
    if hasattr(target, 'validate_adapters'):
        target.validate_adapters(adapters)
    from peft import PeftConfig
    from peft.tuners.lora import LoraConfig
    from transformers.modeling_utils import load_state_dict

    from lmdeploy.pytorch.adapter.adapter import find_all_target, get_ranks_and_scalings, load_lora_weights
    from lmdeploy.pytorch.nn.linear import LoRA
    num_adapters = len(adapters)
    if num_adapters == 0:
        return

    if device is None:
        device = torch.device('cuda')

    # model could be graph runner
    if hasattr(model, 'get_model'):
        model = model.get_model()
    ctx_mgr = model.ctx_mgr

    adapter_names = list(adapters.keys())
    adapter_names = sorted(adapter_names)

    adapter_cfgs = [PeftConfig.from_pretrained(adapters[name]) for name in adapter_names]

    # insert one for no adapter
    adapter_cfgs = [LoraConfig(r=0, target_modules=[])] + adapter_cfgs
    adapter_names = [None] + adapter_names
    adapter_id_map = dict(zip(adapter_names, range(len(adapter_names))))

    # target layer name to add adapter
    target_names = set()
    for cfg in adapter_cfgs:
        target_names = target_names.union(cfg.target_modules)
    target_names = list(target_names)
    target_names = sorted(target_names)

    target_infos = dict()
    for _, target_name in enumerate(target_names):
        # get ranks and scalings
        ranks, scalings = get_ranks_and_scalings(target_name, adapter_cfgs, device=device)
        # split in case target_name has '.' like 'attention.wo'
        # which cannot be used as name of a module
        # and it's not aligned with key in model.packed_modules_mapping
        target_name = target_name.split('.')[-1]
        found_mods, pack_idx = find_all_target(model, target_name)
        sum_rank = ranks.sum().item()

        in_features = 0
        out_features = 0
        colwise = True
        for _, mod in found_mods:
            assert hasattr(mod, 'lora_adapters')
            in_features = mod.in_features
            colwise = mod.colwise
            if pack_idx is None:
                base_slice = slice(0, mod.out_features)
                out_features = mod.out_features
                lora_b_spliter = getattr(mod, 'weight_spliter_lora_b', None)
            else:
                prev_feats = sum(mod.all_out_features[:pack_idx])
                out_features = mod.all_out_features[pack_idx]
                base_slice = slice(prev_feats, prev_feats + out_features)
                lora_b_spliter = None
            lora_a = torch.empty((sum_rank, in_features), dtype=dtype, device=device)
            lora_b = torch.empty((sum_rank, out_features), dtype=dtype, device=device)

            lora = LoRA(
                in_features,
                out_features,
                ranks=ranks,
                scalings=scalings,
                lora_a=lora_a,
                lora_b=lora_b,
                base_slice=base_slice,
                ctx_mgr=ctx_mgr,
                colwise=colwise,
                is_tp=mod.is_tp,
                lora_b_spliter=lora_b_spliter,
            )
            mod.lora_adapters[target_name] = lora

    # fill adapter data
    for name, path in adapters.items():
        adapter_id = adapter_id_map[name]
        checkpoint_path = f'{path}/adapter_model.bin'
        if not osp.exists(checkpoint_path):
            checkpoint_path = f'{path}/adapter_model.safetensors'
        state_dict = load_state_dict(checkpoint_path, map_location=device)

        if hasattr(model, 'load_lora_weights'):
            model.load_lora_weights(state_dict.items(), adapter_id=adapter_id)
        else:
            load_lora_weights(model, state_dict.items(), adapter_id=adapter_id)

    return target_infos


BUILD_MODEL_CTX = BuildModelContext()


@contextlib.contextmanager
def build_model_context(ctx: BuildModelContext):
    """Context manager for building model."""
    global BUILD_MODEL_CTX
    old_ctx = BUILD_MODEL_CTX
    ctx = ctx or old_ctx
    BUILD_MODEL_CTX = ctx
    yield
    BUILD_MODEL_CTX = old_ctx


def get_build_model_context() -> BuildModelContext:
    """Get build model context."""
    global BUILD_MODEL_CTX
    return BUILD_MODEL_CTX


def add_prefix(name: str, prefix: str) -> str:
    """Add prefix to module name."""
    return name if not prefix else f'{prefix}.{name}'
