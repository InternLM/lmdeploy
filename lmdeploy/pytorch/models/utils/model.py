# Copyright (c) OpenMMLab. All rights reserved.
import functools
import re
from collections.abc import Iterable

import torch

from lmdeploy.pytorch.config import QuantizationConfig
from lmdeploy.pytorch.distributed import get_dist_manager
from lmdeploy.pytorch.engine.input_process import BaseModelInputProcessor
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta, StepContext
from lmdeploy.pytorch.models.patch import get_build_model_context
from lmdeploy.pytorch.multimodal.data_type import MultiModalData
from lmdeploy.pytorch.nn.embedding import ParallelEmbedding
from lmdeploy.pytorch.nn.linear import build_rowwise_linear
from lmdeploy.vl.constants import Modality


def add_language_root_rules(quant_config: QuantizationConfig, root: str,
                            replacement: str = '') -> QuantizationConfig:
    r"""Append re-rooted spellings of every ignore rule.

    Wrapper checkpoints (InternVL / LLaVA / Gemma3-VL / ...) prefix the text
    tower with a root such as `language_model.` while the inner language
    model dispatches on its own bare prefix (`model.layers.*`), so rules
    written in checkpoint spelling can never match. Each rule that starts
    with ``root`` is re-registered as ``replacement + rule[len(root):]``
    (bare stripping when ``replacement`` is empty), so both spellings are
    known and the inner builder's spelling always matches. A `re:` rule
    body may also spell the root as a non-capturing group wrapping exactly
    it (`(?:language_model\.)`); that equivalent spelling reroots too.
    """
    if quant_config is None:
        return quant_config
    ignored = getattr(quant_config, 'ignored_layers', None)
    if not ignored:
        return quant_config
    stripped = []
    escaped_root = re.escape(root)
    escaped_replacement = re.escape(replacement)
    # Equivalent spellings of the root prefix inside a `re:` rule body: the
    # bare or escaped root, or a non-capturing group wrapping exactly that
    # root (`(?:language_model\.)`). Classifying by a literal startswith
    # missed the group spelling, so no rerooted variant was registered and
    # the rerooted modules fell to the AWQ route (review of #5215).
    root_prefix = re.compile(
        rf'(?:\(\?:{re.escape(escaped_root)}\)'
        rf'|\(\?:{re.escape(root)}\)'
        rf'|{re.escape(escaped_root)}'
        rf'|{re.escape(root)})')
    for rule in ignored:
        if rule.startswith('re:'):
            body = rule[3:]
            anchor = '^' if body.startswith('^') else ''
            if anchor:
                body = body[1:]
            m = root_prefix.match(body)
            if m is None:
                continue
            suffix = body[m.end():]
            if suffix.startswith('?'):
                # `(?:root)?` already matches both spellings: no variant.
                continue
            if not (escaped_replacement or suffix):
                continue
            stripped.append(f're:{anchor}{escaped_replacement}{suffix}')
            continue
        elif rule.startswith(root):
            rerooted = replacement + rule[len(root):]
            if rerooted:
                stripped.append(rerooted)
    quant_config.ignored_layers = list(dict.fromkeys(ignored + stripped))
    return quant_config


class BaseModelMetaProcessor:
    """Model meta processor base class."""

    def update_inputs(self, inputs: ModelInputs, device: torch.device) -> ModelInputs:
        """Update model inputs."""
        return inputs

    def update_delta(self, inputs: ModelInputs, delta: ModelInputsDelta) -> ModelInputs:
        """Update model inputs for delta."""
        return inputs

    def merge(self, inputs: ModelInputs, other: ModelInputs) -> ModelInputs:
        """Merge model inputs with deltas."""
        return inputs


class DeployModelMixin:

    def forward(self, *args, **kwargs):
        """Forward of model."""
        raise NotImplementedError('Not Implemented')

    def prepare_inputs_for_generation(
        self,
        past_key_values: list[list[torch.Tensor]],
        inputs_embeds: torch.Tensor | None = None,
        context: StepContext = None,
    ):
        """Prepare input."""
        raise NotImplementedError('Not Implemented')

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        """Load weights."""
        raise NotImplementedError('Not Implemented')

    def get_logits(self, hidden_states: torch.Tensor):
        """Compute logits of the model output."""
        return hidden_states

    @classmethod
    def rename_weight(cls, name: str) -> str:
        """Rename weight."""
        return name

    def update_weights(self):
        """Update weights."""
        pass

    def update_model_metas(self,
                           past_key_values: list[list[torch.Tensor]],
                           inputs_embeds: torch.Tensor | None = None,
                           context: StepContext = None):
        """Update model meta."""
        return None

    def get_input_processor(self) -> BaseModelInputProcessor:
        """Get input processor."""
        return None

    def get_modelmeta_processor(self) -> BaseModelMetaProcessor:
        """Get model meta preprocessor."""
        return BaseModelMetaProcessor()

    @classmethod
    def update_quant_config(cls, quant_config: QuantizationConfig):
        """Update quant config."""
        if quant_config is None:
            return
        if quant_config.quant_method == 'compressed-tensors':
            # CT ignore rules are evaluated against canonical checkpoint FQNs.
            # Treating `re:` rules as literal weight names would corrupt them.
            return quant_config
        if getattr(quant_config, 'ignored_layers', None) is None:
            return quant_config
        original_ignored = list(quant_config.ignored_layers)
        ignored_layers = [cls.rename_weight(name) for name in original_ignored]

        if quant_config.quant_method == 'gptq':
            # GPTQ matches exact/ancestor prefixes and builders already resolve
            # fused projections per source (rejecting partial exclusion). Keep
            # both checkpoint and renamed spellings without densifying a whole
            # fused projection or routed-expert stack from a single rule.
            quant_config.ignored_layers = list(dict.fromkeys(original_ignored + ignored_layers))
            return quant_config

        added_ignore_layers = set()

        # The densify arms must run over both spellings. A re-rooting wrapper
        # (rename_weight maps `model.language_model.*` -> `model.*`) keeps the
        # checkpoint spelling alive in the config while the builder resolves
        # fused sources on the module spelling: densifying only one side
        # leaves the other half-excluded and the fused build dies on the
        # mixed excluded/quantized branch.
        for layer_name in list(dict.fromkeys(original_ignored + ignored_layers)):
            if '.q_proj' in layer_name:
                added_ignore_layers.add(layer_name.replace(
                    '.q_proj',
                    '.qkv_proj',
                ))
            elif '.gate_proj' in layer_name or '.up_proj' in layer_name:
                if '.experts' in layer_name:
                    added_ignore_layers.add(layer_name.split('.experts', 1)[0] + '.experts')
                else:
                    proj = '.gate_proj' if '.gate_proj' in layer_name else '.up_proj'
                    added_ignore_layers.add(layer_name.replace(proj, '.gate_up_proj'))
            elif '.down_proj' in layer_name:
                if '.experts' in layer_name:
                    added_ignore_layers.add(layer_name.split('.experts', 1)[0] + '.experts')
                else:
                    added_ignore_layers.add(layer_name)
            elif '.experts' in layer_name and layer_name.rsplit('.', 1)[-1] in ('w1', 'w2', 'w3'):
                # Mixtral/PhiMoE expert projections are spelled w1/w2/w3;
                # densify the whole experts group like the gate/down arms.
                added_ignore_layers.add(layer_name.split('.experts', 1)[0] + '.experts')

        added_ignore_layers = list(added_ignore_layers)

        ignored_layers.extend(added_ignore_layers)
        # Builders receive canonical checkpoint prefixes, while this hook maps
        # the same rules into the module namespace. Keep both spellings so an
        # exclusion cannot silently stop matching after rename_weight.
        quant_config.ignored_layers = list(dict.fromkeys(original_ignored + ignored_layers))

        return quant_config


class DeployModelMixinV1(DeployModelMixin):

    def get_logits(self, hidden_states: torch.Tensor):
        """Compute logits of the model output."""
        head_dtype = self.lm_head.weight.dtype
        if hidden_states.dtype != head_dtype:
            hidden_states = hidden_states.to(dtype=head_dtype)
        hidden_states = self.lm_head(hidden_states)
        return hidden_states

    def get_input_embeddings(self):
        """Get embeds."""
        raise NotImplementedError('Not Implemented')

    def update_weights(self):
        """Update weights."""
        if getattr(self.config, 'tie_word_embeddings', False):
            self.lm_head.weight = self.get_input_embeddings().weight

    def build_lm_head(self,
                      hidden_size: int,
                      vocab_size: int,
                      bias: bool = False,
                      dtype: torch.dtype | None = None,
                      device: torch.device | None = None,
                      **kwargs):
        """Build LM Head."""
        bm_ctx = get_build_model_context()
        head_dtype = torch.float32 if bm_ctx.fp32_lm_head else dtype
        lm_head = build_rowwise_linear(
            hidden_size,
            vocab_size,
            bias,
            dtype=head_dtype,
            device=device,
            **kwargs,
        )
        return lm_head

    def get_multimodal_mask(self, input_ids: torch.Tensor, mm_inputs: list[MultiModalData]) -> torch.Tensor:
        """Get position masks for multimodal tokens."""
        image_token_id = next((m.meta.get('image_token_id') for m in mm_inputs if m.modality == Modality.IMAGE), None)
        video_token_id = next((m.meta.get('video_token_id') for m in mm_inputs if m.modality == Modality.VIDEO), None)
        audio_token_id = next((m.meta.get('audio_token_id') for m in mm_inputs if m.modality == Modality.AUDIO), None)
        ts_token_id = next((m.meta.get('ts_token_id') for m in mm_inputs if m.modality == Modality.TIME_SERIES), None)

        image_mask, video_mask, audio_mask, ts_mask = None, None, None, None
        if image_token_id is not None:
            image_mask = (input_ids == image_token_id)
        if video_token_id is not None:
            video_mask = (input_ids == video_token_id)
        if audio_token_id is not None:
            audio_mask = (input_ids == audio_token_id)
        if ts_token_id is not None:
            ts_mask = (input_ids == ts_token_id)

        masks = [m for m in (image_mask, video_mask, audio_mask, ts_mask) if m is not None]
        multimodal_mask = None if not masks else torch.stack(masks, dim=0).any(dim=0)

        return multimodal_mask

def vlm_model(vlm_cls):
    if not issubclass(vlm_cls, torch.nn.Module):
        raise ValueError('Only subclasses of nn.Module can be decorated with @vlm_model.')

    @functools.wraps(vlm_cls)
    def wrapper(*args, **kwargs):
        bm_ctx = get_build_model_context()
        language_model_only = bm_ctx.language_model_only
        if language_model_only:
            mod = torch.nn.Identity()
            mod._is_dummy_mod = True
            return mod
        else:
            return vlm_cls(*args, **kwargs)

    return wrapper


def validate_dcp_joint_expert_reduction(block_name: str) -> None:
    """Check DCP before jointly reducing routed and shared expert outputs."""
    dist_config = get_dist_manager().current_config()
    if dist_config.dcp > 1 and dist_config.moe_tp != dist_config.attn_tp:
        raise ValueError(f'{block_name} requires matching attention and routed-expert TP widths with DCP '
                         f'(attn_tp={dist_config.attn_tp}, moe_tp={dist_config.moe_tp}) '
                         'to avoid summing the routed output more than once.')


def build_embedding(vocab_size: int,
                    hidden_size: int,
                    padding_idx: int,
                    dtype: torch.dtype = None,
                    device: torch.device = None,
                    is_tp: bool = False,
                    **kwargs):
    """Build embedding."""
    bm_ctx = get_build_model_context()

    # run with fp32 only when share weights with lm_head
    force_dtype = None
    if bm_ctx.fp32_lm_head and bm_ctx.tie_word_embeddings:
        force_dtype = torch.float32

    return ParallelEmbedding(
        vocab_size,
        hidden_size,
        padding_idx,
        dtype=dtype,
        device=device,
        is_tp=is_tp,
        force_dtype=force_dtype,
        **kwargs,
    )
