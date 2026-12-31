# Copyright (c) OpenMMLab. All rights reserved.

from contextlib import contextmanager

import torch

from ..config import BackendConfig, CacheConfig, MiscConfig, ModelConfig, SpecDecodeConfig
from ..distributed import DistContext
from ..engine.logits_process import SamplingInputs
from ..model_inputs import ModelInputs, SpecModelBuildContext
from ..strategies.base.model_agent import ExtraInputs, ModelAgentStrategy
from ..strategies.base.model_inputs import ModelInputsStrategy


def _build_draft_dist_ctx(dist_ctx: DistContext, specdecode_config: SpecDecodeConfig) -> DistContext:
    """Build draft dist context."""
    if specdecode_config is None:
        return None

    draft_dist_config = specdecode_config.dist_config
    draft_dist_config.communication_backend = dist_ctx.dist_config.communication_backend
    if specdecode_config.method in ('qwen3_5_mtp', 'hy3_mtp') or draft_dist_config == dist_ctx.dist_config:
        return dist_ctx

    if dist_ctx.communicator_builder is None:
        return DistContext.build(rank=dist_ctx.rank, dist_config=draft_dist_config)
    return DistContext.build(
        rank=dist_ctx.rank,
        dist_config=draft_dist_config,
        communicator_builder=dist_ctx.communicator_builder,
    )


class BaseSpecModelAgent:
    """Speculative model agent."""

    packed_verification = None

    def __init__(
        self,
        specdecode_config: SpecDecodeConfig,
        backend_config: BackendConfig,
        inputs_strategy: ModelInputsStrategy,
        agent_strategy: ModelAgentStrategy,
        misc_config: MiscConfig,
        dist_ctx: DistContext,
        device: str = 'cuda',
    ):
        self.packed_verification = None
        self._enabled = specdecode_config is not None
        self.specdecode_config = specdecode_config
        self.num_spec_tokens = specdecode_config.num_speculative_tokens if specdecode_config is not None else 0
        self.backend_config = backend_config
        self.dist_ctx = dist_ctx
        self.rank = dist_ctx.rank
        self.draft_dist_ctx = _build_draft_dist_ctx(dist_ctx, specdecode_config)
        self.device = device
        self.cache_engine = None
        self.block_cache_plan = None
        self.state_cache_engine = None
        self.adaptive_verification = None
        self.inputs_strategy = inputs_strategy
        self.agent_strategy = agent_strategy
        self.misc_config = misc_config
        self.proposer = None
        self.model_config = specdecode_config.model_config if specdecode_config is not None else None
        self.cache_config = specdecode_config.cache_config if specdecode_config is not None else None
        self.method = specdecode_config.method if specdecode_config is not None else None

    def is_enabled(self):
        return self._enabled

    def get_planned_draft_num_tokens(self, inputs: ModelInputs) -> int:
        """Plan DP draft load before the target forward, using only host
        metadata."""
        count = getattr(inputs, 'num_draft_seqs', None)
        if (count is None and hasattr(inputs, 'draft_batch_size') and hasattr(self, 'num_spec_tokens')
                and (not inputs.is_mixed_batch or inputs.prefill_layout is not None)):
            from .proposers.base import ProposalMethod
            if self.get_proposal_method() != ProposalMethod.DIFFUSION:
                return inputs.input_ids.numel()
            width = getattr(getattr(self, 'proposer', None), 'draft_query_len', None)
            if width is None:
                # Proposer-less TP followers use the same method-specific geometry as the owner.
                config = getattr(self, 'specdecode_config', None)
                policy = getattr(config, self.method, config)
                width = getattr(policy, 'draft_query_len', None) or self.num_spec_tokens + 1
            return max(1, inputs.draft_batch_size()) * width
        # Legacy schedulers may supply an explicit count or a CPU emission mask.
        if getattr(self, 'method', None) != 'dspark':
            return inputs.input_ids.numel()
        if count is None and not getattr(inputs, 'is_mixed_batch', False):
            return inputs.input_ids.numel()

        def host_count(value):
            if isinstance(value, torch.Tensor) and value.device.type != 'cpu':
                raise ValueError('Mixed draft counts must be computed by the host scheduler.')
            return int(value)

        if count is None:
            decode = host_count(inputs.num_decode_seqs)
            final = getattr(inputs, 'num_final_prefill_seqs', None)
            if final is None:
                mask = getattr(inputs, 'seq_emits_token_mask', None)
                if mask is None:
                    mask = getattr(inputs, 'prefill_is_last_chunk', None)
                if mask is None or (isinstance(mask, torch.Tensor) and mask.device.type != 'cpu'):
                    raise ValueError('Mixed draft planning requires a host draft count or host emission mask.')
                final = sum(bool(flag) for flag in mask[decode:])
            count = decode + host_count(final)
        # Even a rank with zero emitting sequences participates in draft EP.
        return max(1, host_count(count)) * self.specdecode_config.dspark.draft_query_len

    def get_proposal_method(self):
        """Return the proposal protocol, including on proposer-less followers.

        Resolve the registered class rather than a rank-local instance so DP participants agree on the metadata schema.
        Disabled spec returns None.
        """
        if self.method is None:
            return None
        from .proposers.base import SPEC_PROPOSERS
        proposer_cls = SPEC_PROPOSERS.get(self.method)
        if proposer_cls is None:
            raise ValueError(f'{self.method} not found in {SPEC_PROPOSERS.module_dict.keys()}')
        return proposer_cls.proposal_method

    @property
    def shares_target_weights(self) -> bool:
        config = getattr(self, 'specdecode_config', None)
        return getattr(getattr(config, 'dspark', None), 'bundled_draft', False) is True

    def allows_frozen_weight_skip(self) -> bool:
        from ..envs import is_v41_mtp_frozen
        return self.shares_target_weights and is_v41_mtp_frozen()

    def on_level2_sleep_prepare(self) -> bool:
        """Return whether to park a detached draft on CPU."""
        return False

    def on_level2_wakeup_restore(self, target_model: torch.nn.Module) -> None:
        """Restore any draft parked by on_level2_sleep_prepare."""

    def on_cache_wakeup(self) -> None:
        """Recreate draft-local scratch after weight restoration."""

    def release_shared_weights(self) -> None:
        """Drop references to any target-owned modules."""

    def sync_shared_target_weights(self, target_model: torch.nn.Module) -> None:
        """Optional rebinding hook for a rank with a target-sharing draft."""

    def split_updated_weights(self, weights: list[tuple[str, torch.Tensor]]):
        """Route HF-named update tensors before model-specific renaming."""
        if not self.is_enabled():
            return weights, []

        method = self.method
        draft_names = ()
        bundled_dspark = (method == 'dspark' and self.specdecode_config.dspark is not None
                          and self.specdecode_config.dspark.bundled_draft)
        if method == 'qwen3_5_mtp' or bundled_dspark:
            draft_prefixes = ('mtp.', )
        elif method == 'deepseek_mtp':
            # DeepSeek/GLM store physical MTP layers after the main stack, not
            # under mtp.*. Use the language config: ModelConfig.num_layers is
            # only the number of draft layers. This config also exists on
            # follower ranks that have no local proposer/model.
            config = getattr(self.model_config, 'llm_config', None)
            if config is None:
                config = self.model_config.hf_config
            draft_names = getattr(self.model_config, 'draft_weight_names', ())
            start = config.num_hidden_layers
            count = getattr(config, 'num_nextn_predict_layers', 1)
            # GLM-5.3 checkpoints wrap the language model in a multimodal model.
            draft_prefixes = tuple(f'{prefix}{idx}.'
                                   for prefix in ('model.layers.', 'model.language_model.layers.')
                                   for idx in range(start, start + count))
        else:
            return weights, []

        main, draft = [], []
        for name, weight in weights:
            destination = draft if name in draft_names or name.startswith(draft_prefixes) else main
            destination.append((name, weight))
        return main, draft

    def build_model_context(self) -> SpecModelBuildContext:
        """Build speculative metadata consumed during model construction."""
        config = self.specdecode_config
        if config is None:
            return SpecModelBuildContext()
        target_layer_ids = config.target_layer_ids or ()
        mask_token_id = config.mask_token_id
        return SpecModelBuildContext(
            target_aux_hidden_state_layers=tuple(target_layer_ids),
            speculative_mask_token_id=mask_token_id,
        )

    def set_cache_config(self, cache_config: CacheConfig):
        """Set all cache config."""
        pass

    def set_model_config(self, model_config: ModelConfig):
        """Set model config."""
        pass

    def build_model(self, empty_init: bool, target_model=None, build_model_ctx=None):
        """Build draft model."""
        pass

    def build_graph_runner(self):
        """Build graph runner."""
        pass

    def build_cache_engine(self, cache_stream: torch.cuda.Stream):
        """Build cache engine."""
        pass

    def build_cache_plan(self, cache_config: CacheConfig | None) -> int:
        """Build this rank's draft cache plan and return logical-block
        bytes."""
        self.block_cache_plan = None
        return 0

    async def async_model_forward(self,
                                model_inputs: ModelInputs,
                                extra_inputs: ExtraInputs,
                                sampling_inputs: SamplingInputs):
        """Draft model forward."""
        return extra_inputs

    async def async_sampling_logits(self, model_inputs: 'ModelInputs', extra_inputs: ExtraInputs,
                                    sampling_inputs: SamplingInputs):
        """Sample target logits and run rejection sampling."""
        pass

    def warmup(self, max_batches: int, target_model_config: ModelConfig, plan=None):
        """warmup."""
        pass

    def reset_graph_runner(self):
        'reset graph runner'
        pass

    def reset_runtime_state(self):
        """Discard request-local runtime state after sleep cancels sessions."""
        pass

    def update_main_model_outputs(self, output: dict[str, torch.Tensor],
                                  model_inputs: ModelInputs):
        """Update outputs of main model."""
        if not self.is_enabled():
            hidden_states = output.pop('hidden_states')
            return hidden_states, output

        hidden_states = output['hidden_states']

        is_decoding = model_inputs.is_decoding

        if getattr(model_inputs, 'is_mixed_batch', False):
            hidden_states = hidden_states.index_select(1, model_inputs.logits_indices)
        elif not is_decoding:
            logits_indices = model_inputs.seq_length.cumsum(0) - 1
            hidden_states = hidden_states[:, logits_indices]
        aux = output.pop('aux_hidden_states', None)
        layers = self.specdecode_config.target_layer_ids
        if layers:
            expected = (*model_inputs.input_ids.shape, len(layers) * hidden_states.size(-1))
            if aux is None or aux.shape != expected:
                actual = None if aux is None else tuple(aux.shape)
                raise RuntimeError(f'{self.method} expected aux_hidden_states of shape {expected}, got {actual}.')
        if aux is not None:
            output['hidden_states'] = aux
        return hidden_states, output

    def get_model(self):
        """Get model."""
        return None

    def get_padding_batch_size(self, num_tokens: int):
        """Get padding batch size."""
        padding_batch_size = num_tokens // (self.num_spec_tokens + 1) if self.is_enabled() else num_tokens
        return padding_batch_size

    @contextmanager
    def post_broadcast(self, extra_inputs: ExtraInputs, dist_ctx, need_broadcast: bool):
        """Post broadcast."""
        enable = need_broadcast and self.is_enabled()
        if not enable:
            yield
            return

        with self.agent_strategy.post_broadcast(extra_inputs, dist_ctx) as handle:
            yield handle
