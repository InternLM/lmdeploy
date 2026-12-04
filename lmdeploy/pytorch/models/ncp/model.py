# Copyright (c) OpenMMLab. All rights reserved.
from collections.abc import Iterable
from itertools import accumulate

import torch
from torch import nn

from lmdeploy.pytorch.backends.concept_state import ConceptState
from lmdeploy.pytorch.backends.gated_delta_chunk import GatedDeltaDecodeMetadata
from lmdeploy.pytorch.backends.mudd import CrossMuddBuildSpec
from lmdeploy.pytorch.configurations.ncp import validate_ncp_config, validate_ncp_geometry
from lmdeploy.pytorch.distributed import get_dist_manager
from lmdeploy.pytorch.models.patch import get_build_model_context
from lmdeploy.pytorch.models.utils.cudagraph import CudaGraphMixin
from lmdeploy.pytorch.models.utils.model import DeployModelMixin
from lmdeploy.pytorch.nn.concept_state import ConceptStateOperator
from lmdeploy.pytorch.nn.embedding import ParallelEmbedding
from lmdeploy.pytorch.nn.gated_delta import GatedDeltaChunkWorkspace
from lmdeploy.pytorch.nn.mudd import CrossMudd
from lmdeploy.pytorch.weight_loader.model_weight_loader import default_weight_loader, load_weight

from .cache import NCPPrefillChunkPolicy
from .layers import NCPGatedDeltaNet, NCPLayer, NCPNorm, make_linear, make_parameter, refresh_buffer
from .routing import NCPConceptInjection, NCPCrossRoute, NCPRoutes


class NCPStack(nn.Module):
    """Encoder, Predictor or Decoder parameter tree; routes have unique
    owners."""

    def __init__(self, config, stage, source_counts, dtype, device):
        super().__init__()
        self.stage = stage
        self.concept_state = ConceptStateOperator() if stage == 'decoder' else None
        self.block_size = config.self_mudd_block_size
        self.cross_eps = config.cross_mudd_epsilon
        self.cross_operator = CrossMudd(CrossMuddBuildSpec(self.cross_eps))
        depth = getattr(config, f'{stage}_layers')
        offset = dict(encoder=0, predictor=config.encoder_layers,
                      decoder=config.encoder_layers + config.predictor_layers)[stage]
        clock = 'concept' if stage == 'predictor' else 'text'
        self.layers = nn.ModuleList(
            NCPLayer(config, index, dtype, device, layer_id=offset + index, clock=clock) for index in range(depth))
        self.final_norm = NCPNorm(config.hidden_size, config.layernorm_epsilon, 'zero_centered', dtype, device)
        self.cross_route_groups = nn.ModuleList(
            nn.ModuleList(NCPCrossRoute(config, count, dtype, device, stage) for _ in range(depth))
            for count in source_counts)
        self.concept_routes = (nn.ModuleList(NCPConceptInjection(config, dtype, device) for _ in range(depth))
                               if stage == 'decoder' else None)


    def forward(self, rows, self_routes, row_layout, gdn_metadata, mla_metadata, state_caches,
                block_caches, workspace, source_banks=(), aligned_concepts=None, concept_rows=None):
        """Execute one packed stage and retain only its exported depth sources.

        Predictor sources can be compact with a per-text-row index. Learned per-layer scales remain inside each Cross-
        MUDD route.
        """
        if row_layout.stage != self.stage or rows.ndim != 2 or len(rows) != row_layout.num_rows:
            raise ValueError('Stage inputs and row layout differ.')
        if len(self_routes) != len(self.layers) or len(source_banks) != len(self.cross_route_groups):
            raise ValueError('Stage route groups do not match the configured layers/banks.')
        if concept_rows is not None and (self.stage != 'decoder' or concept_rows.shape != (len(rows),)):
            raise ValueError('Concept indices require one entry per Decoder text row.')
        if self.stage == 'decoder' and (
                aligned_concepts is None or aligned_concepts.ndim != 2 or aligned_concepts.size(1) != rows.size(1)
                or (concept_rows is None and aligned_concepts.shape != rows.shape)):
            raise ValueError('Decoder requires a concept aligned to every text position.')
        for i, (bank, group) in enumerate(zip(source_banks, self.cross_route_groups)):
            shape = aligned_concepts.shape if i == 1 and concept_rows is not None else rows.shape
            if len(bank) != group[0].num_sources or any(source.shape != shape for source in bank):
                raise ValueError('Cross-MUDD banks must be aligned to the current stage positions.')
        if not len(rows):
            sources = (rows,) * (1 + len(self.layers) // self.block_size) if self.stage != 'decoder' else ()
            return rows, sources
        decoding = isinstance(gdn_metadata, GatedDeltaDecodeMetadata)
        history = (rows,)
        streams = (rows,) * 4
        # Cross mixing and concept injection consume raw Self streams in later stacks.
        fuse_self = (self.stage == 'encoder' and decoding and len(rows) <= 64
                     and self_routes[0].operator.supports_input_norm(rows))
        input_norm = None
        for index, layer in enumerate(self.layers):
            current = layer(streams, row_layout, gdn_metadata, mla_metadata, state_caches, block_caches, workspace,
                            input_norm is not None)
            route = self_routes[index]
            input_norm = (self.layers[index + 1].decode_input_norm()
                          if fuse_self and index + 1 < len(self.layers) and route.num_sources in (2, 3) else None)
            if input_norm is None:
                streams = route(current, history, decoding=decoding)
            else:
                streams = route(current, history, decoding=decoding, input_norm=input_norm)
            if source_banks:
                reciprocal = self.cross_operator.inverse_rms(current)
                for i, (group, bank) in enumerate(zip(self.cross_route_groups, source_banks)):
                    if i == 1 and concept_rows is not None:
                        streams = group[index](current, bank, streams, reciprocal, decoding=decoding,
                                               source_rows=concept_rows)
                    else:
                        streams = group[index](current, bank, streams, reciprocal, decoding=decoding)
            if self.concept_routes is not None:
                route = self.concept_routes[index]
                if concept_rows is None and hasattr(route, 'inject_into'):
                    if index == len(self.layers) - 1:
                        final_stream, = route.inject_into((streams[3],), aligned_concepts)
                        streams = (*streams[:3], final_stream)
                    else:
                        streams = route.inject_into(streams, aligned_concepts)
                else:
                    delta = route(aligned_concepts)
                    streams = self.concept_state.add_rows(streams, delta, concept_rows)
            if (index + 1) % self.block_size == 0:
                history = (*history, current)
        return self.final_norm(streams[3]), history if self.stage != 'decoder' else ()


class NCPModel(nn.Module):
    """Three independently clocked stages and shared concept parameters."""

    def __init__(self, config, dtype, device):
        super().__init__()
        self.config = config
        # EOS also serves as the tokenizer's padding ID. Do not zero that row
        # when loading a checkpoint: its learned embedding must be retained.
        self.embed_tokens = ParallelEmbedding(config.vocab_size, config.hidden_size, padding_idx=None,
                                              dtype=dtype, device=device, is_tp=False)
        self.encoder = NCPStack(config, 'encoder', (), dtype, device)
        self.predictor = NCPStack(config, 'predictor', (config.encoder_cross_num_sources,), dtype, device)
        self.decoder = NCPStack(config, 'decoder',
                                (config.encoder_cross_num_sources, config.predictor_cross_num_sources), dtype, device)
        self.concept_state = self.decoder.concept_state
        self.mudd = NCPRoutes(config, dtype, device)
        self.prediction_heads = make_linear(config.hidden_size, config.num_codebooks * config.codebook_size,
                                            dtype, device, bias=True)
        self.codebooks = make_parameter((config.num_codebooks, config.codebook_size,
                                         config.hidden_size // config.num_codebooks), dtype, device)
        self.fusion_encoder_norm = NCPNorm(config.hidden_size, config.layernorm_epsilon, 'standard', dtype, device)
        self.fusion_repeated_norm = NCPNorm(config.hidden_size, config.layernorm_epsilon, 'standard', dtype, device)
        self.fusion_alpha = make_parameter((), dtype, device)
        build_ctx = get_build_model_context()
        max_requests = max(1, build_ctx.max_batch_size)
        max_rows = min(NCPPrefillChunkPolicy.max_rows,
                       max(128, max_requests, build_ctx.max_prefill_token_num))
        self.gdn_workspace = GatedDeltaChunkWorkspace(self.encoder.layers[0].attention.gdn.spec,
                                                     max_requests, max_rows, dtype, device)


    def forward(self, hidden, layouts, concept_metadata, gdn_metadata, mla_metadata, state_caches, block_caches,
                stage_graphs=None, checkpoints=()):
        """Advance both clocks once for one bounded, packed execution phase."""
        from .concept import predict_concept
        # Prepare from this forward's bound pages. Capture records preparation so
        # replay uses the updated page table, row order, and lengths of each clock.
        text_mla = self.encoder.layers[3].attention.prepare_compact_plan(mla_metadata[0], block_caches)
        concept_mla = self.predictor.layers[3].attention.prepare_compact_plan(mla_metadata[1], block_caches)
        mla_metadata = (text_mla, concept_mla, text_mla)
        encoder, predictor, decoder = stage_graphs or (self.encoder, self.predictor, self.decoder)
        encoded, encoder_bank = encoder(
            hidden, self.mudd.routes['encoder'], layouts[0], gdn_metadata[0], mla_metadata[0],
            state_caches, block_caches, self.gdn_workspace)
        concept_state = ConceptState(*(state_caches[name] for name in (
            'encoder_pool', 'encoder_bank_pool', 'latest_concept', 'latest_predictor_bank')))
        for checkpoint in checkpoints:
            checkpoint.save_pool(concept_state, encoded, encoder_bank)
        pooled, pooled_bank = self.concept_state.pool(encoded, encoder_bank, concept_state, concept_metadata)
        predicted, predictor_bank = predictor(
            pooled, self.mudd.routes['predictor'], layouts[1], gdn_metadata[1], mla_metadata[1],
            state_caches, block_caches, self.gdn_workspace, (pooled_bank,))
        concepts = predict_concept(predicted, self.prediction_heads, self.codebooks, self.concept_state.project_heads)
        for checkpoint in checkpoints:
            checkpoint.save_latest(concept_state, concepts, predictor_bank)
        aligned, aligned_bank = self.concept_state.align(concepts, predictor_bank, concept_state, concept_metadata)
        concept_rows = concept_metadata.text_to_concept
        delta = self.fusion_alpha * self.fusion_repeated_norm(aligned)
        decoder_input, = self.concept_state.add_rows((self.fusion_encoder_norm(encoded),), delta, concept_rows)
        decoded, _ = decoder(
            decoder_input, self.mudd.routes['decoder'], layouts[2], gdn_metadata[2], mla_metadata[2],
            state_caches, block_caches, self.gdn_workspace, (encoder_bank, aligned_bank), aligned, concept_rows)
        return decoded


class NCPForCausalLM(nn.Module, DeployModelMixin, CudaGraphMixin):
    """LMDeploy-owned NCP structure and complete, shard-aware weight loading.

    Packed phases use framework-owned state and pages for both clocks. No HF model or vLLM runtime is constructed or
    imported by this class.
    """

    supports_lora = False
    decode_graph_limit = 96
    decode_graph_min_uses = 8

    def __init__(self, config, ctx_mgr, dtype=None, device=None):
        super().__init__()
        validate_ncp_config(config)
        if device is None or torch.device(device).type == 'cuda':
            validate_ncp_geometry(config)
        dtype = dtype or torch.bfloat16
        if dtype != torch.bfloat16:
            raise ValueError('NCP currently requires BF16 model parameters.')
        dist_config = get_dist_manager().current_config()
        if any(getattr(dist_config, key) != 1 for key in ('tp', 'attn_tp', 'mlp_tp', 'ep', 'dcp')):
            raise ValueError('NCP currently requires TP=EP=DCP=1.')
        build_context = get_build_model_context()
        if build_context.quant_config.quant_method is not None:
            raise ValueError('NCP quantized weights are not supported.')
        if build_context.fp32_lm_head:
            raise ValueError('NCP requires a BF16 LM head for the current numerical contract.')
        self.config = config
        self.ctx_mgr = ctx_mgr
        from lmdeploy.pytorch.nn.rotary_embedding import build_rotary_embedding_from_config
        with torch.device(device if device is not None else torch.get_default_device()):
            self.rotary = build_rotary_embedding_from_config(config, device)
        if self.rotary.inv_freq.shape != (32,) or self.rotary.inv_freq.dtype != torch.float32:
            raise ValueError('NCP YaRN requires exactly 32 FP32 rotary frequencies.')
        self.model = NCPModel(config, dtype, device)
        self.lm_head = make_linear(config.hidden_size, config.vocab_size, dtype, device)
        self.requires_grad_(False)
        self._weight_targets = self._build_weight_targets()
        self._loaded_names = None
        self._weights_ready = False

    def _build_weight_targets(self):
        """Map original checkpoint names to their single registered storage."""
        targets = {name: (name, None) for name, _ in self.named_parameters()}
        size = self.config.codebook_size
        for suffix in ('weight', 'bias'):
            target = f'model.prediction_heads.{suffix}'
            del targets[target]
            for index in range(self.config.num_codebooks):
                targets[f'model.prediction_heads.{index}.{suffix}'] = (target, slice(index * size, (index + 1) * size))
        del targets['model.codebooks']
        for index in range(self.config.num_codebooks):
            targets[f'model.codebooks.{index}'] = ('model.codebooks', index)
        return targets

    def begin_weight_load(self):
        """Begin a complete checkpoint load, discarding any unfinished shard
        accounting."""
        self._loaded_names = set()
        self._weights_ready = False

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        """Consume a shard; update_weights validates the complete checkpoint.

        A new load invalidates readiness until all source parameters arrive. Heads and codebooks are copied directly
        into registered packed storage, so reloads cannot leave a stale concatenated copy behind.
        """
        if self._loaded_names is None:
            self.begin_weight_load()
        parameters = dict(self.named_parameters())
        loaded_targets = set()
        for name, weight in weights:
            if name == 'model.concept_vq_pred_norm.weight':
                # Auxiliary training loss target. Validate once across all shards.
                if (name in self._loaded_names or weight.is_meta or weight.dtype != torch.bfloat16
                        or tuple(weight.shape) != (self.config.hidden_size,)):
                    raise ValueError(f'Invalid auxiliary NCP loss parameter: {name}')
                self._loaded_names.add(name)
                continue
            if name not in self._weight_targets:
                raise ValueError(f'Unexpected NCP checkpoint parameter: {name}')
            if name in self._loaded_names:
                raise ValueError(f'Duplicate NCP checkpoint parameter: {name}')
            target_name, index = self._weight_targets[name]
            parameter = parameters[target_name]
            destination = parameter if index is None else parameter[index]
            if tuple(destination.shape) != tuple(weight.shape):
                raise ValueError(f'NCP shape mismatch for {name}: expected {tuple(destination.shape)}, '
                                 f'got {tuple(weight.shape)}')
            if weight.is_meta or parameter.is_meta:
                raise ValueError(f'NCP cannot load meta tensors: {name}')
            if weight.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError(f'Unsupported NCP checkpoint dtype for {name}: {weight.dtype}')
            # Preserve exported GDN gate and convolution masters. Build
            # the BF16 convolution view only after the checkpoint is complete.
            if name.endswith(('.conv1d.weight', '.attention.A_log', '.attention.dt_bias')):
                if parameter.dtype == weight.dtype:
                    parameter.data.copy_(weight)
                else:
                    parameter.data = weight.to(device=parameter.device, copy=True)
            elif index is None:
                load_weight(parameter, weight)
            else:
                default_weight_loader(destination, weight)
            self._loaded_names.add(name)
            loaded_targets.add(target_name)
        return loaded_targets

    def update_weights(self):
        """Finish the framework's complete checkpoint load, including
        reloads."""
        if self._loaded_names is None and self._weights_ready:
            return
        missing = self._weight_targets.keys() - (self._loaded_names or set())
        if missing:
            sample = ', '.join(sorted(missing)[:8])
            raise ValueError(f'Incomplete NCP checkpoint: {len(missing)} parameters missing ({sample})')
        for routes in self.model.mudd.routes.values():
            for route in routes:
                route.prepare_router_weights()
        for stack in (self.model.predictor, self.model.decoder):
            for group in stack.cross_route_groups:
                for route in group:
                    route.prepare_router_weights()
        for stack in (self.model.encoder, self.model.predictor, self.model.decoder):
            refresh_buffer(stack.final_norm, 'gain', stack.final_norm.weight + 1.0)
            if stack.concept_routes is not None:
                for route in stack.concept_routes:
                    route.prepare_norm_gain()
            for layer in stack.layers:
                layer.prepare_norm_gains()
                if hasattr(layer.attention, 'conv1d'):
                    attention = layer.attention
                    master = attention.conv1d.weight.detach()
                    refresh_buffer(attention, 'convolution_weight', master.to(dtype=attention.in_proj.weight.dtype))
                    refresh_buffer(attention, 'neg_exp_a_log', -attention.A_log.detach().float().exp())
                else:
                    layer.attention.prepare_norm_gains()
                    if layer.attention.content_key_weight is not None:
                        layer.attention.prepare_key_projection()
        self._loaded_names = None
        self._weights_ready = True

    @staticmethod
    def get_default_decode_capture_sizes(max_batch):
        """Return whole-model decode capture sizes in text requests."""
        from .decode_graph import text_capture_sizes
        return text_capture_sizes(max_batch)

    def get_stateful_graph_samples(self, max_batch, prefill_cap, decode_sizes=None):
        """Yield prefill lengths and paired text and concept decode warmup
        samples."""
        from .decode_graph import warmup_decode_samples
        from .prefill_graph import packed_prefill_samples, prefill_capture_sizes

        if prefill_cap:
            prefill_cap = min(prefill_cap, self.model.gdn_workspace.max_rows)
            for rows in prefill_capture_sizes(prefill_cap):
                yield (0,), (rows,), False
            for lengths in packed_prefill_samples(max_batch, prefill_cap):
                yield (0,) * len(lengths), lengths, False
        if decode_sizes is None:
            decode_sizes = self.get_default_decode_capture_sizes(max_batch)
        yield from warmup_decode_samples(decode_sizes)

    def create_prefill_stage_graphs(self, max_tokens):
        """Create one prefill graph manager per stack using its own row
        budget."""
        from .prefill_graph import NCPStageGraph, packed_prefill_limit

        max_tokens = min(max_tokens, self.model.gdn_workspace.max_rows)
        # Stages run sequentially against one workspace. Cold GDN captures
        # leave only temporary allocations in this shared pool.
        gdn_pool = torch.cuda.graph_pool_handle()
        packed_limit = packed_prefill_limit(self.model.gdn_workspace.max_requests, max_tokens)
        return tuple(NCPStageGraph(stack, self.model.mudd.routes[stack.stage],
                                   max(1, max_tokens // (4 if stack.stage == 'predictor' else 1)), gdn_pool,
                                   max_packed_tokens=packed_limit)
                     for stack in (self.model.encoder, self.model.predictor, self.model.decoder))

    def support_cuda_graph(self, **kwargs):
        """Check that all text requests and active concept requests can use
        whole-model decode."""
        data = kwargs.get('ncp_metadata')
        info = kwargs.get('sequence_info')
        if info is not None and info.state_checkpoints:
            return False
        if data is None or kwargs.get('is_dummy') or kwargs.get('inputs_embeds') is not None:
            return False
        return (kwargs['input_ids'].numel() == len(data.text.query_lengths) and
                all(q == 1 for q in data.text.query_lengths) and min(data.text.history_lengths, default=0) > 0
                and all(h > 0 for h in data.concept.history_lengths))

    def _decode_graph_pages(self, pages_per_request, block_size):
        # Size the page *indices* for the equal share of this worker's KV pool.
        # A skewed batch can still select a wider bucket for either clock.
        stages = (self.model.encoder, self.model.predictor, self.model.decoder)
        if not all(stack.layers[3].attention.compact_cache for stack in stages):
            return 0
        max_pages = (self.config.max_position_embeddings + block_size - 1) // block_size
        return min(pages_per_request, max_pages)

    def get_cudagraph_extra_key(self, ncp_metadata, kernel_block_size, *, pages_per_request=0, **kwargs):
        """Distinguish concept and page-table capacities within a text batch
        bucket."""
        from .decode_graph import decode_key
        reserved_pages = self._decode_graph_pages(pages_per_request, kernel_block_size)
        return decode_key(ncp_metadata, kernel_block_size, reserved_pages)

    def find_compatible_decode_graph(self, key, runners):
        """Reuse compact MLA page buffers when all execution dimensions
        match."""
        stacks = (self.model.encoder, self.model.predictor, self.model.decoder)
        if not all(stack.layers[3].attention.compact_cache for stack in stacks):
            return None
        from .decode_graph import covering_page_graph
        return covering_page_graph(key, runners)

    def make_buffers_cudagraph(self, graph_meta, input_ids, **kwargs):
        """Allocate fixed input storage for this text/concept graph bucket."""
        from .decode_graph import NCPDecodeGraphInputs
        graph_meta.step_meta_plan = None
        pages_per_request = (graph_meta.num_blocks + graph_meta.max_batchs - 1) // graph_meta.max_batchs
        reserved_pages = self._decode_graph_pages(pages_per_request, kwargs['kernel_block_size'])
        return dict(ids=input_ids.new_zeros((1, graph_meta.max_batchs)),
                    bindings=NCPDecodeGraphInputs.allocate(self, kwargs, graph_meta.max_batchs, reserved_pages))

    def fill_buffers_cudagraph(self, graph_meta, input_ids, **kwargs):
        """Refresh the current request records at the captured addresses."""
        buffers = graph_meta.input_buffers
        buffers['ids'][:, :input_ids.numel()].copy_(input_ids)
        bindings = buffers['bindings']
        bindings.fill(kwargs)
        return dict(kwargs, input_ids=buffers['ids'], decode_step=bindings.step)

    def update_context_cudagraph(self, graph_meta, context):
        """Use the bound decode step as the source of attention metadata on
        both clocks."""
        pass

    def get_stateful_warmup_plans(self, max_batch_size, max_prefill_tokens):
        """Warm a full prefill phase and batched decode across a pooling
        boundary."""
        from lmdeploy.pytorch.model_inputs import StatefulWarmupPlan
        rows = self.model.gdn_workspace.max_rows
        batch = min(max_batch_size, rows)
        # Warm the largest execution phase, then the request-parallel state
        # update path, including a concept clock advance after four tokens.
        return (StatefulWarmupPlan(1, min(rows, max_prefill_tokens), 4),
                StatefulWarmupPlan(batch, 64, 4))

    def get_input_embeddings(self):
        """Return the embedding module shared by packed text inputs."""
        return self.model.embed_tokens

    def get_logits(self, hidden_states):
        """Project selected hidden rows without modifying recurrent state."""
        if not self._weights_ready:
            raise RuntimeError('NCP requires a complete weight load before computing logits.')
        return self.lm_head(hidden_states)

    def prepare_inputs_for_generation(self, past_key_values, inputs_embeds=None, context=None):
        """Bind packed inputs to engine-owned state slots and KV pages for this
        step."""
        from .metadata import NCPMetadata
        context = context or self.ctx_mgr.current_context()
        if context.sequence_info is None:
            raise ValueError('NCP requires authoritative host sequence metadata.')
        metadata = NCPMetadata.build(context.sequence_info, self.config.chunk_size, context.is_dummy)
        return dict(input_ids=context.input_ids, position_ids=context.position_ids,
                    past_key_values=past_key_values, attn_metadata=context.attn_metadata,
                    ncp_metadata=metadata, state_caches=context.named_state_caches,
                    block_caches=context.block_caches, inputs_embeds=inputs_embeds,
                    sequence_info=context.sequence_info,
                    block_offsets=context.block_offsets, kernel_block_size=context.cache_config.kernel_block_size,
                    is_dummy=context.is_dummy, is_decoding=context.global_is_decoding(), output_ranges=None)

    def forward(self, input_ids=None, position_ids=None, past_key_values=None, attn_metadata=None,
                inputs_embeds=None, ncp_metadata=None, sequence_info=None, state_caches=None, block_caches=None,
                block_offsets=None, kernel_block_size=64, is_dummy=False, output_ranges=None,
                **kwargs):
        from lmdeploy.pytorch.backends.gated_delta_chunk import GatedDeltaChunkMetadata

        from .metadata import NCPRowLayout, build_concept_metadata, iter_ncp_phases
        if not self._weights_ready:
            raise RuntimeError('NCP requires a complete weight load before execution.')
        if ncp_metadata is None or sequence_info is None:
            raise ValueError('NCP execution requires host sequence metadata from StepContext.')
        if is_dummy:
            # DP padding must retain output geometry without
            # writing real or reserved request slots and cache pages.
            count = input_ids.numel() if inputs_embeds is None else inputs_embeds.numel() // self.config.hidden_size
            return self.model.embed_tokens.weight.new_zeros((1, count, self.config.hidden_size))
        if sequence_info.state_checkpoints and (kwargs.get('is_decoding') or kwargs.get('decode_step') is not None):
            raise ValueError('Internal checkpoints require a prefill forward.')
        if state_caches is None or block_caches is None or block_offsets is None:
            raise ValueError('NCP execution requires framework-owned state caches and KV pages.')
        step = kwargs.get('decode_step')
        if step is None and kwargs.get('is_decoding', False) and self.support_cuda_graph(
                input_ids=input_ids, ncp_metadata=ncp_metadata, inputs_embeds=inputs_embeds):
            from .decode_graph import prepare_decode
            step = prepare_decode(self, dict(ncp_metadata=ncp_metadata, block_offsets=block_offsets,
                                             kernel_block_size=kernel_block_size))
        if step is not None:
            hidden = self.model.embed_tokens(input_ids.flatten())
            return self.model(hidden, *step, state_caches, block_caches).unsqueeze(0)
        count = ncp_metadata.text.num_tokens
        if inputs_embeds is not None:
            flat = inputs_embeds.reshape(-1, self.config.hidden_size)
        elif input_ids is not None:
            flat = input_ids.flatten()
        else:
            raise ValueError('NCP requires token IDs or embeddings.')
        if len(flat) != count:
            raise ValueError('NCP packed input rows disagree with sequence metadata.')
        result = None
        budget = self.model.gdn_workspace.max_rows
        if not kwargs.get('is_decoding') and not ncp_metadata.fits_single_phase(budget):
            from lmdeploy.pytorch.backends.graph_runner import is_preparing_prefill
            if not is_preparing_prefill():
                ncp_metadata = ncp_metadata.with_prompt_tail(sequence_info, budget, kwargs.get('stage_graphs'))
        phases = iter_ncp_phases(sequence_info, budget, ncp_metadata)
        checkpoint_plans = None
        if sequence_info.state_checkpoints:
            targets = {slot: mark for slot, mark in zip(sequence_info.state_ids, sequence_info.state_checkpoints)
                       if mark is not None}
            if any(dest >= state_caches['latest_concept'].size(0) for _, dest in targets.values()):
                raise ValueError('NCP checkpoint lies outside the named-state allocation.')
            # Check both clocks of every phase before mutating any live slot.
            phases = tuple(phases)
            checkpoint_plans = [phase.gdn_checkpoints(targets) for phase in phases]
        for phase_index, phase in enumerate(phases):
            whole = phase.covers_input(count)
            metadata = phase.metadata
            if whole:
                selected, pages = flat, block_offsets
            else:
                span = phase.input_slice
                if span is None:
                    indices = torch.tensor(phase.input_indices, device=flat.device, dtype=torch.long)
                    selected = flat.index_select(0, indices)
                else:
                    selected = flat[span]
                if phase.request_indices == tuple(range(len(block_offsets))):
                    pages = block_offsets
                else:
                    requests = torch.tensor(phase.request_indices, device=flat.device, dtype=torch.long)
                    pages = block_offsets.index_select(0, requests)
            layers = (self.model.encoder.layers[3].attention, self.model.predictor.layers[3].attention)
            gdn, mla = [], []
            text_targets, concept_targets, unchanged = (checkpoint_plans[phase_index] if checkpoint_plans else
                                                       (None, None, ()))
            if unchanged:
                # The boundary precedes this phase's first new concept. Preserve input
                # before any Predictor layer advances. A cold slot may contain stale bytes.
                for layer in self.model.predictor.layers:
                    if isinstance(layer.attention, NCPGatedDeltaNet):
                        for tensor in layer.attention.get_state_caches(state_caches).values():
                            for src, dst in unchanged:
                                if src is None:
                                    tensor[dst].zero_()
                                else:
                                    tensor[dst].copy_(tensor[src])
            for stage, layer, divisor, targets in zip((metadata.text, metadata.concept), layers, (1, 4),
                                                      (text_targets, concept_targets)):
                if stage.num_tokens:
                    gdn.append(GatedDeltaChunkMetadata.build(stage.history_lengths, stage.query_offsets,
                                                             stage.state_ids, flat.device, targets))
                    mla.append(layer.prepare_metadata(stage, pages, kernel_block_size // divisor, self.rotary))
                else:
                    gdn.append(None)
                    mla.append(None)
            hidden = selected if inputs_embeds is not None else self.model.embed_tokens(selected)
            concept_metadata = build_concept_metadata(metadata, flat.device, indexed=metadata.text.num_tokens > 1)
            layouts = tuple(NCPRowLayout.build(metadata, stage) for stage in ('encoder', 'predictor', 'decoder'))
            output = self.model(hidden, layouts, concept_metadata, (gdn[0], gdn[1], gdn[0]),
                                (mla[0], mla[1], mla[0]), state_caches, block_caches,
                                kwargs.get('stage_graphs'), phase.concept_checkpoints(text_targets))
            if whole:
                return output.unsqueeze(0)
            if result is None:
                if output_ranges is None:
                    rows = count
                else:
                    offsets = tuple(accumulate(map(len, output_ranges), initial=0))
                    rows = offsets[-1]
                result = output.new_empty((rows, self.config.hidden_size))
            if output_ranges is not None:
                phase.copy_output_rows(output, result, output_ranges, offsets)
            elif span is not None:
                result[span].copy_(output)
            else:
                result.index_copy_(0, indices, output)
        if result is None:
            result = self.model.embed_tokens.weight.new_empty((0, self.config.hidden_size))
        if output_ranges is not None:
            return dict(hidden_states=result.unsqueeze(0), hidden_rows_selected=True)
        return result.unsqueeze(0)
