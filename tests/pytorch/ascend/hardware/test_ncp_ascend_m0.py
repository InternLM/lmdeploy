# ruff: noqa: E402
# Copyright (c) OpenMMLab. All rights reserved.
"""M0 NCP smoke validation on a real Ascend NPU using the Default backend."""

from functools import partial

import pytest
import torch

torch_npu = pytest.importorskip('torch_npu')

if not torch.npu.is_available():
    pytest.skip('Ascend NPU is required', allow_module_level=True)

from lmdeploy.hf_configs.configuration_ncp import NCPQwen35Config
from lmdeploy.pytorch.backends.default.ncp_sampling import DefaultNCPSamplingImpl
from lmdeploy.pytorch.config import CacheConfig
from lmdeploy.pytorch.configurations import AutoModelConfigBuilder
from lmdeploy.pytorch.devices import DeviceContext, get_device_manager
from lmdeploy.pytorch.engine.cache_engine import CacheEngine, StateCacheEngine
from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
from lmdeploy.pytorch.engine.cache_engine.plan import build_block_cache_plan
from lmdeploy.pytorch.engine.model_agent.agent import model_forward
from lmdeploy.pytorch.model_inputs import BuildModelContext, ModelInputs, SequenceInfo
from lmdeploy.pytorch.models.patch import build_model_from_hf_config


def _tiny_config():
    values = dict(
        model_type='ncp_qwen35_v3', architectures=['NCPQwen35V3ForCausalLM'],
        auto_map={'AutoModelForCausalLM': 'modeling_ncp_qwen35_v3.NCPQwen35V3ForCausalLM'},
        concept_merge_mode='raw_logits', chunk_size=4, shift_tokens=3, tie_word_embeddings=False,
        branch_output_rmsnorm=True, attention_output_gate=False, hidden_size=16, intermediate_size=24,
        vocab_size=32, encoder_layers=4, predictor_layers=4, decoder_layers=4, num_hidden_layers=12,
        self_mudd_block_size=4, cross_mudd_block_size=4, num_codebooks=2, codebook_size=3,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=4, linear_value_head_dim=4,
        linear_conv_kernel_dim=4, q_lora_rank=8, kv_lora_rank=8, num_attention_heads=2, num_key_value_heads=2,
        qk_head_dim=4, v_head_dim=8, encoder_cross_num_sources=2, predictor_cross_num_sources=2,
        layernorm_epsilon=1e-6, mudd_epsilon=1e-6, cross_mudd_epsilon=1e-6, concept_route_epsilon=1e-5,
        bos_token_id=None, eos_token_id=31, pad_token_id=31, head_dim=256, qk_pos_emb_head_dim=64,
        mla_rotary_percent=1.0, max_position_embeddings=262144,
        rope_parameters=dict(rope_type='yarn', factor=32.0, beta_fast=32.0, beta_slow=1.0, truncate=True,
                             mscale=1.0, mscale_all_dim=0.0, rope_theta=10000000., partial_rotary_factor=0.25,
                             original_max_position_embeddings=8192,
                             attention_factor=1.3465735902799727),
        rotary_base=10000000.)
    return NCPQwen35Config.from_dict(values)


def _weights(model, seed=42):
    generator = torch.Generator().manual_seed(seed)
    weights = {}
    for name, param in model.named_parameters():
        data = torch.randn(param.shape, generator=generator).to(torch.bfloat16)
        if name.startswith('model.prediction_heads.'):
            suffix = name.rsplit('.', 1)[-1]
            for index, part in enumerate(data.split(model.config.codebook_size)):
                weights[f'model.prediction_heads.{index}.{suffix}'] = part.clone()
        elif name == 'model.codebooks':
            for index, part in enumerate(data):
                weights[f'model.codebooks.{index}'] = part.clone()
        else:
            weights[name] = data
    return weights


def _inputs(histories, counts, slots, device='npu', input_offset=0):
    token_ids = torch.arange(input_offset, input_offset + sum(counts), device=device)
    return ModelInputs(
        input_ids=token_ids[None],
        seq_length=torch.tensor(counts, device=device),
        history_lengths=torch.tensor(histories, device=device),
        block_offsets=torch.arange(len(counts) * 2, device=device).view(len(counts), 2),
        is_decoding=all(count == 1 for count in counts),
        num_ignored_history=torch.zeros(len(counts), device=device),
        max_q_seqlen=max(counts, default=0),
        max_kv_seqlen=max((h + q for h, q in zip(histories, counts)), default=0),
        sum_kv_seqlen=sum(histories) + sum(counts),
        state_offsets=torch.tensor(slots, device=device),
        model_metas=[{'slot': slot} for slot in slots],
        sequence_info=SequenceInfo(tuple(histories), tuple(counts),
                                   tuple(h + q for h, q in zip(histories, counts)), tuple(slots)))


def test_ncp_m0_tiny_model_prefill_decode_and_chunked_consistency():
    with get_device_manager().context(DeviceContext('ascend')):
        config = _tiny_config()
        ctx = BuildModelContext(max_batch_size=2, max_prefill_token_num=64)
        model = build_model_from_hf_config(config, dtype=torch.bfloat16, device='npu', build_model_ctx=ctx)
        model.load_weights(_weights(model).items())
        model.update_weights()
        model_config = AutoModelConfigBuilder.build(config, device_type='ascend')
        model_config.dtype = torch.bfloat16

        def make_caches():
            cache = CacheConfig(2, 64, 0, 8, kernel_block_size=64, num_state_caches=4,
                                states_shapes=model_config.states_shapes, device_type='ascend')
            plan = build_block_cache_plan(model_config, cache, 1,
                                          partial(collect_block_cache_requests, model))
            return CacheEngine(cache, block_cache_plan=plan), StateCacheEngine(cache, model_config)

        # Prefill, then one-token decode on the same cache.
        blocks, state = make_caches()
        prefill = _inputs([0], [4], [1])
        hidden = model_forward(model, prefill, model_config, blocks, state)['hidden_states']
        assert hidden.shape == (1, 4, 16)
        assert torch.isfinite(hidden.float()).all()
        decode_input = _inputs([4], [1], [1], input_offset=4)
        decode_input.block_offsets = prefill.block_offsets.clone()
        decoded = model_forward(model, decode_input, model_config, blocks, state)['hidden_states']
        assert decoded.shape == (1, 1, 16)
        assert torch.isfinite(decoded.float()).all()

        # Batched prefill + batched decode exercise source_rows and multi-request state.
        blocks, state = make_caches()
        batched = _inputs([0, 0], [3, 2], [1, 2])
        batched.block_offsets = torch.tensor([[0, 1], [2, 3]], device='npu')
        out = model_forward(model, batched, model_config, blocks, state)['hidden_states']
        assert out.shape == (1, 5, 16) and torch.isfinite(out.float()).all()
        dec = _inputs([3, 2], [1, 1], [1, 2], input_offset=3)
        dec.block_offsets = batched.block_offsets.clone()
        out = model_forward(model, dec, model_config, blocks, state)['hidden_states']
        assert out.shape == (1, 2, 16) and torch.isfinite(out.float()).all()

        # Full prefill and a chunked prefill agree within BF16 GEMM row-rounding tolerance.
        def run_splits(splits):
            blocks, state = make_caches()
            base = _inputs([0], [sum(splits)], [1])
            outputs, history = [], 0
            for count in splits:
                inputs = _inputs([history], [count], [1], input_offset=history)
                inputs.block_offsets = base.block_offsets.clone()
                outputs.append(model_forward(model, inputs, model_config, blocks, state)['hidden_states'].float())
                history += count
            return torch.cat(outputs, dim=1)

        full = run_splits([4])
        chunked = run_splits([2, 2])
        # Chunked prefill re-chunks the sequence, so BF16 GEMM row-sum rounding
        # differs per split. This is a finiteness/consistency smoke check with a
        # loose relative-norm bound, not a bit-exact gate.
        rel = (full - chunked).norm() / full.norm().clamp_min(1e-6)
        assert rel < 0.06


def test_ncp_default_sampling_is_device_independent():
    generator = torch.Generator().manual_seed(17)
    scores = torch.randn(3, 128, generator=generator, dtype=torch.float32)
    seeds = torch.tensor([42, 43, 1 << 40], dtype=torch.int64)
    offsets = torch.tensor([1, 8, 513], dtype=torch.int64)
    temperature = torch.tensor([0.6, 1.0, 0.8], dtype=torch.float32)
    top_p = torch.tensor([0.9, 0.8, 0.95], dtype=torch.float32)
    cpu_sampler = DefaultNCPSamplingImpl()
    cpu_scores = cpu_sampler.apply_temperature(scores.clone(), temperature)
    cpu_scores = cpu_sampler.filter_top_k_top_p(cpu_scores, None, top_p)
    cpu_ids = cpu_sampler.sample_gumbel(cpu_scores, seeds, offsets)

    npu_sampler = DefaultNCPSamplingImpl()
    npu_scores = npu_sampler.apply_temperature(scores.to('npu').clone(), temperature.to('npu'))
    npu_scores = npu_sampler.filter_top_k_top_p(npu_scores, None, top_p.to('npu'))
    npu_ids = npu_sampler.sample_gumbel(npu_scores, seeds.to('npu'), offsets.to('npu')).cpu()
    assert torch.equal(npu_ids, cpu_ids)


def _padded_graph_scenario(count, capacity):
    """Padded whole-model decode graph capture and replay invariants on NPU.

    Prefills ``capacity`` requests (4 tokens each), captures one whole-model
    decode graph with ``count`` live rows padded to ``capacity``, then
    replays the same graph with a grown batch (all ``capacity`` rows live)
    and a shrunk batch drawn from the untouched tail rows. Asserts the
    fill-refreshed graph metadata after every step, the finiteness of every
    replay, and that physical slot 0 survives every padded replay untouched
    (the capture branch must write every capacity row, masked by device
    ``kv_seqlens``).
    """
    from types import SimpleNamespace

    from lmdeploy.pytorch.devices import DeviceContext, get_device_manager
    from lmdeploy.pytorch.models.ncp.metadata import NCPMetadata

    # Shrink replay uses the untouched tail rows: count live rows down to
    # capacity - count, so no request decodes a fourth time (a fourth decode
    # would cross the four-token pooling boundary and change the concept
    # bucket the captured graph was allocated with).
    shrink = capacity - count
    shrink_offset = count
    histories_init = tuple(4 for _ in range(capacity))

    with get_device_manager().context(DeviceContext('ascend')):
        config = _tiny_config()
        ctx = BuildModelContext(max_batch_size=capacity, max_prefill_token_num=1024)
        model = build_model_from_hf_config(config, dtype=torch.bfloat16, device='npu', build_model_ctx=ctx)
        model.load_weights(_weights(model).items())
        # The tiny random checkpoint can overflow on wide batches; shrink it so
        # every row stays finite (the test checks graph mechanics, not numerics).
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.mul_(0.1)
        model.update_weights()
        model_config = AutoModelConfigBuilder.build(config, device_type='ascend')
        model_config.dtype = torch.bfloat16

        def make_caches():
            cache = CacheConfig(capacity, 64, 0, capacity * 2, kernel_block_size=64,
                                num_state_caches=capacity + 1, states_shapes=model_config.states_shapes,
                                device_type='ascend')
            plan = build_block_cache_plan(model_config, cache, 1,
                                          partial(collect_block_cache_requests, model))
            return CacheEngine(cache, block_cache_plan=plan), StateCacheEngine(cache, model_config)

        def decode_step_kwargs(offset, live, step_index, token_base, blocks, state, block_caches, advanced):
            """Decode kwargs for ``live`` requests starting at ``offset``."""
            rows = range(offset, offset + live)
            info = SequenceInfo(tuple(histories_init[r] + advanced[r] for r in rows), (1,) * live,
                                tuple(histories_init[r] + advanced[r] + 1 for r in rows),
                                tuple(r + 1 for r in rows))
            metadata = NCPMetadata.build(info)
            vocab = config.vocab_size
            ids = torch.tensor([[(token_base + step_index * capacity + (r - offset)) % vocab for r in rows]],
                               dtype=torch.long, device='npu')
            return dict(input_ids=ids, ncp_metadata=metadata, sequence_info=info,
                        state_caches=state.named_state_caches, block_caches=block_caches.block_caches,
                        block_offsets=blocks, kernel_block_size=64,
                        is_decoding=True, is_dummy=False, inputs_embeds=None, output_ranges=None)

        def prefill_kwargs(blocks, state, block_caches):
            info = SequenceInfo((0,) * capacity, (4,) * capacity, (4,) * capacity,
                                tuple(range(1, capacity + 1)))
            prompt = (torch.arange(capacity * 4, device='npu').view(capacity, 4).to(torch.long)
                      % config.vocab_size)
            return dict(input_ids=prompt, ncp_metadata=NCPMetadata.build(info), sequence_info=info,
                        state_caches=state.named_state_caches, block_caches=block_caches.block_caches,
                        block_offsets=blocks, kernel_block_size=64, is_decoding=False, is_dummy=False,
                        inputs_embeds=None, output_ranges=None)

        # (offset, live) per step: warmup and capture on the head rows, then a
        # grown replay covering every capacity row, then a shrunk replay on
        # the untouched tail.
        plan_steps = ((0, count), (0, count), (0, capacity), (shrink_offset, shrink))

        blocks_g = torch.arange(capacity * 2, device='npu').view(capacity, 2).to(torch.int32)
        block_g, state_g = make_caches()
        advanced = [0] * capacity
        with torch.inference_mode():
            model(**prefill_kwargs(blocks_g, state_g, block_g))

            graph_meta = SimpleNamespace(max_batchs=capacity, num_blocks=capacity * 2, input_buffers=None)
            kwargs_warm = decode_step_kwargs(*plan_steps[0], 0, 5000, blocks_g, state_g, block_g, advanced)
            graph_meta.input_buffers = model.make_buffers_cudagraph(graph_meta, **kwargs_warm)
            padded_warm = model.fill_buffers_cudagraph(graph_meta, **kwargs_warm)
            out_warm = model(**padded_warm)
            warm_hidden = out_warm.float()
            assert torch.isfinite(warm_hidden[:, :count]).all()
            for r in range(count):
                advanced[r] += 1

            latent, scale = model.model.encoder.mla_attention.get_kv_caches(block_g.block_caches)
            slot0_record = latent[0, 0, 0].clone()
            slot0_scale = scale[0, 0].clone()

            def expected_clock_values(live_rows, step_index):
                rows = range(plan_steps[step_index][0], plan_steps[step_index][0] + live_rows)
                histories = tuple(histories_init[r] + advanced[r] for r in rows)
                text_kv = [h + 1 for h in histories] + [0] * (capacity - live_rows)
                text_pos = list(histories) + [0] * (capacity - live_rows)
                text_slots = list(range(plan_steps[step_index][0] + 1,
                                        plan_steps[step_index][0] + live_rows + 1)) + [0] * (capacity - live_rows)
                return text_kv, text_pos, text_slots

            # Same metadata as the warmup's successor step. NPUGraph capture
            # does NOT execute device work on Ascend (the wrapped forward's
            # effects are not applied), so the state is still at this step's
            # input when the replays run; only replays advance the state.
            kwargs_cap = decode_step_kwargs(*plan_steps[1], 1, 5000, blocks_g, state_g, block_g, advanced)
            padded_cap = model.fill_buffers_cudagraph(graph_meta, **kwargs_cap)
            layouts, routing, gdn, mla = padded_cap['decode_step']
            kv_ref, pos_ref, slot_ref = expected_clock_values(count, 1)
            assert mla[0].attention.kv_seqlens.tolist() == kv_ref
            assert mla[0].positions.tolist() == pos_ref
            assert gdn[0].slots.tolist() == slot_ref
            assert mla[1] is None or mla[1].attention.kv_seqlens.tolist() == [0] * mla[1].attention.kv_seqlens.numel()

            graph = torch.npu.NPUGraph()
            side = torch.npu.Stream()
            side.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(side):
                with torch.npu.graph(graph, auto_dispatch_capture=True, stream=side):
                    out_cap = model(**padded_cap)
            torch.npu.current_stream().wait_stream(side)
            cap_buffers = model.make_output_buffers(out_cap)
            cap_hidden = cap_buffers['hidden_states'].float()
            assert torch.isfinite(cap_hidden[:, :count]).all()

            for step_index, (offset, live) in enumerate(plan_steps[2:], start=2):
                kwargs = decode_step_kwargs(offset, live, step_index, 5000, blocks_g, state_g, block_g,
                                            advanced)
                padded = model.fill_buffers_cudagraph(graph_meta, **kwargs)
                _, _, gdn_p, mla_p = padded['decode_step']
                kv_ref, pos_ref, slot_ref = expected_clock_values(live, step_index)
                assert mla_p[0].attention.kv_seqlens.tolist() == kv_ref
                assert mla_p[0].positions.tolist() == pos_ref
                assert gdn_p[0].slots.tolist() == slot_ref
                graph.replay()
                hidden = cap_buffers['hidden_states'].float()
                assert torch.isfinite(hidden[:, :live]).all()
                for r in range(offset, offset + live):
                    advanced[r] += 1

            # Padding rows (kv_seqlens == 0) must never overwrite slot 0.
            latent_after, scale_after = model.model.encoder.mla_attention.get_kv_caches(block_g.block_caches)
            assert torch.equal(latent_after[0, 0, 0], slot0_record)
            assert torch.equal(scale_after[0, 0], slot0_scale)


@pytest.mark.parametrize(('count', 'capacity'), [(3, 4), (48, 64)])
def test_ncp_padded_decode_graph_capture_replay_and_block0(count, capacity):
    """Padded capture must cover every capacity row: growing and shrinking
    replays refresh the fill metadata correctly and padding writes never
    touch block 0 slot 0."""
    _padded_graph_scenario(count, capacity)
