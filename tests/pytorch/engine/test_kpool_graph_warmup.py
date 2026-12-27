# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from tests.pytorch.distributed_test_utils import spawn_with_timeout


@pytest.mark.parametrize('kpool,eager,device,expected', [
    (False, False, 'cuda', ({},)),
    (True, True, 'cuda', ({},)),
    (True, False, 'maca', ({},)),
    (True, False, 'cuda', ({'kpool_all_fit': False}, {'kpool_all_fit': True})),
])
def test_decode_warmup_only_expands_opted_in_graphs(kpool, eager, device, expected):
    from lmdeploy.pytorch.backends.cuda.graph_runner.runner import CUDAGraphRunner
    from lmdeploy.pytorch.models.glm5_next import Glm5NextForConditionalGeneration

    runner = CUDAGraphRunner.__new__(CUDAGraphRunner)
    runner.model = (Glm5NextForConditionalGeneration.__new__(Glm5NextForConditionalGeneration)
                    if kpool else object())
    runner.backend_config = SimpleNamespace(device_type=device, eager_mode=eager)
    assert runner.get_decode_warmup_variants() == expected


@torch.inference_mode()
def _check_dp8_warmup(rank, rendezvous, checkpoint):
    from lmdeploy.pytorch.config import (
        BackendConfig,
        CacheConfig,
        DistConfig,
        MiscConfig,
        ModelConfig,
        SSMStateCapacity,
    )
    from lmdeploy.pytorch.devices import DeviceContext
    from lmdeploy.pytorch.distributed import DistContext
    from lmdeploy.pytorch.engine.executor import _finalize_sparse_mla_cache_policy
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    torch.cuda.set_device(rank)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=8, timeout=timedelta(minutes=5))
    try:
        dc = DistConfig(dp=8, ep=8, tp=1, dp_rank=rank)
        ctx = DistContext.build(rank, dc)
        model = ModelConfig.from_pretrained(checkpoint, trust_remote_code=True, dist_config=dc, device_type='cuda')
        cache = CacheConfig(max_batches=2, block_size=64, num_cpu_blocks=0, num_gpu_blocks=34, num_state_caches=4,
                            max_prefill_token_num=2048, cudagraph_capture_batch_sizes=[1, 2],
                            states_shapes=model.states_shapes)
        cache.compact_state_capacity = SSMStateCapacity.from_cache_config(cache, 1)
        _finalize_sparse_mla_cache_policy([model], cache)
        if model.update_cache_config_func is not None:
            model.update_cache_config_func(cache)
        agent = BaseModelAgent(checkpoint, model, cache, BackendConfig(eager_mode=False),
                               MiscConfig(language_model_only=True), ctx, DeviceContext(), trust_remote_code=True)
        agent.build_model()
        agent.build_cache_plans(cache)
        agent.build_cache_engine()
        agent.build_graph_runner()
        with agent.all_context(), torch.cuda.stream(agent.stream):
            # The replay check needs valid addresses, not a real prompt.
            for allocation in (agent.cache_engine.gpu_allocation, agent.state_cache_engine.allocation):
                for pool in allocation.pools:
                    pool.tensor.zero_()
            agent.warmup()
            runner = agent.patched_model
            warmed = runner._full_graph_runners.copy()
            for batch in (1, 2):
                for short in (False, True):
                    assert (batch, True, False, 1, short) in warmed
            short_graph = warmed[1, True, False, 1, True]
            scoring_graph = warmed[1, True, False, 1, False]
            with (patch.object(runner, '_capture_full_graph', side_effect=AssertionError('serving captured a graph')),
                  patch.object(short_graph, 'forward', wraps=short_graph.forward) as short_replay,
                  patch.object(scoring_graph, 'forward', wraps=scoring_graph.forward) as scoring_replay):
                for length in (2051, 2052, 2051, 2052):
                    inputs = agent.inputs_strategy.make_dummy(1, is_decoding=True, device='cuda',
                                                              vocab_size=model.vocab_size, meta=agent.make_dummy_meta)
                    if rank == 7:
                        inputs.is_dummy = False
                        inputs.max_kv_seqlen = inputs.sum_kv_seqlen = length
                        inputs.history_lengths.fill_(length - 1)
                        inputs.block_offsets = torch.arange(1, 34, device='cuda', dtype=torch.int32)[None, :]
                        inputs.state_offsets.fill_(1)
                        inputs.ssm_state_meta.state_ids.fill_(1)
                        inputs.ssm_state_meta.input_state_ids.fill_(1)
                        inputs.ssm_state_meta.output_state_ids.fill_(1)
                    inputs, _ = asyncio.run(agent._prepare_dp_v1(inputs))
                    assert inputs.dp_meta.max_kv_seqlen == length
                    agent._forward_impl(inputs)
                    torch.cuda.synchronize()
                    assert (short_replay.call_count, scoring_replay.call_count) == (
                        int(length == 2051), int(length == 2052))
                    short_replay.reset_mock()
                    scoring_replay.reset_mock()
            assert runner._full_graph_runners == warmed
        agent.release()
    finally:
        dist.destroy_process_group()


def test_glm53_dp8_replays_warmed_kpool_graphs(tmp_path):
    checkpoint = os.getenv('LMDEPLOY_TEST_GLM53_MODEL')
    if not checkpoint or torch.cuda.device_count() < 8:
        pytest.skip('requires eight GPUs and LMDEPLOY_TEST_GLM53_MODEL pointing to the GLM-5.3-Flash checkpoint')
    assert Path(checkpoint, 'config.json').is_file()
    spawn_with_timeout(_check_dp8_warmup, (f'file://{tmp_path}/dp8', checkpoint), nprocs=8, timeout=600)
