# Copyright (c) OpenMMLab. All rights reserved.
import os
import subprocess
import sys
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def test_tp8_markov_interpreter(tmp_path):
    pytest.importorskip('triton.runtime.interpreter')
    subprocess.run([sys.executable, __file__, (tmp_path / 'store').as_uri()], check=True, timeout=150,
                   env=dict(os.environ, TRITON_INTERPRET='1', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                            GLOO_SOCKET_IFNAME='lo'))


def _check_group(rank, world, uri):
    from lmdeploy.pytorch.models.deepseek_v41.dspark import DeepseekV41DSparkModel
    from lmdeploy.pytorch.nn.embedding import ParallelLMHead

    dist.init_process_group('gloo', init_method=uri, rank=rank, world_size=world, timeout=timedelta(seconds=45))
    torch.manual_seed(23)
    model = DeepseekV41DSparkModel.__new__(DeepseekV41DSparkModel)
    torch.nn.Module.__init__(model)
    model._proposal_seed = torch.initial_seed()
    model._proposal_counter = 1 << 48
    model.dspark_draft_query_len = model.dspark_num_speculative_tokens = 5
    model.dspark_sample_from_anchor = True
    model.confidence_head = None
    model.norm = torch.nn.Identity()
    model.layers = torch.nn.ModuleList()
    model._in_online_weight_update = False
    model._load_buffers = {}
    previous = None
    k = 5
    # Partial/empty last shard, smaller batches, capacity growth and reuse.
    for b, vocab in ((4, 31), (2, 23), (5, 31), (5, 31)):
        model.args = SimpleNamespace(dim=8, vocab_size=vocab)
        head = torch.nn.Linear(8, vocab)
        model.set_output_head(head)
        w1 = torch.nn.Embedding(vocab, 4)
        bias = torch.nn.Linear(4, vocab, bias=False)
        w2 = ParallelLMHead.__new__(ParallelLMHead)
        torch.nn.Module.__init__(w2)
        w2.tp, w2.rank, w2.tp_group = world, rank, dist.group.WORLD
        w2.vocab_size, w2.vocab_size_padded, w2.all_reduce = vocab, 4, True
        w2.start_index, w2.end_index = rank * 4, rank * 4 + 4
        w2.get_local_logits = lambda x, start=rank * 4, proj=bias: proj(x)[:, start:start + 4].contiguous()
        model.markov_head = SimpleNamespace(markov_w1=w1, markov_w2=w2, head_type='vanilla')
        x = torch.randn(b, k, 8)
        ids = torch.zeros(b, k, dtype=torch.long)
        temp = torch.tensor([1., .6, 2., .3, .8])[:b]
        greedy = torch.tensor([True, False, False, True, False])[:b]
        out = torch.empty(b + 1, k, vocab)
        metadata = {}
        with patch.object(torch.Tensor, 'is_cuda', property(lambda self: True)), \
                patch('lmdeploy.pytorch.models.deepseek_v41.dspark.get_dist_group',
                      return_value=SimpleNamespace(gpu_group=dist.group.WORLD)), \
                patch.object(dist, 'broadcast', side_effect=AssertionError), \
                patch.object(dist, 'all_gather', side_effect=AssertionError), \
                patch.object(dist, 'gather', wraps=dist.gather) as gather, \
                patch.object(dist, 'all_reduce', wraps=dist.all_reduce) as reduce:
            tokens, _, probs = model.sample_proposal(x, ids, temperature=temp, is_greedy=greedy,
                                                      return_draft_probs=True, draft_probs_out=out,
                                                      sync_output=metadata)
            assert metadata['draft_tokens_tp_synced'] is True
            assert gather.call_count == 1 and reduce.call_count == 2 * k + 2
        peers = [torch.empty_like(tokens) for _ in range(world)]
        dist.all_gather(peers, tokens)
        assert all(torch.equal(peer, tokens) for peer in peers)
        prev = torch.cat((ids[:, :1], tokens[:, :-1]), 1)
        logits = head(x) + bias(w1(prev))
        assert torch.equal(tokens[greedy], logits[greedy].argmax(-1))
        if rank == 0:
            storage = model._proposal_gather
            assert storage.shape[0] >= world * b * k
            if previous is not None:
                assert (storage is previous) == (previous.size(0) >= world * b * k)
            previous = storage
            shards = gather.call_args.args[1]
            assert all(t.is_contiguous() and t.shape == (b, k, 4) for t in shards)
            assert shards[0].data_ptr() == storage.data_ptr() != out.data_ptr()
            assert probs.data_ptr() == out.data_ptr()
            torch.testing.assert_close(probs, (logits / temp[:, None, None]).softmax(-1), atol=2e-7, rtol=2e-6)
            torch.testing.assert_close(probs.sum(-1), torch.ones(b, k), atol=3e-7, rtol=0)
        else:
            assert probs is None and getattr(model, '_proposal_gather', None) is None
    model.on_sleep(1)
    assert model._proposal_gather is None
    model.on_wakeup()
    model._sampling_buffer('_proposal_gather', 2, 4, torch.device('cpu'))
    model.on_release()
    assert model._proposal_gather is None
    dist.destroy_process_group()


def _check_categorical():
    from lmdeploy.pytorch.models.deepseek_v41.dspark_sampling import ShardedProposal

    n, k = 128, 5
    model = SimpleNamespace(_proposal_seed=9234, _proposal_counter=1 << 48,
                            _sampling_buffer=lambda name, b, v, dev: torch.empty(b, v))
    head = SimpleNamespace(vocab_size_padded=4, vocab_size=4, all_reduce=False)
    p = torch.tensor([.05, .15, .3, .5])
    ids = torch.empty(n, k, dtype=torch.long)
    base = p.log().expand(n, -1).contiguous()
    draws = []
    for _ in range(3):
        sampler = ShardedProposal(model, head, ids, 1., None, True)
        for i in range(k):
            packed = sampler.draw(base, torch.zeros_like(base), i, 0, 4)
            ids[:, i] = 0xFFFFFF - (packed & 0xFFFFFF)
        draws.append(ids.clone())
        torch.testing.assert_close(sampler.probabilities(4, None), p.expand(n, k, -1))
    assert not torch.equal(draws[0], draws[1])
    actual = torch.cat(draws).flatten().bincount(minlength=4) / (n * k * len(draws))
    torch.testing.assert_close(actual, p, rtol=0, atol=.04)


if __name__ == '__main__':
    mp.start_processes(_check_group, args=(8, sys.argv[1]), nprocs=8, start_method='fork')
    _check_categorical()
