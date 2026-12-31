import os
import time
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from lmdeploy.pytorch.distributed import DefaultContext
from lmdeploy.pytorch.model_inputs import BuildModelContext
from lmdeploy.pytorch.models.patch import build_model_context
from lmdeploy.pytorch.nn import ParallelEmbedding, ParallelLMHead

requires_tp_gpus = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason='requires at least 2 CUDA devices',
)


def parallel_emb(rank: int, world_size: int, vocab_size: int, feat_size: int, padding_idx: int, dtype: torch.dtype,
                 x: torch.Tensor, weight: torch.Tensor, result_queue: mp.Queue):
    dist.init_process_group('nccl', rank=rank, world_size=world_size)
    gpu_group = dist.new_group(ranks=list(range(world_size)), backend='nccl')

    DefaultContext.attn_tp_group.rank = rank
    DefaultContext.dist_config.attn_tp = world_size
    DefaultContext.attn_tp_group.gpu_group = gpu_group

    model = ParallelEmbedding(vocab_size=vocab_size,
                              hidden_size=feat_size,
                              padding_idx=padding_idx,
                              dtype=dtype,
                              is_tp=True,
                              device=torch.device(type='cuda', index=rank))

    weight = weight.to(torch.device(type='cuda', index=rank))
    model.weight_loader(model.weight, weight)

    input = x.to(torch.device(type='cuda', index=rank))

    with torch.inference_mode():
        out = model(input)

    if rank == 0:
        result_queue.put(mp.reductions.reduce_tensor(out))

    if dist.is_initialized():
        dist.destroy_process_group()


def parallel_lm_head(rank: int, world_size: int, vocab_size: int, feat_size: int, dtype: torch.dtype,
                     x: torch.Tensor, weight: torch.Tensor, result_queue: mp.Queue):
    dist.init_process_group('nccl', rank=rank, world_size=world_size)
    gpu_group = dist.new_group(ranks=list(range(world_size)), backend='nccl')

    DefaultContext.attn_tp_group.rank = rank
    DefaultContext.dist_config.attn_tp = world_size
    DefaultContext.attn_tp_group.gpu_group = gpu_group

    device = torch.device(type='cuda', index=rank)
    model = ParallelLMHead(vocab_size=vocab_size,
                           hidden_size=feat_size,
                           dtype=dtype,
                           device=device)
    model.weight_loader(model.weight, weight)

    with torch.inference_mode():
        out = model(x.to(device))

    expected = torch.nn.functional.linear(x.to(device), weight.to(device))
    torch.testing.assert_close(out, expected)
    if rank == 0:
        result_queue.put(mp.reductions.reduce_tensor(out))

    dist.destroy_process_group()


@requires_tp_gpus
class TestEmbedding:

    @pytest.fixture
    def vocab_size(self, request):
        yield request.param

    @pytest.fixture
    def feat_size(self, request):
        yield request.param

    @pytest.fixture
    def padding_idx(self, request):
        yield request.param

    @pytest.fixture
    def dtype(self, request):
        yield request.param

    @pytest.fixture
    def tp(self, request):
        yield request.param

    @pytest.fixture
    def seqlen(self, request):
        yield request.param

    @pytest.fixture
    def weight(self, vocab_size, feat_size, dtype):
        yield torch.rand(vocab_size, feat_size, dtype=dtype)

    @pytest.fixture
    def x(self, seqlen, vocab_size):
        yield torch.randint(low=0, high=vocab_size, size=(seqlen, ), dtype=torch.int32)

    @pytest.fixture
    def gt(self, x, vocab_size, feat_size, padding_idx, dtype, weight):
        token_emb = nn.Embedding(vocab_size,
                                 feat_size,
                                 padding_idx=padding_idx,
                                 dtype=dtype,
                                 device=torch.device(type='cuda', index=0))
        token_emb.weight.data.copy_(weight)
        token_emb._fill_padding_idx_with_zero()
        input = x.to(torch.device(type='cuda', index=0))
        yield token_emb(input)

    @pytest.mark.parametrize('vocab_size', [65576, 65533, 3333], indirect=True)
    @pytest.mark.parametrize('feat_size', [4096, 768], indirect=True)
    @pytest.mark.parametrize('padding_idx', [None], indirect=True)
    @pytest.mark.parametrize('seqlen', [1024, 1011, 128], indirect=True)
    @pytest.mark.parametrize('tp', [2], indirect=True)
    @pytest.mark.parametrize('dtype', [torch.bfloat16], indirect=True)
    def test_embedding(self, vocab_size, feat_size, padding_idx, seqlen, tp, dtype, x, weight, gt):
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = '29500'
        os.environ['NCCL_SOCKET_IFNAME'] = 'lo'

        world_size = tp
        processes = []
        mp.set_start_method('spawn', force=True)
        result_queue = mp.Queue()

        for rank in range(world_size):
            p = mp.Process(target=parallel_emb,
                           args=(rank, world_size, vocab_size, feat_size, padding_idx, dtype, x, weight, result_queue))
            processes.append(p)
            p.start()
            time.sleep(0.5)

        func, args = result_queue.get()
        out = func(*args)

        for p in processes:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
                if p.is_alive():
                    p.kill()

        torch.testing.assert_close(out, gt)


@requires_tp_gpus
def test_parallel_lm_head():
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '29501'
    os.environ['NCCL_SOCKET_IFNAME'] = 'lo'

    world_size = 2
    vocab_size = 131
    feat_size = 32
    dtype = torch.bfloat16
    x = torch.rand(4, feat_size, dtype=dtype)
    weight = torch.rand(vocab_size, feat_size, dtype=dtype)

    mp.set_start_method('spawn', force=True)
    result_queue = mp.Queue()
    processes = [
        mp.Process(target=parallel_lm_head,
                   args=(rank, world_size, vocab_size, feat_size, dtype, x, weight, result_queue))
        for rank in range(world_size)
    ]
    for process in processes:
        process.start()

    func, args = result_queue.get()
    out = func(*args)
    for process in processes:
        process.join(timeout=10)
        assert process.exitcode == 0

    expected = torch.nn.functional.linear(x.cuda(), weight.cuda())
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize('model_name', ['deepseek', 'glm'])
@pytest.mark.parametrize('enabled', [False, True])
def test_fp32_lm_head(model_name, enabled):
    from lmdeploy.pytorch.models.deepseek_v32 import DeepseekV32ForCausalLM
    from lmdeploy.pytorch.models.glm_moe_dsa import GlmMoeDsaForCausalLM

    model_cls = DeepseekV32ForCausalLM if model_name == 'deepseek' else GlmMoeDsaForCausalLM
    # Zero decoder layers exercise real embedding/head construction on CPU.
    config = SimpleNamespace(vocab_size=128, hidden_size=64, pad_token_id=0, num_hidden_layers=0, num_experts_per_tok=2,
                             rms_norm_eps=1e-6, qk_rope_head_dim=8, max_position_embeddings=128,
                             rope_theta=10000., index_topk=8, tie_word_embeddings=False)
    with build_model_context(BuildModelContext(fp32_lm_head=enabled, tie_word_embeddings=False)):
        model = model_cls(config, None, dtype=torch.bfloat16, device='cpu')
    emb, head = model.get_input_embeddings(), model.lm_head
    dtype = torch.float32 if enabled else torch.bfloat16
    assert head.weight.dtype == dtype
    assert emb.weight.dtype == torch.bfloat16
    assert head.weight is not emb.weight
    generator = torch.Generator().manual_seed(123)
    weight = torch.randn(128, 64, dtype=torch.bfloat16, generator=generator)
    hidden = torch.randn(3, 64, dtype=torch.bfloat16, generator=generator)
    head.weight_loader(head.weight, weight)
    logits = head(hidden)
    expected = torch.nn.functional.linear(hidden.to(dtype), weight.to(dtype))
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
    if enabled:
        assert not torch.equal(logits, torch.nn.functional.linear(hidden, weight).float())


def test_tied_head_survives_weight_finalization_and_conversion():
    from transformers import Qwen3Config

    from lmdeploy.pytorch.models.qwen3 import Qwen3ForCausalLM
    from lmdeploy.pytorch.weight_loader.model_weight_loader import process_weights_after_loading

    config = Qwen3Config(vocab_size=128, hidden_size=64, num_hidden_layers=0, tie_word_embeddings=True)
    with build_model_context(BuildModelContext(tie_word_embeddings=True)):
        model = Qwen3ForCausalLM(config, None, dtype=torch.bfloat16, device='cpu')
    embedding = model.get_input_embeddings()
    for dtype in (torch.float32, torch.bfloat16):
        process_weights_after_loading(model)
        model.to(dtype=dtype)
        assert model.lm_head.weight is embedding.weight
        assert embedding.weight.weight_loader == embedding.weight_loader


@pytest.mark.parametrize('tied', [True, False])
def test_internlm2_repeated_weight_refresh(tied):
    from lmdeploy.pytorch.models.internlm2 import InternLM2ForCausalLM
    from lmdeploy.pytorch.weight_loader.model_weight_loader import process_weights_after_loading

    config = SimpleNamespace(vocab_size=128, hidden_size=64, pad_token_id=None, num_hidden_layers=0,
                             rms_norm_eps=1e-6, num_attention_heads=4, max_position_embeddings=128,
                             tie_word_embeddings=tied)
    with build_model_context(BuildModelContext(tie_word_embeddings=tied)):
        model = InternLM2ForCausalLM(config, None, dtype=torch.float32, device='cpu')
    for value in (1., 2.):
        embedding = torch.full((128, 64), value)
        weights = [('model.tok_embeddings.weight', embedding), ('output.weight', -embedding)]
        model.load_weights(weights if value == 1. else reversed(weights))
        process_weights_after_loading(model)
        assert (model.output.weight is model.get_input_embeddings().weight) == tied
        torch.testing.assert_close(model.output.weight, embedding if tied else -embedding)

    output = torch.full((128, 64), 3.)
    model.load_weights(iter([('output.weight', output)]))
    process_weights_after_loading(model)
    torch.testing.assert_close(model.output.weight, output)
    torch.testing.assert_close(model.get_input_embeddings().weight, output if tied else embedding)
    assert (model.output.weight is model.get_input_embeddings().weight) == tied
