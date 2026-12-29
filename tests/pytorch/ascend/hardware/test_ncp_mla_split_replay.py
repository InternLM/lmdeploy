# Copyright (c) OpenMMLab. All rights reserved.
"""MLA split-prefill bucket replay across different live token counts."""
import pytest
import torch

torch_npu = pytest.importorskip('torch_npu')
if not torch.npu.is_available():
    pytest.skip('Ascend NPU is required', allow_module_level=True)

from lmdeploy.pytorch.backends.ascend.graph_runner.piecewise import (  # noqa: E402
    PaddedTensorOutputAdapter,
    eager_boundary,
    piecewise_graph_execution,
    trace_piecewise_npu_graph,
)
from lmdeploy.pytorch.models.ncp.layers import NCPMLAttention  # noqa: E402


class _FakeProjection:

    def __init__(self, table):
        self.table = table
        self.proj_calls = []

    def forward_compact_projection(self, query, key, positions, inv_freq, factor, weights, ckw=None):
        cap = query.shape[0]
        self.proj_calls.append((query.shape[0], positions.shape[0]))
        pos = positions.to(query.dtype).unsqueeze(1)
        q_all = (query[:, :2] + pos).unsqueeze(1).contiguous()          # [cap, 1, 2]
        record = (key[:, :4] + pos).contiguous()                         # [cap, 4]
        scale = torch.ones((cap, 1), dtype=query.dtype, device=query.device)
        return q_all, record, scale

    def forward_compact_page_attend(self, q_all, record_all, scale_new, positions, latent, scale,
                                    metadata, history_lengths, query_lengths, weights, ckw):
        live = q_all.shape[0]
        write_pos = positions[:live].to(torch.long)
        self.table.index_copy_(0, write_pos, record_all[:live])
        read = self.table.index_select(0, write_pos)
        out = (q_all + read[:, :2].unsqueeze(1)).contiguous()
        return out

    def project_output(self, hidden, weight, *, decoding=False):
        return hidden * weight


class _OutProj:

    def __init__(self, weight):
        self.weight = weight


def _make_attention(bucket, table):
    attn = object.__new__(NCPMLAttention)
    attn.config = type('C', (), {'hidden_size': 4})()
    attn.compact_cache = True
    attn.content_key_weight = torch.zeros(1, device='npu')
    attn.mla_projection = _FakeProjection(table)
    attn.out_proj = _OutProj(torch.ones(2, device='npu', dtype=torch.bfloat16))
    attn._projection_weights = lambda: None
    attn.get_kv_caches = lambda block_caches: (None, None)
    attn._mla_split_enabled = lambda: True
    attn._page_attend = eager_boundary(
        adapter_factory=PaddedTensorOutputAdapter,
        reuse_bridge_after_next_step=True,
    )(NCPMLAttention._page_attend_eager)
    return attn


def _metadata(bucket_size, n, buffer):
    positions = torch.arange(n, dtype=torch.long, device='npu')
    buffer.zero_()
    buffer[:n].copy_(positions)
    return type('Meta', (), {
        'positions_buffer': buffer,
        'positions': positions,
        'inv_freq': torch.zeros(4, dtype=torch.float32, device='npu'),
        'attention_factor': 1.0,
        'attention': type('Attn', (), {'is_decoding': False})(),
        'history_lengths': (n,),
        'query_lengths': (n,),
    })()


@pytest.mark.parametrize('capture_tokens,replay_tokens', [(1, 4), (4, 1)])
def test_mla_split_same_bucket_replay_one_to_four_and_back(capture_tokens, replay_tokens):
    bucket = 4
    buffer = torch.zeros(1024, dtype=torch.long, device='npu')
    table = torch.zeros((32, 4), dtype=torch.bfloat16, device='npu')
    attn = _make_attention(bucket, table)
    x = torch.arange(bucket * 4, dtype=torch.bfloat16, device='npu').reshape(bucket, 4) * 0.01
    k = torch.arange(bucket * 4, dtype=torch.bfloat16, device='npu').reshape(bucket, 4) * 0.02
    meta_capture = _metadata(bucket, capture_tokens, buffer)

    def run(x_in, k_in):
        with piecewise_graph_execution(capture_tokens, bucket):
            return attn._forward_split(x_in, k_in, meta_capture, None)

    plan = trace_piecewise_npu_graph(run, (x, k), warmup_iterations=1, frame_inputs={'metadata': meta_capture})
    # replay with a different live token count in the same bucket
    meta_replay = _metadata(bucket, replay_tokens, buffer)
    xr = x.clone()
    kr = k.clone()
    xr[:replay_tokens] = xr[:replay_tokens] + 0.5
    kr[:replay_tokens] = kr[:replay_tokens] + 0.25
    table.zero_()

    def bind(static_inputs):
        static_inputs[0].copy_(xr)
        static_inputs[1].copy_(kr)

    with piecewise_graph_execution(replay_tokens, bucket):
        out = plan.replay_with_input_binder(bind, {'metadata': meta_replay})
    torch.npu.synchronize()
    out_replay = out[:replay_tokens].float().clone()
    table_replay = table.clone()

    # eager reference for the same replay step
    table.zero_()
    meta_eager = _metadata(bucket, replay_tokens, buffer)
    with piecewise_graph_execution(replay_tokens, bucket):
        eager = attn._forward_split(xr, kr, meta_eager, None)
    torch.npu.synchronize()
    eager = eager[:replay_tokens].float()
    torch.testing.assert_close(out_replay, eager, rtol=0, atol=0)
    torch.testing.assert_close(table_replay[:replay_tokens], table[:replay_tokens], rtol=0, atol=0)
    assert torch.isfinite(out_replay).all()
