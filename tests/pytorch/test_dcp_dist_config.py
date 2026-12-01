# Copyright (c) OpenMMLab. All rights reserved.
"""Check DCP group sizes and GQA KV-head replication under DP/EP."""
from types import SimpleNamespace

import pytest

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.config import DistConfig, ModelConfig, TPMode
from lmdeploy.pytorch.engine.config_builder import ConfigBuilder


@pytest.mark.parametrize('params,expected', [
    ({}, (1, 1, 1, 1)),
    (dict(dp=8, ep=8), (8, 1, 1, 1)),
    (dict(tp=8, dcp=2), (8, 8, 8, 8)),
    (dict(tp=8, ep=8, dcp=4, attn_tp_size=8, mlp_tp_size=8, moe_tp_size=1), (8, 8, 8, 1)),
    (dict(tp=4, dp=2, ep=8, dcp=2), (8, 4, 4, 1)),
    (dict(tp=4, dp=2, ep=8, mlp_tp_size=1), (8, 4, 1, 1)),
    (dict(tp=8, dp=2, ep=8, dcp=4), (8, 4, 8, 1)),
    (dict(tp=4, dp=4, ep=8, dcp=2), (8, 2, 4, 1)),
    (dict(tp=8, dp=2, attn_tp_size=0, mlp_tp_size=0, moe_tp_size=0, dcp=2), (8, 4, 8, 8)),
    (dict(tp=8, dp=2, mlp_tp_size=4), (8, 4, 4, 8)),
    (dict(tp=8, dp=2, mlp_tp_size=4, dcp=2), (8, 4, 4, 8)),
    (dict(tp=8, dp=2, moe_tp_size=4, dcp=2), (8, 4, 8, 4)),
    (dict(tp=4, dp=2), (4, 2, 4, 4)),
])
def test_parallel_layout(params, expected):
    engine_config = PytorchEngineConfig(max_batch_size=8, **params)
    cfg = ConfigBuilder.build_dist_config(ConfigBuilder.update_engine_config(engine_config))
    assert (cfg.world_size, cfg.attn_tp, cfg.mlp_tp, cfg.moe_tp) == expected
    assert cfg.tp == cfg.attn_tp and engine_config.tp == params.get('tp', 1)
    assert cfg.mlp_tp_mode == (TPMode.DP_TP if expected[2] > expected[1] else TPMode.DEFAULT)
    assert cfg.moe_tp_mode == (TPMode.DP_TP if expected[3] > expected[1] else TPMode.DEFAULT)


@pytest.mark.parametrize('dcp', [1, 2])
@pytest.mark.parametrize('params,error', [
    (dict(dp=2, ep=8), 'attn_tp_size .*4.*requested tp .*1'),
    (dict(tp=1, dp=2, ep=8), 'attn_tp_size .*4.*requested tp .*1'),
    (dict(dp=2, mlp_tp_size=8), 'mlp_tp_size .*8.*requested tp .*1'),
    (dict(dp=2, moe_tp_size=8), 'moe_tp_size .*8.*requested tp .*1'),
    (dict(dp=2), r'world_size .*1.*dp .*2'),
    (dict(tp=6, dp=2, ep=8), 'world_size .*8.*requested tp .*6'),
    (dict(tp=8, dp=3), 'world_size .*8.*dp .*3'),
    (dict(tp=8, dp=2, attn_tp_size=2), 'attn_tp_size .*2.*world_size .*8.*dp .*2'),
    (dict(tp=8, dp=2, mlp_tp_size=2), 'mlp_tp_size .*2.*multiple of attn_tp .*4'),
    (dict(tp=8, dp=2, moe_tp_size=3), 'moe_tp_size .*3.*requested tp .*8'),
    (dict(tp=8, dp=2, ep=8, moe_tp_size=4), 'moe_tp_size must be 1 with ep=8'),
    (dict(tp=8, mlp_tp_size=4), 'mlp_tp_size must be 8 with dp=1'),
    (dict(tp=8, moe_tp_size=4), 'moe_tp_size must be 8 with dp=1'),
])
def test_invalid_parallel_layout(params, error, dcp):
    engine_config = PytorchEngineConfig(max_batch_size=8, dcp=dcp, **params)
    with pytest.raises(ValueError, match=error):
        ConfigBuilder.build_dist_config(ConfigBuilder.update_engine_config(engine_config))


@pytest.mark.parametrize('field,value', [
    ('tp', 0), ('dp', False), ('ep', -1), ('dcp', 1.5), ('dp_rank', -1), ('dp_rank', 1),
])
def test_invalid_parallel_sizes(field, value):
    for config in (PytorchEngineConfig, DistConfig):
        with pytest.raises(ValueError, match=field):
            config(**{field: value})


@pytest.mark.parametrize('field,value', [('attn_tp_size', False), ('mlp_tp_size', -1), ('moe_tp_size', 0.0)])
def test_invalid_layer_tp(field, value):
    with pytest.raises(ValueError, match=field):
        DistConfig.from_engine_config(PytorchEngineConfig(**{field: value}))


@pytest.mark.parametrize('tp,dp,dcp', [(8, 2, 8), (4, 2, 4), (8, 4, 4)])
def test_dcp_rejects_bad_attn_tp_divisibility(tp, dp, dcp):
    with pytest.raises(ValueError, match='attn_tp .*must be divisible by dcp'):
        DistConfig(tp=tp, dp=dp, dcp=dcp)


def _gqa_hf_config(num_kv_heads=4, num_heads=64):
    """Use Qwen3-235B head geometry with a device-independent test dtype."""
    return SimpleNamespace(
        model_type='qwen3_moe',
        architectures=['Qwen3MoeForCausalLM'],
        torch_dtype='float16',
        hidden_size=4096,
        head_dim=128,
        num_hidden_layers=2,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        bos_token_id=0,
        eos_token_id=1,
        vocab_size=152064,
        use_sliding_window=False,
    )


@pytest.mark.parametrize('dcp', [1, 2])
@pytest.mark.parametrize('num_kv_heads', [0, 3, 12])
def test_gqa_rejects_uneven_kv_heads_before_replication(num_kv_heads, dcp):
    hf = _gqa_hf_config(num_kv_heads=num_kv_heads, num_heads=24)
    with pytest.raises(ValueError, match='num_key_value_heads'):
        ModelConfig.from_hf_config(hf, dist_config=DistConfig(tp=8, dcp=dcp))
    assert hf.num_key_value_heads == num_kv_heads
    assert not hasattr(hf, 'num_replicate_key_value_heads')


def test_gqa_head_checks_survive_optimized_python():
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent('''
        from lmdeploy.pytorch.config import DistConfig, ModelConfig
        from tests.pytorch.test_dcp_dist_config import _gqa_hf_config

        for num_q, num_kv in [(24, 0), (24, 3), (24, 12), (30, 4), (24, 8)]:
            try:
                ModelConfig.from_hf_config(_gqa_hf_config(num_heads=num_q, num_kv_heads=num_kv),
                                           dist_config=DistConfig(tp=8, dcp=2))
            except ValueError:
                pass
            else:
                raise RuntimeError(f'Accepted Q={num_q}, KV={num_kv}, TP8/DCP2')
        for num_kv in (2, 4):
            model = ModelConfig.from_hf_config(_gqa_hf_config(num_heads=24, num_kv_heads=num_kv),
                                              dist_config=DistConfig(tp=8, dcp=2))
            if model.num_replicate_key_value_heads != 8 // num_kv:
                raise RuntimeError('Incorrect KV replication')
    ''')
    result = subprocess.run([sys.executable, '-O', '-c', script], text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize('tp,dp,dcp,replicas', [
    (8, 1, 2, 2),  # attn_tp=8 replicates each of the 4 KV heads twice: DCP2 legal
    (8, 2, 1, 1),  # attn_tp=4 owns each KV head once: dcp>1 impossible
])
def test_gqa_kv_replication_is_dp_aware(tp, dp, dcp, replicas):
    cfg = ModelConfig.from_hf_config(_gqa_hf_config(),
                                     dist_config=DistConfig(tp=tp, dp=dp, ep=1, dcp=dcp))
    assert cfg.num_replicate_key_value_heads == replicas


@pytest.mark.parametrize('ep', [1, 8])
def test_gqa_dcp_rejected_when_dp_removes_kv_replication(ep):
    """Qwen3-235B has no KV replicas under TP8/DP2."""
    dist_config = DistConfig(tp=8, dp=2, ep=ep, dcp=2)
    with pytest.raises(ValueError, match='replicated KV heads'):
        ModelConfig.from_hf_config(_gqa_hf_config(), dist_config=dist_config)


@pytest.mark.parametrize('dcp', [2, 4])
def test_gqa_replication_within_dp_ep_replica(dcp):
    dist_config = DistConfig(tp=8, dp=2, ep=8, dcp=dcp)
    hf_config = _gqa_hf_config(num_kv_heads=2)
    if dcp == 4:
        with pytest.raises(ValueError, match='KV replication factor 2 at attn_tp 4'):
            ModelConfig.from_hf_config(hf_config, dist_config=dist_config)
    else:
        model = ModelConfig.from_hf_config(hf_config, dist_config=dist_config)
        assert model.num_replicate_key_value_heads == 2
