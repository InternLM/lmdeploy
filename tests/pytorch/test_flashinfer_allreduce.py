# Copyright (c) OpenMMLab. All rights reserved.
from unittest.mock import Mock

import pytest
import torch

from lmdeploy.pytorch.backends.cuda.comm import flashinfer_allreduce as module


@pytest.mark.parametrize('shape,dtype', [((16, 4096), torch.bfloat16), ((64, 1152), torch.float16)])
def test_workspace_mismatch_preserves_inputs_and_existing_workspace(monkeypatch, shape, dtype):
    monkeypatch.setattr(module.dist, 'get_world_size', lambda group: 2)
    monkeypatch.setattr(module.dist, 'get_rank', lambda group: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (9, 0))
    provider = module.FlashInferAllReduce('group')
    provider._comm = Mock()
    provider._comm.allreduce_fusion.side_effect = lambda **kwargs: kwargs['input'] * 2
    matching = torch.ones(64, 1152, dtype=torch.bfloat16)
    assert provider.all_reduce_(matching)
    torch.testing.assert_close(matching, torch.full_like(matching, 2))
    workspace = provider._workspace

    incompatible = torch.ones(shape, dtype=dtype)
    residual = torch.full_like(incompatible, 0.5)
    weight = torch.ones(shape[-1], dtype=dtype)
    assert not provider.all_reduce_(incompatible)
    assert provider.fused_all_reduce_residual_rms_norm(incompatible, residual, weight, 1e-6) is None
    torch.testing.assert_close(incompatible, torch.ones_like(incompatible))
    torch.testing.assert_close(residual, torch.full_like(residual, 0.5))
    provider._comm.allreduce_fusion.assert_called_once()
    assert provider._workspace is workspace
    assert not provider._disabled

    assert provider.all_reduce_(matching)
    torch.testing.assert_close(matching, torch.full_like(matching, 4))
    provider._comm.create_allreduce_fusion_workspace.assert_called_once()
    assert provider._workspace is workspace
    workspace.destroy.assert_not_called()
    provider.close()
    workspace.destroy.assert_called_once()


def test_inplace_output_avoids_copy_and_sm90_tp8_twoshot(monkeypatch):
    monkeypatch.setattr(module.dist, 'get_world_size', lambda group: 8)
    monkeypatch.setattr(module.dist, 'get_rank', lambda group: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (9, 0))
    provider = module.FlashInferAllReduce('group')
    provider._comm = Mock()

    calls = []

    def _fake_ar(**kwargs):
        calls.append(kwargs)
        out = kwargs['output']
        assert out is kwargs['input']
        out.mul_(2)
        return out

    provider._comm.allreduce_fusion.side_effect = _fake_ar

    # C=1 (10 KiB <= 512 KiB): one-shot, in-place without extra copy.
    t1 = torch.ones(1, 5120, dtype=torch.bfloat16)
    assert provider.all_reduce_(t1)
    torch.testing.assert_close(t1, torch.full_like(t1, 2))
    assert calls[-1]['use_oneshot'] is True

    # C=64 (640 KiB), C=128 (1.28 MiB), & C=64 Q=6 verify (384 tok = 3.75 MiB):
    # admitted under 4 MiB SM90 TP8 cap using two-shot.
    for bsz in (64, 128, 384):
        tb = torch.ones(bsz, 5120, dtype=torch.bfloat16)
        assert provider.all_reduce_(tb)
        torch.testing.assert_close(tb, torch.full_like(tb, 2))
        assert calls[-1]['use_oneshot'] is False

    # Above 4 MiB (e.g., 512 * 5120 * 2 = 5.0 MiB): cleanly rejected for NCCL fallback.
    t512 = torch.ones(512, 5120, dtype=torch.bfloat16)
    assert not provider.all_reduce_(t512)
    torch.testing.assert_close(t512, torch.ones_like(t512))

    # Narrow batch <= tp_size above one_shot_max_size stays one-shot (two-shot requires T > tp_size).
    provider._one_shot_max_size = 1024
    t8 = torch.ones(8, 5120, dtype=torch.bfloat16)
    assert provider.all_reduce_(t8)
    assert calls[-1]['use_oneshot'] is True
    provider.close()


def test_workspace_creation_collective_vote_peer_failure_disables_all_ranks(monkeypatch):
    monkeypatch.setattr(module.dist, 'is_available', lambda: True)
    monkeypatch.setattr(module.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(module.dist, 'get_world_size', lambda group: 4)
    monkeypatch.setattr(module.dist, 'get_rank', lambda group: 0)
    monkeypatch.setattr(module.dist, 'get_backend', lambda group: 'gloo')
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (9, 0))

    vote_calls = []

    def _peer_failed_vote(tensor, op=None, group=None):
        vote_calls.append((int(tensor.item()), tensor.device.type, op, group))
        # Simulate another TP rank voting 0 while rank 0 succeeded locally (1).
        tensor.zero_()

    monkeypatch.setattr(module.dist, 'all_reduce', _peer_failed_vote)

    provider = module.FlashInferAllReduce('tp_cpu_group')
    provider._comm = Mock()
    local_ws = Mock()
    provider._comm.create_allreduce_fusion_workspace.return_value = local_ws

    x = torch.ones(8, 5120, dtype=torch.bfloat16)
    assert provider.all_reduce_(x) is False
    assert vote_calls == [(1, 'cpu', module.dist.ReduceOp.MIN, 'tp_cpu_group')]
    local_ws.destroy.assert_called_once()
    assert provider._workspace is None
    assert provider._disabled is True
    provider._comm.allreduce_fusion.assert_not_called()
    torch.testing.assert_close(x, torch.ones_like(x))


def test_workspace_creation_collective_vote_local_failure_still_participates(monkeypatch):
    monkeypatch.setattr(module.dist, 'is_available', lambda: True)
    monkeypatch.setattr(module.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(module.dist, 'get_world_size', lambda group: 4)
    monkeypatch.setattr(module.dist, 'get_rank', lambda group: 1)
    monkeypatch.setattr(module.dist, 'get_backend', lambda group: 'gloo')
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (9, 0))

    vote_calls = []

    def _record_vote(tensor, op=None, group=None):
        vote_calls.append((int(tensor.item()), tensor.device.type, op, group))

    monkeypatch.setattr(module.dist, 'all_reduce', _record_vote)

    provider = module.FlashInferAllReduce('tp_cpu_group')
    provider._comm = Mock()
    provider._comm.create_allreduce_fusion_workspace.side_effect = RuntimeError('ipc open failed')

    x = torch.ones(8, 5120, dtype=torch.bfloat16)
    assert provider.all_reduce_(x) is False
    assert vote_calls == [(0, 'cpu', module.dist.ReduceOp.MIN, 'tp_cpu_group')]
    assert provider._workspace is None
    assert provider._disabled is True


def test_workspace_creation_collective_vote_all_ok_runs_once_and_prefers_cpu_group(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(module.dist, 'is_available', lambda: True)
    monkeypatch.setattr(module.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(module.dist, 'get_world_size', lambda group: 4)
    monkeypatch.setattr(module.dist, 'get_rank', lambda group: 0)
    monkeypatch.setattr(module.dist, 'get_backend', lambda group: 'gloo')
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (9, 0))

    vote_calls = []

    def _all_ok_vote(tensor, op=None, group=None):
        vote_calls.append((int(tensor.item()), tensor.device.type, op, group))

    monkeypatch.setattr(module.dist, 'all_reduce', _all_ok_vote)

    wrapped_group = SimpleNamespace(cpu_group='inner_cpu_pg')
    provider = module.FlashInferAllReduce(wrapped_group)
    provider._comm = Mock()
    provider._comm.allreduce_fusion.side_effect = lambda **kwargs: kwargs['output']

    x = torch.ones(8, 5120, dtype=torch.bfloat16)
    assert provider.all_reduce_(x) is True
    assert provider.all_reduce_(x) is True
    assert vote_calls == [(1, 'cpu', module.dist.ReduceOp.MIN, 'inner_cpu_pg')]
    assert provider._disabled is False
    provider.close()


def test_requires_cuda_peer_visibility_aligns_auto_mega_moe_and_engram(monkeypatch):
    from types import SimpleNamespace

    from lmdeploy.pytorch.backends.cuda.comm import policy as comm_policy
    from lmdeploy.pytorch.config import DistConfig

    for name in ('enable_flashinfer_allreduce', 'enable_symm_mem_allreduce', 'enable_symm_mem_lmhead'):
        monkeypatch.setattr(comm_policy.envs, name, False)
    monkeypatch.delenv('LMDEPLOY_ENABLE_FLASHINFER_ALLREDUCE', raising=False)
    monkeypatch.delenv('LMDEPLOY_V41_MOE_BACKEND', raising=False)
    monkeypatch.delenv('LMDEPLOY_ENGRAM_PLACEMENT', raising=False)
    monkeypatch.delenv('LMDEPLOY_ENGRAM_GPU_PEER', raising=False)
    monkeypatch.setattr(comm_policy.envs, 'v41_moe_backend', 'auto')
    monkeypatch.setattr(comm_policy.envs, 'engram_placement', 'auto')
    monkeypatch.setattr(comm_policy.envs, 'engram_gpu_peer', True)

    dp8 = DistConfig(tp=1, dp=8, ep=8)
    tp8_ep8 = DistConfig(tp=8, dp=1, ep=8)
    v41_model_cfg = SimpleNamespace(hf_config=SimpleNamespace(model_type='deepseek_v41'))

    # 1. Auto MegaMoE on SM90 DP+EP (dp > 1, ep > 1, moe_tp == 1) with deep_gemm_mega installed.
    monkeypatch.setattr(comm_policy.importlib.util, 'find_spec',
                        lambda name: object() if name == 'deep_gemm_mega' else None)
    monkeypatch.setattr(comm_policy.torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(comm_policy.torch.cuda, 'get_device_capability', lambda: (9, 0))
    assert comm_policy.requires_cuda_peer_visibility(dp8, 'default') is True

    # Non-V4.1 bare TP=EP=8 (dp == 1) remains False without V4.1 marker.
    assert comm_policy.requires_cuda_peer_visibility(tp8_ep8, 'default') is False
    # DeepSeek-V4.1 TP=EP=8 enables peer visibility when SM90 MegaMoE or auto Engram applies.
    assert comm_policy.requires_cuda_peer_visibility(tp8_ep8, 'default', model_config=v41_model_cfg) is True

    # Deterministic mode disables auto MegaMoE.
    dp8_det = SimpleNamespace(
        attn_tp=1, moe_tp=1, dcp=1, dp=8, ep=8, world_size=8,
        enable_microbatch=False, communication_backend='nccl', enable_deterministic=True,
    )
    assert comm_policy.requires_cuda_peer_visibility(dp8_det, 'default') is False

    # Non-SM90 GPU or missing deep_gemm_mega or non-MegaMoE backend disables auto MegaMoE.
    monkeypatch.setattr(comm_policy.torch.cuda, 'get_device_capability', lambda: (8, 0))
    assert comm_policy.requires_cuda_peer_visibility(dp8, 'default') is False
    monkeypatch.setattr(comm_policy.torch.cuda, 'get_device_capability', lambda: (9, 0))
    monkeypatch.setenv('LMDEPLOY_V41_MOE_BACKEND', 'triton')
    assert comm_policy.requires_cuda_peer_visibility(dp8, 'default') is False
    monkeypatch.delenv('LMDEPLOY_V41_MOE_BACKEND', raising=False)
    monkeypatch.setattr(comm_policy.importlib.util, 'find_spec', lambda name: None)
    assert comm_policy.requires_cuda_peer_visibility(dp8, 'default') is False

    # 2. Auto Engram GPU placement for DeepSeek-V4.1 on 8-GPU topologies.
    monkeypatch.setenv('LMDEPLOY_V41_MOE_BACKEND', 'triton')
    assert comm_policy.requires_cuda_peer_visibility(dp8, 'default', model_config=v41_model_cfg) is True
    assert comm_policy.requires_cuda_peer_visibility(tp8_ep8, 'default', model_config=v41_model_cfg) is True
    dp8_marked = SimpleNamespace(
        attn_tp=1, moe_tp=1, dcp=1, dp=8, ep=8, world_size=8,
        enable_microbatch=False, communication_backend='nccl', _is_deepseek_v41=True,
    )
    assert comm_policy.requires_cuda_peer_visibility(dp8_marked, 'default') is True
    # < 8 GPUs stays CPU under auto Engram.
    dp4 = DistConfig(tp=1, dp=4, ep=4)
    assert comm_policy.requires_cuda_peer_visibility(dp4, 'default', model_config=v41_model_cfg) is False
    # Disabling peer Engram or forcing CPU placement disables peer visibility.
    monkeypatch.setenv('LMDEPLOY_ENGRAM_GPU_PEER', '0')
    assert comm_policy.requires_cuda_peer_visibility(dp8, 'default', model_config=v41_model_cfg) is False
    monkeypatch.delenv('LMDEPLOY_ENGRAM_GPU_PEER', raising=False)
    monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', 'cpu')
    assert comm_policy.requires_cuda_peer_visibility(dp8, 'default', model_config=v41_model_cfg) is False
