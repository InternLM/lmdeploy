# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for Qwen3_5GatedDeltaNet._patch_qkv_weight_loader TP sharding."""

from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.models.qwen3_5 import Qwen3_5GatedDeltaNet
from lmdeploy.pytorch.nn.linear.awq import AwqLinear


def _make_fake_awq(in_features: int, out_features: int, group_size: int, world_size: int, rank: int,
                   float_qzeros: bool = False):
    mod = object.__new__(AwqLinear)
    torch.nn.Module.__init__(mod)
    mod.is_tp = world_size > 1
    mod.elem_per_int = 8
    mod.group_size = group_size
    mod.in_features = in_features
    mod.out_features = out_features // world_size
    mod.get_tp_world_rank = lambda: (world_size, rank)
    mod.qweight = torch.nn.Parameter(
        torch.empty((in_features, mod.out_features // 8), dtype=torch.int32), requires_grad=False)
    mod.scales = torch.nn.Parameter(
        torch.empty((in_features // group_size, mod.out_features), dtype=torch.float32), requires_grad=False)
    qz_dtype = torch.float32 if float_qzeros else torch.int32
    qz_cols = mod.out_features if float_qzeros else mod.out_features // 8
    mod.qzeros = torch.nn.Parameter(
        torch.empty((in_features // group_size, qz_cols), dtype=qz_dtype), requires_grad=False)
    mod.bias = torch.nn.Parameter(torch.empty((mod.out_features,), dtype=torch.float32), requires_grad=False)
    return mod


@pytest.mark.parametrize('float_qzeros', [False, True])
def test_qkv_weight_loader_awq_tp2(float_qzeros):
    key_dim, val_dim = 64, 192
    out_dim = 2 * key_dim + val_dim  # 320
    in_dim, gs = 128, 32
    gdn = SimpleNamespace(key_dim=key_dim, value_dim=val_dim)

    full_qw = torch.arange(in_dim * (out_dim // 8), dtype=torch.int32).view(in_dim, out_dim // 8)
    full_sc = torch.arange((in_dim // gs) * out_dim, dtype=torch.float32).view(in_dim // gs, out_dim)
    qz_cols = out_dim if float_qzeros else out_dim // 8
    full_qz = (torch.arange((in_dim // gs) * qz_cols,
                            dtype=torch.float32 if float_qzeros else torch.int32) + 1000).view(
        in_dim // gs, qz_cols)
    full_b = torch.arange(out_dim, dtype=torch.float32)

    for rank in (0, 1):
        mod = _make_fake_awq(in_dim, out_dim, gs, world_size=2, rank=rank, float_qzeros=float_qzeros)
        Qwen3_5GatedDeltaNet._patch_qkv_weight_loader(gdn, mod)
        mod.qweight.weight_loader(mod.qweight, full_qw)
        mod.scales.weight_loader(mod.scales, full_sc)
        mod.qzeros.weight_loader(mod.qzeros, full_qz)
        mod.bias.weight_loader(mod.bias, full_b)

        k8, v8 = key_dim // 8, val_dim // 8
        exp_qw = torch.cat([
            full_qw[:, rank * (k8 // 2):(rank + 1) * (k8 // 2)],
            full_qw[:, k8 + rank * (k8 // 2):k8 + (rank + 1) * (k8 // 2)],
            full_qw[:, 2 * k8 + rank * (v8 // 2):2 * k8 + (rank + 1) * (v8 // 2)],
        ], dim=1)
        assert torch.equal(mod.qweight, exp_qw)

        exp_sc = torch.cat([
            full_sc[:, rank * (key_dim // 2):(rank + 1) * (key_dim // 2)],
            full_sc[:, key_dim + rank * (key_dim // 2):key_dim + (rank + 1) * (key_dim // 2)],
            full_sc[:, 2 * key_dim + rank * (val_dim // 2):2 * key_dim + (rank + 1) * (val_dim // 2)],
        ], dim=1)
        assert torch.equal(mod.scales, exp_sc)

        if float_qzeros:
            exp_qz = torch.cat([
                full_qz[:, rank * (key_dim // 2):(rank + 1) * (key_dim // 2)],
                full_qz[:, key_dim + rank * (key_dim // 2):key_dim + (rank + 1) * (key_dim // 2)],
                full_qz[:, 2 * key_dim + rank * (val_dim // 2):2 * key_dim + (rank + 1) * (val_dim // 2)],
            ], dim=1)
        else:
            exp_qz = torch.cat([
                full_qz[:, rank * (k8 // 2):(rank + 1) * (k8 // 2)],
                full_qz[:, k8 + rank * (k8 // 2):k8 + (rank + 1) * (k8 // 2)],
                full_qz[:, 2 * k8 + rank * (v8 // 2):2 * k8 + (rank + 1) * (v8 // 2)],
            ], dim=1)
        assert torch.equal(mod.qzeros, exp_qz)

        exp_b = torch.cat([
            full_b[rank * (key_dim // 2):(rank + 1) * (key_dim // 2)],
            full_b[key_dim + rank * (key_dim // 2):key_dim + (rank + 1) * (key_dim // 2)],
            full_b[2 * key_dim + rank * (val_dim // 2):2 * key_dim + (rank + 1) * (val_dim // 2)],
        ], dim=0)
        assert torch.equal(mod.bias, exp_b)


def test_qkv_weight_loader_blocked_fp8_tp2():
    key_dim, val_dim = 256, 512
    out_dim = 2 * key_dim + val_dim  # 1024
    in_dim, bs = 256, 128
    gdn = SimpleNamespace(key_dim=key_dim, value_dim=val_dim)

    class _FakeFP8(torch.nn.Module):
        def __init__(self, rank: int):
            super().__init__()
            self.is_tp = True
            self.block_size = bs
            self._rank = rank
            self.weight = torch.nn.Parameter(torch.empty((out_dim // 2, in_dim)), requires_grad=False)
            self.weight_scale_inv = torch.nn.Parameter(
                torch.empty((out_dim // 2 // bs, in_dim // bs)), requires_grad=False)

        def get_tp_world_rank(self):
            return 2, self._rank

        def setup_loaders(self):
            self.weight.weight_loader = self.weight_loader
            self.weight._weight_type = 'qweight'
            self.weight_scale_inv.weight_loader = self.weight_loader
            self.weight_scale_inv._weight_type = 'scales'

    full_w = torch.arange(out_dim * in_dim, dtype=torch.float32).view(out_dim, in_dim)
    full_s = torch.arange((out_dim // bs) * (in_dim // bs), dtype=torch.float32).view(out_dim // bs, in_dim // bs)
    mod = _FakeFP8(rank=1)
    Qwen3_5GatedDeltaNet._patch_qkv_weight_loader(gdn, mod)
    mod.weight.weight_loader(mod.weight, full_w)
    mod.weight_scale_inv.weight_loader(mod.weight_scale_inv, full_s)
    exp_s = torch.cat([full_s[1:2], full_s[3:4], full_s[6:8]], dim=0)
    assert torch.equal(mod.weight_scale_inv, exp_s)
