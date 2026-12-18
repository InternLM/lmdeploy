# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""TurboMind float-lane linear modules (NVFP4 and CT FP8).

Kernel-level numeric proof on SM86: checkpoint-layout bundles packed through
the PT route reconstruct the fp32 reference. Loader tests cover the
checkpoint-suffix parameter names and the per-shard global-scale routing.
"""
import sys
from pathlib import Path

import pytest
import torch

from lmdeploy import turbomind

if not turbomind.is_available():
    pytest.skip('TurboMind is not built', allow_module_level=True)

from lmdeploy.pytorch.nn.linear.tm_quant import MergedTmQuantLinear, QKVTmQuantLinear, TmQuantLinear  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[2] / 'turbomind'))
from nvfp4_reference import _dequant_nvfp4_core, _quantize_nvfp4_core  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')


def _dequant_nvfp4(codes_packed: torch.Tensor, scales: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    """Fp32 reconstruction of a raw NVFP4 bundle -> [N, K]."""
    return _dequant_nvfp4_core(codes_packed, scales, global_scale)


def _quantize_nvfp4(w_dense: torch.Tensor):
    """Quantize a [N, K] dense weight to the raw checkpoint bundle (fp8
    scales)."""
    bits, scale, global_scale = _quantize_nvfp4_core(w_dense)
    return bits, scale.to(torch.float8_e4m3fn), global_scale


class TestNvfp4Linear:

    def test_plain_matches_reference(self):
        torch.manual_seed(0)
        K, N = 512, 256
        module = TmQuantLinear(K, N, lane='nvfp4', bias=False, device=torch.device('cuda')).cuda()
        bits, scale, gs = _quantize_nvfp4(torch.randn(N, K) * 0.05)
        module.weight_packed.data.copy_(bits)
        module.weight_scale.data.copy_(scale)
        module.weight_global_scale.data[0] = gs
        module.update_weights()

        x = torch.randn(8, K, dtype=torch.bfloat16, device='cuda')
        out = module(x)
        w_ref = _dequant_nvfp4(bits.cuda(), scale.cuda(), gs.cuda())
        ref = x.float() @ w_ref.T
        err = (out.float() - ref).abs().max().item()
        assert out.dtype == torch.bfloat16
        assert err < 1e-2 * ref.abs().max().item() + 0.05, err

    def test_quantizer_produces_nonzero_codes(self):
        """Dropping the gs factor (the historical bug) collapsed every
        magnitude code onto zero, making the kernel proof above vacuous."""
        torch.manual_seed(0)
        w = torch.randn(64, 512) * 0.05
        bits, scale, gs = _quantize_nvfp4(w)
        codes = torch.stack(((bits & 0xF).long(), (bits >> 4).long()), dim=-1).view(64, 512)
        nz_mag = ((codes & 0x7) != 0).float().mean().item()
        assert nz_mag > 0.3, nz_mag
        w_ref = _dequant_nvfp4(bits, scale, gs)
        assert w_ref.abs().max() > 0

    def test_plain_wrong_global_scale_is_loud(self):
        """Reloading the same bundle with a wrong scale must move the output
        far from the reference; with all-zero codes this passes vacuously."""
        torch.manual_seed(0)
        K, N = 512, 256
        module = TmQuantLinear(K, N, lane='nvfp4', bias=False, device=torch.device('cuda')).cuda()
        bits, scale, gs = _quantize_nvfp4(torch.randn(N, K) * 0.05)
        module.weight_packed.data.copy_(bits)
        module.weight_scale.data.copy_(scale)
        module.weight_global_scale.data[0] = gs
        module.update_weights()

        x = torch.randn(8, K, dtype=torch.bfloat16, device='cuda')
        ref = x.float() @ _dequant_nvfp4(bits.cuda(), scale.cuda(), gs.cuda()).T
        out = module(x)
        err_ok = (out.float() - ref).abs().max().item()
        assert err_ok < 1e-2 * ref.abs().max().item() + 0.05, err_ok

        # Same codes, epilogue factor off by 8x.
        module.weight_global_scale.data[0] = gs * 8
        module.update_weights()
        err_wrong = (module(x).float() - ref).abs().max().item()
        assert err_wrong > 0.5 * ref.abs().max().item(), (err_ok, err_wrong)

    def test_gs_less_bundle_raises_at_prepare(self):
        """A checkpoint bundle with no global scale for a shard must fail
        loudly at update_weights; previously the never-loaded slot kept its
        initializer garbage and the epilogue silently skipped the multiply
        (output off by gs)."""
        K, N = 512, 256
        module = TmQuantLinear(K, N, lane='nvfp4', bias=False, device=torch.device('cuda')).cuda()
        bits, scale, gs = _quantize_nvfp4(torch.randn(N, K) * 0.05)
        module.weight_packed.data.copy_(bits)
        module.weight_scale.data.copy_(scale)
        # No gs load: the slot stays at its NaN initializer.
        assert not bool(torch.isfinite(module.weight_global_scale).all())
        with pytest.raises(ValueError, match='uninitialized'):
            module.update_weights()

        # Loading the scale clears the gate.
        module.weight_global_scale.data[0] = gs
        module.update_weights()

    def test_param_names_match_checkpoint_suffixes(self):
        module = TmQuantLinear(256, 64, lane='nvfp4', bias=False, device=torch.device('cuda'))
        names = dict(module.named_parameters())
        assert 'weight_packed' in names and 'weight_scale' in names
        assert 'weight_global_scale' in names
        assert names['weight_packed'].dtype == torch.uint8
        assert names['weight_packed'].shape == (64, 128)
        assert names['weight_scale'].dtype == torch.float8_e4m3fn
        assert names['weight_scale'].shape == (64, 16)
        assert names['weight_global_scale'].shape == (1, )

    def test_merged_keeps_per_shard_global_scales(self):
        torch.manual_seed(0)
        K, N = 256, 128
        module = MergedTmQuantLinear(K, [N, N], lane='nvfp4', bias=False, device=torch.device('cuda')).cuda()
        assert module.num_shards == 2
        bundles = []
        for shard in range(2):
            bits, scale, _ = _quantize_nvfp4(torch.randn(N, K) * 0.05)
            module.weight_packed.data.split(module.all_out_features, 0)[shard].copy_(bits.cuda())
            module.weight_scale.data.split(module.all_out_features, 0)[shard].copy_(scale.cuda())
            bundles.append((bits.cuda(), scale.cuda()))
        # loader routing: shard ids map into the fused parameter rows and
        # each shard's GEMM applies its own slot's scale; with collapsed
        # codes this proof used to pass vacuously
        module.global_scale_loader(module.weight_global_scale, torch.tensor(4.5), shard_id=0)
        module.global_scale_loader(module.weight_global_scale, torch.tensor(8.0), shard_id=1)
        assert module.weight_global_scale.tolist() == [4.5, 8.0]
        module.update_weights()

        x = torch.randn(4, K, dtype=torch.bfloat16, device='cuda')
        refs = [
            x.float() @ _dequant_nvfp4(b, s, torch.tensor(g).cuda()).T
            for (b, s), g in zip(bundles, module.weight_global_scale.tolist())
        ]
        ref = torch.cat(refs, dim=-1)
        out = module(x)
        err = (out.float() - ref).abs().max().item()
        assert err < 1e-2 * ref.abs().max().item() + 0.05, err


class TestQkvGlobalScale:
    """A fused QKV checkpoint module carries ONE per-tensor global scale; every
    shard that packs it must receive it."""

    def _make_module(self):
        K = 256
        module = QKVTmQuantLinear(K, 4, 2, 32, 32, lane='nvfp4', bias=False, device=torch.device('cuda')).cuda()
        assert list(module.get_qkv_out_feautures()) == [128, 64, 64]
        return module, K

    def test_fused_single_global_scale_reaches_all_shards(self):
        torch.manual_seed(0)
        module, K = self._make_module()
        sections = module.get_qkv_out_feautures()
        bits, scale, gs = _quantize_nvfp4(torch.randn(sum(sections), K) * 0.05)
        module.weight_packed.data.copy_(bits)
        module.weight_scale.data.copy_(scale)
        # fused checkpoint style: one key, no shard id
        module.global_scale_loader(module.weight_global_scale, gs)
        assert module.weight_global_scale.tolist() == pytest.approx([gs.item()] * 3)
        module.update_weights()

        x = torch.randn(4, K, dtype=torch.bfloat16, device='cuda')
        out = module(x)
        ref = x.float() @ _dequant_nvfp4(bits.cuda(), scale.cuda(), gs.cuda()).T
        assert torch.isfinite(out).all()
        err = (out.float() - ref).abs().max().item()
        assert err < 1e-2 * ref.abs().max().item() + 0.05, err

    def test_shard_id_routing_stays_per_slot(self):
        """Unfused checkpoints (separate q/k/v keys) keep their distinct per-
        tensor scales in their own slots."""
        module, _ = self._make_module()
        module.global_scale_loader(module.weight_global_scale, torch.tensor(4.5), shard_id='q')
        module.global_scale_loader(module.weight_global_scale, torch.tensor(8.0), shard_id='k')
        module.global_scale_loader(module.weight_global_scale, torch.tensor(16.0), shard_id='v')
        assert module.weight_global_scale.tolist() == [4.5, 8.0, 16.0]


class TestCtFp8Linear:

    def test_plain_per_channel_matches_reference(self):
        torch.manual_seed(0)
        K, N = 512, 256
        module = TmQuantLinear(K, N, lane='ct_fp8', bias=False, device=torch.device('cuda')).cuda()
        w = (torch.randn(N, K) * 0.05).to(torch.float8_e4m3fn).cuda()
        s = (torch.rand(N, 1).bfloat16() * 0.01 + 0.005).cuda()
        module.weight.data.copy_(w)
        module.weight_scale.data.copy_(s)
        module.update_weights()

        x = torch.randn(8, K, dtype=torch.bfloat16, device='cuda')
        out = module(x)
        ref = x.float() @ w.float().T * s.float().T
        err = (out.float() - ref).abs().max().item()
        assert out.dtype == torch.bfloat16
        assert err < 1e-2 * ref.abs().max().item() + 0.05, err

    def test_blocked_lane_matches_reference(self):
        torch.manual_seed(0)
        K, N = 512, 256
        module = TmQuantLinear(K, N, lane='ct_fp8', fp8_blocked=True, bias=False,
                               device=torch.device('cuda')).cuda()
        assert module.weight_scale.shape == (2, 4)  # [N/128, K/128]
        w = (torch.randn(N, K) * 0.05).to(torch.float8_e4m3fn).cuda()
        # Blocked checkpoint scales: [ceil(N/128), ceil(K/128)], one scale
        # per output block per input group.
        s = (torch.rand(N // 128, K // 128).bfloat16() * 0.01 + 0.005).cuda()
        module.weight.data.copy_(w)
        module.weight_scale.data.copy_(s)
        module.update_weights()

        x = torch.randn(8, K, dtype=torch.bfloat16, device='cuda')
        out = module(x)
        expanded = s.float().repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[:N, :K]
        ref = x.float() @ (w.float() * expanded).T
        err = (out.float() - ref).abs().max().item()
        assert err < 1e-2 * ref.abs().max().item() + 0.05, err

    def test_param_names_match_checkpoint_suffixes(self):
        module = TmQuantLinear(256, 64, lane='ct_fp8', bias=False, device=torch.device('cuda'))
        names = dict(module.named_parameters())
        assert 'weight' in names and 'weight_scale' in names
        assert names['weight'].dtype == torch.float8_e4m3fn
        assert names['weight_scale'].shape == (64, 1)
        assert names['weight_scale'].dtype == torch.bfloat16

    def test_blocked_tp_is_rejected(self, monkeypatch):
        from types import SimpleNamespace

        from lmdeploy.pytorch.config import TPMode
        from lmdeploy.pytorch.nn.linear import base as linear_base
        from lmdeploy.pytorch.nn.linear import utils as linear_utils

        # At tp=1, is_tp=True coerces down and is accepted.
        mod = TmQuantLinear(256, 64, lane='ct_fp8', fp8_blocked=True, bias=False, device=torch.device('cuda'),
                            is_tp=True)
        assert mod.tp == 1

        # At tp=2, blocked CT FP8 TP sharding is rejected.
        for target in (linear_base, linear_utils):
            monkeypatch.setattr(target, 'get_tp_world_rank', lambda layer_type=None: (2, 0))
        monkeypatch.setattr(
            linear_base,
            'get_dist_manager',
            lambda: SimpleNamespace(
                current_config=lambda: SimpleNamespace(get_tp_by_layer=lambda lt: (2, TPMode.DEFAULT)),
                current_context=lambda: SimpleNamespace(dist_config=SimpleNamespace(mlp_tp=2, attn_tp=2)),
            ),
        )
        monkeypatch.setattr(
            linear_base,
            'get_dist_group',
            lambda layer_type='attn': SimpleNamespace(gpu_group=None, gpu_gather_group=None),
        )
        with pytest.raises(NotImplementedError, match='Blocked CT FP8 TP sharding'):
            TmQuantLinear(256, 64, lane='ct_fp8', fp8_blocked=True, bias=False, device=torch.device('cuda'),
                          is_tp=True)


class TestEnvGates:

    def test_off_is_loud(self, monkeypatch):
        monkeypatch.setenv('LMDEPLOY_TM_KERNELS', 'nvfp4=off')
        with pytest.raises(RuntimeError, match='no native fallback'):
            TmQuantLinear(256, 64, lane='nvfp4', bias=False, device=torch.device('cuda'))

    def test_ct_fp8_off_is_loud(self, monkeypatch):
        monkeypatch.setenv('LMDEPLOY_TM_KERNELS', 'ct_fp8=off')
        with pytest.raises(RuntimeError, match='no native fallback'):
            TmQuantLinear(256, 64, lane='ct_fp8', bias=False, device=torch.device('cuda'))


class TestCpuResidency:
    """B6: the checkpoint-layout quant params are the CPU source of truth
    (single occupancy); module moves must not re-upload them, and packing
    goes through the channel's device-agnostic prepare_weight."""

    def test_params_stay_cpu_through_module_moves(self):
        module = TmQuantLinear(256, 64, lane='nvfp4', bias=True, device=torch.device('cuda')).cuda()
        assert module.cpu_resident
        assert module.weight_packed.device.type == 'cpu'
        assert module.weight_scale.device.type == 'cpu'
        assert module.weight_global_scale.device.type == 'cpu'
        # bias travels with the module: forward adds it python-side
        assert module.bias.device.type == 'cuda'

    def test_fp8_lane_params_stay_cpu(self):
        module = TmQuantLinear(256, 64, lane='ct_fp8', bias=False, device=torch.device('cuda')).cuda()
        assert module.weight.device.type == 'cpu'
        assert module.weight_scale.device.type == 'cpu'


class TestCpuResidentFloatLane:
    """MLA absorption builds its kv_b projection with cpu_resident=False:

    the float-lane params stay device-resident, the packed forward stays correct, and get_unquantized_weight returns
    exactly [N, K].
    """

    def test_device_resident_params_and_accessor_shape(self):
        torch.manual_seed(0)
        K, N = 512, 256
        module = TmQuantLinear(K, N, lane='nvfp4', bias=False, device=torch.device('cuda'),
                               cpu_resident=False)
        bits, scale, gs = _quantize_nvfp4(torch.randn(N, K) * 0.05)
        module.weight_packed.data.copy_(bits.cuda())
        module.weight_scale.data.copy_(scale.cuda())
        module.weight_global_scale.data[0] = gs.cuda()
        module.update_weights()
        assert module.weight_packed.device.type == 'cuda'
        w = module.get_unquantized_weight(torch.float16)
        assert w.shape == (N, K)
        assert w.device.type == 'cuda'
        w_ref = _dequant_nvfp4(bits.cuda(), scale.cuda(), gs.cuda())
        err = (w.float() - w_ref.float()).abs().max().item()
        assert err < 1e-2 * w_ref.abs().max().item() + 0.05, err

    def test_forward_parity_device_resident(self):
        torch.manual_seed(0)
        K, N = 512, 256
        module = TmQuantLinear(K, N, lane='nvfp4', bias=False, device=torch.device('cuda'),
                               cpu_resident=False)
        bits, scale, gs = _quantize_nvfp4(torch.randn(N, K) * 0.05)
        module.weight_packed.data.copy_(bits.cuda())
        module.weight_scale.data.copy_(scale.cuda())
        module.weight_global_scale.data[0] = gs.cuda()
        module.update_weights()

        x = torch.randn(8, K, dtype=torch.bfloat16, device='cuda')
        out = module(x)
        w_ref = _dequant_nvfp4(bits.cuda(), scale.cuda(), gs.cuda())
        ref = x.float() @ w_ref.T
        err = (out.float() - ref).abs().max().item()
        assert err < 1e-2 * ref.abs().max().item() + 0.05, err

    def test_default_stays_cpu_direct(self):
        module = TmQuantLinear(256, 64, lane='nvfp4', bias=False, device=torch.device('cuda'))
        assert module.weight_packed.device.type == 'cpu'
        assert module.weight_scale.device.type == 'cpu'
