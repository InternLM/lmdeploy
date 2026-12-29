# Copyright (c) OpenMMLab. All rights reserved.
"""Unit tests for DeepSeek-V4.1 Engram hashing, range loader, and two-pass
hook."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import mmap
import multiprocessing as mp
import os.path as osp
import socket
import tempfile
from functools import lru_cache
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.backends.default.v41_engram import _dequant_fp8_e8m0_cpu
from lmdeploy.pytorch.distributed import DistGroup
from lmdeploy.pytorch.models.deepseek_v41.engram import (
    EngramHasher,
    EngramLayout,
    V41Engram,
    build_compressed_token_map,
    is_prime,
    resolve_engram_placement,
)
from lmdeploy.pytorch.models.deepseek_v41.engram_loader import (
    _PERSISTENT_CPU_SHM_CACHE,
    PeerTableHandle,
    ShmTableHandle,
    _build_peer_pointer_tensors,
    build_engram_s3_client,
    check_intra_node_nvlink_p2p,
    clear_local_host_cpu_group_cache,
    clear_local_host_gpu_group_cache,
    clear_persistent_engram_shm_cache,
    get_local_host_cpu_group,
    get_local_host_gpu_group,
    load_engram_weights,
    resolve_engram_tensor_locs,
    unwrap_dist_group,
)
from lmdeploy.pytorch.weight_loader.model_weight_loader import ModelWeightLoader

_META_DIR = '/work/scratch/meta'
_HAS_META = osp.isfile(osp.join(_META_DIR, 'tokenizer.json')) and osp.isfile(
    osp.join(_META_DIR, 'inference', 'engram.py'))
_EXPECTED_SHA256 = 'c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481'
_REAL_S3_ENDPOINT = 'http://hdd2.h.pjlab.org.cn:8060'
_REAL_S3_URI = 's3://pjlab-shared-public/public-models/deepseek-ai/DeepSeek-V4.1-Flash-1214'


def _has_fp8_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)


@lru_cache(maxsize=1)
def _can_cuda_host_register_uva() -> bool:
    if not _has_fp8_cuda():
        return False
    handle = None
    try:
        shm_dir = '/dev/shm' if osp.isdir('/dev/shm') else None
        with tempfile.TemporaryFile(dir=shm_dir) as tmp:
            tmp.truncate(4096)
            mm = mmap.mmap(tmp.fileno(), 4096)
        handle = ShmTableHandle(mm, '<uva-probe>', unlinked=True)
        ok, _ = handle.register_uva((16, 64), (16, 2), 2048, 4096, device='cuda:0')
        if ok:
            handle.unregister_uva()
        return bool(ok)
    except Exception:
        return False
    finally:
        if handle is not None:
            handle.close()


def _load_ref_engram_module():
    spec = importlib.util.spec_from_file_location('ref_dsv41_engram', osp.join(_META_DIR, 'inference', 'engram.py'))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_fake_s3_client(file_map: dict[tuple[str, str], bytes], calls: list[dict] | None = None):
    class _Body:

        def __init__(self, data: bytes):
            self._bio = io.BytesIO(data)

        def read(self, n: int = -1) -> bytes:
            return self._bio.read(n)

        def readinto(self, b) -> int:
            return self._bio.readinto(b)

        def close(self) -> None:
            self._bio.close()

    class _Client:

        def get_object(self, Bucket: str, Key: str, Range: str | None = None):
            if calls is not None:
                calls.append({'Bucket': Bucket, 'Key': Key, 'Range': Range})
            raw = file_map[(Bucket, Key)]
            if Range is not None:
                assert Range.startswith('bytes=')
                s_str, e_str = Range[len('bytes='):].split('-')
                start, end = int(s_str), int(e_str)
                assert 0 <= start <= end < len(raw)
                raw = raw[start:end + 1]
            return {'Body': _Body(raw)}

    return _Client()


def test_miller_rabin_and_prime_sums():
    assert not is_prime(0) and not is_prime(1)
    assert is_prime(2) and is_prime(3) and not is_prime(4)
    # Carmichael numbers and known primes near 16M
    assert not is_prime(561) and not is_prime(1105) and not is_prime(341550071728321)
    assert is_prime(16000057)

    cfg = SimpleNamespace(
        engram_layer_ids=[1, 14],
        engram_num_embeddings=[384006168, 384016682],
        engram_max_ngram_size=4,
        engram_vocab_size=16000000,
        engram_n_heads=8,
        engram_head_dim=256,
    )
    layout = EngramLayout.from_config(cfg)
    assert layout is not None
    assert layout.n_hash_cols == 24
    sums = [sum(p for g in lp for p in g) for lp in layout.primes]
    assert sums == [384006168, 384016682]
    # All 48 primes are strictly disjoint
    all_primes = [p for lp in layout.primes for g in lp for p in g]
    assert len(set(all_primes)) == 48


def test_layout_mismatch_raises():
    cfg = {
        'text_config': {
            'engram_layer_ids': [1, 14],
            'engram_num_embeddings': [123, 456],
            'engram_max_ngram_size': 4,
            'engram_vocab_size': 16000000,
            'engram_n_heads': 8,
            'engram_head_dim': 256,
        }
    }
    with pytest.raises(ValueError, match='prime sum mismatch'):
        EngramLayout.from_config(cfg)


@pytest.mark.skipif(not _HAS_META, reason='Real checkpoint metadata not available at /work/scratch/meta')
def test_compressed_token_map_and_sha256():
    token_map, vocab_size = build_compressed_token_map(_META_DIR)
    assert len(token_map) == 129280
    assert vocab_size == 99092
    sha = hashlib.sha256(np.asarray(token_map, dtype=np.int32).tobytes()).hexdigest()
    assert sha == _EXPECTED_SHA256


@pytest.mark.skipif(not _HAS_META, reason='Real checkpoint metadata not available at /work/scratch/meta')
@pytest.mark.parametrize('device_str', ['cpu', 'cuda'])
def test_hasher_exact_49248_match_vs_reference(device_str):
    if device_str == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    device = torch.device(device_str)
    ref_mod = _load_ref_engram_module()
    with open(osp.join(_META_DIR, 'config.json'), encoding='utf-8') as f:
        cfg = json.load(f)
    tc = cfg['text_config']
    layout = EngramLayout.from_config(tc)
    assert layout is not None

    from transformers import AutoTokenizer
    hf_tok = AutoTokenizer.from_pretrained(_META_DIR)
    ref_args = SimpleNamespace(
        engram_layer_ids=tc['engram_layer_ids'],
        engram_num_embeddings=tc['engram_num_embeddings'],
        engram_max_ngram_size=tc['engram_max_ngram_size'],
        engram_vocab_size=tc['engram_vocab_size'],
        engram_n_heads=tc['engram_n_heads'],
        engram_head_dim=tc['engram_head_dim'],
        engram_compressed_vocab_size=tc['engram_compressed_vocab_size'],
        engram_pad_id=tc['engram_pad_token_id'],
        max_batch_size=8,
        max_seq_len=256,
    )
    ref_layout = ref_mod.EngramLayout.from_args(ref_args)
    ref_hasher = ref_mod.NgramHashState(ref_args, ref_layout, hf_tok).to(device)
    hasher = EngramHasher(layout, _META_DIR, compressed_vocab_size=99092, pad_token_id=2, device=device)
    assert hasher.token_map_sha256 == _EXPECTED_SHA256

    # 8 sequences * 128 tokens = 1024 tokens * 2 layers * 24 cols = 49,152, plus extra -> >= 49,248.
    # Specifically 8 * 129 = 1032 tokens * 48 = 49,536 (and exact 1026 * 48 = 49,248 with lengths below).
    rng = np.random.default_rng(42)
    seq_lens = [128, 129, 127, 130, 126, 128, 129, 129]  # sum = 1026; 1026 * 2 * 24 = 49,248!
    assert sum(seq_lens) * 2 * 24 == 49248
    max_len = max(seq_lens)
    ids_full = torch.tensor(rng.integers(0, 129280, size=(8, max_len), dtype=np.int64), device=device)
    img_full = torch.tensor(rng.random(size=(8, max_len)) < 0.08, device=device)
    # Force an image token right across chunk boundaries (positions 0, 1, 2, 3, 63, 64, 65).
    img_full[0, [0, 3, 64]] = True
    img_full[1, [1, 2, 63, 65]] = True
    ids_full[img_full] = 129264

    ref_out = ref_hasher(ids_full, start_pos=0, token_mask=~img_full)  # [8, max_len, 2, 24]

    # Run through EngramHasher with jagged random chunk sizes (1..17) + duplicate -1 pad slots.
    state_cache = torch.full((12, 3), 999999, dtype=torch.int32, device=device)  # deliberately dirty
    slots = [0, 3, 5, 2, 9, 1, 7, 11]
    cursors = [0] * 8
    collected = [[] for _ in range(8)]
    while any(cursors[b] < seq_lens[b] for b in range(8)):
        step_ids, step_img, step_lens, step_hist, step_slots, active = [], [], [], [], [], []
        for b in range(8):
            rem = seq_lens[b] - cursors[b]
            if rem == 0:
                continue
            take = int(min(rem, rng.integers(1, 18)))
            c = cursors[b]
            step_ids.append(ids_full[b, c:c + take])
            step_img.append(img_full[b, c:c + take])
            step_lens.append(take)
            step_hist.append(c)
            step_slots.append(slots[b])
            active.append((b, take))
            cursors[b] += take
        # Append two padded -1 state slots (seq_len=0) to ensure no race with real slot 0!
        step_lens.extend([0, 0])
        step_hist.extend([0, 0])
        step_slots.extend([-1, -1])

        flat_ids = torch.cat(step_ids, dim=0).unsqueeze(0)  # [1, T]
        flat_img = torch.cat(step_img, dim=0).unsqueeze(0)  # [1, T]
        out = hasher(
            flat_ids,
            torch.tensor(step_lens, dtype=torch.int32, device=device),
            torch.tensor(step_hist, dtype=torch.int32, device=device),
            torch.tensor(step_slots, dtype=torch.int32, device=device),
            state_cache,
            image_mask=flat_img,
        )
        off = 0
        for b, take in active:
            collected[b].append(out[off:off + take])
            off += take

    total_checked = 0
    for b in range(8):
        got = torch.cat(collected[b], dim=0)
        exp = ref_out[b, :seq_lens[b]]
        assert torch.equal(got, exp), f'Mismatch on seq {b}'
        total_checked += got.numel()
    assert total_checked == 49248


def _write_synthetic_ckpt(tmp_path, num_rows: int = 128, head_dim: int = 64, layer_id: int = 1):
    rng = np.random.default_rng(7)
    w_u8 = torch.tensor(rng.integers(0, 256, size=(num_rows, head_dim), dtype=np.uint8))
    # Avoid FP8 NaN (0x7F, 0xFF) so BF16 reference comparison stays finite.
    w_u8 = torch.where((w_u8 & 0x7F) == 0x7F, torch.zeros_like(w_u8), w_u8)
    s_u8 = torch.tensor(rng.integers(0, 255, size=(num_rows, head_dim // 32), dtype=np.uint8))
    # Include explicit edge E8M0 bytes 0 (2^-127), 127 (1.0), 130 (8.0)
    s_u8[0, 0] = 0
    s_u8[0, 1] = 127
    s_u8[1, 0] = 130
    w_name, s_name = V41Engram.embed_tensor_names(layer_id)
    small_w = torch.randn(4, 32, dtype=torch.bfloat16)
    other_w = torch.randn(8, 8, dtype=torch.bfloat16)

    shard0 = 'model-00001-of-00003.safetensors'
    shard1 = 'model-00002-of-00003.safetensors'
    shard_unused = 'model-00003-of-00003.safetensors'
    save_file({'other.weight': other_w}, str(tmp_path / shard0))
    save_file(
        {
            w_name: w_u8.view(torch.float8_e4m3fn),
            s_name: s_u8.view(torch.float8_e8m0fnu),
            f'layers.{layer_id}.engram.q_weight': small_w,
        },
        str(tmp_path / shard1),
    )
    save_file({'mtp.0.unused': torch.ones(2, dtype=torch.float32)}, str(tmp_path / shard_unused))
    index = {
        'weight_map': {
            'other.weight': shard0,
            w_name: shard1,
            s_name: shard1,
            f'layers.{layer_id}.engram.q_weight': shard1,
            'mtp.0.unused': shard_unused,
        }
    }
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps(index), encoding='utf-8')
    return w_u8, s_u8, shard0, shard1, shard_unused


@pytest.mark.parametrize('use_s3', [False, True])
def test_range_loader_cpu_shm_and_gpu_and_e8m0_exact(tmp_path, use_s3, monkeypatch):
    monkeypatch.delenv('LMDEPLOY_ENGRAM_CPU_BACKEND', raising=False)
    before = set(_PERSISTENT_CPU_SHM_CACHE)
    monkeypatch.setattr('lmdeploy.pytorch.models.deepseek_v41.engram_loader._try_cumem_numa',
                        lambda *args: pytest.fail('auto must respect an explicit shm_dir'))
    w_u8, s_u8, shard0, shard1, _ = _write_synthetic_ckpt(tmp_path, num_rows=128, head_dim=64, layer_id=1)
    w_name, s_name = V41Engram.embed_tensor_names(1)
    shm_dir = tmp_path / 'shm'
    calls: list[dict] = []
    if use_s3:
        file_map = {
            ('bkt', f'pfx/{shard0}'): (tmp_path / shard0).read_bytes(),
            ('bkt', f'pfx/{shard1}'): (tmp_path / shard1).read_bytes(),
        }
        client = _make_fake_s3_client(file_map, calls)
        runai_uri = 's3://bkt/pfx'
    else:
        client = None
        runai_uri = None

    # CPU /dev/shm placement with tiny chunk_bytes (forces multi-chunk parallel reads)
    lw, ls, vs, ve, handle = load_engram_weights(
        str(tmp_path),
        w_name,
        s_name,
        num_embeddings=128,
        head_dim=64,
        block_size=32,
        layer_id=1,
        placement='cpu',
        runai_uri=runai_uri,
        chunk_bytes=512,
        max_workers=4,
        shm_dir=str(shm_dir),
        s3_client=client,
    )
    try:
        assert handle is not None and handle.backend == 'shm' and handle.unlinked
        assert list(shm_dir.iterdir()) == [], 'shm file must be unlinked immediately after mmap'
        assert (vs, ve) == (0, 128)
        assert lw.dtype == torch.uint8 and ls.dtype == torch.uint8
        assert torch.equal(lw, w_u8)
        assert torch.equal(ls, s_u8)
        if use_s3:
            assert len(calls) > 4
    finally:
        del lw, ls
        if handle is not None:
            handle.close()
    assert set(_PERSISTENT_CPU_SHM_CACHE) == before

    # GPU placement (on CUDA if available, else CPU device)
    dev = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    gw, gs, gvs, gve, ghandle = load_engram_weights(
        str(tmp_path),
        w_name,
        s_name,
        num_embeddings=128,
        head_dim=64,
        block_size=32,
        layer_id=1,
        placement='gpu',
        device=dev,
        runai_uri=runai_uri,
        chunk_bytes=512,
        max_workers=4,
        s3_client=client,
    )
    assert ghandle is None
    assert (gvs, gve) == (0, 128)
    assert gw.device == dev and gs.device == dev
    assert torch.equal(gw.cpu(), w_u8)
    assert torch.equal(gs.cpu(), s_u8)


@pytest.mark.parametrize('use_s3', [False, True])
@pytest.mark.parametrize('max_workers', [2, 4])
def test_gpu_range_loader_under_inference_mode_multiworker(tmp_path, use_s3: bool, max_workers: int):
    """Worker threads must copy cleanly into inference-mode GPU buffers
    (load_model_weights uses inference_mode)."""
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    from lmdeploy.pytorch.models.deepseek_v41.engram import EngramTableStore

    w_u8, s_u8, shard0, shard1, _ = _write_synthetic_ckpt(tmp_path, num_rows=128, head_dim=64, layer_id=1)
    w_name, s_name = V41Engram.embed_tensor_names(1)
    calls: list[dict] = []
    if use_s3:
        file_map = {
            ('bkt', f'pfx/{shard0}'): (tmp_path / shard0).read_bytes(),
            ('bkt', f'pfx/{shard1}'): (tmp_path / shard1).read_bytes(),
        }
        client = _make_fake_s3_client(file_map, calls)
        runai_uri = 's3://bkt/pfx'
    else:
        client = None
        runai_uri = None

    # Use a non-zero CUDA device when available so worker-thread default device 0 is also exercised.
    dev = torch.device('cuda:1') if torch.cuda.device_count() >= 2 else torch.device('cuda:0')
    with torch.inference_mode():
        gw, gs, gvs, gve, ghandle = load_engram_weights(
            str(tmp_path),
            w_name,
            s_name,
            num_embeddings=128,
            head_dim=64,
            block_size=32,
            layer_id=1,
            placement='gpu',
            device=dev,
            runai_uri=runai_uri,
            chunk_bytes=128,
            max_workers=max_workers,
            s3_client=client,
        )
    assert ghandle is None
    assert (gvs, gve) == (0, 128)
    assert gw.device == dev and gs.device == dev
    assert gw.is_inference() and gs.is_inference()
    assert torch.equal(gw.cpu(), w_u8)
    assert torch.equal(gs.cpu(), s_u8)
    if use_s3:
        assert len(calls) > 4

    # Exercise GPU sleep(1/2)/wakeup and CPU placement under inference_mode once.
    if not use_s3 and max_workers == 2:
        store = EngramTableStore(num_embeddings=128, head_dim=64, block_size=32, placement='gpu', device=dev)
        with torch.inference_mode():
            store.load_from_source(
                model_path=str(tmp_path),
                weight_name=w_name,
                scale_name=s_name,
                layer_id=1,
                device=dev,
                chunk_bytes=128,
                max_workers=2,
            )
            store.on_sleep(1)
            assert store.weight is None and store._offloaded_weight is not None
            store.on_wakeup()
            assert store.weight is not None and store.weight.device == dev
            assert torch.equal(store.weight.cpu(), w_u8)
            store.on_sleep(2)
            assert store.weight is None and store._offloaded_weight is None
            store.on_wakeup()
            assert store.weight is not None and store.weight.device == dev
            assert torch.equal(store.weight.cpu(), w_u8)
        store.close()

        shm_dir = tmp_path / 'shm_inf'
        with torch.inference_mode():
            cw, cs, _, _, chandle = load_engram_weights(
                str(tmp_path),
                w_name,
                s_name,
                num_embeddings=128,
                head_dim=64,
                block_size=32,
                layer_id=1,
                placement='cpu',
                chunk_bytes=128,
                max_workers=4,
                shm_dir=str(shm_dir),
            )
        try:
            assert torch.equal(cw, w_u8)
            assert torch.equal(cs, s_u8)
        finally:
            if chandle is not None:
                chandle.close()


def test_engram_module_to_cuda_keeps_cpu_table_and_matches_ref(tmp_path):
    if not _has_fp8_cuda():
        pytest.skip('CUDA SM89+ required for float8_e4m3fn Triton kernels')
    num_rows, head_dim, n_heads, max_ng = 128, 64, 2, 3  # n_hash_cols = 4
    hidden_size, hc_mult = 32, 4
    w_u8, s_u8, _, _, _ = _write_synthetic_ckpt(tmp_path, num_rows=num_rows, head_dim=head_dim, layer_id=1)
    # Keep scales moderate so dot products stay well-behaved for BF16 comparison.
    s_u8.copy_(torch.randint(120, 134, s_u8.shape, dtype=torch.uint8))
    w_name, s_name = V41Engram.embed_tensor_names(1)
    save_file(
        {
            w_name: w_u8.view(torch.float8_e4m3fn),
            s_name: s_u8.view(torch.float8_e8m0fnu),
        },
        str(tmp_path / 'model-00002-of-00003.safetensors'),
    )
    layout = EngramLayout(
        max_ngram_size=max_ng,
        layer_ids=(1, ),
        num_embeddings=(num_rows, ),
        primes=(((32, 32), (32, 32)), ),
        n_heads=n_heads,
        head_dim=head_dim,
    )
    shm_dir = tmp_path / 'shm_mod'
    mod_cpu = V41Engram(1, 0, layout, hidden_size, hc_mult, 1e-20, None, torch.bfloat16, 'cuda:0', placement='cpu')
    mod_gpu = V41Engram(1, 0, layout, hidden_size, hc_mult, 1e-20, None, torch.bfloat16, 'cuda:0', placement='gpu')
    mod_cpu.load_embed_from_source(str(tmp_path), shm_dir=str(shm_dir), chunk_bytes=512)
    mod_gpu.load_embed_from_source(str(tmp_path), device='cuda:0', chunk_bytes=512)
    torch.manual_seed(0)
    mod_cpu.wkv.weight.copy_(torch.randn_like(mod_cpu.wkv.weight) * 0.01)
    mod_gpu.wkv.weight.copy_(mod_cpu.wkv.weight)
    mod_gpu.q_weight.copy_(torch.randn_like(mod_cpu.q_weight))
    mod_cpu.q_weight.copy_(mod_gpu.q_weight)
    mod_gpu.k_weight.copy_(torch.randn_like(mod_cpu.k_weight))
    mod_cpu.k_weight.copy_(mod_gpu.k_weight)

    # model.to('cuda:0') MUST keep CPU table on CPU!
    mod_cpu.to('cuda:0')
    assert mod_cpu.store.weight is not None and mod_cpu.store.weight.device.type == 'cpu'
    assert mod_gpu.store.weight is not None and mod_gpu.store.weight.device.type == 'cuda'

    x = torch.randn(1, 16, hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda:0')
    hash_ids = torch.randint(0, num_rows, (16, 4), dtype=torch.int64, device='cuda:0')
    img_mask = torch.zeros(16, dtype=torch.bool, device='cuda:0')
    img_mask[[2, 9]] = True

    out_cpu = mod_cpu(x, hash_ids, image_mask=img_mask)
    out_gpu = mod_gpu(x, hash_ids, image_mask=img_mask)
    assert torch.isfinite(out_cpu).all()
    assert torch.equal(out_cpu, out_gpu)
    # Image positions pass through untouched.
    assert torch.equal(out_cpu[0, [2, 9]], x[0, [2, 9]])

    # Compare against exact PyTorch FP32 reference.
    w_ref = w_u8.view(torch.float8_e4m3fn).float().unflatten(-1, (-1, 32))
    s_ref = s_u8.view(torch.float8_e8m0fnu).float().unsqueeze(-1)
    emb_ref = (w_ref * s_ref).flatten(-2).to(torch.bfloat16)[hash_ids.cpu()].to('cuda:0').flatten(-2)
    kv = mod_cpu.wkv(emb_ref)
    key, val = kv.split([hc_mult * hidden_size, hidden_size], dim=-1)
    key = key.float().unflatten(-1, (hc_mult, hidden_size))
    h = x[0].float()
    wt = mod_cpu.q_weight.float() * mod_cpu.k_weight.float()
    rstd = torch.rsqrt(h.square().mean(-1) + 1e-20) * torch.rsqrt(key.square().mean(-1) + 1e-20)
    dot = (h * wt * key).sum(-1) * rstd * (hidden_size**-0.5)
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    gate = gate.masked_fill(img_mask.unsqueeze(-1), 0.0)
    ref = (h + gate.unsqueeze(-1) * val.float().unsqueeze(-2)).to(torch.bfloat16).unsqueeze(0)
    assert torch.allclose(out_cpu, ref, atol=1e-2, rtol=1e-2)

    # Sleep / wakeup lifecycle
    mod_cpu.on_sleep(1)
    assert mod_cpu.store.is_loaded  # level 1 keeps /dev/shm untouched
    mod_gpu.on_sleep(1)
    assert not mod_gpu.store.is_loaded
    mod_gpu.on_wakeup()
    assert mod_gpu.store.is_loaded and mod_gpu.store.weight.device.type == 'cuda'
    assert torch.equal(mod_gpu(x, hash_ids, image_mask=img_mask), out_gpu)
    mod_cpu.on_sleep(2)
    assert not mod_cpu.store.is_loaded
    mod_cpu.on_wakeup()
    assert mod_cpu.store.is_loaded
    mod_cpu.store.close()
    mod_gpu.store.close()


def test_weight_loader_two_pass_local_and_runai(tmp_path):
    _, _, _, shard1, shard_unused = _write_synthetic_ckpt(tmp_path, num_rows=32, head_dim=64, layer_id=1)
    w_name, s_name = V41Engram.embed_tensor_names(1)

    events: list[str] = []
    loaded_names: list[str] = []

    class _DummyModel(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

        def is_unused_checkpoint_weight(self, name: str) -> bool:
            return name in (w_name, s_name) or name.startswith('mtp.')

        def load_weights(self, weights):
            for k, _ in weights:
                loaded_names.append(k)
            events.append('load_weights')

        def load_external_weights(self, model_path, *, runai_uri=None, device=None, runai_config=None):
            events.append(f'load_external:{model_path}:{runai_uri}')

        def to(self, *args, **kwargs):
            events.append('to_device')
            return super().to(*args, **kwargs)

    # Local path: unused shard never opened, unused engram.embed never read, external runs before to().
    opened_files: list[str] = []
    from safetensors.torch import safe_open as real_safe_open

    def _spy_safe_open(path, *args, **kwargs):
        opened_files.append(osp.basename(path))
        return real_safe_open(path, *args, **kwargs)

    model = _DummyModel()
    with patch('lmdeploy.pytorch.weight_loader.model_weight_loader.safe_open', side_effect=_spy_safe_open):
        ModelWeightLoader(str(tmp_path)).load_model_weights(model, device=torch.device('cpu'))

    assert shard_unused not in opened_files
    assert shard1 in opened_files  # contains non-unused q_weight
    assert set(loaded_names) == {'other.weight', 'layers.1.engram.q_weight'}
    ext_idx = next(i for i, e in enumerate(events) if e.startswith('load_external:'))
    to_idx = events.index('to_device')
    assert ext_idx < to_idx
    assert events[ext_idx].endswith(':None')

    # Run:ai path: verify tensor_names excludes engram.embed.* and mtp.*, and hook runs before to().
    runai_dir = tmp_path / 'runai_cache'
    runai_dir.mkdir()
    (runai_dir / 'model.safetensors.index.json').write_text((tmp_path / 'model.safetensors.index.json').read_text())
    (runai_dir / '.lmdeploy_runai_source.json').write_text(
        json.dumps({
            'model_uri': 's3://bkt/pfx',
            's3_endpoint': None
        }))
    captured: dict = {}

    class _FakeStreamer:

        total_size = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def stream_files(self, files, **kwargs):
            captured['files'] = files
            captured['tensor_names'] = kwargs['tensor_names']

        def get_tensors(self):
            return iter([('other.weight', torch.zeros(1))])

    events.clear()
    loaded_names.clear()
    fake_mod = SimpleNamespace(SafetensorsStreamer=_FakeStreamer)
    with patch.dict('sys.modules', {'runai_model_streamer': fake_mod}), \
            patch('lmdeploy.pytorch.weight_loader.model_weight_loader.get_runai_s3_credentials', return_value=None), \
            patch('lmdeploy.utils.get_runai_s3_endpoint', return_value=None):
        ModelWeightLoader(str(runai_dir)).load_model_weights(
            model,
            device=torch.device('cpu'),
            runai_config={
                'distributed': False,
                'memory_limit': 0
            },
        )

    assert captured['tensor_names'] == ['layers.1.engram.q_weight', 'other.weight']
    assert all(shard_unused not in f for f in captured['files'])
    ext_idx = next(i for i, e in enumerate(events) if e.startswith('load_external:'))
    to_idx = events.index('to_device')
    assert ext_idx < to_idx
    assert events[ext_idx].endswith(':s3://bkt/pfx')


@pytest.mark.skipif(not _HAS_META, reason='Real checkpoint metadata not available at /work/scratch/meta')
def test_real_s3_header_only_range_check(monkeypatch):
    monkeypatch.setenv('RUNAI_STREAMER_S3_ENDPOINT', _REAL_S3_ENDPOINT)
    monkeypatch.setenv('AWS_ENDPOINT_URL', _REAL_S3_ENDPOINT)
    monkeypatch.setenv('RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING', '0')
    monkeypatch.setenv('RUNAI_STREAMER_S3_UNSIGNED', '1')
    monkeypatch.setenv('AWS_DEFAULT_REGION', 'us-east-1')
    monkeypatch.setenv('AWS_EC2_METADATA_DISABLED', 'true')
    w_name, s_name = V41Engram.embed_tensor_names(1)
    client = build_engram_s3_client(max_workers=2)
    locs = resolve_engram_tensor_locs(_META_DIR, (w_name, s_name), runai_uri=_REAL_S3_URI, s3_client=client)
    w_loc, s_loc = locs[w_name], locs[s_name]
    assert w_loc.shard_name == 'model-00047-of-00048.safetensors'
    assert w_loc.dtype == 'F8_E4M3' and w_loc.shape == (384006168, 256)
    assert w_loc.nbytes == 384006168 * 256
    assert w_loc.data_start >= 8
    assert s_loc.dtype == 'F8_E8M0' and s_loc.shape == (384006168, 8)
    assert s_loc.nbytes == 384006168 * 8


def test_triton_e8m0_all_256_bytes_and_row_sharding():
    if not _has_fp8_cuda():
        pytest.skip('CUDA SM89+ required for float8_e4m3fn Triton kernels')
    from lmdeploy.pytorch.models.deepseek_v41.engram import EngramTableStore

    # 256 rows, head_dim=32 -> 1 scale byte per row covering all 256 uint8 values.
    w_u8 = torch.full((256, 32), 0x38, dtype=torch.uint8)  # 0x38 in E4M3FN = 1.0
    s_u8 = torch.arange(256, dtype=torch.uint8).unsqueeze(1)
    assert w_u8.view(torch.float8_e4m3fn).float().eq(1.0).all()

    idx = torch.arange(256, dtype=torch.int64, device='cuda:0').unsqueeze(1)
    ref = s_u8.view(torch.float8_e8m0fnu).float().expand(256, 32).unsqueeze(1).to('cuda:0')

    store_cpu = EngramTableStore(256, 32, 32, placement='cpu', device='cuda:0')
    store_cpu.set_tables(w_u8.clone(), s_u8.clone(), 0, 256)
    out_cpu = store_cpu.lookup(idx, out_dtype=torch.float32)

    store_r0 = EngramTableStore(256, 32, 32, placement='gpu', device='cuda:0')
    store_r0.set_tables(w_u8[:128].to('cuda:0'), s_u8[:128].to('cuda:0'), 0, 128)
    store_r1 = EngramTableStore(256, 32, 32, placement='gpu', device='cuda:0')
    store_r1.set_tables(w_u8[128:].to('cuda:0'), s_u8[128:].to('cuda:0'), 128, 256)
    out_gpu_sum = store_r0.lookup(idx, out_dtype=torch.float32) + store_r1.lookup(idx, out_dtype=torch.float32)

    assert torch.equal(out_cpu[:255], ref[:255])
    assert torch.isnan(out_cpu[255]).all()
    assert torch.equal(out_gpu_sum[:255], ref[:255])
    assert torch.isnan(out_gpu_sum[255]).all()


def test_real_runai_streamer_excludes_engram_embed(tmp_path):
    runai_mod = pytest.importorskip('runai_model_streamer')
    w_name, s_name = V41Engram.embed_tensor_names(1)
    shard = tmp_path / 'model-00001-of-00001.safetensors'
    big_w = torch.zeros((4096, 256), dtype=torch.uint8).view(torch.float8_e4m3fn)  # 1 MiB
    big_s = torch.full((4096, 8), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)  # 32 KiB
    small_q = torch.ones((4, 32), dtype=torch.bfloat16)  # 256 B
    save_file({w_name: big_w, s_name: big_s, 'layers.1.engram.q_weight': small_q}, str(shard))
    with runai_mod.SafetensorsStreamer() as streamer:
        streamer.stream_files([str(shard)],
                              device='cpu',
                              is_distributed=False,
                              tensor_names=['layers.1.engram.q_weight'],
                              owned=True)
        got = list(streamer.get_tensors())
    assert streamer.total_size == small_q.numel() * small_q.element_size()
    assert [name for name, _ in got] == ['layers.1.engram.q_weight']


def test_unwrap_dist_group_real_dataclass_and_auto_placement(monkeypatch):
    # Real DistGroup has no .world_size attribute.
    assert not hasattr(DistGroup(), 'world_size')
    assert unwrap_dist_group(None) == (None, 1, 0)
    assert unwrap_dist_group(DistGroup(rank=0)) == (None, 1, 0)

    cpu_pg = object()
    gpu_pg = object()
    dg = DistGroup(rank=2, cpu_group=cpu_pg, gpu_group=gpu_pg)
    def _fake_ws(group=None):
        return 4 if group in (cpu_pg, gpu_pg) else 1

    with patch('torch.distributed.is_initialized', return_value=True), \
            patch('torch.distributed.get_world_size', side_effect=_fake_ws), \
            patch('torch.distributed.get_rank', return_value=3):
        assert unwrap_dist_group(dg, prefer_cpu=True) == (cpu_pg, 4, 2)
        assert unwrap_dist_group(dg, prefer_cpu=False) == (gpu_pg, 4, 2)
        dg_gpu_only = DistGroup(rank=1, cpu_group=None, gpu_group=gpu_pg)
        assert unwrap_dist_group(dg_gpu_only, prefer_cpu=True) == (gpu_pg, 4, 1)
        raw_pg = gpu_pg
        assert unwrap_dist_group(raw_pg, prefer_cpu=False) == (raw_pg, 4, 3)

    with patch('torch.distributed.is_initialized', return_value=False):
        assert unwrap_dist_group(dg, prefer_cpu=False) == (gpu_pg, 1, 0)

    # Auto placement follows attn_tp (not global world_size, so DP8+EP8 stays CPU).
    monkeypatch.delenv('LMDEPLOY_ENGRAM_PLACEMENT', raising=False)
    layout = EngramLayout(
        max_ngram_size=3,
        layer_ids=(1, ),
        num_embeddings=(16, ),
        primes=(((4, 4), (4, 4)), ),
        n_heads=2,
        head_dim=32,
    )
    with patch('lmdeploy.pytorch.models.deepseek_v41.engram.get_tp_world_rank', return_value=(1, 0)) as mock_tp:
        m_dp = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, 'cpu', placement='auto')
        assert m_dp.placement == 'cpu' and m_dp.store.placement == 'cpu'
        mock_tp.assert_called_once_with('attn')
    with patch('lmdeploy.pytorch.models.deepseek_v41.engram.get_tp_world_rank', return_value=(8, 0)):
        m_tp8 = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, 'cpu', placement='auto')
        assert m_tp8.placement == 'gpu' and m_tp8.store.placement == 'gpu'


def _make_tiny_wordlevel_tokenizer(vocab_size: int = 64):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    vocab = {f'tok_{i}': i for i in range(vocab_size)}
    return Tokenizer(WordLevel(vocab=vocab, unk_token='tok_0'))


def test_cpu_sync_and_uva_error_fallback_parity(tmp_path, monkeypatch):
    """CPU-sync (LMDEPLOY_ENGRAM_CPU_UVA=0) and cudaHostRegister rc=801/rc=2
    fallback parity always run on CPU and A100/SM80 without requiring UVA."""
    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_BACKEND', 'shm')
    num_rows, head_dim = 512, 64
    w_u8, s_u8, _, _, _ = _write_synthetic_ckpt(tmp_path, num_rows=num_rows, head_dim=head_dim, layer_id=1)
    w_u8[:256, :] = 0x38
    s_u8[:256, :] = torch.arange(256, dtype=torch.uint8).unsqueeze(1)
    w_name, s_name = V41Engram.embed_tensor_names(1)
    save_file(
        {
            w_name: w_u8.view(torch.float8_e4m3fn),
            s_name: s_u8.view(torch.float8_e8m0fnu),
        },
        str(tmp_path / 'model-00002-of-00003.safetensors'),
    )
    layout = EngramLayout(
        max_ngram_size=3,
        layer_ids=(1, ),
        num_embeddings=(num_rows, ),
        primes=(((128, 128), (128, 128)), ),
        n_heads=2,
        head_dim=head_dim,
    )
    shm_dir = tmp_path / 'shm_cpu_sync_fb'
    load_dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '0')
    m_sync = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, load_dev, placement='cpu')
    m_sync.load_embed_from_source(str(tmp_path), device=load_dev, shm_dir=str(shm_dir), chunk_bytes=1024)
    assert not m_sync.store.has_uva
    assert m_sync.store.weight is not None and m_sync.store.weight.device.type == 'cpu'
    if torch.cuda.is_available():
        assert m_sync.prefetch_local(
            torch.zeros((2, 4), dtype=torch.int64, device='cuda:0'), torch.cuda.Stream()
        ) is None

    idx_edge_cpu = torch.arange(256, dtype=torch.int64).view(64, 4)
    idx_rand_cpu = torch.randint(256, num_rows, (32, 4), dtype=torch.int64)
    ref_edge_f32 = s_u8[:256].view(torch.float8_e8m0fnu).float().repeat_interleave(32, dim=-1)
    out_sync_f32 = m_sync.store.lookup(idx_edge_cpu, out_dtype=torch.float32).view(256, head_dim)
    assert torch.equal(out_sync_f32[:255], ref_edge_f32[:255])
    assert torch.isnan(out_sync_f32[255]).all()
    out_sync_rand_bf16 = m_sync.store.lookup(idx_rand_cpu, out_dtype=torch.bfloat16)

    # Fallback when cudaHostRegister returns rc=801 (cudaErrorNotSupported on A100/containers) or rc=2.
    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '1')
    for rc, err_msg in ((801, b'operation not supported'), (2, b'out of memory')):
        fake_rt = SimpleNamespace(
            cudaHostRegister=lambda ptr, sz, flg, _rc=rc: _rc,
            cudaGetErrorString=lambda _rc, _msg=err_msg: _msg,
            cudaGetLastError=lambda: 0,
        )
        m_fb = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, load_dev, placement='cpu')
        with patch('lmdeploy.pytorch.models.deepseek_v41.engram_loader._load_cudart', return_value=fake_rt):
            m_fb.load_embed_from_source(str(tmp_path), device=load_dev, shm_dir=str(shm_dir), chunk_bytes=1024)
        try:
            assert not m_fb.store.has_uva
            assert m_fb.store.is_loaded
            assert torch.equal(m_fb.store.lookup(idx_rand_cpu, out_dtype=torch.bfloat16), out_sync_rand_bf16)
            fb_edge_f32 = m_fb.store.lookup(idx_edge_cpu, out_dtype=torch.float32).view(256, head_dim)
            assert torch.equal(fb_edge_f32[:255], ref_edge_f32[:255])
            assert torch.isnan(fb_edge_f32[255]).all()
            if _has_fp8_cuda():
                idx_rand_cuda = idx_rand_cpu.to('cuda:0')
                assert torch.equal(
                    m_fb.store.lookup(idx_rand_cuda, out_dtype=torch.bfloat16),
                    m_sync.store.lookup(idx_rand_cuda, out_dtype=torch.bfloat16),
                )
        finally:
            m_fb.store.close()

    m_sync.store.close()
    assert list(shm_dir.iterdir()) == []


def test_cpu_uva_parity_vs_cpu_sync_and_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_BACKEND', 'shm')
    if not _can_cuda_host_register_uva():
        pytest.skip('CUDA SM89+ and working cudaHostRegister UVA required')
    num_rows, head_dim = 512, 64
    w_u8, s_u8, _, _, _ = _write_synthetic_ckpt(tmp_path, num_rows=num_rows, head_dim=head_dim, layer_id=1)
    # Rows 0..255 cover all 256 E8M0 scale bytes (including 0x00 and 0xFF).
    w_u8[:256, :] = 0x38
    s_u8[:256, :] = torch.arange(256, dtype=torch.uint8).unsqueeze(1)
    w_name, s_name = V41Engram.embed_tensor_names(1)
    save_file(
        {
            w_name: w_u8.view(torch.float8_e4m3fn),
            s_name: s_u8.view(torch.float8_e8m0fnu),
        },
        str(tmp_path / 'model-00002-of-00003.safetensors'),
    )
    layout = EngramLayout(
        max_ngram_size=3,
        layer_ids=(1, ),
        num_embeddings=(num_rows, ),
        primes=(((128, 128), (128, 128)), ),
        n_heads=2,
        head_dim=head_dim,
    )
    shm_dir = tmp_path / 'shm_uva'
    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '1')
    m_uva = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, 'cuda:0', placement='cpu')
    m_uva.load_embed_from_source(str(tmp_path), device='cuda:0', shm_dir=str(shm_dir), chunk_bytes=1024)
    assert m_uva.store.has_uva
    assert m_uva.store.weight is not None and m_uva.store.weight.device.type == 'cpu'

    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '0')
    m_sync = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, 'cuda:0', placement='cpu')
    m_sync.load_embed_from_source(str(tmp_path), device='cuda:0', shm_dir=str(shm_dir), chunk_bytes=1024)
    assert not m_sync.store.has_uva
    assert m_sync.prefetch_local(torch.zeros((2, 4), dtype=torch.int64, device='cuda:0'), torch.cuda.Stream()) is None

    # All 256 edge rows (reshaped [64, 4]) + 128 random rows ([32, 4])
    idx_edge = torch.arange(256, dtype=torch.int64, device='cuda:0').view(64, 4)
    out_uva_f32 = m_uva.store.lookup(idx_edge, out_dtype=torch.float32)
    out_sync_f32 = m_sync.store.lookup(idx_edge, out_dtype=torch.float32)
    valid = torch.arange(256, device='cuda:0') != 255
    assert (out_uva_f32.view(256, head_dim)[valid] - out_sync_f32.view(256, head_dim)[valid]).abs().max().item() == 0.0
    assert torch.isnan(out_uva_f32.view(256, head_dim)[255]).all()

    idx_rand = torch.randint(256, num_rows, (32, 4), dtype=torch.int64, device='cuda:0')
    assert torch.equal(
        m_uva.store.lookup(idx_rand, out_dtype=torch.bfloat16),
        m_sync.store.lookup(idx_rand, out_dtype=torch.bfloat16),
    )

    # Fallback when cudaHostRegister returns an error.
    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '1')
    fake_rt = SimpleNamespace(
        cudaHostRegister=lambda ptr, sz, flg: 2,
        cudaGetErrorString=lambda rc: b'out of memory',
    )
    m_fb = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, 'cuda:0', placement='cpu')
    with patch('lmdeploy.pytorch.models.deepseek_v41.engram_loader._load_cudart', return_value=fake_rt):
        m_fb.load_embed_from_source(str(tmp_path), device='cuda:0', shm_dir=str(shm_dir), chunk_bytes=1024)
    assert not m_fb.store.has_uva
    assert torch.equal(
        m_fb.store.lookup(idx_rand, out_dtype=torch.bfloat16),
        m_sync.store.lookup(idx_rand, out_dtype=torch.bfloat16),
    )
    m_uva.store.close()
    m_sync.store.close()
    m_fb.store.close()
    assert list(shm_dir.iterdir()) == []


def test_cpu_uva_pinned_crossover_at_1025(tmp_path, monkeypatch):
    monkeypatch.setenv('LMDEPLOY_ENGRAM_PREFILL_MODE', 'auto')
    if not _can_cuda_host_register_uva():
        pytest.skip('CUDA SM89+ and working cudaHostRegister UVA required')
    num_rows, head_dim = 128, 64
    _write_synthetic_ckpt(tmp_path, num_rows=num_rows, head_dim=head_dim, layer_id=1)
    layout = EngramLayout(
        max_ngram_size=3,
        layer_ids=(1, ),
        num_embeddings=(num_rows, ),
        primes=(((32, 32), (32, 32)), ),
        n_heads=2,
        head_dim=head_dim,
    )
    shm_dir = tmp_path / 'shm_pin'
    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '1')
    m_uva = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, 'cuda:0', placement='cpu')
    m_uva.load_embed_from_source(str(tmp_path), device='cuda:0', shm_dir=str(shm_dir), chunk_bytes=512)
    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '0')
    m_sync = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, 'cuda:0', placement='cpu')
    m_sync.load_embed_from_source(str(tmp_path), device='cuda:0', shm_dir=str(shm_dir), chunk_bytes=512)

    idx = torch.randint(0, num_rows, (1025, 4), dtype=torch.int64, device='cuda:0')
    assert m_uva.store._pin_idx is None
    out_pin = m_uva.store.lookup(idx, out_dtype=torch.bfloat16)
    assert m_uva.store._pin_idx is not None and m_uva.store._pin_idx.numel() == 1025 * 4
    out_sync = m_sync.store.lookup(idx, out_dtype=torch.bfloat16)
    assert torch.equal(out_pin, out_sync)

    # Also check prefetch_local at T=1025 uses UVA async and matches bitwise.
    side = torch.cuda.Stream()
    fork_ev, done_ev = torch.cuda.Event(), torch.cuda.Event()
    fork_ev.record()
    side.wait_event(fork_ev)
    pf = m_uva.prefetch_local(idx, side)
    done_ev.record(side)
    torch.cuda.current_stream().wait_event(done_ev)
    assert pf is not None and torch.equal(pf, out_sync)

    # on_sleep(1) frees pinned scratch while preserving /dev/shm + UVA.
    m_uva.on_sleep(1)
    assert m_uva.store._pin_idx is None and m_uva.store._dev_w is None
    assert m_uva.store.is_loaded and m_uva.store.has_uva
    m_uva.store.close()
    m_sync.store.close()


@pytest.mark.parametrize('placement', ['cpu', 'gpu'])
def test_cuda_graph_engram_and_prefetch_fork_join(tmp_path, monkeypatch, placement):
    if placement == 'cpu':
        if not _can_cuda_host_register_uva():
            pytest.skip('CUDA SM89+ and working cudaHostRegister UVA required')
    elif not _has_fp8_cuda():
        pytest.skip('CUDA SM89+ required for float8_e4m3fn Triton kernels')
    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '1')
    num_rows, head_dim = 128, 64
    w_u8, s_u8, _, _, _ = _write_synthetic_ckpt(tmp_path, num_rows=num_rows, head_dim=head_dim, layer_id=1)
    s_u8.copy_(torch.randint(120, 132, s_u8.shape, dtype=torch.uint8))
    w_name, s_name = V41Engram.embed_tensor_names(1)
    save_file(
        {
            w_name: w_u8.view(torch.float8_e4m3fn),
            s_name: s_u8.view(torch.float8_e8m0fnu),
        },
        str(tmp_path / 'model-00002-of-00003.safetensors'),
    )
    layout = EngramLayout(
        max_ngram_size=3,
        layer_ids=(1, ),
        num_embeddings=(num_rows, ),
        primes=(((31, 29), (23, 19)), ),
        n_heads=2,
        head_dim=head_dim,
    )
    tok = _make_tiny_wordlevel_tokenizer(64)
    hasher = EngramHasher(layout, tok, compressed_vocab_size=64, pad_token_id=2, device='cuda:0')
    mod = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, 'cuda:0', placement=placement)
    torch.manual_seed(3)
    mod.wkv.weight.copy_(torch.randn_like(mod.wkv.weight) * 0.01)
    mod.load_embed_from_source(str(tmp_path), device='cuda:0', shm_dir=str(tmp_path / 'shm_cg'), chunk_bytes=512)

    # Unconditional clamp check when image_mask=None.
    hc_clamp = torch.zeros((4, 2), dtype=torch.int32, device='cuda:0')
    oob_ids = torch.tensor([[99999, -5]], dtype=torch.int64, device='cuda:0')
    clamped_ids = torch.tensor([[63, 0]], dtype=torch.int64, device='cuda:0')
    h_oob = hasher(oob_ids, torch.tensor([2], device='cuda:0'), torch.tensor([0], device='cuda:0'),
                   torch.tensor([0], device='cuda:0'), hc_clamp.clone())
    h_cl = hasher(clamped_ids, torch.tensor([2], device='cuda:0'), torch.tensor([0], device='cuda:0'),
                  torch.tensor([0], device='cuda:0'), hc_clamp.clone())
    assert torch.equal(h_oob, h_cl)

    bsz = 8
    in_ids = torch.randint(0, 64, (1, bsz), dtype=torch.int64, device='cuda:0')
    seq_l = torch.ones(bsz, dtype=torch.int32, device='cuda:0')
    hist_l = torch.full((bsz, ), 4, dtype=torch.int32, device='cuda:0')
    s_ids = torch.arange(bsz, dtype=torch.int32, device='cuda:0')
    hc_init = torch.randint(0, 64, (16, 2), dtype=torch.int32, device='cuda:0')
    hc_inline = hc_init.clone()
    hc_pf = hc_init.clone()
    x_in = torch.randn(1, bsz, 4, 32, dtype=torch.bfloat16, device='cuda:0')

    cap_stream = torch.cuda.Stream()
    side_stream = torch.cuda.Stream()
    fork_ev = torch.cuda.Event()
    done_ev = torch.cuda.Event()

    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        for _ in range(2):
            ht = hasher(in_ids, seq_l, hist_l, s_ids, hc_init.clone())
            _ = mod(x_in, ht[:, 0])
            fork_ev.record(cap_stream)
            side_stream.wait_event(fork_ev)
            pf_t = mod.prefetch_local(ht[:, 0], side_stream)
            done_ev.record(side_stream)
            cap_stream.wait_event(done_ev)
            _ = mod(x_in, ht[:, 0], prefetched=pf_t)
    torch.cuda.current_stream().wait_stream(cap_stream)
    torch.cuda.synchronize()

    g_inline = torch.cuda.CUDAGraph()
    g_pf = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_inline, stream=cap_stream):
            torch.cuda.set_sync_debug_mode('error')
            h_g = hasher(in_ids, seq_l, hist_l, s_ids, hc_inline)
            y_inline = mod(x_in, h_g[:, 0])
            torch.cuda.set_sync_debug_mode(0)

        with torch.cuda.graph(g_pf, stream=cap_stream):
            torch.cuda.set_sync_debug_mode('error')
            h_p = hasher(in_ids, seq_l, hist_l, s_ids, hc_pf)
            fork_ev.record(cap_stream)
            side_stream.wait_event(fork_ev)
            pf = mod.prefetch_local(h_p[:, 0], side_stream)
            done_ev.record(side_stream)
            cap_stream.wait_event(done_ev)
            y_pf = mod(x_in, h_p[:, 0], prefetched=pf)
            torch.cuda.set_sync_debug_mode(0)

        # Replay with mutated inputs under sync_debug_mode('error').
        new_ids = torch.randint(0, 64, (1, bsz), dtype=torch.int64, device='cuda:0')
        new_x = torch.randn_like(x_in)
        torch.cuda.set_sync_debug_mode('error')
        in_ids.copy_(new_ids)
        x_in.copy_(new_x)
        hc_inline.copy_(hc_init)
        hc_pf.copy_(hc_init)
        g_inline.replay()
        g_pf.replay()
        torch.cuda.set_sync_debug_mode(0)
    finally:
        torch.cuda.set_sync_debug_mode(0)

    torch.cuda.synchronize()
    hc_ref = hc_init.clone()
    h_ref = hasher(new_ids, seq_l, hist_l, s_ids, hc_ref)
    y_ref = mod(new_x, h_ref[:, 0])
    assert torch.equal(y_inline, y_ref)
    assert torch.equal(y_pf, y_ref)
    assert torch.equal(hc_inline, hc_ref)
    assert torch.equal(hc_pf, hc_ref)
    del g_inline, g_pf
    mod.store.close()


def test_shm_handle_close_sleep_wakeup_unregister_order(tmp_path, monkeypatch):
    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_BACKEND', 'shm')
    if not _can_cuda_host_register_uva():
        pytest.skip('CUDA SM89+ and working cudaHostRegister UVA required')
    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '1')
    _write_synthetic_ckpt(tmp_path, num_rows=64, head_dim=64, layer_id=1)
    layout = EngramLayout(
        max_ngram_size=3,
        layer_ids=(1, ),
        num_embeddings=(64, ),
        primes=(((16, 16), (16, 16)), ),
        n_heads=2,
        head_dim=64,
    )
    shm_dir = tmp_path / 'shm_order'
    mod = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, 'cuda:0', placement='cpu')
    mod.load_embed_from_source(str(tmp_path), device='cuda:0', shm_dir=str(shm_dir), chunk_bytes=512)
    assert mod.store.has_uva and mod.store._shm_handle is not None
    idx = torch.randint(0, 64, (4, 4), dtype=torch.int64, device='cuda:0')
    ref = mod.store.lookup(idx, out_dtype=torch.bfloat16)

    order: list[str] = []
    handle = mod.store._shm_handle
    real_cudart = handle._cudart
    real_unreg = real_cudart.cudaHostUnregister
    real_mm = handle._mm

    class _SpyCudart:

        def cudaHostUnregister(self, ptr):
            order.append('unregister')
            return real_unreg(ptr)

        def cudaGetErrorString(self, rc):
            return real_cudart.cudaGetErrorString(rc)

    class _SpyMmap:

        @property
        def closed(self):
            return real_mm.closed

        def close(self):
            order.append('close')
            return real_mm.close()

    handle._cudart = _SpyCudart()
    handle._mm = _SpyMmap()
    # Level-2 sleep keeps UVA registration ALIVE while parked for 0.0s RL wakeup!
    mod.on_sleep(2)
    assert order == []
    assert handle.has_uva and not real_mm.closed
    assert not mod.store.is_loaded and not mod.store.has_uva

    # Wakeup rebinds parked UVA in 0.0s: ZERO disk/S3 reads and ZERO cudaHostRegister calls!
    handle._mm = real_mm
    with patch(
            'lmdeploy.pytorch.models.deepseek_v41.engram_loader.resolve_engram_tensor_locs',
            side_effect=AssertionError('sleep(2) wakeup must hit persistent shm cache with 0 disk/S3 reads'),
    ), patch.object(
            handle,
            'register_uva',
            side_effect=AssertionError('sleep(2) wakeup must reuse live parked UVA without re-registering'),
    ):
        mod.on_wakeup()
    assert mod.store.is_loaded and mod.store.has_uva
    assert mod.store._shm_handle is handle
    assert torch.equal(mod.store.lookup(idx, out_dtype=torch.bfloat16), ref)

    # Hard release unregisters UVA strictly before closing mmap (idempotent).
    order.clear()
    handle._mm = _SpyMmap()
    mod.on_release()
    assert order == ['unregister', 'close']
    assert real_mm.closed
    # Idempotent second close / release
    handle.close()
    mod.on_release()
    assert order == ['unregister', 'close']
    assert not mod.store.is_loaded and not mod.store.has_uva
    torch.cuda.synchronize()
    assert list(shm_dir.iterdir()) == []


def _two_rank_engram_worker(rank: int, rendezvous: str, ckpt_dir: str, shm_dir: str, mode: str, out_q):
    import os

    import torch.distributed as dist

    from lmdeploy.pytorch.models.deepseek_v41 import engram_loader as loader

    os.environ['LMDEPLOY_ENGRAM_CPU_UVA'] = '1'
    os.environ['LMDEPLOY_ENGRAM_CPU_BACKEND'] = 'cumem_numa' if mode != 'shm' else 'shm'
    os.environ.pop('LMDEPLOY_ENGRAM_HUGETLBFS_DIR', None)
    if mode == 'reject_peer' and rank == 1:
        def reject(self, fds):
            raise RuntimeError('simulate cuMemImport failure')

        loader.CuMemHostNumaHandle.import_fds = reject
    try:
        dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2)
        torch.cuda.set_device(0)
        w_name, s_name = V41Engram.embed_tensor_names(1)
        dg = DistGroup(rank=rank, cpu_group=dist.group.WORLD, gpu_group=None)
        lw, ls, vs, ve, handle = load_engram_weights(
            ckpt_dir,
            w_name,
            s_name,
            num_embeddings=128,
            head_dim=64,
            block_size=32,
            layer_id=1,
            placement='cpu',
            device='cuda:0',
            tp_group=dg,
            chunk_bytes=512,
            max_workers=2,
            shm_dir=shm_dir,
        )
        assert handle is not None
        backend = handle.backend
        if mode == 'cumem_numa' and backend != 'cumem_numa':
            del lw, ls
            handle.close()
            dist.barrier()
            out_q.put({'rank': rank, 'ok': True, 'uva_sha': '', 'backend': backend})
            return
        assert handle.has_uva and handle.uva_weight is not None
        # Both ranks see the complete table (each loaded half) and shm file is already unlinked.
        shm_entries = os.listdir(shm_dir)
        from safetensors.torch import load_file
        gt = load_file(osp.join(ckpt_dir, 'model-00002-of-00003.safetensors'))
        w_ok = bool(torch.equal(lw, gt[w_name].view(torch.uint8)))
        s_ok = bool(torch.equal(ls, gt[s_name].view(torch.uint8)))
        # Verify UVA lookup on GPU matches CPU reference bitwise across both halves.
        import hashlib

        from lmdeploy.pytorch.models.deepseek_v41.engram import EngramTableStore
        store = EngramTableStore(128, 64, 32, placement='cpu', device='cuda:0')
        store.set_tables(lw, ls, vs, ve, handle)
        ref_store = EngramTableStore(128, 64, 32, placement='cpu', device='cuda:0')
        ref_store.set_tables(lw, ls, vs, ve, None)
        idx = torch.arange(128, dtype=torch.int64, device='cuda:0').view(32, 4)
        uva_out = store.lookup(idx, out_dtype=torch.bfloat16).cpu()
        ref_out = ref_store.lookup(idx, out_dtype=torch.bfloat16).cpu()
        uva_ok = bool(torch.equal(uva_out.view(torch.uint16), ref_out.view(torch.uint16)))
        uva_sha = hashlib.sha256(uva_out.view(torch.uint16).contiguous().numpy().tobytes()).hexdigest()
        ref_store.close()
        del lw, ls, handle, ref_store
        store.close()
        dist.barrier()
        out_q.put({
            'rank': rank,
            'ok': w_ok and s_ok and uva_ok and shm_entries == [],
            'w_ok': w_ok,
            's_ok': s_ok,
            'uva_ok': uva_ok,
            'shm_entries': shm_entries,
            'uva_sha': uva_sha,
            'backend': backend,
        })
    except Exception as exc:
        import traceback
        out_q.put({'rank': rank, 'ok': False, 'err': f'{exc}\n{traceback.format_exc()}'})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize('mode', ['shm', 'cumem_numa', 'reject_peer'])
def test_two_rank_shared_unlinked_shm_uva(tmp_path, mode):
    if not torch.distributed.is_gloo_available():
        pytest.skip('Requires CUDA and gloo')
    if mode in ('shm', 'reject_peer'):
        if not _can_cuda_host_register_uva():
            pytest.skip('CUDA SM89+ and working cudaHostRegister UVA required')
    elif not _has_fp8_cuda():
        pytest.skip('CUDA SM89+ required for float8_e4m3fn Triton kernels')
    _write_synthetic_ckpt(tmp_path, num_rows=128, head_dim=64, layer_id=1)
    shm_dir = tmp_path / 'shm_2r'
    shm_dir.mkdir()
    rendezvous = (tmp_path / 'gloo-init').as_uri()
    ctx = mp.get_context('spawn')
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_two_rank_engram_worker, args=(r, rendezvous, str(tmp_path), str(shm_dir), mode, q))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    res = sorted((q.get(timeout=60) for _ in range(2)), key=lambda d: d['rank'])
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    assert all(r['ok'] for r in res), res
    assert res[0]['uva_sha'] == res[1]['uva_sha']
    assert res[0]['backend'] == res[1]['backend']
    if mode == 'cumem_numa' and res[0]['backend'] != mode:
        pytest.skip('HOST_NUMA FD sharing unavailable')
    if mode == 'reject_peer':
        assert res[0]['backend'] == 'shm'
    assert list(shm_dir.iterdir()) == []


def test_get_local_host_cpu_group_grouping_and_cache(tmp_path):
    clear_local_host_cpu_group_cache()
    fallback = object()
    with patch('torch.distributed.is_initialized', return_value=False):
        assert get_local_host_cpu_group(str(tmp_path), fallback_group=fallback) is fallback

    with patch('torch.distributed.is_initialized', return_value=True), \
            patch('torch.distributed.get_world_size', return_value=1):
        assert get_local_host_cpu_group(str(tmp_path), fallback_group=fallback) is fallback

    fake_world_1 = object()
    fake_world_2 = object()
    fake_pg_1 = object()
    fake_pg_2 = object()
    seen_groups: list[list[list[int]]] = []
    seen_backends: list[str | None] = []
    gathered_namespaces = [('nodeA', 10), ('nodeB', 20), ('nodeA', 10), ('nodeB', 20)]

    def _fake_all_gather(out_list, obj, group=None):
        out_list[:] = gathered_namespaces

    def _fake_new_subgroups(rank_groups, backend=None, **kwargs):
        seen_groups.append(rank_groups)
        seen_backends.append(backend)
        pg = fake_pg_1 if len(seen_groups) == 1 else fake_pg_2
        return pg, [pg]

    def _fake_ws(group=None):
        return 2 if group in (fake_pg_1, fake_pg_2) else 4

    with patch('torch.distributed.is_initialized', return_value=True), \
            patch('torch.distributed.get_world_size', side_effect=_fake_ws), \
            patch('torch.distributed.group', SimpleNamespace(WORLD=fake_world_1)), \
            patch('lmdeploy.pytorch.models.deepseek_v41.engram_loader._read_host_shm_namespace',
                  return_value=('nodeA', 10)), \
            patch('torch.distributed.all_gather_object', side_effect=_fake_all_gather) as mock_ag, \
            patch('torch.distributed.new_subgroups_by_enumeration', side_effect=_fake_new_subgroups):
        pg = get_local_host_cpu_group(str(tmp_path), fallback_group=fallback)
        assert pg is fake_pg_1
        assert seen_groups == [[[0, 2], [1, 3]]]
        assert seen_backends == ['gloo']
        assert mock_ag.call_count == 1
        # Second call hits cache without running collectives.
        assert get_local_host_cpu_group(str(tmp_path), fallback_group=fallback) is fake_pg_1
        assert len(seen_groups) == 1 and mock_ag.call_count == 1

    # New WORLD process group invalidates cache cleanly.
    with patch('torch.distributed.is_initialized', return_value=True), \
            patch('torch.distributed.get_world_size', side_effect=_fake_ws), \
            patch('torch.distributed.group', SimpleNamespace(WORLD=fake_world_2)), \
            patch('lmdeploy.pytorch.models.deepseek_v41.engram_loader._read_host_shm_namespace',
                  return_value=('nodeA', 10)), \
            patch('torch.distributed.all_gather_object', side_effect=_fake_all_gather), \
            patch('torch.distributed.new_subgroups_by_enumeration', side_effect=_fake_new_subgroups):
        pg2 = get_local_host_cpu_group(str(tmp_path), fallback_group=fallback)
        assert pg2 is fake_pg_2
        assert len(seen_groups) == 2
    clear_local_host_cpu_group_cache()


def test_shm_free_space_check_and_gpu_mem_check(tmp_path, monkeypatch):
    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_BACKEND', 'shm')
    _write_synthetic_ckpt(tmp_path, num_rows=128, head_dim=64, layer_id=1)
    w_name, s_name = V41Engram.embed_tensor_names(1)
    shm_dir = tmp_path / 'shm_space'
    shm_dir.mkdir()

    fake_vfs = SimpleNamespace(f_bavail=1, f_frsize=512)  # 512 bytes available < table bytes
    with patch('os.statvfs', return_value=fake_vfs):
        with pytest.raises(RuntimeError, match='Insufficient free space'):
            load_engram_weights(
                str(tmp_path),
                w_name,
                s_name,
                num_embeddings=128,
                head_dim=64,
                block_size=32,
                layer_id=1,
                placement='cpu',
                shm_dir=str(shm_dir),
            )
    assert list(shm_dir.iterdir()) == []

    # GPU free-memory guard for placement='gpu' (uses mem_get_info free HBM, not just total_memory).
    with patch('torch.cuda.is_available', return_value=True), \
            patch('torch.cuda.current_device', return_value=0), \
            patch('torch.cuda.mem_get_info', return_value=(1024, 140 * 1024**3)), \
            patch('torch.cuda.memory_reserved', return_value=0), \
            patch('torch.cuda.memory_allocated', return_value=0):
        with pytest.raises(ValueError, match='free memory'):
            load_engram_weights(
                str(tmp_path),
                w_name,
                s_name,
                num_embeddings=128,
                head_dim=64,
                block_size=32,
                layer_id=1,
                placement='gpu',
                device='cuda:0',
            )


def test_parked_uva_rebind_and_unregister_failure_keeps_state(tmp_path, monkeypatch):
    """CPU-runnable verification of 0s parked-UVA rebind, UVA-off unregister,
    and unregister rc!=0 state retention."""
    clear_persistent_engram_shm_cache()
    _write_synthetic_ckpt(tmp_path, num_rows=64, head_dim=64, layer_id=1)
    w_name, s_name = V41Engram.embed_tensor_names(1)
    layout = EngramLayout(
        max_ngram_size=3,
        layer_ids=(1, ),
        num_embeddings=(64, ),
        primes=(((16, 16), (16, 16)), ),
        n_heads=2,
        head_dim=64,
    )
    shm_dir = tmp_path / 'shm_uva_cpu'
    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '0')
    mod = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, 'cpu', placement='cpu')
    mod.load_embed_from_source(str(tmp_path), device='cpu', shm_dir=str(shm_dir), chunk_bytes=512)
    handle = mod.store._shm_handle
    assert handle is not None and handle._mm is not None
    raw_mm = handle._mm

    # Attach synthetic live UVA state + spy cudart (works without CUDA hardware).
    unreg_calls: list[int] = []
    fail_rc = [0]

    class _FakeCudart:

        def cudaHostUnregister(self, ptr):
            unreg_calls.append(int(ptr.value))
            return fail_rc[0]

        def cudaGetErrorString(self, rc):
            return f'err_{rc}'.encode()

        def cudaGetLastError(self):
            return 0

    handle._cudart = _FakeCudart()
    handle._registered_host_ptr = 0x1234000
    handle._registered_dev_ptr = 0x1234000
    handle._uva_device = torch.device('cuda:0')
    handle.uva_weight = torch.empty((64, 64), dtype=torch.uint8)
    handle.uva_scale = torch.empty((64, 2), dtype=torch.uint8)

    # 1. sleep(2) keeps UVA alive on the parked handle (zero cudaHostUnregister calls!).
    mod.on_sleep(2)
    assert unreg_calls == []
    assert handle.has_uva and handle._registered_host_ptr == 0x1234000
    assert not raw_mm.closed

    # 2. Cache hit with LMDEPLOY_ENGRAM_CPU_UVA=1 & matching cuda:0 skips register_uva completely (0.0s rebind!).
    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '1')
    with patch.object(handle, 'register_uva', side_effect=AssertionError('must skip register_uva on parked UVA hit')):
        lw, ls, _, _, h2 = load_engram_weights(
            str(tmp_path),
            w_name,
            s_name,
            num_embeddings=64,
            head_dim=64,
            block_size=32,
            layer_id=1,
            placement='cpu',
            device='cuda:0',
            shm_dir=str(shm_dir),
            chunk_bytes=512,
        )
    assert h2 is handle and handle.has_uva and unreg_calls == []
    mod.store.set_tables(lw, ls, 0, 64, h2)
    del lw, ls, h2

    # 3. Park again, then wakeup with LMDEPLOY_ENGRAM_CPU_UVA=0 cleanly unregisters parked UVA.
    mod.on_sleep(2)
    assert unreg_calls == []
    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '0')
    lw2, ls2, _, _, h3 = load_engram_weights(
        str(tmp_path),
        w_name,
        s_name,
        num_embeddings=64,
        head_dim=64,
        block_size=32,
        layer_id=1,
        placement='cpu',
        device='cuda:0',
        shm_dir=str(shm_dir),
        chunk_bytes=512,
    )
    assert h3 is handle and not handle.has_uva and unreg_calls == [0x1234000]
    mod.store.set_tables(lw2, ls2, 0, 64, h3)
    del lw2, ls2, h3

    # 4. If cudaHostUnregister returns non-zero rc, registration state & mmap are kept intact for retry.
    handle._cudart = _FakeCudart()
    handle._registered_host_ptr = 0x5678000
    handle._registered_dev_ptr = 0x5678000
    handle._uva_device = torch.device('cuda:0')
    handle.uva_weight = torch.empty((64, 64), dtype=torch.uint8)
    handle.uva_scale = torch.empty((64, 2), dtype=torch.uint8)
    fail_rc[0] = 4
    mod.store.weight = None
    mod.store.scale = None
    mod.store.uva_weight = None
    mod.store.uva_weight_fp8 = None
    mod.store.uva_scale = None
    assert handle.unregister_uva() is False
    assert handle._registered_host_ptr == 0x5678000
    handle.close()
    assert not raw_mm.closed and handle._registered_host_ptr == 0x5678000

    # Once cudaHostUnregister succeeds (rc=0), retry close() unregisters and closes mmap cleanly.
    fail_rc[0] = 0
    handle.close()
    assert raw_mm.closed and handle._registered_host_ptr is None
    mod.on_release()
    assert len(_PERSISTENT_CPU_SHM_CACHE) == 0


def test_persistent_cpu_shm_sleep2_zero_byte_reload_and_release(tmp_path):
    clear_persistent_engram_shm_cache()
    w_u8, s_u8, shard0, shard1, _ = _write_synthetic_ckpt(tmp_path, num_rows=128, head_dim=64, layer_id=1)
    layout = EngramLayout(
        max_ngram_size=3,
        layer_ids=(1, ),
        num_embeddings=(128, ),
        primes=(((32, 32), (32, 32)), ),
        n_heads=2,
        head_dim=64,
    )
    calls: list[dict] = []
    file_map = {
        ('bkt', f'persist/{shard0}'): (tmp_path / shard0).read_bytes(),
        ('bkt', f'persist/{shard1}'): (tmp_path / shard1).read_bytes(),
    }
    client = _make_fake_s3_client(file_map, calls)
    shm_dir = tmp_path / 'shm_persist'
    runai_uri = 's3://bkt/persist'

    mod1 = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, 'cpu', placement='cpu')
    mod1.load_embed_from_source(
        str(tmp_path),
        runai_uri=runai_uri,
        device='cpu',
        chunk_bytes=512,
        max_workers=2,
        shm_dir=str(shm_dir),
        s3_client=client,
    )
    initial_calls = len(calls)
    assert initial_calls > 4
    handle1 = mod1.store._shm_handle
    assert handle1 is not None and handle1._mm is not None
    raw_mm = handle1._mm
    cache_key = handle1._cache_key
    assert cache_key is not None and cache_key in _PERSISTENT_CPU_SHM_CACHE

    # Level-2 sleep parks the handle without closing mmap or losing data.
    mod1.on_sleep(2)
    assert not mod1.store.is_loaded
    assert mod1.store._shm_handle is None
    assert not raw_mm.closed
    assert cache_key in _PERSISTENT_CPU_SHM_CACHE

    # Rebuilt model after sleep(2) reuses the cached handle with ZERO S3 calls.
    mod2 = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, 'cpu', placement='cpu')
    mod2.load_embed_from_source(
        str(tmp_path),
        runai_uri=runai_uri,
        device='cpu',
        chunk_bytes=512,
        max_workers=2,
        shm_dir=str(shm_dir),
        s3_client=client,
    )
    assert len(calls) == initial_calls
    assert mod2.store._shm_handle is handle1
    assert mod2.store.weight is not None and torch.equal(mod2.store.weight, w_u8)
    assert mod2.store.scale is not None and torch.equal(mod2.store.scale, s_u8)

    # Releasing while sleeping still hard-closes the parked handle and empties the cache.
    mod2.on_sleep(2)
    assert not raw_mm.closed
    mod2.on_release()
    assert raw_mm.closed
    assert cache_key not in _PERSISTENT_CPU_SHM_CACHE

    # Verify clear_persistent_engram_shm_cache hard-closes parked handles globally.
    mod3 = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, 'cpu', placement='cpu')
    mod3.load_embed_from_source(
        str(tmp_path),
        runai_uri=runai_uri,
        device='cpu',
        chunk_bytes=512,
        max_workers=2,
        shm_dir=str(shm_dir),
        s3_client=client,
    )
    mm3 = mod3.store._shm_handle._mm
    assert mm3 is not None
    mod3.on_sleep(2)
    assert not mm3.closed
    clear_persistent_engram_shm_cache()
    assert mm3.closed
    assert len(_PERSISTENT_CPU_SHM_CACHE) == 0
    assert list(shm_dir.iterdir()) == []


def test_engram_online_update_frozen_and_trainable(tmp_path, monkeypatch):
    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_BACKEND', 'shm')
    clear_persistent_engram_shm_cache()
    num_rows, head_dim = 256, 64
    orig_w_u8, orig_s_u8, _, _, _ = _write_synthetic_ckpt(tmp_path, num_rows=num_rows, head_dim=head_dim, layer_id=1)
    w_name, s_name = V41Engram.embed_tensor_names(1)
    layout = EngramLayout(
        max_ngram_size=3,
        layer_ids=(1, ),
        num_embeddings=(num_rows, ),
        primes=(((64, 64), (64, 64)), ),
        n_heads=2,
        head_dim=head_dim,
    )
    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    shm_dir = tmp_path / 'shm_online'
    mod_cpu = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, dev, placement='cpu')

    new_w_u8 = torch.full((num_rows, head_dim), 0x38, dtype=torch.uint8)  # 1.0 in E4M3FN
    new_s_u8 = torch.arange(num_rows, dtype=torch.uint8).unsqueeze(1).expand(num_rows, head_dim // 32).contiguous()
    new_w_fp8 = new_w_u8.view(torch.float8_e4m3fn)
    new_s_e8m0 = new_s_u8.view(torch.float8_e8m0fnu)

    # Default frozen=True rejects online updates loudly.
    monkeypatch.delenv('LMDEPLOY_V41_ENGRAM_FROZEN', raising=False)
    with pytest.raises(RuntimeError, match='LMDEPLOY_V41_ENGRAM_FROZEN=0'):
        mod_cpu.load_online_embed_tensor(w_name, new_w_fp8)

    # Unloaded (empty_init=True) store with LMDEPLOY_V41_ENGRAM_FROZEN=0 allocates an owned non-cached table.
    monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '0')
    with pytest.raises(ValueError, match='Unsupported dtype'):
        mod_cpu.load_online_embed_tensor(w_name, torch.zeros((num_rows, head_dim), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match='Shape mismatch'):
        mod_cpu.load_online_embed_tensor(w_name, new_w_fp8[:10])
    with pytest.raises(ValueError, match='Unsupported Engram embedding tensor name'):
        mod_cpu.load_online_embed_tensor('layers.1.engram.embed.unknown', new_w_fp8)
    assert not mod_cpu.store.is_loaded  # validation errors must not allocate!

    # R3-N01: Half-pair unloaded upload (embed.weight only) must leave store.is_loaded == False
    # until embed.scale is also populated, and reuse the already-allocated partner buffer.
    mod_cpu.load_online_embed_tensor(w_name, new_w_fp8)
    assert mod_cpu.store.weight is not None and mod_cpu.store.scale is not None
    assert not mod_cpu.store.is_loaded
    with pytest.raises(RuntimeError, match='has not been loaded yet'):
        mod_cpu.store.lookup(torch.zeros((2, 4), dtype=torch.int64))
    half_w_ptr = mod_cpu.store.weight.data_ptr()
    half_s_ptr = mod_cpu.store.scale.data_ptr()

    mod_cpu.load_online_embed_tensor(s_name, new_s_e8m0)
    assert mod_cpu.store.is_loaded and mod_cpu.store._shm_handle is None and mod_cpu.store._mutated_online
    assert mod_cpu.store.weight.data_ptr() == half_w_ptr
    assert mod_cpu.store.scale.data_ptr() == half_s_ptr
    assert len(_PERSISTENT_CPU_SHM_CACHE) == 0
    assert torch.equal(mod_cpu.store.weight, new_w_u8)
    assert torch.equal(mod_cpu.store.scale, new_s_u8)
    mod_cpu.on_release()

    # Load frozen CPU /dev/shm table, mutate online -> must IMMEDIATELY evict from _PERSISTENT_CPU_SHM_CACHE
    # and on sleep(2) hard-close so rebuilt models reload fresh checkpoint weights (not stale mutated bytes!).
    mod_cpu.load_embed_from_source(str(tmp_path), device=dev, shm_dir=str(shm_dir), chunk_bytes=512)
    assert mod_cpu.store.weight is not None and mod_cpu.store.scale is not None
    shm_handle = mod_cpu.store._shm_handle
    assert shm_handle is not None and shm_handle._mm is not None and shm_handle._cache_key in _PERSISTENT_CPU_SHM_CACHE
    raw_mm = shm_handle._mm
    orig_cache_key = shm_handle._cache_key
    w_ptr = mod_cpu.store.weight.data_ptr()
    s_ptr = mod_cpu.store.scale.data_ptr()
    with torch.inference_mode():
        mod_cpu.load_online_embed_tensor(w_name, new_w_fp8.to(dev))
        mod_cpu.load_online_embed_tensor(s_name, new_s_e8m0.to(dev))
    assert mod_cpu.store.weight.data_ptr() == w_ptr
    assert mod_cpu.store.scale.data_ptr() == s_ptr
    assert orig_cache_key not in _PERSISTENT_CPU_SHM_CACHE
    assert mod_cpu.store._mutated_online
    assert torch.equal(mod_cpu.store.weight, new_w_u8)
    assert torch.equal(mod_cpu.store.scale, new_s_u8)
    idx_cpu = torch.arange(256, dtype=torch.int64).view(64, 4)
    ref_cpu = new_s_e8m0.float().repeat_interleave(32, dim=-1)
    out_cpu_f32 = mod_cpu.store.lookup(idx_cpu, out_dtype=torch.float32).view(256, head_dim)
    assert torch.equal(out_cpu_f32[:255], ref_cpu[:255])
    assert torch.isnan(out_cpu_f32[255]).all()
    if _has_fp8_cuda() and mod_cpu.store.has_uva:
        idx = torch.arange(256, dtype=torch.int64, device='cuda:0').view(64, 4)
        out_f32 = mod_cpu.store.lookup(idx, out_dtype=torch.float32).view(256, head_dim)
        ref = ref_cpu.to('cuda:0')
        assert torch.equal(out_f32[:255], ref[:255])
        assert torch.isnan(out_f32[255]).all()

    # Sleep(2) must preserve the online-mutated CPU /dev/shm backing so wakeup does not clobber RL updates;
    # on_release() hard-closes it so a fresh checkpoint reload sees original checkpoint bytes.
    mod_cpu.on_sleep(2)
    assert not raw_mm.closed
    assert orig_cache_key not in _PERSISTENT_CPU_SHM_CACHE
    assert mod_cpu.store.is_loaded and torch.equal(mod_cpu.store.weight, new_w_u8)
    mod_cpu.on_release()
    assert raw_mm.closed
    mod_rebuilt = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, dev, placement='cpu')
    mod_rebuilt.load_embed_from_source(str(tmp_path), device=dev, shm_dir=str(shm_dir), chunk_bytes=512)
    assert torch.equal(mod_rebuilt.store.weight, orig_w_u8)
    assert torch.equal(mod_rebuilt.store.scale, orig_s_u8)
    mod_rebuilt.on_release()

    # GPU row-sharded empty_init auto-allocation + uneven shard (padding row at end must be zeroed).
    num_odd = 101
    layout_odd = EngramLayout(
        max_ngram_size=3,
        layer_ids=(1, ),
        num_embeddings=(num_odd, ),
        primes=(((25, 25), (25, 26)), ),
        n_heads=2,
        head_dim=head_dim,
    )
    mod_gpu = V41Engram(1, 0, layout_odd, 32, 4, 1e-20, None, torch.bfloat16, dev, placement='gpu')
    upd_w = torch.randint(0, 256, (num_odd, head_dim), dtype=torch.uint8)
    upd_s = torch.arange(num_odd, dtype=torch.uint8).unsqueeze(1).expand(num_odd, head_dim // 32).contiguous()
    upd_s[-1, :] = 0xFF  # Ensure 0xFF byte survives untouched in valid rows.
    upd_s[51, :] = 0x00  # Ensure 0x00 byte survives untouched in valid rows.
    # Unloaded GPU store with attn_tp=(2, rank=1) auto-allocates [51, 102) shard cleanly,
    # staying is_loaded == False after weight-only upload until scale is also provided (R3-N01).
    with patch('lmdeploy.pytorch.models.deepseek_v41.engram.get_tp_world_rank', return_value=(2, 1)), \
            torch.inference_mode():
        mod_gpu.load_online_embed_tensor(w_name, upd_w.view(torch.float8_e4m3fn))
        assert not mod_gpu.store.is_loaded
        gw_ptr = mod_gpu.store.weight.data_ptr()
        gs_ptr = mod_gpu.store.scale.data_ptr()
        mod_gpu.load_online_embed_tensor(s_name, upd_s.view(torch.float8_e8m0fnu))
    assert mod_gpu.store.is_loaded
    assert mod_gpu.store.vocab_start_idx == 51 and mod_gpu.store.vocab_end_idx == 102
    assert mod_gpu.store.weight.data_ptr() == gw_ptr
    assert mod_gpu.store.scale.data_ptr() == gs_ptr
    assert torch.equal(mod_gpu.store.weight[:50].cpu(), upd_w[51:101])
    assert torch.equal(mod_gpu.store.scale[:50].cpu(), upd_s[51:101])
    assert (mod_gpu.store.weight[50:] == 0).all()
    assert (mod_gpu.store.scale[50:] == 0).all()

    # R3-N06: Online update on sleep(1)-offloaded GPU Engram must raise before touching storage.
    mod_gpu.on_sleep(1)
    assert not mod_gpu.store.is_loaded and mod_gpu.store._offloaded_weight is not None
    offloaded_snap = mod_gpu.store._offloaded_weight.clone()
    with pytest.raises(RuntimeError, match=r'Cannot update offloaded GPU Engram table during sleep\(1\)'):
        mod_gpu.load_online_embed_tensor(w_name, upd_w.view(torch.float8_e4m3fn))
    assert torch.equal(mod_gpu.store._offloaded_weight, offloaded_snap)
    mod_gpu.on_wakeup()
    assert mod_gpu.store.is_loaded
    mod_gpu.on_release()

    # R3-N03: clear_persistent_engram_shm_cache(include_in_use=False) only closes idle parked handles
    # and never tears down another live model's _in_use=True handle.
    dir_live = tmp_path / 'ckpt_live'
    dir_parked = tmp_path / 'ckpt_parked'
    dir_live.mkdir()
    dir_parked.mkdir()
    _write_synthetic_ckpt(dir_live, num_rows=num_rows, head_dim=head_dim, layer_id=1)
    _write_synthetic_ckpt(dir_parked, num_rows=num_rows, head_dim=head_dim, layer_id=1)
    mod_live = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, dev, placement='cpu')
    mod_parked = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, dev, placement='cpu')
    mod_live.load_embed_from_source(str(dir_live), device=dev, shm_dir=str(shm_dir), chunk_bytes=512)
    mod_parked.load_embed_from_source(str(dir_parked), device=dev, shm_dir=str(shm_dir), chunk_bytes=512)
    h_live = mod_live.store._shm_handle
    h_parked = mod_parked.store._shm_handle
    assert h_live is not None and h_live._mm is not None and h_live._cache_key is not None
    assert h_parked is not None and h_parked._mm is not None and h_parked._cache_key is not None
    mm_live, mm_parked = h_live._mm, h_parked._mm
    key_live, key_parked = h_live._cache_key, h_parked._cache_key
    mod_parked.on_sleep(2)
    assert not mm_parked.closed and key_parked in _PERSISTENT_CPU_SHM_CACHE
    clear_persistent_engram_shm_cache()  # default include_in_use=False
    assert mm_parked.closed and key_parked not in _PERSISTENT_CPU_SHM_CACHE
    assert not mm_live.closed and key_live in _PERSISTENT_CPU_SHM_CACHE and mod_live.store.is_loaded
    mod_live.on_release()
    assert mm_live.closed and key_live not in _PERSISTENT_CPU_SHM_CACHE

    # Also verify envs.v41_engram_frozen attribute override when env var is unset.
    monkeypatch.delenv('LMDEPLOY_V41_ENGRAM_FROZEN', raising=False)
    if hasattr(envs, 'v41_engram_frozen'):
        monkeypatch.setattr(envs, 'v41_engram_frozen', True)
        with pytest.raises(RuntimeError, match='LMDEPLOY_V41_ENGRAM_FROZEN=0'):
            mod_gpu.load_online_embed_tensor(w_name, upd_w.view(torch.float8_e4m3fn))


def _two_rank_dp_and_consensus_worker(rank: int, rendezvous: str, ckpt_dir: str, shm_dir: str, mode: str, out_q):
    import os
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch.distributed as dist

    os.environ['LMDEPLOY_ENGRAM_CPU_UVA'] = '1'
    os.environ['LMDEPLOY_ENGRAM_CPU_BACKEND'] = 'shm'
    try:
        dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2)
        clear_local_host_cpu_group_cache()
        clear_persistent_engram_shm_cache()
        use_cuda = torch.cuda.is_available()
        dev = 'cuda:0' if use_cuda else 'cpu'
        if use_cuda:
            torch.cuda.set_device(0)
        w_name, s_name = V41Engram.embed_tensor_names(1)

        if mode == 'identity_mismatch':
            os.environ['LMDEPLOY_V41_ENGRAM_FROZEN'] = '0'
            layout = EngramLayout(3, (1,), (128,), (((32, 32), (32, 32)),), 2, 64)
            mod = V41Engram(1, 0, layout, 32, 4, dtype=torch.bfloat16, device='cpu', placement='cpu')
            mod.load_embed_from_source(ckpt_dir, device='cpu', shm_dir=shm_dir)
            key = mod.store._persistent_cache_key
            before = mod.store.weight.clone()
            for case in ('layer', 'name', 'tx', 'prior'):
                mod.layer_id = 14 if case == 'layer' and rank else 1
                name = s_name if case == 'name' and rank else w_name
                data = torch.zeros_like(mod.store.scale if name == s_name else mod.store.weight)
                try:
                    mod.load_online_embed_tensor(
                        name, data, tx_id=1 + int(case == 'tx' and rank),
                        prior_error='regular load failed' if case == 'prior' and rank else None)
                except RuntimeError as exc:
                    assert ('regular load failed' if case == 'prior' else 'identity mismatch') in str(exc)
                else:
                    raise AssertionError('mismatched Engram update accepted')
                assert torch.equal(before, mod.store.weight)
                assert key in _PERSISTENT_CPU_SHM_CACHE and not mod.store._mutated_online
            mod.on_release()
            out_q.put({'rank': rank, 'ok': True})

        elif mode in ('unlink_failure', 'asymmetric_allocation'):
            from contextlib import ExitStack

            from lmdeploy.pytorch.models.deepseek_v41 import engram_loader as loader

            opened = []
            original_open = loader._open_shared_shm
            original_unlink = os.unlink

            def allocate(*args, **kwargs):
                if rank == 0:
                    raise OSError('asymmetric space failure')
                handle = original_open(*args, **kwargs)
                opened.append(handle)
                return handle

            def unlink(path, *args, **kwargs):
                if 'lmdeploy_v41_engram_' in str(path) and rank == 0:
                    original_unlink(path)
                    raise PermissionError('unlink error')
                return original_unlink(path, *args, **kwargs)

            with ExitStack() as stack:
                if mode == 'asymmetric_allocation':
                    stack.enter_context(patch.object(loader, 'get_local_host_cpu_group', return_value=None))
                    stack.enter_context(patch.object(loader, '_open_shared_shm', side_effect=allocate))
                else:
                    stack.enter_context(patch.object(os, 'unlink', side_effect=unlink))
                read = stack.enter_context(patch.object(loader, '_stream_ranges_into_cpu'))
                try:
                    load_engram_weights(ckpt_dir, w_name, s_name, 128, 64, device='cpu', shm_dir=shm_dir)
                except (OSError, RuntimeError) as exc:
                    assert any(x in str(exc) for x in ('unlink', 'asymmetric', 'shm allocation'))
                else:
                    raise AssertionError('peer allocation failure ignored')
                read.assert_not_called()
                if mode == 'asymmetric_allocation' and rank == 1:
                    assert len(opened) == 1 and not opened[0].is_alive
            out_q.put({'rank': rank, 'ok': True})

        elif mode == 'dp_shared_and_sleep2':
            # Simulate DP2+EP2 where attn_tp=1 -> tp_group=None; intra-node Gloo group still shares 1 shm.
            row_ranges: list[tuple[int, int]] = []
            from lmdeploy.pytorch.models.deepseek_v41 import engram_loader as el_mod
            real_make_tasks = el_mod._make_range_tasks

            def _spy_tasks(loc, r_start, r_end, r_bytes, c_bytes):
                row_ranges.append((r_start, r_end))
                return real_make_tasks(loc, r_start, r_end, r_bytes, c_bytes)

            layout = EngramLayout(
                max_ngram_size=3,
                layer_ids=(1, ),
                num_embeddings=(128, ),
                primes=(((32, 32), (32, 32)), ),
                n_heads=2,
                head_dim=64,
            )
            mod = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, dev, placement='cpu')
            with patch.object(el_mod, '_make_range_tasks', side_effect=_spy_tasks):
                mod.load_embed_from_source(
                    ckpt_dir,
                    tp_group=None,
                    device=dev,
                    chunk_bytes=512,
                    max_workers=2,
                    shm_dir=shm_dir,
                )
            from safetensors.torch import load_file
            gt = load_file(osp.join(ckpt_dir, 'model-00002-of-00003.safetensors'))
            assert mod.store.weight is not None and mod.store.scale is not None
            w_ok = bool(torch.equal(mod.store.weight, gt[w_name].view(torch.uint8)))
            s_ok = bool(torch.equal(mod.store.scale, gt[s_name].view(torch.uint8)))
            expected_slice = (0, 64) if rank == 0 else (64, 128)
            slice_ok = row_ranges == [expected_slice, expected_slice]
            handle_id_1 = id(mod.store._shm_handle)
            uva_1 = mod.store.has_uva

            # Sleep(2) -> rebuilt model reloads in 0 bytes across both ranks.
            mod.on_sleep(2)
            mod2 = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, dev, placement='cpu')
            with patch.object(
                    el_mod,
                    'resolve_engram_tensor_locs',
                    side_effect=AssertionError('must hit persistent cache on wakeup'),
            ):
                mod2.load_embed_from_source(
                    ckpt_dir,
                    tp_group=None,
                    device=dev,
                    chunk_bytes=512,
                    max_workers=2,
                    shm_dir=shm_dir,
                )
            reused_ok = id(mod2.store._shm_handle) == handle_id_1 and mod2.store.has_uva == uva_1
            mod2.on_release()
            dist.barrier()
            out_q.put({
                'rank': rank,
                'ok': w_ok and s_ok and slice_ok and reused_ok and os.listdir(shm_dir) == [],
                'slice_ok': slice_ok,
                'reused_ok': reused_ok,
                'uva_1': uva_1,
            })

        elif mode == 'uva_consensus_fallback':
            from lmdeploy.pytorch.models.deepseek_v41 import engram_loader as el_mod
            fake_rt = SimpleNamespace(
                cudaHostRegister=lambda ptr, sz, flg: 2,
                cudaGetErrorString=lambda rc: b'out of memory',
                cudaGetLastError=lambda: 0,
            )
            cm = (patch.object(el_mod, '_load_cudart', return_value=fake_rt)
                  if rank == 1 else patch.object(el_mod, '_cpu_uva_enabled', return_value=True))
            with cm:
                lw, ls, _, _, handle = load_engram_weights(
                    ckpt_dir,
                    w_name,
                    s_name,
                    num_embeddings=128,
                    head_dim=64,
                    block_size=32,
                    layer_id=1,
                    placement='cpu',
                    device=dev,
                    tp_group=None,
                    chunk_bytes=512,
                    max_workers=2,
                    shm_dir=shm_dir,
                )
            assert handle is not None
            has_uva = handle.has_uva
            del lw, ls
            handle.close()
            dist.barrier()
            out_q.put({'rank': rank, 'ok': not has_uva, 'has_uva': has_uva})

        elif mode == 'statvfs_broadcast_error':
            import contextlib

            fake_vfs = SimpleNamespace(f_bavail=1, f_frsize=512)
            cm = patch('os.statvfs', return_value=fake_vfs) if rank == 0 else contextlib.nullcontext()
            got_err = ''
            try:
                with cm:
                    load_engram_weights(
                        ckpt_dir,
                        w_name,
                        s_name,
                        num_embeddings=128,
                        head_dim=64,
                        block_size=32,
                        layer_id=1,
                        placement='cpu',
                        device='cpu',
                        tp_group=None,
                        chunk_bytes=512,
                        max_workers=2,
                        shm_dir=shm_dir,
                    )
            except RuntimeError as exc:
                got_err = str(exc)
            out_q.put({'rank': rank, 'ok': 'Insufficient free space' in got_err, 'err': got_err})

        elif mode == 'uva_env_mismatch_consensus':
            # Rank 0 enables UVA while rank 1 disables it; both must agree UVA=False without deadlocking.
            os.environ['LMDEPLOY_ENGRAM_CPU_UVA'] = '1' if rank == 0 else '0'
            lw, ls, _, _, handle = load_engram_weights(
                ckpt_dir,
                w_name,
                s_name,
                num_embeddings=128,
                head_dim=64,
                block_size=32,
                layer_id=1,
                placement='cpu',
                device=dev,
                tp_group=None,
                chunk_bytes=512,
                max_workers=2,
                shm_dir=shm_dir,
            )
            assert handle is not None
            has_uva = handle.has_uva
            del lw, ls
            handle.close()
            dist.barrier()
            out_q.put({'rank': rank, 'ok': not has_uva, 'has_uva': has_uva})

        elif mode == 'online_cpu_shm_single_writer':
            # Two intra-node ranks share one /dev/shm mmap; unfrozen online update must be rank-0 single-writer
            # surrounded by barriers, and immediately evict from _PERSISTENT_CPU_SHM_CACHE.
            os.environ['LMDEPLOY_V41_ENGRAM_FROZEN'] = '0'
            layout = EngramLayout(
                max_ngram_size=3,
                layer_ids=(1, ),
                num_embeddings=(128, ),
                primes=(((32, 32), (32, 32)), ),
                n_heads=2,
                head_dim=64,
            )
            mod = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, dev, placement='cpu')
            mod.load_embed_from_source(
                ckpt_dir,
                tp_group=None,
                device=dev,
                chunk_bytes=512,
                max_workers=2,
                shm_dir=shm_dir,
            )
            handle = mod.store._shm_handle
            assert handle is not None and handle._mm is not None
            raw_mm = handle._mm
            # Rank 0 writes 0x38; rank 1 supplies distinct 0x11 to verify ONLY rank 0 writes into shared shm!
            val = 0x38 if rank == 0 else 0x11
            upd_w = torch.full((128, 64), val, dtype=torch.uint8).view(torch.float8_e4m3fn)
            upd_s = torch.full((128, 2), 127 if rank == 0 else 99, dtype=torch.uint8).view(torch.float8_e8m0fnu)
            mod.load_online_embed_tensor(w_name, upd_w)
            mod.load_online_embed_tensor(s_name, upd_s)
            assert mod.store.weight is not None and mod.store.scale is not None
            saw_r0_w = bool((mod.store.weight == 0x38).all())
            saw_r0_s = bool((mod.store.scale == 127).all())
            evicted = len(_PERSISTENT_CPU_SHM_CACHE) == 0
            # Sleep(2) preserves the online-mutated shared mapping; on_release() hard-closes it.
            mod.on_sleep(2)
            kept_ok = (not raw_mm.closed and len(_PERSISTENT_CPU_SHM_CACHE) == 0
                       and mod.store.is_loaded and bool((mod.store.weight == 0x38).all()))
            mod.on_release()
            closed_ok = kept_ok and raw_mm.closed and len(_PERSISTENT_CPU_SHM_CACHE) == 0
            dist.barrier()
            out_q.put({
                'rank': rank,
                'ok': saw_r0_w and saw_r0_s and evicted and closed_ok,
                'saw_r0_w': saw_r0_w,
                'saw_r0_s': saw_r0_s,
                'evicted': evicted,
                'closed_ok': closed_ok,
            })

        elif mode == 'online_cpu_shm_validation_abort':
            # R3-N02: Rank 1 fails validation while rank 0 passes; both raise consistently without hanging
            # and the shared /dev/shm table stays untouched.
            os.environ['LMDEPLOY_V41_ENGRAM_FROZEN'] = '0'
            layout = EngramLayout(
                max_ngram_size=3,
                layer_ids=(1, ),
                num_embeddings=(128, ),
                primes=(((32, 32), (32, 32)), ),
                n_heads=2,
                head_dim=64,
            )
            mod = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, dev, placement='cpu')
            mod.load_embed_from_source(
                ckpt_dir,
                tp_group=None,
                device=dev,
                chunk_bytes=512,
                max_workers=2,
                shm_dir=shm_dir,
            )
            assert mod.store.weight is not None
            before = mod.store.weight.clone()
            bad_or_good = (torch.full((128, 64), 0x38, dtype=torch.uint8).view(torch.float8_e4m3fn)
                           if rank == 0 else torch.zeros((10, 64), dtype=torch.uint8).view(torch.float8_e4m3fn))
            err_msg = ''
            try:
                mod.load_online_embed_tensor(w_name, bad_or_good)
            except RuntimeError as exc:
                err_msg = str(exc)
            unchanged = bool(torch.equal(mod.store.weight, before))
            mod.on_release()
            dist.barrier()
            out_q.put({
                'rank': rank,
                'ok': 'aborted before shared shm write' in err_msg and unchanged,
                'err': err_msg,
                'unchanged': unchanged,
            })

        elif mode == 'online_cpu_shm_write_failure_broadcast':
            # R3-N02: Rank 0 fails during copy_() into shared /dev/shm; both ranks raise RuntimeError
            # consistently without hanging and mark store.is_loaded == False.
            os.environ['LMDEPLOY_V41_ENGRAM_FROZEN'] = '0'
            layout = EngramLayout(
                max_ngram_size=3,
                layer_ids=(1, ),
                num_embeddings=(128, ),
                primes=(((32, 32), (32, 32)), ),
                n_heads=2,
                head_dim=64,
            )
            mod = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, dev, placement='cpu')
            mod.load_embed_from_source(
                ckpt_dir,
                tp_group=None,
                device=dev,
                chunk_bytes=512,
                max_workers=2,
                shm_dir=shm_dir,
            )
            upd_w = torch.full((128, 64), 0x38, dtype=torch.uint8).view(torch.float8_e4m3fn)

            class _FailingDst:

                def is_inference(self):
                    return False

                def copy_(self, src):
                    raise OSError('simulated rank-0 shm write failure')

            if rank == 0:
                real_w = mod.store.weight
                mod.store.weight = _FailingDst()  # type: ignore[assignment]
            err_msg = ''
            try:
                mod.load_online_embed_tensor(w_name, upd_w)
            except RuntimeError as exc:
                err_msg = str(exc)
            finally:
                if rank == 0:
                    mod.store.weight = real_w
            unloaded_after_fail = not mod.store.is_loaded
            mod.on_release()
            dist.barrier()
            out_q.put({
                'rank': rank,
                'ok': 'shared shm write failed' in err_msg and unloaded_after_fail,
                'err': err_msg,
                'unloaded_after_fail': unloaded_after_fail,
            })
    except Exception as exc:
        import traceback
        out_q.put({'rank': rank, 'ok': False, 'err': f'{exc}\n{traceback.format_exc()}'})
    finally:
        clear_persistent_engram_shm_cache(include_in_use=True)
        clear_local_host_cpu_group_cache()
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize(
    'mode',
    [
        'identity_mismatch',
        'unlink_failure',
        'asymmetric_allocation',
        'dp_shared_and_sleep2',
        'uva_consensus_fallback',
        'statvfs_broadcast_error',
        'uva_env_mismatch_consensus',
        'online_cpu_shm_single_writer',
        'online_cpu_shm_validation_abort',
        'online_cpu_shm_write_failure_broadcast',
    ],
)
def test_two_rank_dp_shared_shm_and_uva_consensus(tmp_path, mode: str):
    if not torch.distributed.is_gloo_available():
        pytest.skip('Requires torch.distributed gloo')
    if mode == 'uva_consensus_fallback' and not torch.cuda.is_available():
        pytest.skip('Requires CUDA for UVA consensus test')
    _write_synthetic_ckpt(tmp_path, num_rows=128, head_dim=64, layer_id=1)
    shm_dir = tmp_path / f'shm_{mode}'
    shm_dir.mkdir()
    rendezvous = (tmp_path / 'gloo-init').as_uri()
    ctx = mp.get_context('spawn')
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_two_rank_dp_and_consensus_worker,
                    args=(r, rendezvous, str(tmp_path), str(shm_dir), mode, q))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    res = sorted((q.get(timeout=60) for _ in range(2)), key=lambda d: d['rank'])
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    assert all(r['ok'] for r in res), res
    assert list(shm_dir.iterdir()) == []


def test_peer_pointer_table_and_nvlink_p2p_probe(monkeypatch):
    """CPU unit checks for power-of-2 peer pointer table, NVLink P2P consensus,
    and DP8 auto-placement."""
    int64_max = torch.iinfo(torch.int64).max
    for ws, expected_pad in ((1, 1), (2, 2), (3, 4), (4, 4), (6, 8), (8, 8)):
        raw_ptrs = [0x100000 * (r + 1) for r in range(ws)]
        w_ptrs, s_ptrs, starts = _build_peer_pointer_tensors(
            raw_ptrs, part_rows=100, scale_offset=6400, target_device=torch.device('cpu')
        )
        assert w_ptrs.shape == (expected_pad,) and s_ptrs.shape == (expected_pad,) and starts.shape == (expected_pad,)
        for r in range(ws):
            assert int(w_ptrs[r]) == raw_ptrs[r]
            assert int(s_ptrs[r]) == raw_ptrs[r] + 6400
            assert int(starts[r]) == r * 100
        for r in range(ws, expected_pad):
            assert int(w_ptrs[r]) == 0 and int(s_ptrs[r]) == 0 and int(starts[r]) == int64_max

    hdl = PeerTableHandle(
        storage=None,
        symm_hdl=None,
        w_ptrs=w_ptrs,
        s_ptrs=s_ptrs,
        starts=starts,
        peer_world_size=1,
    )
    assert hdl.is_ready
    hdl.close(barrier=False)
    assert not hdl.is_ready
    hdl.close(barrier=False)  # idempotent

    # Disabled env or uninitialized dist -> (False, 1).
    monkeypatch.setenv('LMDEPLOY_ENGRAM_GPU_PEER', '0')
    assert check_intra_node_nvlink_p2p() == (False, 1)
    monkeypatch.setenv('LMDEPLOY_ENGRAM_GPU_PEER', '1')
    with patch('torch.distributed.is_initialized', return_value=False):
        assert check_intra_node_nvlink_p2p() == (False, 1)

    # Mocked 8-rank intra-node NVLink P2P consensus: all OK vs 1 peer failing P2P.
    fake_cpu_pg = object()

    def _mock_ag_dev(out_list, obj, group=None):
        if type(obj) is int:
            for i in range(len(out_list)):
                out_list[i] = i
        else:
            for i in range(len(out_list)):
                out_list[i] = obj

    with patch('torch.cuda.is_available', return_value=True), \
            patch('torch.cuda.current_device', return_value=0), \
            patch('torch.cuda.can_device_access_peer', return_value=True), \
            patch('torch.distributed.is_initialized', return_value=True), \
            patch('torch.distributed.get_world_size', return_value=8), \
            patch('lmdeploy.pytorch.models.deepseek_v41.engram_loader.get_local_host_cpu_group',
                  return_value=fake_cpu_pg), \
            patch('torch.distributed.all_gather_object', side_effect=_mock_ag_dev):
        assert check_intra_node_nvlink_p2p() == (True, 8)

    with patch('torch.cuda.is_available', return_value=True), \
            patch('torch.cuda.current_device', return_value=0), \
            patch('torch.cuda.can_device_access_peer', side_effect=lambda _a, b: b != 3), \
            patch('torch.distributed.is_initialized', return_value=True), \
            patch('torch.distributed.get_world_size', return_value=8), \
            patch('lmdeploy.pytorch.models.deepseek_v41.engram_loader.get_local_host_cpu_group',
                  return_value=fake_cpu_pg), \
            patch('torch.distributed.all_gather_object', side_effect=_mock_ag_dev):
        assert check_intra_node_nvlink_p2p() == (False, 8)

    # resolve_engram_placement auto-selects 'gpu' for DP8+EP8 NVLink (attn_tp=1, local_ws=8) and TP8,
    # while keeping DP4+EP4 / non-NVLink on 'cpu'.
    monkeypatch.delenv('LMDEPLOY_ENGRAM_PLACEMENT', raising=False)
    monkeypatch.setattr(envs, 'engram_placement', 'auto')
    with patch('lmdeploy.pytorch.models.deepseek_v41.engram.check_intra_node_nvlink_p2p', return_value=(True, 8)):
        assert resolve_engram_placement('auto', world_size=1) == 'gpu'
    with patch('lmdeploy.pytorch.models.deepseek_v41.engram.check_intra_node_nvlink_p2p', return_value=(True, 4)):
        assert resolve_engram_placement('auto', world_size=1) == 'cpu'
    with patch('lmdeploy.pytorch.models.deepseek_v41.engram.check_intra_node_nvlink_p2p', return_value=(False, 8)):
        assert resolve_engram_placement('auto', world_size=1) == 'cpu'
        assert resolve_engram_placement('auto', world_size=8) == 'gpu'


def _two_gpu_nvlink_peer_engram_worker(rank: int, port: int, ckpt_dir: str, out_q):
    import os
    import time

    import torch.distributed as dist

    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(port)
    os.environ['LMDEPLOY_ENGRAM_GPU_PEER'] = '1'
    os.environ['LMDEPLOY_V41_ENGRAM_FROZEN'] = '0'
    try:
        torch.cuda.set_device(rank)
        dev = torch.device('cuda', rank)
        dist.init_process_group('nccl', rank=rank, world_size=2, device_id=dev)
        clear_local_host_cpu_group_cache()
        clear_local_host_gpu_group_cache()

        peer_ok, local_ws = check_intra_node_nvlink_p2p(device=dev)
        assert peer_ok and local_ws == 2, f'rank {rank}: expected (True, 2), got {(peer_ok, local_ws)}'
        gpu_pg = get_local_host_gpu_group()
        cpu_pg = get_local_host_cpu_group()

        num_rows, head_dim = 513, 64
        w_name, s_name = V41Engram.embed_tensor_names(1)
        layout = EngramLayout(
            max_ngram_size=3,
            layer_ids=(1, ),
            num_embeddings=(num_rows, ),
            primes=(((128, 128), (128, 129)), ),
            n_heads=2,
            head_dim=head_dim,
        )
        mod = V41Engram(1, 0, layout, 32, 4, 1e-20, None, torch.bfloat16, dev, placement='gpu')
        torch.manual_seed(1234)
        mod.wkv.weight.data.normal_(0, 0.02)
        mod.load_embed_from_source(
            ckpt_dir,
            tp_group=None,
            peer_group=gpu_pg,
            peer_cpu_group=cpu_pg,
            device=dev,
            chunk_bytes=2048,
            max_workers=2,
        )
        assert mod.store.has_peer and mod.store._peer_handle is not None
        backend = mod.store._peer_handle.backend

        from safetensors.torch import load_file
        gt = load_file(osp.join(ckpt_dir, 'model-00002-of-00003.safetensors'))
        gt_w_u8 = gt[w_name].view(torch.uint8)
        gt_s_u8 = gt[s_name].view(torch.uint8)

        def _ref_lookup(ids_cpu: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
            flat = ids_cpu.reshape(-1)
            in_b = (flat >= 0) & (flat < num_rows)
            safe = flat.clamp(0, num_rows - 1)
            out = _dequant_fp8_e8m0_cpu(gt_w_u8.index_select(0, safe), gt_s_u8.index_select(0, safe), 32, out_dtype)
            out = out.masked_fill(~in_b.unsqueeze(-1), 0)
            out = torch.where(out == 0, torch.zeros_like(out), out)
            return out.view(*ids_cpu.shape, head_dim)

        def _assert_bit_exact(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
            a_cpu = actual.cpu()
            e_cpu = expected.cpu()
            assert a_cpu.shape == e_cpu.shape and a_cpu.dtype == e_cpu.dtype, f'{label}: shape/dtype mismatch'
            torch.testing.assert_close(a_cpu, e_cpu, rtol=0.0, atol=0.0, equal_nan=True, msg=lambda m: f'{label}: {m}')

        # 1. Heterogeneous DP batch sizes (rank 0: T=1, rank 1: T=193) with cross-peer IDs, -1 pad & OOB!
        t_local = 1 if rank == 0 else 193
        g = torch.Generator().manual_seed(100 + rank)
        ids_cpu = torch.randint(0, num_rows, (t_local, 4), generator=g, dtype=torch.int64)
        ids_cpu[0, 0] = 0
        ids_cpu[0, 1] = num_rows - 1
        ids_cpu[0, 2] = -1
        ids_cpu[0, 3] = num_rows + 5
        ids_gpu = ids_cpu.to(dev)

        out_bf16 = mod.store.lookup(ids_gpu, out_dtype=torch.bfloat16)
        ref_bf16 = _ref_lookup(ids_cpu, torch.bfloat16)
        _assert_bit_exact(out_bf16, ref_bf16, f'rank {rank} bf16')
        assert (out_bf16[0, 2] == 0).all() and (out_bf16[0, 3] == 0).all()

        out_f32 = mod.store.lookup(ids_gpu, out_dtype=torch.float32)
        ref_f32 = _ref_lookup(ids_cpu, torch.float32)
        _assert_bit_exact(out_f32, ref_f32, f'rank {rank} f32')

        # 2. Side-stream prefetch_local + V41Engram.forward matches inline forward bit-for-bit.
        x_in = torch.randn((1, t_local, 4, 32), dtype=torch.bfloat16, device=dev)
        y_inline = mod(x_in, ids_gpu)
        side = torch.cuda.Stream(device=dev)
        ev_fork = torch.cuda.Event()
        ev_done = torch.cuda.Event()
        main_s = torch.cuda.current_stream(dev)
        ev_fork.record(main_s)
        side.wait_event(ev_fork)
        pf = mod.prefetch_local(ids_gpu, side, out_dtype=torch.bfloat16)
        assert pf is not None
        ev_done.record(side)
        main_s.wait_event(ev_done)
        y_pf = mod(x_in, ids_gpu, prefetched=pf)
        _assert_bit_exact(y_pf, y_inline, f'rank {rank} prefetch')
        ev_fork.record(main_s)
        side.wait_event(ev_fork)
        projected = mod.prefetch_local(ids_gpu, side, out_dtype=torch.bfloat16, include_wkv=True)
        ev_done.record(side)
        main_s.wait_event(ev_done)
        y_proj = mod(x_in, ids_gpu, prefetched_kv=projected)
        _assert_bit_exact(y_proj, y_inline, f'rank {rank} projected peer prefetch')

        # 3. CUDA Graph capture + replay with mutated input hash IDs (and latency measurement).
        cg_t = 128
        cg_ids = torch.randint(0, num_rows, (cg_t, 4), device=dev, dtype=torch.int64)
        cg_ids[0, 0] = -1
        # Warmup Triton JIT before capture.
        _ = mod.store.lookup(cg_ids, out_dtype=torch.bfloat16)
        torch.cuda.synchronize(dev)

        t0 = time.perf_counter()
        for _ in range(50):
            _ = mod.store.lookup(cg_ids, out_dtype=torch.bfloat16)
        torch.cuda.synchronize(dev)
        eager_us = (time.perf_counter() - t0) * 1e6 / 50.0

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_out = mod.store.lookup(cg_ids, out_dtype=torch.bfloat16)
        torch.cuda.synchronize(dev)

        cg_ids_2 = torch.randint(0, num_rows, (cg_t, 4), dtype=torch.int64)
        cg_ids_2[1, 3] = -1
        cg_ids_2[2, 1] = num_rows - 1
        cg_ids.copy_(cg_ids_2.to(dev))
        graph.replay()
        torch.cuda.synchronize(dev)
        _assert_bit_exact(cg_out, _ref_lookup(cg_ids_2, torch.bfloat16), f'rank {rank} CG')

        t1 = time.perf_counter()
        for _ in range(100):
            graph.replay()
        torch.cuda.synchronize(dev)
        cg_us = (time.perf_counter() - t1) * 1e6 / 100.0
        del graph, cg_out

        # 4. sleep(1) -> wakeup() restores NVLink peer shards cleanly.
        mod.on_sleep(1)
        assert not mod.store.is_loaded and not mod.store.has_peer
        mod.on_wakeup()
        assert mod.store.is_loaded and mod.store.has_peer
        out_after_s1 = mod.store.lookup(ids_gpu, out_dtype=torch.bfloat16)
        _assert_bit_exact(out_after_s1, ref_bf16, f'rank {rank} sleep1')

        # 5. sleep(2) -> wakeup() reloads NVLink peer shards from checkpoint cleanly.
        mod.on_sleep(2)
        assert not mod.store.is_loaded and not mod.store.has_peer
        mod.on_wakeup()
        assert mod.store.is_loaded and mod.store.has_peer
        out_after_s2 = mod.store.lookup(ids_gpu, out_dtype=torch.bfloat16)
        _assert_bit_exact(out_after_s2, ref_bf16, f'rank {rank} sleep2')

        # 6. Online update consensus: asymmetric bad shape aborts cleanly without hanging.
        bad_or_good = (
            torch.full((num_rows, head_dim), 0x38, dtype=torch.uint8).view(torch.float8_e4m3fn)
            if rank == 0
            else torch.zeros((10, head_dim), dtype=torch.uint8).view(torch.float8_e4m3fn)
        )
        got_abort = False
        try:
            mod.load_online_embed_tensor(w_name, bad_or_good)
        except RuntimeError as exc:
            got_abort = 'aborted before write' in str(exc)
        assert got_abort
        _assert_bit_exact(mod.store.lookup(ids_gpu, out_dtype=torch.bfloat16), ref_bf16, f'rank {rank} abort')

        # 7. Online update valid write + unloaded lazy peer allocation after sleep(2).
        upd_w_u8 = torch.full((num_rows, head_dim), 0x38, dtype=torch.uint8)  # 1.0 in E4M3FN
        upd_s_u8 = torch.full((num_rows, head_dim // 32), 128, dtype=torch.uint8)  # 2^1 = 2.0 in E8M0
        mod.on_sleep(2)
        mod.load_online_embed_tensor(w_name, upd_w_u8.view(torch.float8_e4m3fn))
        assert not mod.store.is_loaded  # R3-N01 half-pair guard!
        mod.load_online_embed_tensor(s_name, upd_s_u8.view(torch.float8_e8m0fnu))
        assert mod.store.is_loaded and mod.store.has_peer
        out_upd = mod.store.lookup(ids_gpu, out_dtype=torch.float32)
        assert torch.allclose(out_upd[0, 0].cpu(), torch.full((head_dim,), 2.0))
        assert torch.allclose(out_upd[0, 1].cpu(), torch.full((head_dim,), 2.0))
        assert (out_upd[0, 2] == 0).all()

        mod.on_sleep(2)
        mod.on_release()
        dist.barrier()
        out_q.put({
            'rank': rank,
            'ok': True,
            'backend': backend,
            'eager_us': round(eager_us, 2),
            'cg_us': round(cg_us, 2),
        })
    except Exception as exc:
        import traceback
        out_q.put({'rank': rank, 'ok': False, 'err': f'{exc}\n{traceback.format_exc()}'})
    finally:
        clear_local_host_gpu_group_cache()
        clear_local_host_cpu_group_cache()
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='Requires >= 2 NVLink CUDA GPUs')
def test_two_gpu_nvlink_peer_engram_e2e(tmp_path):
    """2-GPU live NVLink peer Engram E2E: symm_mem/IPC, heterogeneous DP, CG, sleep/wakeup, online update."""
    if not _has_fp8_cuda():
        pytest.skip('CUDA SM89+ required for float8_e4m3fn Triton kernels')
    if not torch.cuda.can_device_access_peer(0, 1):
        pytest.skip('GPUs 0 and 1 do not support peer access')
    _write_synthetic_ckpt(tmp_path, num_rows=513, head_dim=64, layer_id=1)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    ctx = mp.get_context('spawn')
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_two_gpu_nvlink_peer_engram_worker, args=(r, port, str(tmp_path), q))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    res = sorted((q.get(timeout=120) for _ in range(2)), key=lambda d: d['rank'])
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    assert all(r['ok'] for r in res), res


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.inference_mode()
def test_fused_hasher_jagged_history_and_image_spans(monkeypatch):
    from lmdeploy.pytorch.models.deepseek_v41 import engram as mod

    monkeypatch.setattr(mod, 'build_compressed_token_map', lambda _: (list(range(251)), 251))
    layout = EngramLayout.from_config(dict(engram_layer_ids=[1, 14], engram_max_ngram_size=4, engram_n_heads=8,
                                           engram_vocab_size=1024, engram_head_dim=32))
    hasher = EngramHasher(layout, None, compressed_vocab_size=251)
    cpu = torch.full((4, 3), -1, dtype=torch.int32)
    gpu = cpu.cuda()
    history = torch.zeros(5, dtype=torch.int64)
    slots = torch.tensor([0, 3, -1, 2, -1])
    for sizes in ([128, 1, 0, 3, 2], [1, 0, 13, 2, 3], [2, 3, 4, 245, 6]):
        lengths = torch.tensor(sizes)
        ids = torch.randint(-10, 270, (sum(sizes),))
        mask = torch.rand(ids.shape) < .05
        mask[sizes[0] - 1] = True
        ref = hasher(ids, lengths, history, slots, cpu, mask)
        result = hasher(ids.cuda(), lengths.cuda(), history.cuda(), slots.cuda(), gpu, mask.cuda())
        assert torch.equal(result.cpu(), ref)
        assert torch.equal(gpu.cpu(), cpu)
        history += lengths


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.inference_mode()
def test_engram_fused_post_wkv_matches_deterministic():
    from lmdeploy.pytorch.backends import get_backend
    from lmdeploy.pytorch.backends.v41_engram import V41EngramOpsBuildSpec

    mod = V41Engram.__new__(V41Engram)
    torch.nn.Module.__init__(mod)
    mod._ops = get_backend().build_op(V41EngramOpsBuildSpec())
    mod.hc_mult, mod.hidden_size = 4, 5120
    mod.norm_eps, mod.clamp_value = 1e-20, 1e-6
    mod.layout = SimpleNamespace(n_hash_cols=1, head_dim=1)
    mod.placement = 'cpu'
    mod.q_weight = torch.randn((4, 5120), dtype=torch.bfloat16, device='cuda')
    mod.k_weight = torch.randn_like(mod.q_weight)
    tokens = 2051
    x = torch.randn((1, tokens, 4, 5120), dtype=torch.bfloat16, device='cuda')
    kv = torch.randn((tokens, 5 * 5120), dtype=torch.bfloat16, device='cuda')
    mod.wkv = lambda emb: kv
    mask = torch.arange(tokens, device='cuda') % 17 == 1
    emb = x.new_zeros(tokens, 1)
    mod.enable_deterministic = True
    ref = mod(x, None, mask, prefetched=emb)
    mod.enable_deterministic = False
    got = mod(x, None, mask, prefetched=emb)
    assert torch.equal(got[:, mask], x[:, mask])
    assert (got.float() - ref.float()).norm() / ref.float().norm() < 1e-3


def test_fd_transfer_batches_and_truncated_cleanup():
    import os
    from contextlib import ExitStack

    from lmdeploy.pytorch.models.deepseek_v41 import engram_loader as loader

    with ExitStack() as resources:
        tx, rx = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        resources.callback(tx.close)
        resources.callback(rx.close)
        fd = os.open(os.devnull, os.O_RDONLY)
        resources.callback(os.close, fd)
        loader._send_fds(tx, [fd] * 131)
        with ExitStack() as received:
            handles = loader._recv_fds(rx, 131, received)
            assert len(set(handles)) == 131
            assert all(os.fstat(h).st_ino == os.fstat(fd).st_ino for h in handles)
        for h in handles:
            with pytest.raises(OSError):
                os.fstat(h)
        loader._send_fds(tx, [fd] * 2)
        with ExitStack() as received, pytest.raises(OSError, match='incomplete'):
            loader._recv_fds(rx, 3, received)


class _TestVmm:
    """Exercise real ctypes views, alignment and cleanup with host RAM and no
    CUDA runtime."""

    def __init__(self):
        self.created = []
        self.access = []
        self.released = []
        self.unmapped = []
        self.freed = []
        self.fail_at = None

    def cuMemGetAllocationGranularity(self, result, prop, option):
        assert option == 0 and prop._obj.location.type == 3
        result._obj.value = 2**21

    def cuMemCreate(self, result, size, prop, flags):
        assert prop._obj.type == prop._obj.requestedHandleTypes == 1
        self.created.append((size, prop._obj.location.id))
        result._obj.value = len(self.created)

    def cuMemAddressReserve(self, result, size, align, addr, flags):
        import ctypes
        self.buffer = ctypes.create_string_buffer(size + align)
        self.base = (ctypes.addressof(self.buffer) + align - 1) // align * align
        result._obj.value = self.base

    def cuMemMap(self, addr, size, offset, h, flags):
        if self.fail_at == h:
            raise RuntimeError('simulated cuMemMap error')
        assert addr == self.base + sum(n for n, _ in self.created[:h - 1])

    def cuMemSetAccess(self, addr, size, desc, count):
        assert count == 2
        self.access.append([(d.location.type, d.location.id, d.flags) for d in desc])

    def cuMemUnmap(self, addr, size):
        self.unmapped.append((addr, size))

    def cuMemAddressFree(self, addr, size):
        self.freed.append((addr, size))

    def cuMemRelease(self, h):
        self.released.append(h)


@pytest.mark.parametrize('failure', [None, 'map', 'vote'])
def test_vmm_cleanup_and_peer_consensus_cpu(monkeypatch, failure):
    import ctypes
    from contextlib import nullcontext

    from lmdeploy.pytorch.models.deepseek_v41 import engram_loader as loader

    drv = _TestVmm()
    drv.fail_at = 2 if failure == 'map' else None
    monkeypatch.setattr(loader, '_CuMemDriver', lambda: drv)
    monkeypatch.setattr(loader, '_online_numa_nodes', lambda: [2, 5])
    monkeypatch.setattr(loader, '_NUMA_STRIPE', 2**21)
    monkeypatch.setattr(torch.cuda, 'device', lambda *_: nullcontext())
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'init', lambda: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *_: None)

    def as_cuda_view(view, device):
        interface = view.__cuda_array_interface__
        shape = interface['shape']
        buf = (ctypes.c_uint8 * (shape[0] * shape[1])).from_address(interface['data'][0])
        return torch.frombuffer(buf, dtype=torch.uint8).view(shape)

    monkeypatch.setattr(torch, 'as_tensor', as_cuda_view)
    if failure == 'vote':
        votes = iter([True, True, False])
        monkeypatch.setattr(loader, '_gather_bool_consensus', lambda *args: next(votes))
    handle = loader._try_cumem_numa('cuda:0', (40000, 64), (40000, 2), None, 0, 1, 'test')
    assert drv.created == [(2**21, 2), (2**21, 5), (2**21, 2)]
    if failure:
        assert handle is None
    else:
        assert handle.is_alive and handle.has_uva
        assert drv.access == [[(1, 0, 1), (3, node, 3)] for node in [2, 5, 2]]
        assert handle.scale_u8.data_ptr() - handle.weight_u8.data_ptr() == 2 * 2**21
        handle.weight_u8.fill_(23)
        assert handle.uva_weight[-1, -1] == 23
        handle.close()
        handle.close()
        assert not handle.is_alive and not handle.has_uva
    assert len(drv.unmapped) == (1 if failure == 'map' else 3)
    assert drv.released == [1, 2, 3]
    assert drv.freed == [(drv.base, 3 * 2**21)]


@pytest.mark.parametrize('backend,rows,alignment', [('shm', 128, 4096), ('hugetlbfs', 32769, 2**21),
                                                    ('cumem_numa', 128, 4096)])
def test_cpu_backend_alignment_and_fallback(tmp_path, monkeypatch, backend, rows, alignment):
    from lmdeploy.pytorch.models.deepseek_v41 import engram_loader as loader

    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_BACKEND', backend)
    monkeypatch.setenv('LMDEPLOY_ENGRAM_HUGETLBFS_DIR', str(tmp_path / 'missing'))
    w, s, *_ = _write_synthetic_ckpt(tmp_path, num_rows=rows, head_dim=64)
    w_name, s_name = V41Engram.embed_tensor_names(1)
    a, b, _, _, handle = loader.load_engram_weights(
        str(tmp_path), w_name, s_name, rows, 64, device='cpu', shm_dir=str(tmp_path / 'tables'))
    assert handle.backend == 'shm' and handle.is_alive
    assert handle._total_bytes % alignment == handle._scale_offset % alignment == 0
    assert torch.equal(a, w) and torch.equal(b, s)
    del a, b
    handle.close()
    assert not handle.is_alive


def test_parallel_dma_gather_preserves_bytes():
    from lmdeploy.pytorch.models.deepseek_v41.engram import _gather_pinned_rows

    idx = torch.randint(0, 4096, (8193,))
    w = torch.randint(0, 256, (4096, 128), dtype=torch.uint8)
    s = torch.randint(0, 256, (4096, 4), dtype=torch.uint8)
    with torch.inference_mode():
        ow, os = w.new_empty((8193, 128)), s.new_empty((8193, 4))
        _gather_pinned_rows(w, s, idx, ow, os)
        assert torch.equal(ow, w[idx]) and torch.equal(os, s[idx])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.inference_mode()
def test_cumem_parking_dma_uva_and_online_update(tmp_path, monkeypatch):
    if not _has_fp8_cuda():
        pytest.skip('CUDA SM89+ required for float8_e4m3fn Triton kernels')
    from lmdeploy.pytorch.models.deepseek_v41 import engram_loader as loader

    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_BACKEND', 'cumem_numa')
    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '1')
    monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '1')
    w, s, *_ = _write_synthetic_ckpt(tmp_path, num_rows=8192, head_dim=64)
    names = V41Engram.embed_tensor_names(1)
    layout = EngramLayout(3, (1,), (8192,), (((2048, 2048), (2048, 2048)),), 2, 64)
    mod = V41Engram(1, 0, layout, 64, 4, dtype=torch.bfloat16, device='cuda:0', placement='cpu')
    mod.load_embed_from_source(str(tmp_path), device='cuda:0', shm_dir=str(tmp_path / 'tables'))
    handle = mod.store._shm_handle
    try:
        if not isinstance(handle, loader.CuMemHostNumaHandle):
            pytest.skip('HOST_NUMA VMM unavailable')
        assert handle.is_alive and handle.has_uva and handle.granularity >= 2**21
        assert torch.equal(mod.store.weight, w) and torch.equal(mod.store.scale, s)
        ptr = handle.uva_weight.data_ptr()
        ids = torch.randint(0, 8192, (4097, 4), device='cuda')
        for mode in ('uva_raw', 'uva_dedup', 'dma_dedup', 'auto'):
            monkeypatch.setenv('LMDEPLOY_ENGRAM_PREFILL_MODE', mode)
            monkeypatch.setenv('LMDEPLOY_ENGRAM_UVA_PERSISTENT_CTAS', '3')
            got = mod.store.lookup_local(ids, force_uva=True)
            if mode == 'uva_raw':
                ref = got
            else:
                assert torch.equal(ref.view(torch.uint16), got.view(torch.uint16))
        with pytest.raises(RuntimeError, match='frozen'):
            mod.load_online_embed_tensor(names[0], w)
        mod.on_sleep(2)
        assert handle.is_alive and not handle._in_use and not mod.store.is_loaded
        assert mod.store._pin_w is None and mod.store._dev_w is None
        with patch.object(loader, 'resolve_engram_tensor_locs', side_effect=AssertionError('unexpected I/O')):
            mod.on_wakeup()
        assert mod.store._shm_handle is handle and handle.uva_weight.data_ptr() == ptr
        monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '0')
        mod.load_online_embed_tensor(names[0], torch.full_like(w, 0x38))
        mod.load_online_embed_tensor(names[1], torch.full_like(s, 127))
        assert handle._cache_key is None and handle.uva_weight.data_ptr() == ptr
        assert (mod.store.lookup_local(ids, force_uva=True) == 1).all()
        mod.on_sleep(2)
        assert handle.is_alive and mod.store.is_loaded
    finally:
        mod.on_release()
    assert not handle.is_alive


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('use_uva', [True, False])
@torch.inference_mode()
def test_side_stream_wkv_prefetch_and_graph_reload(tmp_path, monkeypatch, use_uva):
    if use_uva:
        if not _can_cuda_host_register_uva():
            pytest.skip('CUDA SM89+ and working cudaHostRegister UVA required')
    elif not _has_fp8_cuda():
        pytest.skip('CUDA SM89+ required for float8_e4m3fn Triton kernels')
    from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM as Model
    from lmdeploy.pytorch.nn.linear.blocked_fp8 import BlockedF8Linear

    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', str(int(use_uva)))
    monkeypatch.setenv('LMDEPLOY_ENGRAM_PREFILL_MODE', 'auto')
    monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '1')
    device = torch.device('cuda:0')
    _write_synthetic_ckpt(tmp_path, num_rows=256, head_dim=64)
    layout = EngramLayout(3, (1, 14), (256, 256), (((64, 64), (64, 64)),) * 2, 2, 64)
    layers = []
    for i, lid in enumerate(layout.layer_ids):
        eng = V41Engram(lid, i, layout, 128, 4, dtype=torch.bfloat16, device=device, placement='cpu')
        eng.wkv = BlockedF8Linear(256, 640, False, torch.bfloat16, device, block_size=32, scale_fmt='ue8m0')
        eng.load_embed_from_source(str(tmp_path), tensor_name_prefix='layers.1.engram.embed', device=device,
                                   shm_dir=str(tmp_path / 'tables'))
        # Keep synthetic WKV inputs finite and bounded.
        eng.store.scale.fill_(119)
        layers.append(SimpleNamespace(layer_id=lid, engram=eng))
    ctx = SimpleNamespace(layers=layers, _engram_stream=None, _engram_stream_device=None, enable_deterministic=False,
                          _can_prefetch_engram=Model._can_prefetch_engram,
                          _maybe_mark_auto_quantized_scale=lambda *a: None)
    Model._ensure_engram_stream(ctx, device)

    def update(sign):
        for layer in layers:
            eng = layer.engram
            prefix = f'layers.{layer.layer_id}.engram.'
            params = dict(eng.named_parameters(prefix=prefix[:-1]))
            for name, val in (
                ('q_weight', torch.full_like(eng.q_weight, sign * 0.25)),
                ('k_weight', torch.full_like(eng.k_weight, 1.0 + 0.25 * sign)),
                ('wkv.weight', torch.full_like(eng.wkv.weight, sign, dtype=torch.float32).to(torch.float8_e4m3fn)),
                ('wkv.scale', torch.full_like(eng.wkv.weight_scale_inv, 0.125 if sign > 0 else 0.0625)),
            ):
                Model._load_weights_engram(ctx, prefix + name, val, params)
            eng.wkv.update_weights()

    def pointers():
        return [t.data_ptr() for layer in layers for name in ('_bf16_weight', '_packed_w', '_packed_s')
                if (t := getattr(layer.engram.wkv.impl, name, None)) is not None]

    try:
        update(1)
        if use_uva and not all(layer.engram.store.has_uva for layer in layers):
            pytest.skip('UVA unavailable')
        t = 16 if use_uva else 1025
        ids = torch.randint(0, 256, (t, 2, 4), device=device)
        x = torch.randn(1, t, 4, 128, device=device, dtype=torch.bfloat16)

        def run():
            pending = Model._launch_engram_prefetch(ctx, ids, x.dtype, t, is_decoding=False)
            assert list(pending) == [1, 14]
            outputs = []
            for i, layer in enumerate(layers):
                entry = pending[layer.layer_id]
                assert entry.is_kv
                kv = entry.consume(torch.cuda.current_stream(device))
                outputs.append(layer.engram(x, ids[:, i], prefetched_kv=kv))
            return outputs

        before = run()
        ptrs = pointers()
        for i, layer in enumerate(layers):
            assert torch.equal(before[i], layer.engram(x, ids[:, i]))
        if use_uva:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                live = run()
            graph.replay()
            torch.cuda.synchronize()
        update(-1)
        assert ptrs == pointers()
        if use_uva:
            graph.replay()
        else:
            live = run()
        for i, layer in enumerate(layers):
            assert not torch.equal(before[i], live[i])
            assert torch.equal(live[i], layer.engram(x, ids[:, i]))
    finally:
        for layer in layers:
            layer.engram.on_release()


@pytest.mark.parametrize('err', ['ENOSPC', 'EOPNOTSUPP', 'EINVAL', 'ENOSYS'])
def test_shm_fallocate_errors(tmp_path, monkeypatch, err):
    import errno
    import os

    from lmdeploy.pytorch.models.deepseek_v41.engram_loader import _open_shared_shm

    def fail(fd, offset, size):
        assert os.fstat(fd).st_size == size == 4096 and offset == 0
        raise OSError(getattr(errno, err), err)

    monkeypatch.setattr(os, 'posix_fallocate', fail, raising=False)
    if err == 'ENOSPC':
        with pytest.raises(OSError, match=err):
            _open_shared_shm(str(tmp_path), 'table', 4096, None, 0, 1)
    else:
        h = _open_shared_shm(str(tmp_path), 'table', 4096, None, 0, 1)
        assert h.is_alive
        h.close()
    assert not list(tmp_path.iterdir())


def test_dma_scratch_exclusive_lease(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from lmdeploy.pytorch.models.deepseek_v41.engram import EngramTableStore

    store = EngramTableStore(8, 64)
    started, release, waiting = threading.Event(), threading.Event(), threading.Event()
    store._pin_w = torch.ones(1)

    def lookup(ids, dtype):
        assert store._dma_lock.locked()
        started.set()
        assert release.wait(5)
        assert store._pin_w is not None

    def clear():
        waiting.set()
        store.clear_scratch()

    monkeypatch.setattr(store, '_lookup_dma_locked', lookup)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(store._lookup_dma_dedup, None, None)
        assert started.wait(5)
        second = pool.submit(clear)
        assert waiting.wait(5)
        try:
            assert not second.done()
        finally:
            release.set()
        first.result()
        second.result()
    assert store._pin_w is None


def test_peer_identity_mismatch_before_allocation(monkeypatch):
    from lmdeploy.pytorch.models.deepseek_v41 import engram as mod

    monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '0')
    layout = EngramLayout(3, (1,), (128,), (((32, 32), (32, 32)),), 2, 64)
    eng = V41Engram(1, 0, layout, 32, 4, dtype=torch.bfloat16, device='cpu', placement='gpu')
    eng._peer_gpu_group = eng._peer_cpu_group = object()
    monkeypatch.setattr(mod, 'unwrap_dist_group', lambda pg, **kw: (pg, 2, 0))
    monkeypatch.setattr(mod, '_check_cuda_free_memory', lambda *a: None)

    def vote(output, item, group):
        ok, msg, ident = item
        assert ok and msg is None and ident == (17, 1, 'layers.1.engram.embed.weight', True)
        output[:] = [item, (True, None, (17, 14, 'layers.14.engram.embed.weight', True))]

    monkeypatch.setattr(torch.distributed, 'all_gather_object', vote)
    with pytest.raises(RuntimeError, match='identity mismatch'):
        eng.load_online_embed_tensor('layers.1.engram.embed.weight', torch.zeros(128, 64, dtype=torch.uint8), tx_id=17)
    assert eng.store.weight is None and not eng.store._mutated_online
