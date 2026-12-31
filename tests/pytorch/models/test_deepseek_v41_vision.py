# Copyright (c) OpenMMLab. All rights reserved.
"""Unit and reference-parity tests for DeepSeek-V4.1 vision encoder, aligner,
and image processor."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from lmdeploy.deepseek_v41_encoding import IMAGE_PLACEHOLDER, encode_messages
from lmdeploy.hf_configs.configuration_deepseek_v41 import DeepseekV41Config, DeepseekV41VisionConfig
from lmdeploy.pytorch.models.deepseek_v41.image_processor import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    TEXT,
    ImageInput,
    V41ImageProcessor,
    image_token_types,
    load_image,
    num_image_tokens,
    plan_image_grid,
    prepare_vl_inputs,
)
from lmdeploy.pytorch.models.deepseek_v41.vision import (
    VL_DELIMITER_KEYS,
    V41Aligner,
    V41VisionArgs,
    V41VisionModel,
    build_image_span_embeddings,
    expected_vl_weight_names,
    get_vision_cos_sin,
)


def _first_accessible_dir(*paths: str | None) -> Path | None:
    """Return the first existing, traversable directory, ignoring OSError on
    unreadable parents."""
    for p in paths:
        if not p:
            continue
        try:
            if Path(p).is_dir():
                return Path(p)
        except OSError:  # py<=3.12: is_dir() raises on unreadable parents
            pass
    return None


_META_CANDIDATES = (
    os.environ.get('LMDEPLOY_DSV41_TEST_META'),
    '/work/scratch/meta',
    '/home/daixu/GLM5.3-flash/ds-v41-flash-work/meta',
)
META_DIR: Path | None = _first_accessible_dir(*_META_CANDIDATES)
INDEX_JSON: Path | None = (
    META_DIR / 'model.safetensors.index.json'
    if META_DIR and (META_DIR / 'model.safetensors.index.json').is_file()
    else None
)
CONFIG_JSON: Path | None = (
    META_DIR / 'config.json' if META_DIR and (META_DIR / 'config.json').is_file() else None
)
TOKENIZER_JSON: Path | None = (
    META_DIR / 'tokenizer.json' if META_DIR and (META_DIR / 'tokenizer.json').is_file() else None
)
REF_VISION_PY: Path | None = (
    META_DIR / 'inference' / 'vision.py' if META_DIR and (META_DIR / 'inference' / 'vision.py').is_file() else None
)
REF_IMGPROC_PY: Path | None = (
    META_DIR / 'inference' / 'image_processor.py'
    if META_DIR and (META_DIR / 'inference' / 'image_processor.py').is_file()
    else None
)
REF_ENCODING_PY: Path | None = (
    META_DIR / 'encoding' / 'encoding.py' if META_DIR and (META_DIR / 'encoding' / 'encoding.py').is_file() else None
)

_SKIP_NO_INDEX = pytest.mark.skipif(INDEX_JSON is None, reason='DeepSeek-V4.1 model.safetensors.index.json absent')
_SKIP_NO_CONFIG = pytest.mark.skipif(CONFIG_JSON is None, reason='DeepSeek-V4.1 meta/config.json absent')
_SKIP_NO_TOKENIZER = pytest.mark.skipif(TOKENIZER_JSON is None, reason='DeepSeek-V4.1 meta/tokenizer.json absent')
_SKIP_NO_REF_VISION = pytest.mark.skipif(REF_VISION_PY is None, reason='DeepSeek-V4.1 meta/inference/vision.py absent')
_SKIP_NO_REF_IMGPROC = pytest.mark.skipif(
    REF_IMGPROC_PY is None, reason='DeepSeek-V4.1 meta/inference/image_processor.py absent'
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_ref_args(
    *,
    n_layers: int = 32,
    dim: int = 1024,
    n_heads: int = 16,
    inter_dim: int = 2816,
    text_dim: int = 5120,
    patch_size: int = 14,
    rope_theta: float = 10000.0,
    downsample_ratio: int = 3,
    max_n_token: int = 1024,
    min_pixels: int = 295936,
    max_wh_ratio: int | float | None = None,
    image_token_id: int = 129264,
) -> SimpleNamespace:
    return SimpleNamespace(
        vision_n_layers=n_layers,
        vision_dim=dim,
        vision_n_heads=n_heads,
        vision_inter_dim=inter_dim,
        vision_patch_size=patch_size,
        vision_rope_theta=rope_theta,
        vision_downsample_ratio=downsample_ratio,
        vision_max_n_token=max_n_token,
        vision_min_pixels=min_pixels,
        vision_max_wh_ratio=max_wh_ratio,
        vision_enabled=n_layers > 0,
        dim=text_dim,
        image_token_id=image_token_id,
    )


def _make_png_bytes(width: int, height: int, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode='RGB').save(buf, format='PNG')
    return buf.getvalue()


def _make_pil_image(width: int, height: int, seed: int = 0, mode: str = 'RGB') -> Image.Image:
    rng = np.random.default_rng(seed)
    channels = 4 if mode == 'RGBA' else (1 if mode == 'L' else 3)
    if channels == 1:
        arr = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
    else:
        arr = rng.integers(0, 256, size=(height, width, channels), dtype=np.uint8)
    return Image.fromarray(arr, mode=mode)


# ============================================================
# Manifest, Parameter Names, Shapes, and Dtypes
# ============================================================

def test_v41_vision_args_from_multiple_config_types() -> None:
    vcfg = DeepseekV41VisionConfig(num_hidden_layers=4, hidden_size=64, num_attention_heads=4, intermediate_size=128)
    top_cfg = DeepseekV41Config(text_config={'hidden_size': 256}, vision_config=vcfg, image_token_id=129264)
    ref_args = _make_ref_args(n_layers=4, dim=64, n_heads=4, inter_dim=128, text_dim=256)

    a_top = V41VisionArgs.from_config(top_cfg)
    a_vis = V41VisionArgs.from_config(vcfg, text_hidden_size=256)
    a_ref = V41VisionArgs.from_config(ref_args)
    a_dict = V41VisionArgs.from_config({'vision_config': vcfg.to_dict(), 'text_config': {'hidden_size': 256}})
    assert a_top == a_vis == a_ref == a_dict
    assert a_top.num_hidden_layers == 4
    assert a_top.hidden_size == 64
    assert a_top.text_hidden_size == 256
    assert a_top.rms_norm_eps == 1e-6

    with pytest.raises(ValueError, match='vision_config'):
        V41VisionArgs.from_config(DeepseekV41Config(vision_config=None))


def test_full_size_vision_and_aligner_meta_shapes_and_dtypes() -> None:
    cfg = DeepseekV41Config(vision_config=DeepseekV41VisionConfig())
    with torch.device('meta'):
        vision = V41VisionModel(cfg)
        aligner = V41Aligner(cfg)

    vision_params = dict(vision.named_parameters())
    aligner_params = dict(aligner.named_parameters())
    assert len(vision_params) == 3 + 32 * 8  # 259
    assert len(aligner_params) == 4
    assert all(p.dtype == torch.bfloat16 for p in vision_params.values())
    assert all(p.dtype == torch.bfloat16 for p in aligner_params.values())

    assert tuple(vision_params['patch_embed.proj.weight'].shape) == (1024, 588)
    assert tuple(vision_params['patch_embed.proj.bias'].shape) == (1024,)
    assert tuple(vision_params['blocks.0.attn.wqkv.weight'].shape) == (3072, 1024)
    assert tuple(vision_params['blocks.0.attn.wo.weight'].shape) == (1024, 1024)
    assert tuple(vision_params['blocks.0.mlp.w1.weight'].shape) == (5632, 1024)
    assert tuple(vision_params['blocks.0.mlp.w2.weight'].shape) == (1024, 2816)
    assert tuple(vision_params['blocks.0.norm1.weight'].shape) == (1024,)
    assert tuple(vision_params['norm.weight'].shape) == (1024,)
    assert tuple(aligner_params['w1.weight'].shape) == (5120, 9216)
    assert tuple(aligner_params['w2.weight'].shape) == (5120, 5120)

    total_keys = vision.expected_weight_names() | aligner.expected_weight_names() | set(VL_DELIMITER_KEYS)
    assert total_keys == expected_vl_weight_names(cfg)
    assert len(total_keys) == 266


@_SKIP_NO_INDEX
@_SKIP_NO_CONFIG
def test_checkpoint_manifest_matches_all_vl_keys_exactly() -> None:
    assert INDEX_JSON is not None and CONFIG_JSON is not None
    raw_cfg = json.loads(CONFIG_JSON.read_text(encoding='utf-8'))
    cfg = DeepseekV41Config(**raw_cfg)
    weight_map = json.loads(INDEX_JSON.read_text(encoding='utf-8'))['weight_map']

    ckpt_vision = {k for k in weight_map if k.startswith('vision.')}
    ckpt_aligner = {k for k in weight_map if k.startswith('aligner.')}
    ckpt_delims = {k for k in weight_map if k.startswith('image_')}

    with torch.device('meta'):
        vision = V41VisionModel(cfg)
        aligner = V41Aligner(cfg)

    assert vision.expected_weight_names('vision.') == ckpt_vision
    assert aligner.expected_weight_names('aligner.') == ckpt_aligner
    assert set(VL_DELIMITER_KEYS) == ckpt_delims
    assert expected_vl_weight_names(cfg) == (ckpt_vision | ckpt_aligner | ckpt_delims)
    assert len(ckpt_vision | ckpt_aligner | ckpt_delims) == 266


def test_load_weights_and_unexpected_key_rejection() -> None:
    cfg = DeepseekV41Config(
        text_config={'hidden_size': 32},
        vision_config={'num_hidden_layers': 2, 'hidden_size': 16, 'num_attention_heads': 4, 'intermediate_size': 32},
    )
    vision = V41VisionModel(cfg, dtype=torch.bfloat16)
    aligner = V41Aligner(cfg, dtype=torch.bfloat16)

    torch.manual_seed(7)
    v_weights = [(f'vision.{k}', torch.randn_like(p)) for k, p in vision.named_parameters()]
    a_weights = [(f'aligner.{k}', torch.randn_like(p)) for k, p in aligner.named_parameters()]

    loaded_v = vision.load_weights(v_weights, prefix='vision.')
    loaded_a = aligner.load_weights(a_weights, prefix='aligner.')
    assert loaded_v == {k for k, _ in v_weights}
    assert loaded_a == {k for k, _ in a_weights}
    for k, t in v_weights:
        assert torch.equal(dict(vision.named_parameters())[k[len('vision.'):]], t)
    for k, t in a_weights:
        assert torch.equal(dict(aligner.named_parameters())[k[len('aligner.'):]], t)

    with pytest.raises(ValueError, match='Unexpected'):
        vision.load_weights([('vision.bogus.weight', torch.zeros(1))], prefix='vision.')
    with pytest.raises(ValueError, match='starting with'):
        aligner.load_weights([('vision.norm.weight', torch.zeros(16))], prefix='aligner.')


# ============================================================
# Forward Parity vs meta/inference/vision.py
# ============================================================

def _test_devices() -> list[str]:
    return ['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']


@_SKIP_NO_REF_VISION
@pytest.mark.parametrize('device', _test_devices())
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('grids', [
    [(3, 3)],
    [(6, 9)],
    [(7, 11)],  # non-multiple of downsample_ratio=3 on both axes
    [(1, 5), (5, 1), (4, 8)],  # multi-resolution batch (tall, wide, odd)
])
def test_vision_and_aligner_forward_parity_vs_ref(
    device: str,
    dtype: torch.dtype,
    grids: list[tuple[int, int]],
) -> None:
    assert REF_VISION_PY is not None
    if device == 'cuda' and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip('BF16 not supported on CUDA device')
    ref_mod = _load_module('_ds_v41_ref_vision', REF_VISION_PY)

    ref_args = _make_ref_args(n_layers=3, dim=64, n_heads=4, inter_dim=128, text_dim=96, patch_size=4)
    torch.manual_seed(123)
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        ref_vit = ref_mod.ViT(ref_args)
        ref_aligner = ref_mod.Aligner(ref_args)
    finally:
        torch.set_default_dtype(prev_dtype)

    # Simulate BF16/dtype checkpoint: quantize ref norm weights (which ref allocates in FP32) to `dtype`.
    with torch.no_grad():
        for name, p in ref_vit.named_parameters():
            if p.dtype != dtype:
                p.copy_(p.to(dtype).float())

    vit = V41VisionModel(ref_args, dtype=dtype, device=device)
    aligner = V41Aligner(ref_args, dtype=dtype, device=device)
    vit.load_weights((k, v.detach().to(device=device, dtype=dtype)) for k, v in ref_vit.state_dict().items())
    aligner.load_weights((k, v.detach().to(device=device, dtype=dtype)) for k, v in ref_aligner.state_dict().items())

    # Move ref onto same device and patch its CPU-only get_vision_cos_sin for device execution.
    ref_vit = ref_vit.to(device)
    ref_aligner = ref_aligner.to(device)
    orig_cos_sin = ref_mod.get_vision_cos_sin
    ref_mod.get_vision_cos_sin = lambda nh, nw, d, th: tuple(t.to(device) for t in orig_cos_sin(nh, nw, d, th))
    try:
        patch_list = []
        ref_outs = []
        with torch.inference_mode():
            for idx, (nh, nw) in enumerate(grids):
                # Check cos/sin exactness.
                c_ref, s_ref = ref_mod.get_vision_cos_sin(nh, nw, vit.rope_dim, vit.rope_theta)
                c_got, s_got = get_vision_cos_sin(nh, nw, vit.rope_dim, vit.rope_theta, device=device)
                assert torch.equal(c_got, c_ref)
                assert torch.equal(s_got, s_ref)

                g = torch.Generator(device='cpu').manual_seed(1000 + idx)
                patches = torch.randn(nh * nw, 3, 4, 4, generator=g, dtype=dtype).to(device)
                patch_list.append(patches)

                ref_v = ref_vit(patches, nh, nw)
                got_v = vit(patches, nh, nw)
                ref_a = ref_aligner(ref_v, nh, nw)
                got_a = aligner(got_v, nh, nw)
                ref_outs.append((ref_v, ref_a))

                assert got_v.shape == ref_v.shape and got_v.dtype == dtype
                assert got_a.shape == ref_a.shape and got_a.dtype == dtype
                if dtype == torch.float32:
                    torch.testing.assert_close(got_v, ref_v, rtol=1e-5, atol=1e-5)
                    torch.testing.assert_close(got_a, ref_a, rtol=1e-5, atol=1e-5)
                else:
                    # Identical ops & dtype; exact or 1-ULP BF16 SDPA parity.
                    assert torch.equal(got_v, ref_v) or (got_v.float() - ref_v.float()).abs().max().item() <= 2e-2
                    assert torch.equal(got_a, ref_a) or (got_a.float() - ref_a.float()).abs().max().item() <= 2e-2

            # forward_batch on packed multi-image tensor must match per-image forward identically.
            packed = torch.cat(patch_list, dim=0)
            batch_v = vit.forward_batch(packed, grids)
            assert len(batch_v) == len(grids)
            for (nh, nw), patches, bv in zip(grids, patch_list, batch_v):
                assert torch.equal(bv, vit(patches, nh, nw))
    finally:
        ref_mod.get_vision_cos_sin = orig_cos_sin

    # Verify _apply clears cached RoPE tensors on device transfer (no CUDA leak on sleep).
    assert len(vit._rope_cache) > 0
    vit.to('cpu')
    assert len(vit._rope_cache) == 0


def test_build_image_span_embeddings_layout() -> None:
    n_llm_h, n_llm_w, dim = 2, 3, 8
    types = image_token_types(n_llm_h, n_llm_w)
    assert types.tolist() == [
        IMAGE_START,
        IMAGE, IMAGE, IMAGE, IMAGE_NEW_LINE,
        IMAGE, IMAGE, IMAGE, IMAGE_NEW_LINE,
        IMAGE_END,
    ]
    embeds = torch.arange(1, 1 + n_llm_h * n_llm_w, dtype=torch.bfloat16).unsqueeze(-1).expand(-1, dim).contiguous()
    start_v = torch.full((dim,), 100.0, dtype=torch.bfloat16)
    end_v = torch.full((dim,), 200.0, dtype=torch.bfloat16)
    nl_v = torch.full((dim,), 300.0, dtype=torch.bfloat16)

    span = build_image_span_embeddings(embeds, types, start_v, end_v, nl_v)
    assert span.shape == (num_image_tokens(n_llm_h, n_llm_w), dim)
    assert torch.equal(span[0], start_v)
    assert torch.equal(span[1:4], embeds[0:3])
    assert torch.equal(span[4], nl_v)
    assert torch.equal(span[5:8], embeds[3:6])
    assert torch.equal(span[8], nl_v)
    assert torch.equal(span[9], end_v)


# ============================================================
# Image Processor Parity vs meta/inference/image_processor.py
# ============================================================

_ASPECT_RATIOS = [
    (1, 1),          # degenerate tiny square
    (16, 16),        # tiny square (below min_pixels)
    (32, 12),        # tiny wide
    (12, 32),        # tiny tall
    (544, 544),      # exact min_pixels square
    (560, 560),      # n_vit=40 (non-multiple of 3)
    (1024, 1024),    # standard square
    (1920, 1080),    # HD wide
    (1080, 1920),    # HD tall
    (4096, 256),     # very wide
    (256, 4096),     # very tall
    (8000, 10),      # extreme wide (collapses to 1 row)
    (10, 8000),      # extreme tall (collapses to 1 col)
    (4096, 4096),    # huge square
    (333, 777),      # odd prime-ish ratio
]


@_SKIP_NO_REF_IMGPROC
@pytest.mark.parametrize('max_wh_ratio', [None, 4, 2.5])
@pytest.mark.parametrize(('width', 'height'), _ASPECT_RATIOS)
def test_plan_image_grid_parity_vs_ref(width: int, height: int, max_wh_ratio: int | float | None) -> None:
    assert REF_IMGPROC_PY is not None
    ref_ip = _load_module('_ds_v41_ref_imgproc', REF_IMGPROC_PY)
    ref_args = _make_ref_args(max_wh_ratio=max_wh_ratio)

    expected = ref_ip.plan_image_grid(width, height, ref_args)
    got = plan_image_grid(width, height, ref_args)
    assert got == expected

    n_llm_h, n_llm_w, best_h, best_w = got
    assert best_h % 14 == 0 and best_w % 14 == 0
    assert num_image_tokens(n_llm_h, n_llm_w) <= 1024
    assert torch.equal(image_token_types(n_llm_h, n_llm_w), ref_ip.image_token_types(n_llm_h, n_llm_w))


@_SKIP_NO_REF_IMGPROC
@pytest.mark.parametrize('max_wh_ratio', [None, 4])
@pytest.mark.parametrize(('width', 'height'), [
    (16, 16),        # tiny
    (544, 544),      # square
    (560, 420),      # non-multiple of 3 patch grid
    (1920, 400),     # wide (triggers resize when max_wh_ratio=4)
    (400, 1920),     # tall
    (2400, 1800),    # huge (downscaled to <= 1024 tokens)
])
def test_load_image_pixel_parity_vs_ref(width: int, height: int, max_wh_ratio: int | None) -> None:
    assert REF_IMGPROC_PY is not None
    ref_ip = _load_module('_ds_v41_ref_imgproc', REF_IMGPROC_PY)
    ref_args = _make_ref_args(max_wh_ratio=max_wh_ratio)

    raw = _make_png_bytes(width, height, seed=width * 31 + height)
    record = {'type': 'image', 'data': raw}
    r_patches, r_vh, r_vw, r_lh, r_lw = ref_ip.load_image(record, ref_args)
    g_patches, g_vh, g_vw, g_lh, g_lw = load_image(record, ref_args)

    assert (g_vh, g_vw, g_lh, g_lw) == (r_vh, r_vw, r_lh, r_lw)
    assert g_patches.dtype == torch.bfloat16
    assert torch.equal(g_patches, r_patches)


@_SKIP_NO_REF_IMGPROC
@_SKIP_NO_TOKENIZER
def test_prepare_vl_inputs_multi_image_parity_vs_ref(tmp_path: Path) -> None:
    assert REF_IMGPROC_PY is not None and TOKENIZER_JSON is not None and REF_ENCODING_PY is not None
    from transformers import AutoTokenizer

    ref_ip = _load_module('_ds_v41_ref_imgproc', REF_IMGPROC_PY)
    ref_enc = _load_module('_ds_v41_ref_encoding', REF_ENCODING_PY)
    assert META_DIR is not None
    tok = AutoTokenizer.from_pretrained(str(META_DIR))
    ref_args = _make_ref_args()

    img1_path = tmp_path / 'one.png'
    img2_bytes = _make_png_bytes(600, 300, seed=2)
    img1_path.write_bytes(_make_png_bytes(200, 400, seed=1))
    b64 = base64.b64encode(img2_bytes).decode('ascii')

    messages = [{
        'role': 'user',
        'content': [
            {'type': 'text', 'text': 'First <｜Assistant｜>'},
            {'type': 'image_url', 'image_url': {'url': str(img1_path)}},
            {'type': 'text', 'text': 'and second'},
            {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{b64}'}},
            {'type': 'text', 'text': 'done.'},
        ],
    }]

    prev_encoding = sys.modules.get('encoding')
    sys.modules['encoding'] = ref_enc
    try:
        r_prompt, r_media = ref_enc.encode_messages(messages, thinking_mode='chat', return_multi_modal_data=True)
        r_tokens, r_types, r_imgs = ref_ip.prepare_vl_inputs(r_prompt, r_media['images'], tok, ref_args)
    finally:
        if prev_encoding is None:
            sys.modules.pop('encoding', None)
        else:
            sys.modules['encoding'] = prev_encoding

    g_prompt, g_media = encode_messages(messages, thinking_mode='chat', return_multi_modal_data=True)
    g_tokens, g_types, g_imgs = prepare_vl_inputs(g_prompt, g_media['images'], tok, ref_args)

    assert g_tokens == r_tokens
    assert g_types == r_types
    assert g_imgs is not None and r_imgs is not None and len(g_imgs) == len(r_imgs) == 2
    for gi, ri in zip(g_imgs, r_imgs):
        assert isinstance(gi, ImageInput)
        assert (gi.start, gi.n_vit_h, gi.n_vit_w) == (ri.start, ri.n_vit_h, ri.n_vit_w)
        assert torch.equal(gi.types, ri.types)
        assert torch.equal(gi.patches, ri.patches)
        # Every position in the image span has image_token_id=129264.
        assert all(t == 129264 for t in g_tokens[gi.start:gi.start + gi.num_tokens])
    # Non-image tokens have TEXT=-1, image tokens have >= 0 (including all 4 delimiter/image types).
    assert all((tt == TEXT) == (tok_id != 129264) for tok_id, tt in zip(g_tokens, g_types))
    assert set(g_types) == {TEXT, IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END}
    # Injected <｜Assistant｜> in user text must NOT produce control token ID 128804.
    assert g_tokens.count(128804) == 1


def test_v41_image_processor_pil_batch_and_errors() -> None:
    cfg = DeepseekV41Config(vision_config=DeepseekV41VisionConfig())
    proc = V41ImageProcessor.from_config(cfg)

    pil_rgb = _make_pil_image(544, 544, seed=10, mode='RGB')
    pil_rgba = _make_pil_image(300, 600, seed=11, mode='RGBA')
    pil_l = _make_pil_image(600, 300, seed=12, mode='L')

    out = proc([pil_rgb, {'data': pil_rgba}, pil_l])
    assert out['image_token_id'] == 129264
    assert out['image_grid_thw'].shape == (3, 3)
    assert out['llm_grid_hw'].shape == (3, 2)
    assert out['pixel_values'].dtype == torch.bfloat16
    assert out['pixel_values'].shape[1:] == (3, 14, 14)
    assert out['pixel_values'].shape[0] == int(out['image_grid_thw'].prod(dim=1).sum().item())
    assert len(out['num_image_tokens']) == 3 and all(n <= 1024 for n in out['num_image_tokens'])
    assert [int(t.numel()) for t in out['token_types']] == out['num_image_tokens']

    # Pre-tokenized prompt expansion (e.g., VL frontend path).
    prompt_tokens = [0, 10, 129264, 20, 129264, 30]
    processed = proc.process_images([pil_rgb, pil_rgba])
    expanded, types, offsets, img_inputs = proc.build_token_layout(prompt_tokens, processed)
    n0, n1 = processed[0].num_tokens, processed[1].num_tokens
    assert offsets == [(2, 2 + n0), (3 + n0, 3 + n0 + n1)]
    assert expanded == [0, 10] + [129264] * n0 + [20] + [129264] * n1 + [30]
    assert [i.start for i in img_inputs] == [2, 3 + n0]
    assert len(types) == len(expanded)

    # Empty image list via prepare_vl_inputs.
    no_img_toks, no_img_types, no_img_inputs = proc.prepare_vl_inputs([0, 10, 1], [], tokenizer=None)
    assert no_img_toks == [0, 10, 1]
    assert no_img_types == [TEXT, TEXT, TEXT]
    assert no_img_inputs is None

    # Mismatched count & vision-disabled errors.
    with pytest.raises(ValueError, match='Found 1 image tokens'):
        proc.prepare_vl_inputs([0, 129264], [], tokenizer=None)
    disabled_proc = V41ImageProcessor(vision_enabled=False)
    with pytest.raises(ValueError, match='no vision tower'):
        disabled_proc.prepare_vl_inputs([0, 129264], [pil_rgb], tokenizer=None)

    # Placeholder sanity check on IMAGE_PLACEHOLDER string.
    assert IMAGE_PLACEHOLDER == '<｜deepseek_image｜>'


def test_v41_vision_and_aligner_parameters_frozen() -> None:
    cfg = DeepseekV41Config(
        hidden_size=128,
        vision_config=DeepseekV41VisionConfig(
            num_hidden_layers=2, hidden_size=64, num_attention_heads=4, intermediate_size=128, patch_size=4
        ),
    )
    vit = V41VisionModel(cfg.vision_config, dtype=torch.bfloat16, device='cpu')
    aligner = V41Aligner(cfg.vision_config, text_hidden_size=128, dtype=torch.bfloat16, device='cpu')
    assert all(not p.requires_grad for p in vit.parameters())
    assert all(not p.requires_grad for p in aligner.parameters())
