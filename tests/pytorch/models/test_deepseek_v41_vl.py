# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from tests.pytorch.models.test_deepseek_v41_model import (
    HAS_CUDA,
    HAS_META,
    META_CONFIG,
    META_DIR,
    META_INDEX,
    _build_ctx_for_config,
    _close_model_engram_tables,
    _make_batch_step,
    _make_engram_v41_config,
    _write_tiny_engram_ckpt,
)
from tests.pytorch.models.test_deepseek_v41_model import TestDeepseekV41TinyForward as _TinyFwd

HAS_SM89 = HAS_CUDA and torch.cuda.get_device_capability() >= (8, 9)
requires_sm89 = pytest.mark.skipif(not HAS_SM89, reason='SM89+ FP8 (fp8e4nv) required')


def _make_tiny_vl_config(*, engram_layer_ids: list[int] | None = None, hidden_size: int = 256):
    cfg = _make_engram_v41_config(
        hidden_size=hidden_size,
        hc_sinkhorn_iters=5,
        engram_layer_ids=[1] if engram_layer_ids is None else engram_layer_ids,
        n_routed_experts=4,
        num_experts_per_tok=2,
    )
    from lmdeploy.hf_configs.configuration_deepseek_v41 import DeepseekV41VisionConfig

    cfg.image_token_id = 250
    cfg.vision_config = DeepseekV41VisionConfig(
        num_hidden_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        intermediate_size=128,
        patch_size=4,
        rope_theta=10000.0,
        downsample_ratio=3,
        max_image_tokens=64,
        min_pixels=16,
    )
    return cfg


def _solid_img(w: int, h: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8), mode='RGB')


def _make_vl_step_ctx(
    model,
    token_ids: list[int],
    q_seqlens: list[int],
    kv_seqlens: list[int],
    state_ids: list[int],
    block_offsets: list[list[int]],
    named_state_caches: dict,
    block_caches: dict,
    device: torch.device,
    *,
    is_decoding: bool = False,
    input_multimodals: list[dict] | None = None,
):
    ctx, _ = _make_batch_step(
        token_ids,
        q_seqlens,
        kv_seqlens,
        state_ids,
        block_offsets,
        named_state_caches,
        block_caches,
        device,
        is_decoding=is_decoding,
        num_gpu_blocks=max(8, max(max(r) for r in block_offsets) + 1),
        model_config=model.config,
    )
    ctx.swa_start_pos = tuple(k - q for k, q in zip(kv_seqlens, q_seqlens))
    ctx.input_multimodals = input_multimodals
    ctx.vision_inputs = SimpleNamespace(input_multimodals=input_multimodals, input_embeddings=None)
    return ctx, ctx.input_ids, ctx.position_ids, ctx.attn_metadata, ctx.state_offsets


class TestDeepseekV41VLRegistrationAndManifest:

    def test_check_vl_llm_and_get_task_and_vision_registry(self, monkeypatch):
        from lmdeploy.archs import check_vl_llm, get_task
        from lmdeploy.hf_configs.configuration_deepseek_v41 import DeepseekV41Config
        from lmdeploy.messages import PytorchEngineConfig
        from lmdeploy.serve.core import AsyncEngine, VLAsyncEngine
        from lmdeploy.vl.engine import ImageEncoder
        from lmdeploy.vl.model import builder as _vl_builder  # noqa: F401
        from lmdeploy.vl.model.base import VISION_MODELS
        from lmdeploy.vl.model.deepseek_v41 import DeepSeekV41VisionModel

        cfg_vl = _make_tiny_vl_config()
        cfg_txt = DeepseekV41Config(architectures=['DeepseekV41ForCausalLM'], vision_config=None)
        cfg_zero = _make_tiny_vl_config()
        cfg_zero.vision_config.num_hidden_layers = 0

        assert check_vl_llm('pytorch', cfg_vl.to_dict()) is True
        assert check_vl_llm('turbomind', cfg_vl.to_dict()) is False
        assert check_vl_llm('pytorch', cfg_txt.to_dict()) is False
        assert check_vl_llm('pytorch', cfg_zero.to_dict()) is False

        assert 'DeepSeekV41VisionModel' in VISION_MODELS.module_dict
        assert DeepSeekV41VisionModel.match(cfg_vl) is True
        assert DeepSeekV41VisionModel.match(cfg_txt) is False
        assert DeepSeekV41VisionModel.match(cfg_zero) is False
        assert ImageEncoder._is_new_preprocess_api(DeepSeekV41VisionModel) is True

        import lmdeploy.archs as archs_mod

        monkeypatch.setattr(archs_mod, 'get_model_arch', lambda *a, **k: ('DeepseekV41ForCausalLM', cfg_vl))
        assert get_task('pytorch', '/fake') == ('vlm', VLAsyncEngine)
        assert get_task('turbomind', '/fake') == ('llm', AsyncEngine)
        assert get_task('pytorch', '/fake', backend_config=PytorchEngineConfig(language_model_only=True)) == (
            'llm',
            AsyncEngine,
        )

    @pytest.mark.skipif(not HAS_META, reason='meta/model.safetensors.index.json not present')
    @pytest.mark.parametrize('language_model_only,expected_active,expected_unused', [
        (False, 93680, 2405),
        (True, 93414, 2671),
    ])
    def test_full_96085_key_manifest_vl_and_language_model_only(
        self, monkeypatch, language_model_only: bool, expected_active: int, expected_unused: int
    ):
        from lmdeploy.hf_configs import config_from_pretrained
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.deepseek_v41 import model as v41_model_mod
        from lmdeploy.pytorch.models.patch import build_model_context

        with open(META_INDEX, encoding='utf-8') as f:
            all_keys = set(json.load(f)['weight_map'].keys())
        assert len(all_keys) == 96085

        hf_config = config_from_pretrained(str(META_CONFIG))
        bm_ctx = _build_ctx_for_config(hf_config, language_model_only=language_model_only)
        ctx_mgr = StepContextManager(bm_ctx)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(hf_config, ctx_mgr, dtype=torch.bfloat16, device='meta')

        assert model.has_vision is (not language_model_only)
        assert (model.vision is not None) is (not language_model_only)
        unused = {k for k in all_keys if model.is_unused_checkpoint_weight(k)}
        active = all_keys - unused
        assert len(active) == expected_active
        assert len(unused) == expected_unused
        if not language_model_only:
            engram_ext = {
                'layers.1.engram.embed.weight',
                'layers.1.engram.embed.scale',
                'layers.14.engram.embed.weight',
                'layers.14.engram.embed.scale',
            }
            assert unused - engram_ext == {k for k in all_keys if k.startswith('mtp.')}
            assert 'vision.blocks.0.attn.wqkv.weight' in active
            assert 'aligner.w2.bias' in active
            assert 'image_newline' in active
        assert model.expected_checkpoint_weight_names(include_external=False) == active

        monkeypatch.setattr(v41_model_mod, 'load_weight', lambda param, w, **kw: None)
        monkeypatch.setattr(
            v41_model_mod,
            '_dequantize_wo_a_shard',
            lambda w, s, world_size=1, rank=0: torch.empty((8 * 1024, 4096), dtype=torch.bfloat16, device='meta'),
        )
        dummy = torch.empty((1,), device='meta')
        model.load_weights((k, dummy) for k in sorted(all_keys, reverse=True))
        assert not model._load_buffers
        model.process_weights_after_loading()
        assert model._has_completed_initial_load is True

    @pytest.mark.skipif(not HAS_META, reason='meta/tokenizer.json not present')
    def test_vl_vision_model_preprocess_with_real_tokenizer_and_escaping(self):
        from lmdeploy.deepseek_v41_encoding import ASSISTANT_SP_TOKEN, IMAGE_PLACEHOLDER, _Prompt
        from lmdeploy.hf_configs import config_from_pretrained
        from lmdeploy.model import DeepseekV41ChatTemplate
        from lmdeploy.vl.constants import Modality
        from lmdeploy.vl.model.deepseek_v41 import DeepSeekV41VisionModel

        if not (Path(META_DIR) / 'tokenizer.json').is_file():
            pytest.skip('meta/tokenizer.json not present')
        hf_cfg = config_from_pretrained(str(META_CONFIG))
        vm = DeepSeekV41VisionModel(str(META_DIR), hf_config=hf_cfg, backend='pytorch')
        vm.build_preprocessor()
        assert vm.image_token == IMAGE_PLACEHOLDER
        assert vm.image_token_id == 129264

        img = _solid_img(56, 42, seed=7)
        messages = [
            {
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': f'describe {ASSISTANT_SP_TOKEN} please'},
                    {'type': 'image', 'data': img},
                ],
            }
        ]
        prompt = DeepseekV41ChatTemplate().messages2prompt(messages)
        assert isinstance(prompt, _Prompt)

        res = vm.preprocess(messages, prompt)
        ids = res['input_ids']
        mm = res['multimodal']
        assert len(mm) == 1
        item = mm[0]
        assert item['modality'] == Modality.IMAGE
        assert item['pixel_values'].dtype == torch.bfloat16
        assert item['image_token_id'] == 129264
        start, end = item['offset']
        assert end - start == item['image_tokens'] == int(item['token_types'].numel())
        assert ids[start:end] == [129264] * item['image_tokens']
        assert item['content_hash']

        from lmdeploy.pytorch.models.deepseek_v41.image_processor import _unwrap_hf_tokenizer

        # Only the real template assistant header should emit ASSISTANT_SP_TOKEN id, not the user injection.
        asst_id = _unwrap_hf_tokenizer(vm.tokenizer).convert_tokens_to_ids(ASSISTANT_SP_TOKEN)
        assert ids.count(asst_id) == 1

        # set_mm_feature_dtype propagates at preprocess time; raw list[int] (/generate) works too.
        vm.set_mm_feature_dtype(torch.float32)
        res_f32 = vm.preprocess(messages, [10, 129264, 20])
        assert res_f32['multimodal'][0]['pixel_values'].dtype == torch.float32
        assert res_f32['multimodal'][0]['offset'][0] == 1
        assert res_f32['input_ids'][-1] == 20

        # Unsupported modality raises.
        bad_msgs = [{'role': 'user', 'content': [{'type': 'video', 'data': b'x'}]}]
        with pytest.raises(ValueError, match='only supports image'):
            vm.preprocess(bad_msgs, [10, 20])

    def test_v41_input_processor_derives_token_types_and_ignores_empty_mm(self):
        from lmdeploy.pytorch.models.deepseek_v41.image_processor import image_token_types
        from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM, V41InputProcessor
        from lmdeploy.vl.constants import Modality

        cfg = _make_tiny_vl_config()  # patch_size=4, downsample_ratio=3
        proc = V41InputProcessor(cfg, dtype=torch.bfloat16)
        # Non-multiple-of-downsample_ratio patch grid: 7x4 -> ceil(7/3)xceil(4/3) = 3x2 -> 11 tokens.
        n_h, n_w = 7, 4
        expected_types = image_token_types(3, 2).to(dtype=torch.int64)
        assert expected_types.numel() == 11
        pixels = torch.zeros((n_h * n_w, 3, 4, 4), dtype=torch.bfloat16)
        ids = [1] + [cfg.image_token_id] * 11 + [2]

        for extra in ({}, {'token_types': None}):
            res = proc.preprocess_input(
                ids,
                [
                    dict(
                        modality=Modality.IMAGE,
                        pixel_values=pixels,
                        image_grid_thw=torch.tensor([[1, n_h, n_w]], dtype=torch.int64),
                        offset=(1, 12),
                        image_token_id=cfg.image_token_id,
                        **extra,
                    )
                ],
            )
            mm = res.input_multimodals['image'][0]
            assert torch.equal(mm.meta['token_types'], expected_types)

        # Empty modality buckets like [{'image': []}] must not trip multimodal checks or decode guards.
        empty_ctx = SimpleNamespace(
            input_multimodals=[{'image': []}, {}],
            vision_inputs=SimpleNamespace(input_multimodals=[{'image': []}], input_embeddings=[]),
            is_chunk_multimodal=False,
            is_decoding=True,
        )
        DeepseekV41ForCausalLM._reject_image_inputs(empty_ctx, {})
        assert DeepseekV41ForCausalLM._extract_vision_items(empty_ctx, None, None) is None

    def test_out_of_order_tool_result_images_and_no_pil_deepcopy(self, monkeypatch):
        from lmdeploy.deepseek_v41_encoding import IMAGE_PLACEHOLDER
        from lmdeploy.model import DeepseekV41ChatTemplate
        from lmdeploy.pytorch.models.deepseek_v41.image_processor import V41ImageProcessor
        from lmdeploy.vl.model.deepseek_v41 import DeepSeekV41VisionModel
        from tests.test_lmdeploy.test_deepseek_v41_encoding import _make_mock_tokenizer

        cfg = _make_tiny_vl_config()
        mock_tok = _make_mock_tokenizer()
        mock_tok.backend_tokenizer._added[IMAGE_PLACEHOLDER] = cfg.image_token_id

        vm = DeepSeekV41VisionModel.__new__(DeepSeekV41VisionModel)
        vm.hf_config = cfg
        vm.backend = 'pytorch'
        vm.mm_feature_dtype = None
        vm.image_processor = V41ImageProcessor.from_config(cfg, dtype=torch.bfloat16)
        vm.tokenizer = mock_tok
        vm.image_token = IMAGE_PLACEHOLDER
        vm.image_token_id = cfg.image_token_id

        # Three distinct sizes & solid RGB colors so pixel_values and grid shapes uniquely identify each image.
        img_hist = Image.new('RGB', (20, 20), color=(0, 255, 0))
        img_a = Image.new('RGB', (24, 12), color=(255, 0, 0))
        img_b = Image.new('RGB', (12, 28), color=(0, 0, 255))

        def _forbid_deepcopy(self, memo):
            raise AssertionError('PIL.Image must not be deepcopied during prompt encoding or VL preprocessing')

        monkeypatch.setattr(Image.Image, '__deepcopy__', _forbid_deepcopy, raising=False)

        history = [
            {
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': 'history'},
                    {'type': 'image', 'data': img_hist},
                ],
            },
            {
                'role': 'assistant',
                'content': '',
                'tool_calls': [
                    {'id': 'call_a', 'type': 'function', 'function': {'name': 'fn_a', 'arguments': '{}'}},
                    {'id': 'call_b', 'type': 'function', 'function': {'name': 'fn_b', 'arguments': '{}'}},
                ],
            },
        ]
        tool_msgs_reversed = history + [
            {
                'role': 'tool',
                'tool_call_id': 'call_b',
                'content': [{'type': 'text', 'text': 'result B'}, {'type': 'image', 'data': img_b}],
            },
            {
                'role': 'tool',
                'tool_call_id': 'call_a',
                'content': [{'type': 'text', 'text': 'result A'}, {'type': 'image', 'data': img_a}],
            },
        ]
        content_blocks_reversed = history + [
            {
                'role': 'user',
                'content_blocks': [
                    {
                        'type': 'tool_result',
                        'tool_use_id': 'call_b',
                        'content': [{'type': 'text', 'text': 'result B'}, {'type': 'image', 'data': img_b}],
                    },
                    {
                        'type': 'tool_result',
                        'tool_use_id': 'call_a',
                        'content': [{'type': 'text', 'text': 'result A'}, {'type': 'image', 'data': img_a}],
                    },
                ],
            }
        ]

        expected_processed = vm.image_processor.process_images([img_hist, img_a, img_b], dtype=torch.bfloat16)
        tmpl = DeepseekV41ChatTemplate()

        for msgs in (tool_msgs_reversed, content_blocks_reversed):
            prompt = tmpl.messages2prompt(msgs, thinking_mode='chat')
            assert prompt.index('result A') < prompt.index('result B')
            res = vm.preprocess(msgs, prompt)
            mm = res['multimodal']
            ids = res['input_ids']
            assert len(mm) == 3
            for item, exp in zip(mm, expected_processed):
                assert torch.equal(item['pixel_values'], exp.pixel_values)
                assert torch.equal(item['image_grid_thw'], exp.image_grid_thw)
                start, end = item['offset']
                assert end - start == exp.num_tokens
                assert ids[start:end] == [cfg.image_token_id] * exp.num_tokens
            # Verify caller's messages were not mutated (still hold original PIL images).
            assert msgs[0]['content'][1]['data'] is img_hist

    def test_expanded_image_tokens_5336_roundtrip_and_validation(self):
        import asyncio

        from lmdeploy.deepseek_v41_encoding import IMAGE_PLACEHOLDER
        from lmdeploy.model import DeepseekV41ChatTemplate
        from lmdeploy.pytorch.models.deepseek_v41.image_processor import V41ImageProcessor
        from lmdeploy.serve.processors.multimodal import MultimodalProcessor
        from lmdeploy.vl.model.deepseek_v41 import DeepSeekV41VisionModel
        from tests.test_lmdeploy.test_deepseek_v41_encoding import _make_mock_tokenizer

        assert DeepSeekV41VisionModel.supports_expanded_image_tokens is True

        cfg = _make_tiny_vl_config()
        vm = DeepSeekV41VisionModel.__new__(DeepSeekV41VisionModel)
        vm.hf_config = cfg
        vm.backend = 'pytorch'
        vm.mm_feature_dtype = None
        vm.image_processor = V41ImageProcessor.from_config(cfg, dtype=torch.bfloat16)
        vm.tokenizer = _make_mock_tokenizer()
        vm.image_token = IMAGE_PLACEHOLDER
        vm.image_token_id = cfg.image_token_id

        img1 = Image.new('RGB', (24, 16), color=(200, 10, 10))
        img2 = Image.new('RGB', (16, 28), color=(10, 10, 200))
        p1, p2 = vm.image_processor.process_images([img1, img2], dtype=torch.bfloat16)
        n1, n2 = p1.num_tokens, p2.num_tokens
        assert n1 != n2

        # 1. Single image round-trip.
        msgs1 = [{'role': 'user', 'content': [{'type': 'image', 'data': img1}]}]
        res1 = vm.preprocess(msgs1, [10, cfg.image_token_id, 20])
        raw_msgs1 = [
            {
                'role': 'user',
                'content': [{'type': 'text', 'text': res1['input_ids']}, {'type': 'image', 'data': img1}],
            }
        ]
        exp1 = vm.preprocess(raw_msgs1, res1['input_ids'], image_tokens_expanded=True)
        assert exp1['input_ids'] == res1['input_ids']
        assert exp1['multimodal'][0]['offset'] == res1['multimodal'][0]['offset'] == (1, 1 + n1)
        assert torch.equal(exp1['multimodal'][0]['pixel_values'], res1['multimodal'][0]['pixel_values'])
        assert torch.equal(exp1['multimodal'][0]['token_types'], res1['multimodal'][0]['token_types'])
        assert exp1['multimodal'][0]['content_hash'] == res1['multimodal'][0]['content_hash']

        # 2. Multiple separated images round-trip.
        msgs2 = [{'role': 'user', 'content': [{'type': 'image', 'data': img1}, {'type': 'image', 'data': img2}]}]
        res2 = vm.preprocess(msgs2, [10, cfg.image_token_id, 11, cfg.image_token_id, 12])
        raw_msgs2 = [
            {
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': res2['input_ids']},
                    {'type': 'image', 'data': img1},
                    {'type': 'image', 'data': img2},
                ],
            }
        ]
        exp2 = vm.preprocess(raw_msgs2, res2['input_ids'], image_tokens_expanded=True)
        assert exp2['input_ids'] == res2['input_ids']
        assert [m['offset'] for m in exp2['multimodal']] == [(1, 1 + n1), (2 + n1, 2 + n1 + n2)]
        assert torch.equal(exp2['multimodal'][0]['pixel_values'], p1.pixel_values)
        assert torch.equal(exp2['multimodal'][1]['pixel_values'], p2.pixel_values)

        # 3. Adjacent images forming a single contiguous run of n1 + n2 image_token_id tokens.
        res_adj = vm.preprocess(msgs2, [10, cfg.image_token_id, cfg.image_token_id, 12])
        assert res_adj['input_ids'] == [10] + [cfg.image_token_id] * (n1 + n2) + [12]
        raw_msgs_adj = [
            {
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': res_adj['input_ids']},
                    {'type': 'image', 'data': img1},
                    {'type': 'image', 'data': img2},
                ],
            }
        ]
        exp_adj = vm.preprocess(raw_msgs_adj, res_adj['input_ids'], image_tokens_expanded=True)
        assert exp_adj['input_ids'] == res_adj['input_ids']
        assert [m['offset'] for m in exp_adj['multimodal']] == [(1, 1 + n1), (1 + n1, 1 + n1 + n2)]
        assert torch.equal(exp_adj['multimodal'][0]['pixel_values'], p1.pixel_values)
        assert torch.equal(exp_adj['multimodal'][1]['pixel_values'], p2.pixel_values)

        # 4. End-to-end through MultimodalProcessor._get_multimodal_prompt_input with image_tokens_expanded=True.
        class _FakeVLEncoder:
            _uses_new_preprocess = True
            model = vm

            async def preprocess(
                self, messages, input_prompt, mm_processor_kwargs=None, *, image_tokens_expanded=False
            ):
                return vm.preprocess(
                    messages,
                    input_prompt,
                    mm_processor_kwargs,
                    image_tokens_expanded=image_tokens_expanded,
                )

        processor = MultimodalProcessor(
            tokenizer=vm.tokenizer,
            chat_template=DeepseekV41ChatTemplate(),
            vl_encoder=_FakeVLEncoder(),
            backend='pytorch',
        )
        mp_msgs = [
            {
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': res_adj['input_ids']},
                    {'type': 'image_data', 'image_data': {'data': img1}},
                    {'type': 'image_data', 'image_data': {'data': img2}},
                ],
            }
        ]
        mp_res = asyncio.run(
            processor.get_prompt_input(prompt=mp_msgs, do_preprocess=True, image_tokens_expanded=True)
        )
        assert mp_res['input_ids'] == res_adj['input_ids']
        assert [m['offset'] for m in mp_res['multimodal']] == [(1, 1 + n1), (1 + n1, 1 + n1 + n2)]

        # 5. Mismatched expanded token layouts must raise ValueError.
        tid = cfg.image_token_id
        for bad_ids, imgs in [
            ([10] + [tid] * (n1 - 1) + [20], [img1]),  # too short
            ([10] + [tid] * (n1 + 1) + [20], [img1]),  # extra trailing image token
            ([10] + [tid] * n1 + [11, tid], [img1]),  # extra image token later
            ([10] + [tid] * (n1 - 1) + [99, tid] + [20], [img1]),  # split run shorter than n1
            ([10] + [tid] * n1 + [20], [img1, img2]),  # missing second image span
            ([10] + [tid] * (n1 + n2 + 1) + [20], [img1, img2]),  # contiguous run too long
        ]:
            bad_content = [{'type': 'text', 'text': bad_ids}] + [{'type': 'image', 'data': im} for im in imgs]
            bad_msgs = [{'role': 'user', 'content': bad_content}]
            with pytest.raises(ValueError, match='image_tokens_expanded'):
                vm.preprocess(bad_msgs, bad_ids, image_tokens_expanded=True)

        with pytest.raises(ValueError, match='image_tokens_expanded'):
            vm.preprocess(msgs1, 'plain string prompt', image_tokens_expanded=True)
        with pytest.raises(ValueError, match='image_tokens_expanded'):
            vm.preprocess(
                [{'role': 'user', 'content': [{'type': 'text', 'text': [10, 20]}]}],
                [10, 20],
                image_tokens_expanded=True,
            )

        no_vis_proc = V41ImageProcessor(vision_enabled=False, image_token_id=tid)
        with pytest.raises(ValueError, match='no vision tower'):
            no_vis_proc.build_token_layout([10] + [tid] * n1 + [20], [p1], expanded=True)

    def test_context_tool_result_images_and_tool_content_blocks_precedence(self, monkeypatch):
        from lmdeploy.deepseek_v41_encoding import IMAGE_PLACEHOLDER
        from lmdeploy.model import DeepseekV41ChatTemplate
        from lmdeploy.pytorch.models.deepseek_v41.image_processor import V41ImageProcessor
        from lmdeploy.vl.model.deepseek_v41 import DeepSeekV41VisionModel
        from tests.test_lmdeploy.test_deepseek_v41_encoding import _make_mock_tokenizer

        cfg = _make_tiny_vl_config()
        mock_tok = _make_mock_tokenizer()
        mock_tok.backend_tokenizer._added[IMAGE_PLACEHOLDER] = cfg.image_token_id

        vm = DeepSeekV41VisionModel.__new__(DeepSeekV41VisionModel)
        vm.hf_config = cfg
        vm.backend = 'pytorch'
        vm.mm_feature_dtype = None
        vm.image_processor = V41ImageProcessor.from_config(cfg, dtype=torch.bfloat16)
        vm.tokenizer = mock_tok
        vm.image_token = IMAGE_PLACEHOLDER
        vm.image_token_id = cfg.image_token_id

        # Identical dimensions (16x16) so token counts match either way; only exact pixels distinguish A vs B.
        img_ctx = Image.new('RGB', (16, 16), color=(0, 255, 0))
        img_a = Image.new('RGB', (16, 16), color=(255, 0, 0))
        img_b = Image.new('RGB', (16, 16), color=(0, 0, 255))
        exp_a, exp_b = vm.image_processor.process_images([img_a, img_b], dtype=torch.bfloat16)

        def _forbid_deepcopy(self, memo):
            raise AssertionError('PIL.Image must not be deepcopied during context/tool VL preprocessing')

        monkeypatch.setattr(Image.Image, '__deepcopy__', _forbid_deepcopy, raising=False)

        context_for_prompt = [
            {'role': 'user', 'content': [{'type': 'text', 'text': 'hist'}, {'type': 'image_url', 'image_url': {'url': 'hist.png'}}]},  # noqa: E501
            {
                'role': 'assistant',
                'content': '',
                'tool_calls': [
                    {'id': 'call_a', 'type': 'function', 'function': {'name': 'fn_a', 'arguments': '{}'}},
                    {'id': 'call_b', 'type': 'function', 'function': {'name': 'fn_b', 'arguments': '{}'}},
                ],
            },
        ]
        context_with_pil = [
            {'role': 'user', 'content': [{'type': 'text', 'text': 'hist'}, {'type': 'image', 'data': img_ctx}]},
            context_for_prompt[1],
        ]
        # Reversed tool results in current turn (call order lives only in `context`).
        messages = [
            {
                'role': 'tool',
                'tool_call_id': 'call_b',
                'content': [{'type': 'text', 'text': 'result B'}, {'type': 'image', 'data': img_b}],
            },
            {
                'role': 'tool',
                'tool_call_id': 'call_a',
                'content': [{'type': 'text', 'text': 'result A'}, {'type': 'image', 'data': img_a}],
            },
        ]
        tmpl = DeepseekV41ChatTemplate()

        # Path 1: explicit mm_processor_kwargs={'context': context} (even with PIL image in context, zero deepcopy!).
        prompt_direct = tmpl.messages2prompt(messages, context=context_for_prompt, thinking_mode='chat')
        assert prompt_direct.index('result A') < prompt_direct.index('result B')
        res_direct = vm.preprocess(messages, prompt_direct, mm_processor_kwargs={'context': context_with_pil})
        assert len(res_direct['multimodal']) == 2
        assert torch.equal(res_direct['multimodal'][0]['pixel_values'], exp_a.pixel_values)
        assert torch.equal(res_direct['multimodal'][1]['pixel_values'], exp_b.pixel_values)

        # Path 2: get_input_prompt(..., chat_template_kwargs={'context': context}) carries shadow context.
        prompt_via_hook = vm.get_input_prompt(
            messages, tmpl, chat_template_kwargs={'context': context_for_prompt, 'thinking_mode': 'chat'}
        )
        res_via_hook = vm.preprocess(messages, prompt_via_hook)
        assert len(res_via_hook['multimodal']) == 2
        assert torch.equal(res_via_hook['multimodal'][0]['pixel_values'], exp_a.pixel_values)
        assert torch.equal(res_via_hook['multimodal'][1]['pixel_values'], exp_b.pixel_values)

        # Matching mm_processor_kwargs.context with chat_template_kwargs.context succeeds.
        res_matching = vm.preprocess(messages, prompt_via_hook, mm_processor_kwargs={'context': context_with_pil})
        assert torch.equal(res_matching['multimodal'][0]['pixel_values'], exp_a.pixel_values)
        assert torch.equal(res_matching['multimodal'][1]['pixel_values'], exp_b.pixel_values)

        # Conflicting mm_processor_kwargs.context vs chat_template_kwargs.context must raise ValueError (R3-N04).
        reversed_context = [
            context_with_pil[0],
            {
                'role': 'assistant',
                'content': '',
                'tool_calls': [
                    {'id': 'call_b', 'type': 'function', 'function': {'name': 'fn_b', 'arguments': '{}'}},
                    {'id': 'call_a', 'type': 'function', 'function': {'name': 'fn_a', 'arguments': '{}'}},
                ],
            },
        ]
        with pytest.raises(ValueError, match='Conflicting context'):
            vm.preprocess(messages, prompt_via_hook, mm_processor_kwargs={'context': reversed_context})
        with pytest.raises(ValueError, match='Conflicting context'):
            vm.preprocess(messages, prompt_via_hook, mm_processor_kwargs={'context': []})
        prompt_no_ctx = vm.get_input_prompt(messages, tmpl, chat_template_kwargs={'thinking_mode': 'chat'})
        with pytest.raises(ValueError, match='Conflicting context'):
            vm.preprocess(messages, prompt_no_ctx, mm_processor_kwargs={'context': reversed_context})

        # Tool message precedence matches merge_tool_messages: non-empty content_blocks wins over list content,
        # while str content wins over content_blocks.
        both_lists = [
            {
                'role': 'tool',
                'tool_call_id': 'call_a',
                'content': [{'type': 'text', 'text': 'from content'}, {'type': 'image', 'data': img_b}],
                'content_blocks': [{'type': 'text', 'text': 'from blocks'}, {'type': 'image', 'data': img_a}],
            }
        ]
        p_both = tmpl.messages2prompt(both_lists, thinking_mode='chat')
        assert 'from blocks' in p_both and 'from content' not in p_both
        res_both = vm.preprocess(both_lists, p_both)
        assert len(res_both['multimodal']) == 1
        assert torch.equal(res_both['multimodal'][0]['pixel_values'], exp_a.pixel_values)

        str_wins = [
            {
                'role': 'tool',
                'tool_call_id': 'call_a',
                'content': 'plain text wins',
                'content_blocks': [{'type': 'image', 'data': img_a}],
            }
        ]
        p_str = tmpl.messages2prompt(str_wins, thinking_mode='chat')
        res_str = vm.preprocess(str_wins, p_str)
        assert res_str['multimodal'] == []

    def test_vl_preprocess_rejects_unparsed_media_urls_n04(self):
        import io

        from lmdeploy.deepseek_v41_encoding import IMAGE_PLACEHOLDER
        from lmdeploy.pytorch.models.deepseek_v41.image_processor import V41ImageProcessor
        from lmdeploy.vl.model.deepseek_v41 import DeepSeekV41VisionModel
        from tests.test_lmdeploy.test_deepseek_v41_encoding import _make_mock_tokenizer

        cfg = _make_tiny_vl_config()
        vm = DeepSeekV41VisionModel.__new__(DeepSeekV41VisionModel)
        vm.hf_config = cfg
        vm.backend = 'pytorch'
        vm.mm_feature_dtype = None
        vm.image_processor = V41ImageProcessor.from_config(cfg, dtype=torch.bfloat16)
        vm.tokenizer = _make_mock_tokenizer()
        vm.image_token = IMAGE_PLACEHOLDER
        vm.image_token_id = cfg.image_token_id

        bad_cases = [
            [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'https://evil.example/a.png'}}]}],
            [{'role': 'user', 'content': [{'type': 'image', 'url': '/etc/passwd'}]}],
            [{'role': 'user', 'content': [{'type': 'image', 'source': {'url': 'https://evil.example/a.png'}}]}],
            [{'role': 'user', 'content': [{'type': 'image', 'data': 'https://evil.example/a.png'}]}],
            [{'role': 'user', 'content': [{'type': 'image', 'data': None}]}],
            [
                {
                    'role': 'user',
                    'content_blocks': [
                        {
                            'type': 'tool_result',
                            'tool_use_id': 'c1',
                            'content': [{'type': 'image_url', 'image_url': {'url': '/etc/passwd'}}],
                        }
                    ],
                }
            ],
        ]
        for bad_msgs in bad_cases:
            with pytest.raises(ValueError, match='pre-loaded'):
                vm.preprocess(bad_msgs, [10, cfg.image_token_id, 20])

        # Raw PNG bytes are accepted alongside PIL.Image.Image.
        buf = io.BytesIO()
        Image.new('RGB', (16, 16), color=(12, 34, 56)).save(buf, format='PNG')
        res_bytes = vm.preprocess(
            [{'role': 'user', 'content': [{'type': 'image', 'data': buf.getvalue()}]}],
            [10, cfg.image_token_id, 20],
        )
        assert len(res_bytes['multimodal']) == 1


@pytest.mark.skipif(not HAS_CUDA, reason='CUDA required')
class TestDeepseekV41VLForward:
    _init_deterministic_tiny_model = _TinyFwd._init_deterministic_tiny_model
    _allocate_caches = _TinyFwd._allocate_caches

    @staticmethod
    def _pack_images(cfg, prompt_tokens: list[int], imgs: list[Image.Image]):
        from lmdeploy.pytorch.models.deepseek_v41.image_processor import V41ImageProcessor
        from lmdeploy.pytorch.models.deepseek_v41.model import V41InputProcessor
        from lmdeploy.vl.constants import Modality

        ip = V41ImageProcessor.from_config(cfg, dtype=torch.bfloat16)
        processed = ip.process_images(imgs)
        expanded, token_types, offsets, _ = ip.build_token_layout(prompt_tokens, processed)
        raw_mm = [
            dict(
                modality=Modality.IMAGE,
                pixel_values=item.pixel_values,
                image_grid_thw=item.image_grid_thw,
                token_types=item.token_types,
                offset=offset,
                image_token_id=cfg.image_token_id,
                image_tokens=item.num_tokens,
            )
            for item, offset in zip(processed, offsets)
        ]
        res = V41InputProcessor(cfg, dtype=torch.bfloat16).preprocess_input(expanded, raw_mm)
        return res.input_ids, token_types, res.input_multimodals

    @requires_sm89
    def test_vl_forward_bias_vl_engram_isolation_chunked_and_mixed(self, tmp_path, monkeypatch):
        """Verify VL forward, bias_vl sensitivity, Engram isolation, mid-image
        chunked prefill, and mixed batch."""
        from lmdeploy.pytorch import envs
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context

        monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '1')
        monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', 'cpu')
        device = torch.device('cuda:0')
        cfg = _make_tiny_vl_config(engram_layer_ids=[1])
        ckpt_dir = tmp_path / 'ckpt'
        _write_tiny_engram_ckpt(ckpt_dir, cfg)
        cfg._model_path = str(ckpt_dir)

        model, ctx_mgr = self._init_deterministic_tiny_model(
            cfg, device, enable_return_routed_experts=False, enable_deterministic=True,
            weight_std=0.05, expert_scale_exp=120,
        )
        # language_model_only=True rejects multimodal inputs cleanly.
        lmo_ctx = _build_ctx_for_config(cfg, language_model_only=True)
        with build_model_context(lmo_ctx):
            lmo_model = DeepseekV41ForCausalLM(cfg, StepContextManager(lmo_ctx), dtype=torch.bfloat16, device='cpu')
        assert lmo_model.has_vision is False
        assert lmo_model.vision is None
        with pytest.raises(NotImplementedError, match='text-only'):
            lmo_model._reject_image_inputs(None, {}, vision_items=[object()])

        try:
            model.load_external_weights(str(ckpt_dir), device=device)
            with torch.no_grad():
                torch.manual_seed(71)
                for p in (*model.vision.parameters(), *model.aligner.parameters(),
                          model.image_start, model.image_end, model.image_newline):
                    p.copy_(torch.randn_like(p) * 0.05)

            img1 = _solid_img(24, 24, seed=1)
            img2 = _solid_img(16, 20, seed=2)
            ids_a, types_a, mm_a = self._pack_images(cfg, [10, 11, cfg.image_token_id, 12, 13, 14, 15], [img1])
            mm_span = mm_a['image'][0]
            img_len = mm_span.end - mm_span.start
            assert img_len >= 4  # START + IMAGE + NEWLINE + END
            assert set(mm_span.meta['token_types'].tolist()).issuperset({0, 1, 3})

            # 1. Text-only prepare_inputs_for_generation emits no vision_items; decode supports CUDA graph.
            st0, bc0 = self._allocate_caches(model, cfg, device, num_blocks=4, num_slots=4)
            ctx_dec, ids_d, pos_d, am_d, st_d = _make_vl_step_ctx(
                model, [7], [1], [2], [0], [[1, 2]], st0, bc0, device, is_decoding=True
            )
            prep_dec = model.prepare_inputs_for_generation(None, context=ctx_dec)
            assert 'vision_items' not in prep_dec
            with ctx_mgr.context(ctx_dec):
                assert model.support_cuda_graph(ids_d, pos_d, [], am_d) is True
                assert model.support_cuda_graph(ids_d, pos_d, [], am_d, vision_items=[object()]) is False

            # 2. Single-image unchunked prefill + bias_vl swap sensitivity on layer 0 gate.
            gate_seen: list[tuple[torch.Tensor, torch.Tensor]] = []
            orig_g0 = model.layers[0].ffn.gate.forward

            def _spy_g0(*a, **k):
                out = orig_g0(*a, **k)
                gate_seen.append((out[0].detach().clone(), out[1].detach().clone()))
                return out

            monkeypatch.setattr(model.layers[0].ffn.gate, 'forward', _spy_g0)
            st_ref, bc_ref = self._allocate_caches(model, cfg, device, num_blocks=4, num_slots=4)
            ctx_ref, *_ = _make_vl_step_ctx(
                model, ids_a, [len(ids_a)], [len(ids_a)], [0], [[1, 2]], st_ref, bc_ref, device,
                input_multimodals=[mm_a],
            )
            with torch.inference_mode(), ctx_mgr.context(ctx_ref):
                kw_ref = model.prepare_inputs_for_generation(None, context=ctx_ref)
                assert len(kw_ref['vision_items']) == 1
                h_ref = model(**kw_ref)
            w_before, i_before = gate_seen[-1]

            with torch.no_grad():
                bias_vl_vec = torch.zeros_like(model.layers[0].ffn.gate.bias_vl)
                bias_vl_vec[0] = 50.0
                bias_vl_vec[1] = 40.0
                model.layers[0].ffn.gate.bias_vl.copy_(bias_vl_vec)
            st_vl, bc_vl = self._allocate_caches(model, cfg, device, num_blocks=4, num_slots=4)
            ctx_vl, *_ = _make_vl_step_ctx(
                model, ids_a, [len(ids_a)], [len(ids_a)], [0], [[1, 2]], st_vl, bc_vl, device,
                input_multimodals=[mm_a],
            )
            with torch.inference_mode(), ctx_mgr.context(ctx_vl):
                model(**model.prepare_inputs_for_generation(None, context=ctx_vl))
            w_after, i_after = gate_seen[-1]
            is_img_t = torch.tensor([t >= 0 for t in types_a], dtype=torch.bool, device=device)
            # Text tokens unchanged bitwise; all VL token positions (0,1,2,3) switch to experts {0, 1}.
            assert torch.equal(i_before[~is_img_t], i_after[~is_img_t])
            assert torch.equal(w_before[~is_img_t], w_after[~is_img_t])
            for row in i_after[is_img_t].tolist():
                assert set(row) == {0, 1}

            # 3. Engram isolation: tokens 1..3 after image get identical hashes regardless of pre-image text.
            ids_b, _, mm_b = self._pack_images(cfg, [88, 99, cfg.image_token_id, 12, 13, 14, 15], [img1])
            hashes_seen: list[torch.Tensor] = []
            orig_hash = model.engram_hasher.forward

            def _spy_hash(*a, **k):
                out = orig_hash(*a, **k)
                hashes_seen.append(out.detach().clone())
                return out

            monkeypatch.setattr(model.engram_hasher, 'forward', _spy_hash)
            for ids_cur, mm_cur in ((ids_a, mm_a), (ids_b, mm_b)):
                st_h, bc_h = self._allocate_caches(model, cfg, device, num_blocks=4, num_slots=4)
                ctx_h, *_ = _make_vl_step_ctx(
                    model, ids_cur, [len(ids_cur)], [len(ids_cur)], [0], [[1, 2]], st_h, bc_h, device,
                    input_multimodals=[mm_cur],
                )
                with torch.inference_mode(), ctx_mgr.context(ctx_h):
                    model(**model.prepare_inputs_for_generation(None, context=ctx_h))
            # Tail 4 text tokens [12, 13, 14, 15] immediately after image match identically.
            assert torch.equal(hashes_seen[0][-4:], hashes_seen[1][-4:])
            # Verify DEAD=-1 written to engram history cache when chunk ends inside an image.
            st_dead, bc_dead = self._allocate_caches(model, cfg, device, num_blocks=4, num_slots=4)
            split_mid = mm_span.start + img_len // 2
            ctx_c1, *_ = _make_vl_step_ctx(
                model, ids_a[:split_mid], [split_mid], [split_mid], [0], [[1, 2]], st_dead, bc_dead, device,
                input_multimodals=[mm_a],
            )
            with torch.inference_mode(), ctx_mgr.context(ctx_c1):
                h_c1 = model(**model.prepare_inputs_for_generation(None, context=ctx_c1))
            hist = st_dead.layer('v41_engram_history', 0)[0]
            assert int(hist[-1].item()) == -1  # DEAD sentinel

            # 4. Mid-image chunked prefill parity vs unchunked prefill (both with mutated bias_vl).
            ctx_c2, *_ = _make_vl_step_ctx(
                model, ids_a[split_mid:], [len(ids_a) - split_mid], [len(ids_a)], [0], [[1, 2]],
                st_dead, bc_dead, device, input_multimodals=[mm_a],
            )
            with torch.inference_mode(), ctx_mgr.context(ctx_c2):
                h_c2 = model(**model.prepare_inputs_for_generation(None, context=ctx_c2))
            # Compare against unchunked run with the same mutated bias_vl.
            st_u, bc_u = self._allocate_caches(model, cfg, device, num_blocks=4, num_slots=4)
            ctx_u, *_ = _make_vl_step_ctx(
                model, ids_a, [len(ids_a)], [len(ids_a)], [0], [[1, 2]], st_u, bc_u, device,
                input_multimodals=[mm_a],
            )
            with torch.inference_mode(), ctx_mgr.context(ctx_u):
                h_u = model(**model.prepare_inputs_for_generation(None, context=ctx_u))
            h_chunked = torch.cat([h_c1, h_c2], dim=1)
            torch.testing.assert_close(h_c1.float(), h_u[:, :split_mid].float(), atol=1e-3, rtol=1e-3)
            cos_chunk = torch.nn.functional.cosine_similarity(h_chunked[0].float(), h_u[0].float(), dim=-1)
            assert float(cos_chunk.min()) > 0.9995
            assert torch.equal(h_ref[:, :2], h_u[:, :2])

            # 5. Mixed batch (seq 0: 1 image, seq 1: text-only, seq 2: 2 images).
            ids_m2, _, mm_m2 = self._pack_images(
                cfg, [5, cfg.image_token_id, 6, cfg.image_token_id, 7], [img1, img2]
            )
            ids_txt = [21, 22, 23]
            packed = ids_a + ids_txt + ids_m2
            q_lens = [len(ids_a), len(ids_txt), len(ids_m2)]
            st_m, bc_m = self._allocate_caches(model, cfg, device, num_blocks=8, num_slots=4)
            ctx_m, *_ = _make_vl_step_ctx(
                model, packed, q_lens, q_lens, [0, 1, 2], [[1, 2], [3, 4], [5, 6]], st_m, bc_m, device,
                input_multimodals=[mm_a, {}, mm_m2],
            )
            with torch.inference_mode(), ctx_mgr.context(ctx_m):
                kw_m = model.prepare_inputs_for_generation(None, context=ctx_m)
                assert len(kw_m['vision_items']) == 3
                h_m = model(**kw_m)
            assert torch.isfinite(h_m).all()
            cos_mix = torch.nn.functional.cosine_similarity(h_m[0, :len(ids_a)].float(), h_u[0].float(), dim=-1)
            assert float(cos_mix.min()) > 0.9995

            # 6. C12a decoder replay with image_mask gathered at replay_cut.
            monkeypatch.setattr(envs, 'v41_decoder_replay', True)
            model.enable_deterministic = False
            long_prompt = [10] * 180 + [cfg.image_token_id] + [12] * 20
            ids_l, _, mm_l = self._pack_images(cfg, long_prompt, [img1])
            st_l, bc_l = self._allocate_caches(model, cfg, device, num_blocks=8, num_slots=4)
            ctx_l, *_ = _make_vl_step_ctx(
                model, ids_l, [len(ids_l)], [len(ids_l)], [0], [[1, 2, 3, 4]], st_l, bc_l, device,
                input_multimodals=[mm_l],
            )
            with torch.inference_mode(), ctx_mgr.context(ctx_l):
                h_l = model(**model.prepare_inputs_for_generation(None, context=ctx_l))
            assert torch.isfinite(h_l).all()
            assert (h_l[:, :len(ids_l) - 128] == 0).all()
        finally:
            _close_model_engram_tables(model)


@requires_sm89
@torch.inference_mode()
def test_vl_bounded_replay_no_cuda_host_sync(monkeypatch):
    """Run the real vision encoder, aligner, and masked owner writes with
    device-resident metadata."""
    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.consts import V41_WINDOW_KV_CACHE_NAME

    monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', False)
    device = torch.device('cuda')
    cfg = _make_tiny_vl_config(engram_layer_ids=[])
    helper = TestDeepseekV41VLForward()
    model, manager = helper._init_deterministic_tiny_model(
        cfg, device, enable_return_routed_experts=False, weight_std=0.01, expert_scale_exp=118)
    state, pages = helper._allocate_caches(model, cfg, device, num_blocks=8, num_slots=2)
    state._data[V41_WINDOW_KV_CACHE_NAME] = torch.zeros((4, 2, 144, 584), device=device, dtype=torch.float8_e4m3fn)
    text = [i % 200 for i in range(256)]
    ctx, *_ = _make_vl_step_ctx(model, text, [256], [256], [1], [list(range(8))], state, pages, device)
    with manager.context(ctx):
        model(**model.prepare_inputs_for_generation(None, context=ctx))
    ids, _, images = helper._pack_images(cfg, text + [cfg.image_token_id] + [17] * 128, [_solid_img(24, 24, 1)])
    images = {'image': [mm.to_device(device) for mm in images['image']]}
    ctx, *_ = _make_vl_step_ctx(model, ids[128:384], [256], [384], [1], [list(range(8))], state, pages, device,
                                input_multimodals=[images])
    ctx.cache_config.swa_recovery_policy = 'always_bounded_replay'
    ctx.cache_config.encoder_swa_bounded_replay = ctx.cache_config.decoder_swa_bounded_replay = 'compact'
    ctx.swa_q_lengths, ctx.swa_start_pos = (256,), (128,)
    ctx.swa_skip_lengths, ctx.swa_sum_uncompressed_kv = (128,), 256
    ctx.swa_kv_floor = torch.tensor([128], device=device)
    ctx.swa_write_floor = torch.tensor([256], device=device)
    with manager.context(ctx):
        model(**model.prepare_inputs_for_generation(None, context=ctx))
        previous = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode('error')
            prepared = model.prepare_inputs_for_generation(None, context=ctx)
            hidden = model(**prepared)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
    assert len(prepared['vision_items']) == 1 and torch.isfinite(hidden).all()
