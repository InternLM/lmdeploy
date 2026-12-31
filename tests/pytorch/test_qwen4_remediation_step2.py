# Copyright (c) OpenMMLab. All rights reserved.
"""Regression tests for PR #5253 Step 2 P0/P1/P2 fixes."""

import asyncio
from types import SimpleNamespace

import torch

from lmdeploy.pytorch.compact_state import SSMPrefillMetadata
from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig, SSMStateCapacity
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.engine.engine import Engine
from lmdeploy.pytorch.engine.logits_process import SamplingInputs
from lmdeploy.pytorch.engine.request import Request, RequestType, Response, ResponseType
from lmdeploy.pytorch.messages import MessageStatus, SamplingParam, SequenceMeta, UpdateTokenMode
from lmdeploy.pytorch.paging import Scheduler
from lmdeploy.pytorch.strategies.ar.sampling import ARSamplingStrategy
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
from lmdeploy.pytorch.strategies.ar_spec.sequence import ARSpecSequenceStrategy


def _make_compact_scheduler(*, enable_prefix_caching: bool = False, width: int = 1, requests: int = 2):
    extra = 2 if enable_prefix_caching else 0
    cache = CacheConfig(
        max_batches=requests,
        block_size=16,
        num_cpu_blocks=0,
        num_gpu_blocks=32,
        enable_prefix_caching=enable_prefix_caching,
        states_shapes=[((2, 2), torch.float32)],
        num_state_caches=requests + 1 + extra,
        prefix_cache_state_budget=extra,
        prefix_cache_exact_kv=enable_prefix_caching,
    )
    cache.compact_state_capacity = SSMStateCapacity.from_cache_config(cache, width)
    return Scheduler(
        SchedulerConfig(max_batches=requests, max_session_len=256),
        cache,
        seq_meta=SequenceMeta(16, strategy=ARSequenceStrategy()),
    )


def test_p0_1_end_session_defers_compact_kv_blocks_without_prefix_cache():
    """P0-1a: end_session must hold in-flight compact KV blocks even when APC is off."""
    scheduler = _make_compact_scheduler(enable_prefix_caching=False, width=1, requests=2)
    owner = scheduler.state_manager
    seq = scheduler.add_session(0).add_sequence([1] * 20)
    assert scheduler.schedule(is_prefill=True).running == [seq]
    blocks = seq.logical_blocks.get_real_blocks().copy()
    access = owner.submit_prefill((owner.bank_for(seq),))
    forward_id = scheduler.sequence_lifecycle.submit_pd_forward([seq])

    scheduler.end_session(0)
    allocator = scheduler.block_manager.allocator
    assert allocator.get_ref_count(blocks).tolist() == [1] * len(blocks)

    owner.acknowledge(access.access_id)
    scheduler.sequence_lifecycle.complete_pd_forward(forward_id)
    assert allocator.get_ref_count(blocks).tolist() == [0] * len(blocks)
    scheduler.shutdown()


def test_p0_1_double_stop_resume_preserves_all_inflight_kv_blocks():
    """P0-1b: two stop/resume cycles before completion must never drop earlier deferred blocks."""
    scheduler = _make_compact_scheduler(enable_prefix_caching=False, width=1, requests=2)
    owner = scheduler.state_manager
    allocator = scheduler.block_manager.allocator
    session = scheduler.add_session(0)
    seq = session.add_sequence([1, 2, 3])
    assert scheduler.schedule(is_prefill=True).running == [seq]
    scheduler.activate_seqs([seq])
    blocks_1 = seq.logical_blocks.get_real_blocks().copy()
    bank = owner.bank_for(seq)
    acc_1 = owner.submit_prefill((bank,))
    fwd_1 = scheduler.sequence_lifecycle.submit_pd_forward([seq])

    scheduler.stop_session(0)
    assert seq._recompute_compact_on_resume is True
    seq.update_token_ids([4, 5], mode=UpdateTokenMode.INPUTS)
    assert seq.num_blocks == 0
    assert allocator.get_ref_count(blocks_1).tolist() == [1] * len(blocks_1)

    # Re-allocate new blocks while fwd_1 is still in flight, submit fwd_2, and stop+resume again.
    seq.state.activate()
    assert scheduler.schedule(is_prefill=True).running == [seq]
    scheduler.activate_seqs([seq])
    blocks_2 = seq.logical_blocks.get_real_blocks().copy()
    assert set(blocks_1.tolist()).isdisjoint(set(blocks_2.tolist()))
    bank2 = owner.bank_for(seq)
    acc_2 = owner.submit_prefill((bank2,))
    fwd_2 = scheduler.sequence_lifecycle.submit_pd_forward([seq])

    scheduler.stop_session(0)
    seq.update_token_ids([6], mode=UpdateTokenMode.INPUTS)
    assert allocator.get_ref_count(blocks_1).tolist() == [1] * len(blocks_1)
    assert allocator.get_ref_count(blocks_2).tolist() == [1] * len(blocks_2)

    owner.acknowledge(acc_1.access_id)
    scheduler.sequence_lifecycle.complete_pd_forward(fwd_1)
    assert allocator.get_ref_count(blocks_1).tolist() == [0] * len(blocks_1)
    assert allocator.get_ref_count(blocks_2).tolist() == [1] * len(blocks_2)

    owner.acknowledge(acc_2.access_id)
    scheduler.sequence_lifecycle.complete_pd_forward(fwd_2)
    assert allocator.get_ref_count(blocks_2).tolist() == [0] * len(blocks_2)
    scheduler.shutdown()


def test_p1_1_natural_finish_and_immediate_resume_defers_prefetched_kv_blocks():
    """P1-1: natural finish behind a prefetched decode + immediate resume holds KV blocks."""
    scheduler = _make_compact_scheduler(enable_prefix_caching=True, width=1, requests=2)
    owner = scheduler.state_manager
    allocator = scheduler.block_manager.allocator
    seq = scheduler.add_session(0).add_sequence([1, 2, 3])
    assert scheduler.schedule(is_prefill=True).running == [seq]
    scheduler.activate_seqs([seq])
    blocks = seq.logical_blocks.get_real_blocks().copy()

    # Prefetched decode already submitted on GPU (after prefill completed and bank admitted to decode).
    bank = owner.bank_for(seq)
    pre_acc = owner.submit_prefill((bank,))
    owner.acknowledge(pre_acc.access_id)
    assert scheduler.schedule_running([seq]) == [True]
    acc = owner.submit_decode((bank,))
    fwd_id = scheduler.sequence_lifecycle.submit_pd_forward([seq])

    # Current step naturally finishes the sequence; EngineLoop marks recompute-on-resume.
    seq.state.finish()
    seq._recompute_compact_on_resume = True

    # Immediate next turn arrives before prefetched decode finishes.
    seq.update_token_ids([9, 10], mode=UpdateTokenMode.INPUTS)
    assert seq.num_blocks == 0
    assert allocator.get_ref_count(blocks).tolist() == [1] * len(blocks)

    owner.acknowledge(acc.access_id)
    scheduler.sequence_lifecycle.complete_pd_forward(fwd_id)
    assert allocator.get_ref_count(blocks).tolist() == [0] * len(blocks)
    scheduler.shutdown()


def test_p1_3_dllm_greedy_merge_preserves_random_offsets():
    """P1-3a: greedy sampling keeps random_offsets as a Tensor so DLLM batch merge succeeds."""
    from lmdeploy.pytorch.strategies.dllm.step_inputs import _merge_sampling_delta_dllm

    strategy = ARSamplingStrategy(pad_token_id=0)
    seq = SimpleNamespace(
        seq_id=1,
        session_id=1,
        session=SimpleNamespace(session_id=1),
        sampling_param=SamplingParam(top_k=1, temperature=1.0),
        num_new_tokens=0,
        num_valid_ids=3,
        all_ids=torch.tensor([1, 2, 3], dtype=torch.long),
        generated_ids=torch.tensor([], dtype=torch.long),
        history_cache=SimpleNamespace(__len__=lambda self: 3),
        random_seed=42,
        random_offset=0,
    )
    si = strategy.make_sampling_inputs([seq])
    assert isinstance(si.random_offsets, torch.Tensor)
    merged = _merge_sampling_delta_dllm(si, si)
    assert isinstance(merged.random_offsets, torch.Tensor)
    assert merged.random_offsets.shape[0] == 2


def test_p1_3_guided_decoding_cleanup_runs_at_sampling_entry():
    """P1-3b: session_to_cleanup is consumed immediately in async_sampling_logits."""
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    removed = []
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.guided_decoding_manager = SimpleNamespace(remove_processor=removed.append)
    agent.spec_agent = SimpleNamespace(
        is_enabled=lambda: True,
        async_sampling_logits=lambda inputs, extra, si: asyncio.sleep(
            0, result=SimpleNamespace(next_token_ids=None, logprobs=None, output_token_ids=None)),
    )
    si = SamplingInputs(session_to_cleanup=[325, 400])
    asyncio.run(agent.async_sampling_logits(torch.zeros((1, 4)), SimpleNamespace(), SimpleNamespace(), si))
    assert removed == [325, 400]
    assert si.session_to_cleanup == []


def test_p1_4_blocked_fp8_supports_qwen4_without_step_context():
    """P1-4: non-Qwen4 TritonFusedMoEBlockedF8Impl must not touch StepContextManager."""
    from lmdeploy.pytorch.backends.cuda.moe.blocked_fp8 import TritonFusedMoEBlockedF8Impl
    from lmdeploy.pytorch.model_inputs import set_step_ctx_manager

    impl = TritonFusedMoEBlockedF8Impl(top_k=2, num_experts=4)
    prev = None
    try:
        from lmdeploy.pytorch.model_inputs import get_step_ctx_manager
        prev = get_step_ctx_manager()
        set_step_ctx_manager(None)
        hidden = torch.zeros((4, 16), dtype=torch.bfloat16)
        weights = torch.ones((4, 2), dtype=torch.float32)
        assert impl.supports_qwen4_fp8(hidden, weights) is False
    finally:
        set_step_ctx_manager(prev)


def test_p1_6_has_active_checkpoints_and_prefill_planner():
    """P1-6: all -1 checkpoint_ids keeps has_active_checkpoints=False; planner maximizes matches."""
    from lmdeploy.pytorch import qwen4_prefill

    meta = SSMPrefillMetadata.from_lengths([128, 256], [0, 0], checkpoint_ids=[-1, -1], checkpoint_offsets=[0, 0])
    assert meta.has_active_checkpoints is False
    assert meta.needs_interior_checkpoint is False

    meta_active = SSMPrefillMetadata.from_lengths(
        [128, 256], [0, 0], checkpoint_ids=[3, -1], checkpoint_offsets=[128, 0])
    assert meta_active.has_active_checkpoints is True
    assert meta_active.needs_interior_checkpoint is False

    # Text prefill 49..511 is no longer a dead zone.
    assert 128 in qwen4_prefill.qwen4_prefill_tokens()
    assert 256 in qwen4_prefill.qwen4_prefill_tokens()

    # Mixed offsets: interval=256 fits budget (1+2+0=3 <= 3) and saves 2 rows vs max=512 saving 1 row.
    orig = qwen4_prefill._supports_periodic_checkpoints
    try:
        qwen4_prefill._supports_periodic_checkpoints = lambda: True
        planned, periodic = qwen4_prefill.plan_qwen4_prefill_checkpoints(
            [300, 600, 200], [0, 0, 0], (256, 512, 64), is_chunk=False)
        assert periodic['checkpoint_interval'] == 256
        assert planned == (256, 512, 0)
    finally:
        qwen4_prefill._supports_periodic_checkpoints = orig


def test_p1_7_cudagraph_admission_caches_rejected_keys_and_bounds_live_bs1(monkeypatch):
    """P1-7: rejected keys do not re-query mem_get_info; live BS1 does not bypass memory headroom."""
    from lmdeploy.pytorch.models.qwen4 import Qwen4MoeForConditionalGeneration

    model = Qwen4MoeForConditionalGeneration.__new__(Qwen4MoeForConditionalGeneration)
    model._rejected_graph_keys = set()
    model.ctx_mgr = SimpleNamespace(current_context=lambda: SimpleNamespace(is_dummy=False))

    calls = 0

    def fake_mem_info(_device):
        nonlocal calls
        calls += 1
        return 0, 100 * 1024**3

    monkeypatch.setattr(torch.cuda, 'mem_get_info', fake_mem_info)
    key = (1, 1, 1, 1, 1)  # live BS1 short graph
    assert model.can_capture_cudagraph(key, (), torch.device('cuda:0')) is False
    assert model.can_capture_cudagraph(key, (), torch.device('cuda:0')) is False
    assert model.can_capture_cudagraph(key, (), torch.device('cuda:0')) is False
    assert calls == 1


def test_p2_1_encode_qwen4_messages_omits_special_tokens_for_im_end():
    """P2-1: continue_assistant strips <|im_end|>\\n using add_special_tokens=False."""
    from lmdeploy.model import HFChatTemplate

    calls = []

    class DummyTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return [10, 20, 30, 99, 100]

        def encode(self, text, **kwargs):
            calls.append((text, kwargs))
            return [99, 100] if kwargs.get('add_special_tokens') is False else [1, 99, 100]

    tpl = HFChatTemplate.__new__(HFChatTemplate)
    tpl.tokenizer = DummyTokenizer()
    ids = tpl.encode_qwen4_messages([{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': 'yo'}])
    assert ids == [10, 20, 30]
    assert calls == [('<|im_end|>\n', {'add_special_tokens': False})]


def test_p2_2_multimodal_qwen4_populates_prompt_when_requested():
    """P2-2: need_prompt_text=True decodes input_ids via self.tokenizer when vision preprocess omits prompt."""
    from lmdeploy.serve.processors.multimodal import MultimodalProcessor

    proc = MultimodalProcessor.__new__(MultimodalProcessor)
    proc.backend = 'pytorch'
    proc.defer_image_decode = False
    proc.allowed_media_domains = None
    proc.tokenizer = SimpleNamespace(decode=lambda ids: f'decoded:{ids}')
    # BaseChatTemplate has no `.tokenizer` attribute; ensure we never touch it.
    proc.chat_template = SimpleNamespace(prepare_multimodal_messages=lambda msgs: msgs)
    proc.vl_encoder = SimpleNamespace(
        _uses_new_preprocess=True,
        model=SimpleNamespace(get_input_prompt=lambda **kw: [1, 2, 3]),
        preprocess=lambda *a, **kw: asyncio.sleep(0, result={'input_ids': [1, 2, 3], 'multimodal': []}),
    )
    proc.async_parse_multimodal_item = lambda msgs, *a, **kw: asyncio.sleep(0, result=msgs)

    res = asyncio.run(proc._get_multimodal_prompt_input(
        messages=[{'role': 'user', 'content': 'img'}],
        do_preprocess=True,
        adapter_name='',
        need_prompt_text=True,
    ))
    assert res['prompt'] == 'decoded:[1, 2, 3]'


def test_p1_3_cleanup_guided_sessions_handles_none_and_early_return():
    """P1-3: _cleanup_guided_sessions safely handles None (DP dummy) and drains at _async_step entry."""
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    removed = []
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.guided_decoding_manager = SimpleNamespace(remove_processor=lambda sid: removed.append(sid))

    # DP dummy passes sampling_inputs=None without crashing.
    agent._cleanup_guided_sessions(None)
    assert removed == []

    si = SamplingInputs(session_to_cleanup=[77, 88])
    agent._cleanup_guided_sessions(si)
    assert removed == [77, 88]
    assert si.session_to_cleanup == []


def test_p2_11_arspec_fixture_with_real_model_config_shape():
    """P2-11: ARSpec stop/resume works cleanly with valid specdecode_config.model_config."""
    from lmdeploy.pytorch.messages import SamplingParam, UpdateTokenMode

    cache = CacheConfig(
        max_batches=1,
        block_size=16,
        num_cpu_blocks=0,
        num_gpu_blocks=16,
        states_shapes=[((2, 2), torch.float32)],
        num_state_caches=2,
        compact_state_capacity=SSMStateCapacity(2, 2),
    )
    scheduler = Scheduler(
        SchedulerConfig(max_batches=1, max_session_len=128),
        cache,
        SequenceMeta(16, strategy=ARSpecSequenceStrategy()),
    )
    engine = Engine.__new__(Engine)
    engine.scheduler = scheduler
    engine.engine_config = SimpleNamespace(role=EngineRole.Hybrid)
    engine.executor = SimpleNamespace(model_config=SimpleNamespace(enable_replayssm=False))
    engine.specdecode_config = SimpleNamespace(method='qwen3_5_mtp', model_config=SimpleNamespace(hf_config=None))
    engine.max_session_len = 128
    engine.req_manager = engine._bind_request_manager()

    resp = Response(ResponseType.INTERNAL_ENGINE_ERROR, 0, asyncio.Event())
    engine.req_manager.process_request(
        RequestType.ADD_SESSION, [Request(RequestType.ADD_SESSION, 0, dict(session_id=0), resp)])
    assert resp.type == ResponseType.SUCCESS

    seq = scheduler.sessions[0].add_sequence(torch.tensor([1, 2, 3, 4]), sampling_param=SamplingParam(max_new_tokens=4))
    scheduler.schedule(is_prefill=True)
    scheduler.stop_session(0)
    assert seq.status == MessageStatus.STOPPED
    seq.update_token_ids(torch.tensor([5, 6]), mode=UpdateTokenMode.INPUTS)
    seq.state.activate()
    assert seq.status == MessageStatus.WAITING
    scheduler.shutdown()


def test_p1_4_qwen4_parallel_tool_results_align_images_and_no_triton_ar_strategy():
    """Verify out-of-order Qwen4 tool results align media order and
    ARStrategyFactory imports without Triton."""
    import subprocess
    import sys

    from lmdeploy.model import HFChatTemplate

    tpl = HFChatTemplate.__new__(HFChatTemplate)
    tpl.uses_qwen4_encoder = True
    tpl.is_glm5_next = False
    img_a, img_b = object(), object()
    msgs = [
        {'role': 'user', 'content': 'run two tools'},
        {
            'role': 'assistant',
            'content': '',
            'tool_calls': [
                {'id': 'call_A', 'type': 'function', 'function': {'name': 'tool_a'}},
                {'id': 'call_B', 'type': 'function', 'function': {'name': 'tool_b'}},
            ],
        },
        {
            'role': 'tool',
            'tool_call_id': 'call_B',
            'content': [{'type': 'text', 'text': 'res_B'}, {'type': 'image', 'image': img_b}],
        },
        {
            'role': 'tool',
            'tool_call_id': 'call_A',
            'content': [{'type': 'text', 'text': 'res_A'}, {'type': 'image', 'image': img_a}],
        },
    ]
    reordered = tpl.prepare_multimodal_messages(msgs)
    assert [m['tool_call_id'] for m in reordered[2:]] == ['call_A', 'call_B']
    assert reordered[2]['content'][1]['image'] is img_a
    assert reordered[3]['content'][1]['image'] is img_b
    # Idempotent and preserves original message list untouched.
    assert tpl.prepare_multimodal_messages(reordered) == reordered
    assert msgs[2]['tool_call_id'] == 'call_B'

    # RunningLeon Inline 0 regression: ARStrategyFactory works when Triton is absent.
    code = (
        "import sys; sys.modules['triton'] = None; "
        'from lmdeploy.pytorch.strategies.ar import ARStrategyFactory; '
        'ARStrategyFactory(None).build_model_agent_strategy()'
    )
    res = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_p1_a_and_p1_b_multimodal_explicit_chat_template_ordering():
    """Verify Qwen4 Jinja override keeps input order while non-Qwen4 calls
    prepare_multimodal_messages."""
    import asyncio

    from lmdeploy.model import HFChatTemplate
    from lmdeploy.serve.processors.multimodal import MultimodalProcessor
    from lmdeploy.vl.model.qwen4 import Qwen4VisionModel

    img_a, img_b = object(), object()
    raw_msgs = [
        {'role': 'user', 'content': 'run two tools'},
        {
            'role': 'assistant',
            'content': '',
            'tool_calls': [
                {'id': 'call_A', 'type': 'function', 'function': {'name': 'tool_a'}},
                {'id': 'call_B', 'type': 'function', 'function': {'name': 'tool_b'}},
            ],
        },
        {'role': 'tool', 'tool_call_id': 'call_B', 'content': [{'type': 'image', 'data': img_b}]},
        {'role': 'tool', 'tool_call_id': 'call_A', 'content': [{'type': 'image', 'data': img_a}]},
    ]

    async def _run_case(chat_template, chat_template_kwargs):
        seen = {}
        proc = MultimodalProcessor.__new__(MultimodalProcessor)
        proc.chat_template = chat_template
        proc.backend = 'pytorch'
        proc.defer_image_decode = False
        proc.allowed_media_domains = None
        proc.tokenizer = None

        async def _fake_parse(messages, *args, **kwargs):
            return messages

        proc.async_parse_multimodal_item = _fake_parse

        class _FakeVLM:
            def get_input_prompt(self, messages, **kwargs):
                seen['prompt_order'] = [m['tool_call_id'] for m in messages[2:]]
                return [101, 102, 103]

        class _FakeEncoder:
            _uses_new_preprocess = True
            model = _FakeVLM()

            async def preprocess(self, messages, input_prompt=None, **kwargs):
                seen['preprocess_order'] = [m['tool_call_id'] for m in messages[2:]]
                seen['images'] = [data for _, data, _ in Qwen4VisionModel.collect_multimodal_items(messages)]
                return {'input_ids': input_prompt, 'multimodal': {}}

        proc.vl_encoder = _FakeEncoder()
        await proc._get_multimodal_prompt_input(
            raw_msgs, do_preprocess=True, adapter_name='', chat_template_kwargs=chat_template_kwargs)
        return seen

    # 1. Qwen4 native encoder (no explicit template): reordered to A, B for both prompt and media.
    q4_tpl = HFChatTemplate.__new__(HFChatTemplate)
    q4_tpl.uses_qwen4_encoder = True
    q4_tpl.is_glm5_next = False
    native_seen = asyncio.run(_run_case(q4_tpl, None))
    assert native_seen['prompt_order'] == ['call_A', 'call_B']
    assert native_seen['preprocess_order'] == ['call_A', 'call_B']
    assert native_seen['images'] == [img_a, img_b]

    # 2. P1-A: Qwen4 with explicit Jinja template override: preserves input order B, A even when prompt is list[int].
    jinja_seen = asyncio.run(_run_case(q4_tpl, {'chat_template': '{{ messages }}'}))
    assert jinja_seen['prompt_order'] == ['call_B', 'call_A']
    assert jinja_seen['preprocess_order'] == ['call_B', 'call_A']
    assert jinja_seen['images'] == [img_b, img_a]

    # Also verify Qwen4VisionModel.preprocess itself does not re-sort messages when input_prompt is list[int].
    from lmdeploy.vl.model.base import MultimodalSpecialTokens
    q4_vlm = Qwen4VisionModel.__new__(Qwen4VisionModel)
    captured_images = []

    class _DummyImageProc:
        pass

    class _DummyProcessor:
        image_processor = _DummyImageProc()

        def __call__(self, *, input_ids, images, images_kwargs, return_tensors):
            captured_images.extend(images)
            return {
                'input_ids': torch.tensor([input_ids], dtype=torch.long),
                'pixel_values': torch.zeros((8, 4), dtype=torch.float32),
                'image_grid_thw': torch.tensor([[1, 2, 2], [1, 2, 2]], dtype=torch.long),
            }

    q4_vlm.processor = _DummyProcessor()
    q4_vlm.mm_feature_dtype = torch.bfloat16
    q4_vlm.mm_tokens = MultimodalSpecialTokens(image_token='<image>', image_token_id=99)
    q4_vlm._postprocess_mm_output = lambda x, dtype: x.to(dtype)
    q4_vlm.preprocess(raw_msgs, input_prompt=[99, 10, 99])
    assert captured_images == [img_b, img_a]

    # 3. P1-B: Non-Qwen4 model (e.g. GLM-5.3-Flash) with explicit
    # chat_template override still runs prepare_multimodal_messages.
    class _FakeGLMTemplate:
        uses_qwen4_encoder = False

        def prepare_multimodal_messages(self, messages):
            return list(messages[:2]) + [messages[3], messages[2]]

    glm_seen = asyncio.run(_run_case(_FakeGLMTemplate(), {'chat_template': '{{ glm_template }}'}))
    assert glm_seen['prompt_order'] == ['call_A', 'call_B']
    assert glm_seen['preprocess_order'] == ['call_A', 'call_B']
    assert glm_seen['images'] == [img_a, img_b]


def test_two_session_stop_append_invalidates_stale_prefill_chunker():
    """Verify STOP + append on A while B is waiting resets A's chunk progress
    and restarts A cleanly at step 0."""
    from lmdeploy.pytorch.engine.engine_loop import RunableEventAsync
    from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync, LongContextChunker

    cache = CacheConfig(
        max_batches=2,
        block_size=64,
        num_cpu_blocks=0,
        num_gpu_blocks=16,
        max_prefill_token_num=128,
        enable_prefix_caching=False,
        states_shapes=[((2, 2), torch.float32)],
        num_state_caches=3,
    )
    cache.compact_state_capacity = SSMStateCapacity.from_cache_config(cache, 1)
    scheduler = Scheduler(
        SchedulerConfig(max_batches=2, max_session_len=1024),
        cache,
        SequenceMeta(64, strategy=ARSequenceStrategy()),
    )
    try:
        seq_a = scheduler.add_session(0).add_sequence(
            torch.full((385,), 1, dtype=torch.long),
            sampling_param=SamplingParam(max_new_tokens=16),
        )
        maker = InputsMakerAsync.__new__(InputsMakerAsync)
        maker.config = SimpleNamespace(role=EngineRole.Hybrid)
        maker.running_seqs = []
        maker.long_context_chunker = LongContextChunker(128)
        chunker = maker.long_context_chunker
        runable = RunableEventAsync(scheduler, maker.has_pending_long_context_chunk)

        # Chunk 1 for A (0..128) is scheduled and activated.
        out = scheduler.schedule(is_prefill=True, prealloc_size=1)
        assert out.running == [seq_a]
        scheduler.activate_seqs([seq_a])
        chunker.set_seq(seq_a)
        chunk1 = SimpleNamespace(is_chunk=True, is_last_chunk=False, max_q_seqlen=128)
        maker.update_running_seqs([seq_a], chunk1)
        assert seq_a.num_history_ids == 128
        assert chunker.next_step == 128

        # Prefetch Chunk 2 (128..256) and track its in-flight PD forward hold.
        assert scheduler.reserve_long_context_chunk(seq_a, 128, is_last_chunk=False)
        fwd_id = scheduler.sequence_lifecycle.submit_pd_forward([seq_a])
        chunk2 = SimpleNamespace(is_chunk=True, is_last_chunk=False, max_q_seqlen=128)

        # Queue B ([2] * 129) alongside STOP for A.
        seq_b = scheduler.add_session(1).add_sequence(
            torch.full((129,), 2, dtype=torch.long),
            sampling_param=SamplingParam(max_new_tokens=16),
        )
        scheduler.stop_session(0)
        assert seq_a.status == MessageStatus.STOPPED
        assert seq_a._recompute_compact_on_resume is True

        # With B waiting, RunableEventAsync.has_unfinished() must still run
        # extra_runable_checker and clear the stopped chunker.
        assert runable.has_unfinished() is True
        assert not chunker.enabled()

        # Also verify the tighter race where ADD_MESSAGE([9]) arrives before
        # has_unfinished() could clear the chunker.
        chunker.seq = seq_a
        chunker.next_step = 128
        chunker.paging_epoch = seq_a._paging_epoch
        seq_a.update_token_ids(torch.tensor([9], dtype=torch.long), mode=UpdateTokenMode.INPUTS)
        seq_a.state.activate()
        assert seq_a.status == MessageStatus.WAITING
        assert seq_a.num_history_ids == 0
        assert seq_a.num_blocks == 0

        # Old Chunk 2 reaches update_running_seqs: must clear stale chunker
        # without restoring step=256 or pushing A into decode running_seqs.
        maker.update_running_seqs([seq_a], chunk2)
        assert not chunker.enabled()
        assert seq_a.num_history_ids == 0
        assert maker.running_seqs == []

        # Retire Chunk 2's deferred pages; B can now take page 0, and A restarts
        # from history 0 with fresh non-overlapping pages.
        assert scheduler.sequence_lifecycle.complete_pd_forward(fwd_id) is True
        out_b = scheduler.schedule(is_prefill=True, prealloc_size=1)
        assert out_b.running == [seq_b]
        assert seq_b.status == MessageStatus.READY
        chunker.set_seq(seq_b)
        # Newly prefetched READY chunker must survive has_unfinished() before activate_seqs().
        assert runable.has_unfinished() is True
        assert chunker.seq is seq_b
        scheduler.activate_seqs([seq_b])
        chunker.clear()
        b_blocks = set(seq_b.logical_blocks.get_real_blocks().tolist())
        assert len(b_blocks) > 0

        out_a2 = scheduler.schedule(is_prefill=True, prealloc_size=1)
        assert out_a2.running == [seq_a]
        assert seq_a.status == MessageStatus.READY
        assert seq_a.num_history_ids == 0
        chunker.set_seq(seq_a)
        assert runable.has_unfinished() is True
        assert chunker.seq is seq_a
        a_blocks = set(seq_a.logical_blocks.get_real_blocks().tolist())
        assert len(a_blocks) > 0 and b_blocks.isdisjoint(a_blocks)
    finally:
        scheduler.shutdown()
