# Copyright (c) OpenMMLab. All rights reserved.
from itertools import combinations
from types import SimpleNamespace

from lmdeploy.pytorch.paging.decode_phase import DecodePhasePolicy, _transitions, choose_transition


def test_clock_alignment_enumeration():
    for size in range(1, 5):
        for phases in combinations(range(4), size):
            for holds in _transitions(phases):
                assert len(holds) <= 3
                last = [(p + len(holds) - sum(p in mask for mask in holds)) % 4 for p in phases]
                assert len(set(last)) == 1
                assert all(len(mask) < size for mask in holds)
    assert choose_transition((0, 0, 24, 8), 16) == ((3,),)
    assert choose_transition((0, 0, 12, 20), 16) == ((3,),)
    assert not choose_transition((0, 8, 0, 0), 16)


def _request(i):
    return SimpleNamespace(seq_id=i, num_new_tokens=0, return_logits=False, return_routed_experts=False,
                           return_ce_loss=False, sampling_param=SimpleNamespace(max_new_tokens=64))


def _decode(policy, rows):
    held = policy.held_rows(rows)
    active = [s for s in rows if s.seq_id not in held]
    assert active
    policy.after_dispatch(active, None)
    return held


def test_deferred_request_has_a_bounded_wait_across_churn():
    policy = DecodePhasePolicy()
    rows = [_request(i) for i in range(32)]
    policy.positions = {i: 510 + int(i >= 24) for i in range(32)}
    assert not policy.held_rows(rows, has_waiters=True)
    first = policy.held_rows(rows)
    assert first == set(range(24, 32))
    policy.after_dispatch([s for s in rows if s.seq_id not in first], None)
    assert len({p % 4 for p in policy.positions.values()}) == 1
    assert not policy.held_rows(rows)
    rows[0] = _request(32)
    policy.positions[32] = 512
    assert not first.intersection(policy.held_rows(rows))


def test_mixed_prefill_during_alignment_keeps_resident_clock():
    policy = DecodePhasePolicy()
    rows = [_request(i) for i in range(24)]
    policy.positions = {0: 100, 1: 101, 2: 102}
    assert _decode(policy, rows[:3]) == {1, 2}
    # The residents advance during mixed prefill. Replanning from scratch
    # would delay rows 1 and 2 again and used to veto the whole transition.
    prompt_lens = [100] * 10 + [101] * 2 + [102] * 6 + [103] * 3
    info = SimpleNamespace(history_lengths=[0] * 21, query_lengths=prompt_lens)
    policy.after_dispatch(rows, SimpleNamespace(num_decode_requests=3, sequence_info=info))
    assert list(policy.positions.values()) == [102, 102, 103] + prompt_lens
    for _ in range(3):
        assert not {0, 1}.intersection(_decode(policy, rows))
    assert len({p % 4 for p in policy.positions.values()}) == 1
    for _ in range(4):
        assert not _decode(policy, rows)


def test_admissions_and_departures_do_not_restart_wait_budget():
    policy = DecodePhasePolicy()
    rows = [_request(i) for i in range(4)]
    policy.positions = {i: 100 + i for i in range(4)}
    holds = [0] * 32
    for i in range(4, len(holds)):
        for seq_id in _decode(policy, rows):
            holds[seq_id] += 1
        # Drop the oldest resident and admit a new prompt every step,
        # alternating pure prefill and mixed prefill.
        rows = rows[1:]
        policy.forget_finished({s.seq_id for s in rows})
        mixed = bool(i % 2)
        current = rows if mixed else []
        info = SimpleNamespace(history_lengths=[64], query_lengths=[12 + i // 2 % 4])
        fresh = _request(i)
        policy.after_dispatch(current + [fresh],
                              SimpleNamespace(num_decode_requests=len(current), sequence_info=info))
        rows.append(fresh)
    assert 0 < max(holds) <= 3
    for _ in range(3):
        for seq_id in _decode(policy, rows):
            holds[seq_id] += 1
    assert max(holds) <= 3
    assert len({p % 4 for p in policy.positions.values()}) == 1
    policy.forget_finished(set())
    assert not policy.positions and policy.target_phase is None and not policy.plan


def test_lookahead_includes_the_costliest_transition_after_admission():
    """Anchor rows keep moving, including across the phase wrap."""
    for anchor in range(4):
        for budget in (8, 16, 64):
            policy = DecodePhasePolicy()
            rows = [_request(i) for i in range(3)]
            # The residents have converged. A new row is one token behind,
            # so it has to sit out three steps to meet their moving phase.
            policy.target_phase = anchor
            policy.positions = {0: 100 + anchor, 1: 100 + anchor, 2: 99 + anchor}
            rows[2].sampling_param.max_new_tokens = budget
            held = [_decode(policy, rows) for _ in range(3)]
            if budget <= 16:
                assert not any(held)
            else:
                assert held == [{2}, {2}, {2}]
                assert len({p % 4 for p in policy.positions.values()}) == 1
            assert not _decode(policy, rows)


def test_prefetched_token_is_not_part_of_the_alignment_budget():
    policy = DecodePhasePolicy()
    rows = [_request(i) for i in range(2)]
    policy.target_phase = 0
    policy.positions = {0: 100, 1: 99}
    # At this phase the fifth saved launch would require all 20 future
    # steps. One of those tokens has already been sampled on the worker.
    rows[0].sampling_param.max_new_tokens = 20
    rows[0].output_pending = True
    assert not _decode(policy, rows)


def test_replanning_retains_short_request_cost_guard():
    policy = DecodePhasePolicy()
    rows = [_request(i) for i in range(3)]
    policy.positions = {0: 100, 1: 101}
    assert _decode(policy, rows[:2]) == {1}
    policy.positions[2] = 100
    rows[2].num_new_tokens = 60
    assert not _decode(policy, rows)


def test_prefill_order_only_changes_for_fewer_occupied_phases():
    policy = DecodePhasePolicy(align=False)
    policy.positions[200] = 512
    waiting = [SimpleNamespace(seq_id=i, num_valid_ids=v) for i, v in enumerate([5, 4, 4])]
    reorderer = SimpleNamespace(
        prefill_scheduler=SimpleNamespace(scheduler_config=SimpleNamespace(max_batches=2),
                                          load_coordinator=SimpleNamespace(is_remote_ready=lambda seq: False),
                                          _prefill_admission_token_count=lambda seq: seq.num_valid_ids),
        _get_reorder_info=lambda seq: SimpleNamespace(is_nonfinal_long_prefill=False))
    turn = SimpleNamespace(allows_nonfinal_long_prefill=True)
    for _ in range(3):
        ordered = policy.order_prefill(waiting, 2, 16, reorderer, False, turn)
        assert [s.seq_id for s in ordered] == [1, 2, 0]
    assert policy.order_prefill(waiting, 2, 16, reorderer, False, turn) == waiting


def test_public_phase_scheduling_modes():
    import pytest

    from lmdeploy import PytorchEngineConfig

    assert PytorchEngineConfig().decode_phase_scheduling == 'align'
    for mode in ('off', 'admission', 'align'):
        assert PytorchEngineConfig(decode_phase_scheduling=mode).decode_phase_scheduling == mode
    # Ascend resolves the default to 'off'; explicit 'align' stays opt-in.
    assert PytorchEngineConfig(device_type='ascend').decode_phase_scheduling == 'off'
    assert PytorchEngineConfig(device_type='ascend',
                               decode_phase_scheduling='align').decode_phase_scheduling == 'align'
    with pytest.raises(ValueError, match='decode_phase_scheduling'):
        PytorchEngineConfig(decode_phase_scheduling='unknown')


def test_default_phase_scheduling_scoped_to_four_token_clock():
    from lmdeploy import PytorchEngineConfig
    from lmdeploy.pytorch.config import EngineRole
    from lmdeploy.pytorch.engine.inputs_maker import InputsMakerConfig

    def make_engine(period):
        return SimpleNamespace(
            engine_config=PytorchEngineConfig(),
            specdecode_config=None,
            dist_config=SimpleNamespace(dp=1),
            misc_config=SimpleNamespace(enable_chunked_prefill=False),
            cache_config=SimpleNamespace(
                max_batches=8, max_prefill_token_num=4096, role=EngineRole.Hybrid,
                block_size=64, kernel_block_size=64, window_size=-1,
                enable_prefix_caching=False, prefix_cache_decode_state_interval=0,
                states_shapes=[], prefill_checkpoint_policy=None, prefill_chunk_policy=None,
                prefix_cache_save_prompt_tail=False, enable_decode_checkpoints=False,
            ),
            model_config=SimpleNamespace(
                decode_phase_period=period, requires_sequence_info=period == 4,
                supports_mixed_prefill=period == 4, use_mrope=False, enable_replayssm=False,
            ),
        )

    assert InputsMakerConfig.from_engine(make_engine(4)).decode_phase_scheduling == 'align'
    assert InputsMakerConfig.from_engine(make_engine(0)).decode_phase_scheduling == 'off'


def _observability_fake_engine(mode='align', period=4, dp=1, spec_decoding=False, role=None):
    from lmdeploy import PytorchEngineConfig
    from lmdeploy.pytorch.config import EngineRole

    return SimpleNamespace(
        engine_config=PytorchEngineConfig(decode_phase_scheduling=mode),
        specdecode_config=(object() if spec_decoding else None),
        dist_config=SimpleNamespace(dp=dp),
        misc_config=SimpleNamespace(enable_chunked_prefill=False),
        scheduler=SimpleNamespace(state_manager=None),
        cache_config=SimpleNamespace(
            max_batches=8, max_prefill_token_num=4096,
            role=EngineRole.Hybrid if role is None else role,
            block_size=64, kernel_block_size=64, window_size=-1,
            enable_prefix_caching=False, prefix_cache_decode_state_interval=0,
            states_shapes=[], prefill_checkpoint_policy=None, prefill_chunk_policy=None,
            prefix_cache_save_prompt_tail=False, enable_decode_checkpoints=False,
        ),
        model_config=SimpleNamespace(
            decode_phase_period=period, requires_sequence_info=period == 4,
            supports_mixed_prefill=period == 4, use_mrope=False, enable_replayssm=False,
        ),
    )


def _observability_inputs_maker(mode, device_type='cuda'):
    from lmdeploy.pytorch.config import EngineRole
    from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync, InputsMakerConfig

    config = InputsMakerConfig(
        max_batches=8, max_prefill_token_num=4096, role=EngineRole.Hybrid,
        block_size=64, kernel_block_size=64, window_size=-1,
        enable_prefix_caching=False, prefix_cache_decode_state_interval=0,
        decode_phase_scheduling=mode, device_type=device_type)
    dummy = SimpleNamespace(device_type='cpu')
    return InputsMakerAsync(
        executor=dummy,
        scheduler=SimpleNamespace(),
        state_checkpoints=SimpleNamespace(),
        adapter_manager=SimpleNamespace(),
        engine_strategy=SimpleNamespace(),
        sampling_strategy=SimpleNamespace(),
        model_agent_strategy=SimpleNamespace(),
        config=config,
        compact_state_manager=None,
    )


def test_effective_decode_phase_scheduling_is_derived_from_policy():
    from lmdeploy.pytorch.config import EngineRole
    from lmdeploy.pytorch.engine.inputs_maker import (
        get_effective_decode_phase_scheduling,
        logger as inputs_maker_logger,
    )

    # Live InputsMakerAsync: OFF keeps the attribute but policy is None.
    off_maker = _observability_inputs_maker('off')
    assert hasattr(off_maker, 'decode_phase_policy') and off_maker.decode_phase_policy is None
    assert off_maker.effective_decode_phase_scheduling == 'off'
    assert _observability_inputs_maker('admission').effective_decode_phase_scheduling == 'admission'
    assert _observability_inputs_maker('align').effective_decode_phase_scheduling == 'align'

    # Pre-loop fallback mirrors the exact instantiation predicate.
    assert get_effective_decode_phase_scheduling(_observability_fake_engine('off')) == 'off'
    assert get_effective_decode_phase_scheduling(_observability_fake_engine('admission')) == 'admission'
    assert get_effective_decode_phase_scheduling(_observability_fake_engine('align')) == 'align'
    assert get_effective_decode_phase_scheduling(_observability_fake_engine('align', period=0)) == 'off'
    assert get_effective_decode_phase_scheduling(_observability_fake_engine('align', dp=2)) == 'off'
    assert get_effective_decode_phase_scheduling(
        _observability_fake_engine('align', spec_decoding=True)) == 'off'
    assert get_effective_decode_phase_scheduling(
        _observability_fake_engine('align', role=EngineRole.Prefill)) == 'off'

    # Once the engine loop exists, the live policy is authoritative.
    live = SimpleNamespace(_engine_loop=SimpleNamespace(
        inputs_maker=SimpleNamespace(effective_decode_phase_scheduling='admission')))
    assert get_effective_decode_phase_scheduling(live) == 'admission'

    # WARN only for explicit Ascend align (CUDA default align is silent).
    warnings = []
    orig_warning = inputs_maker_logger.warning
    inputs_maker_logger.warning = lambda msg, *args, **kwargs: warnings.append(msg)
    try:
        _observability_inputs_maker('off', 'ascend')
        _observability_inputs_maker('admission', 'ascend')
        assert warnings == []
        _observability_inputs_maker('align', 'cuda')
        assert warnings == []
        _observability_inputs_maker('align', 'ascend')
    finally:
        inputs_maker_logger.warning = orig_warning
    assert len(warnings) == 1
    assert '-23 questions' in warnings[0] and '-38 questions' in warnings[0]
    assert 'explicit opt-in' in warnings[0]
