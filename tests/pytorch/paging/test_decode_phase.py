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


def test_deferred_request_has_a_bounded_wait_across_churn():
    policy = DecodePhasePolicy()
    def request(i):
        return SimpleNamespace(seq_id=i, num_new_tokens=0, return_logits=False, return_routed_experts=False,
                               return_ce_loss=False, sampling_param=SimpleNamespace(max_new_tokens=64))
    rows = [request(i) for i in range(32)]
    policy.positions = {i: 510 + int(i >= 24) for i in range(32)}
    assert not policy.held_rows(rows, has_waiters=True)
    first = policy.held_rows(rows)
    assert first == set(range(24, 32))
    policy.after_dispatch([s for s in rows if s.seq_id not in first], None)
    assert len({p % 4 for p in policy.positions.values()}) == 1
    assert not policy.held_rows(rows)
    rows[0] = request(32)
    policy.positions[32] = 512
    assert not first.intersection(policy.held_rows(rows))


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
