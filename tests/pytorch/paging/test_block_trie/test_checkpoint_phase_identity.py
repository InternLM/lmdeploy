import pytest

from lmdeploy.pytorch.messages import UpdateTokenMode


@pytest.mark.parametrize(
    'bi,producer_generated,consumer_generated,expected',
    [
        (True, True, False, 0),
        (True, True, True, 48),
        (True, False, False, 48),
        (False, True, False, 48),
        (True, False, True, 0),
    ],
)
def test_checkpoint_matches_numerical_phase_origin(ssm_scheduler, bi, producer_generated, consumer_generated, expected):
    s = ssm_scheduler
    s.seq_meta.enable_batch_invariant = bi
    tokens = [1] * 32 + [2] * 32
    producer = s.add_session(501).add_sequence(tokens[:32] if producer_generated else tokens)
    if producer_generated:
        producer.update_token_ids(tokens[32:], mode=UpdateTokenMode.DECODE)
    s.block_manager.allocate(producer)
    s.block_trie.allocate(producer)
    assert s.block_trie.state_checkpoints.reserve_save(producer, step=48) >= 0
    assert s.block_trie.state_checkpoints.publish_save(producer)
    consumer_tokens = tokens[:48] + [3] * 32
    consumer = s.add_session(502).add_sequence(consumer_tokens[:32] if consumer_generated else consumer_tokens)
    if consumer_generated:
        consumer.update_token_ids(consumer_tokens[32:], mode=UpdateTokenMode.DECODE)
    consumer.set_step(0)
    s.block_trie.match(consumer)
    assert consumer.num_history_ids == expected
    if expected:
        assert consumer.prefix_cache.restore.is_selected
    else:
        assert not consumer.prefix_cache.restore.is_selected


@pytest.mark.parametrize('enabled,has_state', [(False, False), (False, True), (True, False), (True, True)])
def test_engine_propagates_bi_only_for_recurrent_state(enabled, has_state):
    from types import SimpleNamespace

    from lmdeploy.pytorch.engine.engine import _build_seq_meta

    meta = _build_seq_meta(
        SimpleNamespace(use_mrope=False),
        SimpleNamespace(block_size=16, states_shapes=[('state',)] if has_state else []),
        None,
        None,
        enable_batch_invariant=enabled,
    )
    assert meta.enable_batch_invariant is (enabled and has_state)


def test_multiturn_preserves_checkpoint_identity_and_recompute(ssm_scheduler):
    from lmdeploy.pytorch.engine.inputs_maker import _get_ssm_recompute_lengths

    scheduler = ssm_scheduler
    scheduler.seq_meta.enable_batch_invariant = True
    seq = scheduler.add_session(701).add_sequence([1] * 32)
    for _ in range(33):
        seq.update_token_ids([2], mode=UpdateTokenMode.DECODE)
    trie = scheduler.block_trie
    key = trie._get_block_extra_identity(seq, 32, 48)
    scheduler.block_manager.allocate(seq)
    trie.allocate(seq)
    assert trie.state_checkpoints.reserve_save(seq, step=48) >= 0
    assert trie.state_checkpoints.publish_save(seq)

    seq.update_token_ids([3] * 16, mode=UpdateTokenMode.INPUTS)
    assert key and trie._get_block_extra_identity(seq, 32, 48) == key
    assert not trie._get_block_extra_identity(seq, 64, 80)  # sampled, not yet forwarded
    seq.set_step(0)
    assert _get_ssm_recompute_lengths([seq], [81]) == ((81, ((32, 64),)),)
    seq.set_step(60)
    assert _get_ssm_recompute_lengths([seq], [12]) == ((12, ((0, 4),)),)
    # Independent consumer: equal tokens and same old decode origins can restore;
    # an all-prompt copy of the very same tokens must not get this checkpoint.
    for sid, same in [(702, True), (703, False)]:
        peer = scheduler.add_session(sid).add_sequence([1] * 32 if same else [1] * 32 + [2] * 33 + [3] * 16)
        if same:
            for _ in range(33):
                peer.update_token_ids([2], mode=UpdateTokenMode.DECODE)
            peer.update_token_ids([3] * 16, mode=UpdateTokenMode.INPUTS)
        peer.set_step(0)
        trie.match(peer)
        assert peer.num_history_ids == (48 if same else 0)


@pytest.mark.parametrize('budget', [0, 1])
def test_adjacent_prompt_turns_retain_seam_without_coloring_sample_as_decode(ssm_scheduler, budget):
    from lmdeploy.pytorch.prefix_cache_state import arithmetic_phase, phase_segments, recurrent_spans

    sched = ssm_scheduler
    sched.seq_meta.enable_batch_invariant = True
    a = sched.add_session(910).add_sequence([1] * 32)
    a.update_token_ids([2] * budget, mode=UpdateTokenMode.PREFILL)
    a.state.release_paging_resources()
    a.update_token_ids([3] * 16, mode=UpdateTokenMode.INPUTS)
    length = 48 + budget
    b = sched.add_session(911).add_sequence(a.all_ids.tolist())
    origin = arithmetic_phase(a, 0, length)
    assert recurrent_spans(length, origin) == ()  # sampled token has not been decode-forwarded
    assert list(phase_segments(length, origin)) == [(0, 32, 32), (32, length - 32, length - 32)]
    assert arithmetic_phase(b, 0, length) == length
    block_key = sched.block_trie._get_block_extra_identity
    assert block_key(a, 16, 32) == block_key(b, 16, 32)
    assert block_key(a, 32, 48) != block_key(b, 32, 48)
    assert arithmetic_phase(a, 32, 48) == 16  # hot path starts at the seam


@pytest.mark.parametrize('same_seam', [False, True])
def test_checkpoint_after_prompt_seam_is_not_reused_by_flat_prompt(ssm_scheduler, same_seam):
    s = ssm_scheduler
    s.seq_meta.enable_batch_invariant = True

    def make(sid, seam):
        seq = s.add_session(sid).add_sequence([1] * (32 if seam else 64))
        if seam:
            seq.update_token_ids([], mode=UpdateTokenMode.PREFILL)
            seq.update_token_ids([1] * 32, mode=UpdateTokenMode.INPUTS)
        seq.set_step(0)
        return seq

    a = make(920, True)
    s.block_manager.allocate(a)
    s.block_trie.allocate(a)
    assert s.block_trie.state_checkpoints.reserve_save(a, step=48) >= 0
    assert s.block_trie.state_checkpoints.publish_save(a)
    b = make(921, same_seam)
    s.block_trie.match(b)
    assert b.num_history_ids == (48 if same_seam else 0)
    assert b.prefix_cache.restore.is_selected == same_seam
