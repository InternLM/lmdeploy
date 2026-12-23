import pytest

from lmdeploy.pytorch.messages import UpdateTokenMode


@pytest.mark.parametrize('bi', [True, False])
def test_generated_kv_identity_is_not_reused_as_new_prompt(ssm_scheduler, bi):
    s=ssm_scheduler
    s.seq_meta.enable_batch_invariant=bi
    tokens=[1]*32+[2]*32
    producer=s.add_session(601).add_sequence(tokens[:32])
    producer.update_token_ids(tokens[32:],mode=UpdateTokenMode.DECODE)
    s.block_manager.allocate(producer)
    s.block_trie.allocate(producer)
    assert s.block_trie.state_checkpoints.reserve_save(producer,step=48)>=0
    assert s.block_trie.state_checkpoints.publish_save(producer)
    producer_node=producer.prefix_cache.trie_cursor
    producer_path={}
    while producer_node.parent is not None:
        producer_path[producer_node.prefix_len]=producer_node
        producer_node=producer_node.parent
    # The same IDs now belong entirely to a new prompt, not generated history.
    consumer=s.add_session(602).add_sequence(tokens+[3]*16)
    s.block_trie.match(consumer)
    if bi:
        assert consumer.num_history_ids==0
        assert not consumer.prefix_cache.restore.is_selected
    s.block_manager.allocate(consumer)
    s.block_trie.allocate(consumer)
    # Rejecting a recurrent-state checkpoint alone must not relabel its old
    # generated KV as the canonical trie identity for newly-prefilled rows.
    consumer_node=consumer.prefix_cache.trie_cursor
    consumer_path={}
    while consumer_node.parent is not None:
        consumer_path[consumer_node.prefix_len]=consumer_node
        consumer_node=consumer_node.parent
    if bi:
        assert consumer_path[48] is not producer_path[48]
    generated_aliases = {
        index: block for index, block in consumer.prefix_cache.recompute_overlap.trie_block_map.items() if index >= 2
    }
    if bi:
        assert not generated_aliases,generated_aliases
    else:
        assert consumer.num_history_ids==48


@pytest.mark.parametrize('bi,prompt_end,start,end,expected', [
    (True,32,0,16,None),
    (True,32,16,32,None),
    (True,32,32,48,0),
    (True,35,32,48,3),
    (True,32,48,64,0),
    (True,64,32,48,None),
    (False,32,32,48,None),
])
def test_kv_origin_is_block_local_and_preserves_other_identities(bi,prompt_end,start,end,expected):
    from types import SimpleNamespace

    from lmdeploy.pytorch.paging.block_trie.trie import BlockTrie
    from lmdeploy.pytorch.prefix_cache_state import PrefixArithmeticOrigin, TokenLookahead
    existing=(TokenLookahead(end,(7,)),)
    seq=SimpleNamespace(_seq_meta=SimpleNamespace(enable_batch_invariant=bi),
        num_valid_ids=80,num_new_tokens=80-prompt_end,
        get_prefix_cache_extra_identity=lambda start,end:existing)
    result=BlockTrie._get_block_extra_identity(seq,start,end)
    assert result==existing+(() if expected is None else (PrefixArithmeticOrigin(expected),))
