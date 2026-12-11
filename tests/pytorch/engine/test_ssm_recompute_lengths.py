from types import SimpleNamespace

from lmdeploy.pytorch.engine.inputs_maker import _get_ssm_recompute_lengths


def seq(valid,generated,history):
    return SimpleNamespace(num_valid_ids=valid,num_new_tokens=generated,num_history_ids=history)


def test_original_prefill_is_unchanged():
    assert _get_ssm_recompute_lengths([seq(1280,0,0)],[1280]) is None
    assert _get_ssm_recompute_lengths([seq(1280,0,1024)],[256]) is None


def test_eviction_distinguishes_original_prompt_and_generated_history():
    assert _get_ssm_recompute_lengths([seq(1344,64,0)],[1344]) == ((1344,1280),)
    assert _get_ssm_recompute_lengths([seq(1344,64,1024)],[320]) == ((320,256),)


def test_chunk_before_generated_history_uses_normal_prefill():
    assert _get_ssm_recompute_lengths([seq(1344,64,0)],[1024]) is None


def test_replay_from_generated_checkpoint_and_mixed_batch():
    assert _get_ssm_recompute_lengths([seq(1408,128,1344),seq(32,0,0)],[64,32]) == ((64,0),(32,32))


def test_recompute_plan_moves_with_inputs_but_is_not_decode_state():
    import torch

    from lmdeploy.pytorch.model_inputs import ModelInputs
    plan=((3,2),)
    inputs=ModelInputs(input_ids=torch.tensor([[1,2,3]]),seq_length=torch.tensor([3]),
        history_lengths=torch.tensor([0]),block_offsets=torch.tensor([[1]]),
        is_decoding=True,num_ignored_history=torch.tensor([0]),max_q_seqlen=3,
        max_kv_seqlen=3,sum_kv_seqlen=3,ssm_recompute_lengths=plan)
    moved=inputs.to_device('cpu')
    assert moved.ssm_recompute_lengths==plan
    assert moved.step(torch.tensor([[4,5,6]])).ssm_recompute_lengths is None


def test_multiturn_checkpoint_never_exports_unwritten_chunk_state():
    from lmdeploy.pytorch.engine.inputs_maker import _can_save_recompute_checkpoint

    # Native chunk tile starts at row 72, not at a packed/global multiple of 64.
    phase = ((32, 72),)
    assert not _can_save_recompute_checkpoint(160, phase, 128)
    for step in [32, 48, 72, 136, 160]:
        assert _can_save_recompute_checkpoint(160, phase, step)


def test_multiple_prompt_seams_coexist_with_recurrent_intervals():
    from lmdeploy.pytorch.prefix_cache_state import arithmetic_phase, phase_segments, recurrent_spans

    row = seq(78, 0, 0)
    row.past_recurrent_spans = ((49, 54),)
    row.past_prefill_ends = (32, 65)
    phase = arithmetic_phase(row, 0, 78)
    assert list(phase_segments(78, phase)) == [(0, 32, 32), (32, 22, 17), (54, 11, 11), (65, 13, 13)]
    assert recurrent_spans(78, phase) == ((49, 54),)
    assert list(phase_segments(15, arithmetic_phase(row, 50, 65))) == [(0, 4, 0), (4, 11, 11)]
