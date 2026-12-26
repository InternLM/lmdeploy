import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('sampler_name', [
    'greedy_rejection_sample',
    'random_rejection_sample',
    'sample_recovered_tokens',
])
@pytest.mark.parametrize('output_shape', [(2, 4), (4, 3), (5, 4), (4, 5), (16,), (4, 4, 1)])
def test_rejection_sampling_rejects_invalid_output_shape(sampler_name, output_shape):
    from lmdeploy.pytorch.kernels.cuda import rejection_sampling

    batch_size, num_spec_tokens, vocab_size = 4, 3, 8
    # Keep even the unchecked kernel's writes inside this allocation on a
    # regressed build, so a failing test cannot corrupt unrelated GPU memory.
    storage = torch.full((128,), -99, dtype=torch.long, device='cuda')
    output_size = 1
    for size in output_shape:
        output_size *= size
    output = storage[32:32 + output_size].view(output_shape)
    draft = torch.ones((batch_size, num_spec_tokens), dtype=torch.long, device='cuda')
    rejected = torch.ones(batch_size, dtype=torch.long, device='cuda')
    last = torch.full((batch_size,), -1, dtype=torch.long, device='cuda')
    kwargs = dict(
        output_token_ids=output,
        num_rejected_tokens=rejected,
        last_token_ids=last,
        draft_token_ids=draft,
        is_greedy=None,
    )
    if sampler_name == 'greedy_rejection_sample':
        kwargs['target_token_ids'] = draft.clone()
    else:
        probs = torch.zeros((batch_size, num_spec_tokens, vocab_size), device='cuda')
        # Random rejection accepts every draft; recovery replaces a rejected
        # draft with token 2. Both paths therefore exercise output stores.
        probs[..., 2 if sampler_name == 'sample_recovered_tokens' else 1] = 1
        kwargs.update(
            draft_probs=None,
            target_probs=probs,
            random_seeds=torch.arange(batch_size, device='cuda'),
            random_offsets=torch.zeros(batch_size, dtype=torch.long, device='cuda'),
        )
    if sampler_name != 'sample_recovered_tokens':
        kwargs['bonus_token_ids'] = torch.full((batch_size,), 2, dtype=torch.long, device='cuda')

    with pytest.raises(ValueError, match='output_token_ids'):
        getattr(rejection_sampling, sampler_name)(**kwargs)
    torch.cuda.synchronize()
    assert (storage == -99).all()
    assert (rejected == 1).all()
    assert (last == -1).all()
