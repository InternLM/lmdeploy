"""CPU contracts for BI sampling and committed speculative positions."""

from types import SimpleNamespace

import torch


def enable(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import batch_invariant

    monkeypatch.setattr(batch_invariant, '_BATCH_INVARIANT_POLICY_ENABLED', True)


def policy(ks):
    from lmdeploy.pytorch.engine.logits_process import SamplingInputs

    return SamplingInputs(
        batch_size=len(ks),
        max_top_k=max(ks) if min(ks) > 0 else 0,
        has_greedy=1 in ks,
        top_k=None if len(set(ks)) == 1 else torch.tensor(ks),
    )


def test_mixed_greedy_tie(monkeypatch):
    enable(monkeypatch)
    from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor

    scores, ids = FusedLogitsProcessor(policy([1, 4]))._filter_sorted_logits(torch.zeros(2, 16))
    assert int(ids[0, scores[0].argmax()]) == 0


def test_top7_probability_independent(monkeypatch):
    enable(monkeypatch)
    from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor

    x = torch.randn(1, 257, generator=torch.Generator().manual_seed(123))
    sa, ia = FusedLogitsProcessor(policy([7]))._filter_sorted_logits(x)
    sb, ib = FusedLogitsProcessor(policy([7, 129]))._filter_sorted_logits(x.repeat(2, 1))
    pa = torch.zeros_like(x).scatter(1, ia, sa.softmax(-1))
    pb = torch.zeros_like(x.repeat(2, 1)).scatter(1, ib, sb.softmax(-1))
    assert torch.equal(pa[0], pb[0])


def test_shared_normalization(monkeypatch):
    enable(monkeypatch)
    from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor

    obj = FusedLogitsProcessor(policy([7, 129]))
    x = torch.randn(2, 257, generator=torch.Generator().manual_seed(13))
    p, ids = obj.get_probs(x)
    assert torch.equal(torch.zeros_like(x).scatter(1, ids, p), obj.filter_probs(x))


def test_spec_offset_commits_accepted_tokens():
    from lmdeploy.pytorch.engine.logits_process import SamplingInputsDelta
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs
    from lmdeploy.pytorch.strategies.ar_spec.step_inputs import ARSpecStepInputs

    class Inputs:
        seq_length = torch.tensor([6, 6, 6])

        def step(self, ids, lens, ssm_state_cursor=None):
            return self

    class Stop:
        def clone(self):
            return self

    delta = SamplingInputsDelta(
        num_ignore_eos=torch.tensor([10, 10, 10]), random_offsets=torch.tensor([4096, 4096, 4096])
    )
    extra = ARSpecExtraInputs(
        output_draft_token_ids=torch.zeros(3, 5, dtype=torch.long), num_rejected_tokens=torch.tensor([5, 3, 0])
    )
    state = ARSpecStepInputs(_num_spec_tokens=5)
    state.step_decode(Inputs(), extra, Stop(), delta, torch.tensor([1, 2, 3]), None, None)
    assert state.sampling_delta.random_offsets.tolist() == [4097, 4099, 4102]
    assert state.sampling_delta.num_ignore_eos.tolist() == [9, 7, 4]


def test_spec_min_tokens_positions():
    from lmdeploy.pytorch.engine.logits_process import SamplingInputs
    from lmdeploy.pytorch.spec_decode.spec_agent import _expand_sampling_inputs

    obj = SamplingInputs(batch_size=1, num_ignore_eos=torch.tensor([2]), random_offsets=torch.tensor([100]))
    expanded = _expand_sampling_inputs(obj, 6)
    assert expanded.random_offsets.tolist() == [100, 101, 102, 103, 104, 105]
    assert expanded.num_ignore_eos.tolist() == [2, 1, 0, -1, -2, -3]


def test_bf16_ep_scope_only_after_implementation():
    from lmdeploy.pytorch.backends.cuda.batch_invariant import validate_batch_invariant_quantization

    config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type='glm5_next'),
        dtype=torch.bfloat16,
        quant_config=SimpleNamespace(quant_method=None),
    )
    for ep in [4, 8]:
        validate_batch_invariant_quantization(config, ep_size=ep)


def test_default_backend_rng_request_identity():
    from lmdeploy.pytorch.backends.default.rejection_sampling import DefaultRejectionSamplingImpl

    impl = DefaultRejectionSamplingImpl()

    def run(b, row):
        seed = torch.full((b,), 222, dtype=torch.long)
        seed[row] = 111
        z = impl.forward(
            torch.zeros(b, 3, 17),
            torch.zeros(b, 3, dtype=torch.long),
            torch.zeros(b, dtype=torch.long),
            is_greedy=None,
            random_seeds=seed,
            random_offsets=torch.full((b,), 4096, dtype=torch.long),
        )
        return [a[row] for a in z]

    state = torch.random.get_rng_state()
    a = run(1, 0)
    b = run(2, 1)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert torch.equal(state, torch.random.get_rng_state())
