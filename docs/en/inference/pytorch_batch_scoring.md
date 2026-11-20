# PyTorch batch submission and input-token scoring

The in-process PyTorch `EngineInstance.async_batch_infer` interface accepts token IDs and one `GenerationConfig` per request. It creates fresh sessions, confirms registration, enqueues every message together, then collects results in input order. A submission can exceed `max_batch_size`: the existing scheduler controls admission and cache capacity. This guarantee is different from the concurrent, per-request submission of `pipeline(list)`.

Use one persistent event loop for the engine. Session IDs must be unique within a batch and must not already exist. Concurrent submissions can share an engine when they all score or all generate. Await their completion before switching modes. An overlapping submission in the other mode raises `ValueError` before any sessions are registered. The interface owns and ends its sessions, so cache preservation, migration, and continued chat sessions are excluded. Multiprocess engine wrappers do not implement this batch primitive.

```python
import asyncio
from contextlib import suppress

from lmdeploy import GenerationConfig, PytorchEngineConfig
from lmdeploy.pytorch.engine import Engine


async def main():
    engine = Engine(
        '/path/to/model',
        engine_config=PytorchEngineConfig(
            tp=1,
            max_batch_size=8,
            enable_prefix_caching=False,
            logprobs_mode='raw_logprobs',
        ),
    )
    instance = engine.create_instance()
    try:
        outputs = await instance.async_batch_infer(
            session_ids=[10, 11],
            input_ids=[[100, 200, 300], [400, 500, 600, 700]],
            gen_configs=[
                GenerationConfig(max_new_tokens=8),
                GenerationConfig(max_new_tokens=16),
            ],
        )
        # Each EngineOutput contains the complete generated token_ids and
        # terminal status; check status before consuming its result.
        for output in outputs:
            print(output.status, output.token_ids)

        scores = await instance.async_batch_infer(
            session_ids=[12],
            input_ids=[[100, 200, 300]],
            gen_configs=[GenerationConfig(
                max_new_tokens=0,
                logprobs=0,
                logprob_start_len=1,
                logprob_extra_token_ids=[400, 500],
                return_token_ranks=True,
            )],
        )
        print(scores[0].logprobs, scores[0].token_ranks)
    finally:
        engine.close()
        with suppress(asyncio.CancelledError):
            await engine.wait_tasks()


asyncio.run(main())
```

For input IDs `[t0, t1, ..., tN]`, hidden position `i` predicts `t(i+1)`. `logprob_start_len` is the first **source** position, relative to this request. The example scores token `300` using hidden position 1, and also returns scores for candidate IDs `400` and `500` at that same position. No token is generated. To score a continuation after a context of length `C`, concatenate context and continuation and use `logprob_start_len=C-1`.

Each output row is a dictionary from token ID to score. Repeated target positions remain separate rows; repeated candidate IDs share the same dictionary entry. `logprobs=K` additionally returns the top K vocabulary entries, while each request receives only its own candidate IDs and requested K. Scores use the complete vocabulary denominator, without sampling temperature, penalties, filtering, or other generation modifiers. `logprobs_mode='raw_logits'` returns unnormalized model logits instead.

When `return_token_ranks=True`, `EngineOutput.token_ranks` has the same row and token-key layout. The rank of a target is `1 + count(raw_logit > target_raw_logit)`. Tied maxima therefore all have rank 1. This option requires scoring-only input logprobs and is currently exposed through the low-level PyTorch engine output, not the OpenAI response schema.

The scoring path projects at most 128 selected hidden rows at once, preserves the model LM head dtype, and immediately reduces each vocabulary tile in FP32. It retains compact scores, optional ranks, and at most one raw logits row for the next prefill chunk's boundary token. It does not materialize all selected rows' vocabulary logits before splitting. Temporary logits memory is bounded by the tile size; returned-result memory still scales with the number of scored positions and requested candidates. Explicit full-logits output and the separate `return_ppl` path are not changed by this interface.

Cancelling the batch task waits for collector shutdown and session-release acknowledgements before raising `CancelledError`, including repeated cancellations during cleanup. Consumer exceptions release the batch's sessions too; existing sessions owned by other callers are preserved. If the engine terminates, terminal outputs report an error and the batch releases its remaining scheduler ownership after the request loop has stopped. A fatal model/worker error requires a new engine; it is not a recoverable generation error.

## Mixed prefill and decode

NCP text generation automatically combines admitted prefills with retained decode requests when they fit the same `max_prefill_token_num` budget. For example, two ongoing requests contribute one token each while a new request contributes seven prompt tokens, producing one nine-row model forward and three sampling rows. The scheduler still owns request admission, state slots, and KV pages. The worker keeps the ongoing requests' next tokens and sampling counters on device; every request advances once.

This applies to ordinary AR generation on a single hybrid engine. Non-final long-prefill chunks keep their exclusive execution path; a final chunk can join decode when budget permits. Scoring, explicit prompt logits/CE/routed-expert output, multimodal inputs, speculative decoding, distributed DP/PD, and compact/prefix-cache or connector execution keep their existing paths. Other models must explicitly declare support before using mixed execution. No new caller configuration is required for NCP.

Cancellation, completion, and capacity preemption remove requests from the retained batch before the next merged forward. Newly admitted requests use their allocated slot and page identities, independently of batch order. Released pages/slots can be allocated to another request; this is distinct from reusing a semantic prompt prefix. NCP prefix caching remains disabled until complete recurrent/concept-state restoration is supported.
