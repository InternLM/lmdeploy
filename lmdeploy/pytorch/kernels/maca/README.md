# Native MACA Kernels

This directory holds MetaX MACA (C500/C550/C600, `warp_size=64`) kernels used by
`lmdeploy.pytorch.backends.maca` without requiring `dlinfer`.

## Provenance and Licenses

- `fused_moe.py`: Migrated from `DeepLink-org/dlinfer`
  (`dlinfer/vendor/maca/fused_moe.py` at `3b9096341a41e9d067104a39d914e47ca2d7ec50`),
  originally adapted from vLLM (Apache-2.0), extended for LMDeploy `expert_offset`
  (EP), TP sharding, `int64`/`int32` `topk_ids`, and optional `mcoplib` acceleration.
- `context_flashattention.py`: Migrated from `DeepLink-org/dlinfer`
  (`dlinfer/vendor/maca/context_flashattention.py` at `3b9096341a41e9d067104a39d914e47ca2d7ec50`),
  originally adapted from LightLLM (Apache-2.0) with MetaX `BASE_BLOCK=16` tuning.
- `rms_norm_gated.py`: Adapted from LMDeploy Ascend Triton gated RMSNorm
  (`lmdeploy/pytorch/kernels/ascend/triton_ops/rms_norm_gated.py`), originally from
  `vllm-project/vllm-ascend` / `fla-org/flash-linear-attention` (Apache-2.0 / MIT).
- `gated_delta_rule.py`: Uses `fla.ops.gated_delta_rule.chunk_gated_delta_rule` (MIT)
  for prefill and a Triton `fused_sigmoid_gating_delta_rule_update` decode kernel
  adapted from `fla-org/flash-linear-attention` / `MetaX-MACA/mcoplib` / LMDeploy #5134
  with `int64` state indexing and single-stage circular writeback safety.
- `causal_conv1d.py`: Varlen continuous-batching prefill and decode state update
  compatible with MetaX `causal_conv1d` (`Dao-AILab/causal-conv1d`, BSD-3-Clause)
  and PyTorch/Triton reference fallbacks.
- `rms_norm.py`, `activation.py`, `apply_rotary_pos_emb.py`, `fill_kv_cache.py`,
  `copy_cache.py`, `multinomial_sampling.py`, `rejection_sampling.py`: LMDeploy
  pure-Triton kernels (Apache-2.0) tuned/hardened for MACA (`warp_size=64`, FP32
  zero-centered RMSNorm weights, partial RoPE tail preservation, zero inline PTX).
