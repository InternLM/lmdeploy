# W4A16 GEMM kernel switch

The PyTorch engine can serve W4A16 (INT4/INT8 weight, FP16 activation)
linear layers either with the AWQ Triton kernels (the historical path) or
with the TurboMind GEMM kernels packed at load time. The
`LMDEPLOY_TM_KERNELS` switch decides per kernel class which one runs.

## `LMDEPLOY_TM_KERNELS`

A `;`-separated list of `<class>=<state>` entries, or a single global
state applied to every class:

- `auto` *(default)* — use the TurboMind channel for modules the runtime
  probe reports as supported; fall back to the Triton kernel per module
  otherwise (the fallback is logged, once per reason at WARNING level).
- `on` — force the TurboMind channel; a module the probe rejects raises
  at build time instead of silently degrading.
- `off` — keep the Triton kernel. Classes without a Triton fallback do
  not accept `off` and raise instead (see below).

Example: `LMDEPLOY_TM_KERNELS=off` disables the TurboMind channel for
every class that supports it; `LMDEPLOY_TM_KERNELS=w4a16=on` forces the
TurboMind dense lane only.

## Kernel classes

| Class         | Formats                   | `off` semantics                                                                                                           |
| ------------- | ------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `w4a16`       | AWQ INT4                  | Triton fallback (the historical path)                                                                                     |
| `moe_grouped` | AWQ INT4 (routed experts) | Triton fallback for the dense lane; the routed-expert MoE module raises — the AWQ Triton path has no grouped-expert route |

Classes whose TurboMind lane is the only implementation (introduced by
later PRs of the stack: NVFP4, CT-FP8, MXFP4) have no Triton fallback:
`off` — and any probe failure — raises a descriptive
`ValueError`/`RuntimeError` at model build. Note that turning `w4a16`
(or the legacy variable) `off`/`triton` also disables `moe_grouped`:
an AWQ MoE checkpoint then raises at build instead of serving through
the TurboMind route.

## Legacy variable

`LMDEPLOY_W4A16_GEMM_BACKEND` (`auto` / `turbomind` / `triton`) keeps
working and maps onto the `w4a16` class state. If both the big env and
the legacy env are set explicitly, the big env wins and the conflict is
logged once.

## Notes

- The switch is read once at import time; set it before launching the
  engine, not from inside model code.
- The default `auto` state means every AWQ checkpoint on a native build
  takes the TurboMind channel for supported shapes. Set
  `LMDEPLOY_TM_KERNELS=off` to restore the exact pre-stack Triton
  behavior.
