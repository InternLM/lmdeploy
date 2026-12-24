# W4A16 GEMM kernel switch

The PyTorch engine can serve W4A16 (INT4 weights, FP16 activations)
linear layers either with the AWQ Triton kernels (the historical path) or
with the TurboMind GEMM kernels packed at load time. The
`LMDEPLOY_TM_KERNELS` switch decides per kernel class which one runs.

## `LMDEPLOY_TM_KERNELS`

Use a global value (`auto`, `all`, or `off`) or a `<class>=<state>` entry
with state `auto`, `on`, or `off`. Separate multiple entries with `,` or `;`.
A class setting overrides the global value.

- `auto` *(default)* — use TurboMind for supported layers. Unsupported
  unfused dense layers fall back to AWQ Triton. The TurboMind builder logs
  a warning once per fallback reason.
- `all` *(global)* or `w4a16=on` *(per class)* — force TurboMind. An
  unsupported layer raises an error at build time.
- `off` — disable TurboMind for the selected class.

For example, `LMDEPLOY_TM_KERNELS=all` forces TurboMind globally.
`LMDEPLOY_TM_KERNELS=w4a16=on` forces it for dense W4A16 layers.

## Kernel classes

| Class         | Formats                                                    | `off` semantics |
| ------------- | ---------------------------------------------------------- | --------------- |
| `w4a16`       | Dense INT4 (AWQ, GPTQ, group-128 compressed-tensors)       | AWQ Triton      |
| `moe_grouped` | Grouped INT4 MoE (AWQ, GPTQ, group-128 compressed-tensors) | Build error     |
| `mxfp4`       | Grouped MXFP4 MoE (gpt-oss)                                | Build error     |

AWQ Triton cannot fuse SiLU gate/up projections. A layer that explicitly
requests this fusion raises a build-time error if routed to Triton.

## Hopper (SM90)

TurboMind currently does not support dense W4A16, grouped W4A16 MoE, or
grouped MXFP4 MoE on Hopper (SM90). With `auto`, unfused dense W4A16 layers
fall back to AWQ Triton. Forcing `w4a16=on` raises a build-time error.
The grouped MoE formats listed above have no fallback and raise a
build-time error under both `auto` and `on`.

## Legacy variable

`LMDEPLOY_W4A16_GEMM_BACKEND` (`auto` / `turbomind` / `triton`) keeps
working and maps onto the `w4a16` class state. If `LMDEPLOY_TM_KERNELS`
also sets that state, it takes precedence and any conflict is logged once.

## Notes

- Set the switch before launching the engine. The W4A16 backend is
  resolved at import time.
- Set `LMDEPLOY_TM_KERNELS=w4a16=off` to use AWQ Triton for dense layers.
