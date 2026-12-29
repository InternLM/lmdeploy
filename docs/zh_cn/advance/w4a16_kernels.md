# W4A16 GEMM 内核开关

PyTorch 引擎的 W4A16（INT4 权重 + FP16 激活）线性层可以运行在 AWQ Triton
内核（历史路径）或 TurboMind GEMM 内核（加载时打包）上。`LMDEPLOY_TM_KERNELS`
开关按内核类别决定实际运行路径。

## `LMDEPLOY_TM_KERNELS`

可以设置全局值（`auto`、`all` 或 `off`），也可以用 `<类别>=<状态>` 单独设置某个类别。
类别状态可选 `auto`、`on` 或 `off`，优先于全局值。多个配置项用 `,` 或 `;` 分隔。

- `auto`（默认）— 支持的层使用 TurboMind。不支持的非融合层回退到 AWQ Triton，
  TurboMind 在构建时对每种回退原因记录一次警告。
- `all`（全局）或 `w4a16=on`（单个类别）— 强制使用 TurboMind。遇到不支持的层时，模型构建会报错。
- `off` — 使用 AWQ Triton。

例如，`LMDEPLOY_TM_KERNELS=all` 全局强制使用 TurboMind。
`LMDEPLOY_TM_KERNELS=w4a16=on` 仅对 W4A16 稠密线性层强制使用 TurboMind。

## 内核类别

| 类别    | 格式     | `off` 行为              |
| ------- | -------- | ----------------------- |
| `w4a16` | AWQ INT4 | Triton 回退（历史路径） |

AWQ Triton 不支持 SiLU gate/up 融合。如果某层显式请求这种融合，却选用了
Triton，模型构建会报错。

## 旧环境变量

`LMDEPLOY_W4A16_GEMM_BACKEND`（`auto`/`turbomind`/`triton`）继续生效，
映射到 `w4a16` 类别。如果 `LMDEPLOY_TM_KERNELS` 也设置了该类别的状态，
则以它为准，发生冲突时记录一次警告。

## 注意事项

- W4A16 后端在导入时确定，请在启动引擎前设置开关。
- 设置 `LMDEPLOY_TM_KERNELS=off` 可使用原有的 AWQ Triton 内核。
