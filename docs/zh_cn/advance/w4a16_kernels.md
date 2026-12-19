# W4A16 GEMM 内核开关

PyTorch 引擎的 W4A16（INT4 权重 + FP16 激活）线性层可以运行在 AWQ Triton
内核（历史路径）或 TurboMind GEMM 内核（加载时打包）上。`LMDEPLOY_TM_KERNELS`
开关按内核类别决定实际运行路径。

## `LMDEPLOY_TM_KERNELS`

格式为 `;` 或 `,` 分隔的 `<类别>=<状态>` 列表，或直接写一个全局标记应用到
所有类别：

- `auto`（默认）— 运行时 probe 报告支持的模块走 TurboMind 通道；
  不支持的模块按层回退到 Triton 内核（回退按原因去重，首次以 WARNING
  级别记录）。
- `all`（全局标记）/ `<类别>=on`（单类别状态）— 强制走 TurboMind 通道；
  probe 拒绝的模块在构建期直接报错。
- `off` — 保持 Triton 内核。

示例：`LMDEPLOY_TM_KERNELS=all` 对所有类别强制启用 TurboMind 通道；
`LMDEPLOY_TM_KERNELS=off` 禁用 TurboMind 通道；
`LMDEPLOY_TM_KERNELS=w4a16=on` 仅强制 dense 走 TurboMind。

## 内核类别

| 类别    | 格式     | `off` 行为              |
| ------- | -------- | ----------------------- |
| `w4a16` | AWQ INT4 | Triton 回退（历史路径） |

## 旧环境变量

`LMDEPLOY_W4A16_GEMM_BACKEND`（`auto`/`turbomind`/`triton`）继续生效，
映射到 `w4a16` 类别。如果大环境变量和旧环境变量同时显式设置，大环境
变量优先，冲突记录一次 WARNING。

## 注意事项

- 开关在 import 时读取一次；请在启动引擎前设置，不要在模型代码内部修改。
- 默认 `auto` 意味着原生构建上的每个 AWQ checkpoint 对支持的形状都会走
  TurboMind 通道。设置 `LMDEPLOY_TM_KERNELS=off` 可恢复与 main 分支
  完全一致的 Triton 行为。
