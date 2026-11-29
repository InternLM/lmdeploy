# GLM-5.3-Flash 的可选 FlashKDA prefill

此分支将历史执行分支中 `7b28f6db` 的 FlashKDA 适配移到上游 `3d6f0bbf`。可独立启用；默认仍使用 FLA。适配器用于 SM90 的 indexed prefill、BF16 查询、128 维 head、有下界的 gate，以及支持的 FP32/BF16 递归状态布局。模型从 mixed QKV 直接取带步长的视图，将输入状态读出后再导出末态和中间 checkpoint。终点快照取该请求的末态，内部快照要求 64-token tile 对齐。

## 启用与验证

将与当前 PyTorch、CUDA 匹配的 provider 放在所有 worker 可读的位置。本次验证采用 vLLM 提交 `5328ae2fef` 构建的 `_flashkda_C.abi3.so`，FlashKDA 源码为 `9d9e928e`，该二进制 SHA-256 为 `108f236bf5732ab1a643cb2ede54003d0d8a282c89e0f9a3c6b355daa23db250`。启动服务前设置以下环境变量，清空该变量并重启可恢复默认配置。

```bash
export LMDEPLOY_GLM53_FLASHKDA_LIBRARY="$PROVIDER_PREFIX/_flashkda_C.abi3.so"
python -m pytest -q tests/pytorch/kernel/test_flashkda_prefill.py
```

拆分后的代码已在 H200 上运行上述四个 provider 用例，覆盖带 stride 的输入、非整块长度、空行、可复用的输入状态、末态及内部快照和 CUDA Graph 重放。此外在本分支的 compact backend 上跑通了实际 KDA 分派和状态别名回归。可沿 [KDA 后端入口](../../../lmdeploy/pytorch/backends/cuda/kda.py) 和 [FlashKDA 状态导出](../../../lmdeploy/pytorch/backends/cuda/flashkda.py) 阅读。

历史同配置 C32/MTP5 对照为 1,096.64 → 1,127.82 输出 tok/s。固定 64K 输入的 64 条样本中，27 条首 token 一致；算子允许的数值偏差和业务任务质量应分别验收。该性能数据来自历史集成部署，此次拆分复验的是算子与后端行为。[历史测量口径与数值对照](https://github.com/silencelamb/lmdeploy/blob/427c58e3486d8ed75f36197e035b0ba548d85542/docs/zh_cn/benchmark/glm53_tpot.md)
