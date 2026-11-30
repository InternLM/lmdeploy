# GLM-5.3-Flash 的可选 FlashKDA prefill

此分支将历史执行分支中 `7b28f6db` 的 FlashKDA 适配移到上游 `3d6f0bbf`。可独立启用；默认仍使用 FLA。适配器用于 SM90 的 indexed prefill、BF16 查询、128 维 head、有下界的 gate，以及支持的 FP32/BF16 递归状态布局。模型从 mixed QKV 直接取带步长的视图，将输入状态读出后再导出末态和中间 checkpoint。终点快照取该请求的末态，内部快照要求 64-token tile 对齐。

## 启用与验证

使用 `--build-arg CUDA_VERSION=cu130` 构建的生产和开发镜像分别安装两个独立的 wheel。默认走原 indexed FLA。下表适用于 H200 上满足条件的 compact indexed prefill，环境变量在启动 worker 前设置。

| `FLA_FLASH_KDA` | `LMDEPLOY_FLASH_KDA_LIB` | indexed prefill                                                               |
| --------------- | ------------------------ | ----------------------------------------------------------------------------- |
| 0               | 0                        | 原 indexed FLA                                                                |
| 1               | 0                        | A：经 FLA 的 `chunk_kda` 调用 `flash_kda`（`d7e3b3a`），整理连续 QKV          |
| 0 或 1          | 1                        | C：从 `lmdeploy_flashkda` 包自动加载 `_flashkda_C.abi3.so`，直接读取 QKV 视图 |

A 使用 [#5073](https://github.com/InternLM/lmdeploy/pull/5073) 的 wheel 和 PyTorch/FLA 公开入口，请保持 `FLA_DISABLE_BACKEND_DISPATCH` 未设置。A 仅支持末态，带 checkpoint 元数据的 indexed 批次走原 indexed FLA。C 独立支持末态和中间 checkpoint，使用 vLLM `5328ae2fef` 的注册代码和 `vllm-project/FlashKDA@9d9e928e` 的内核。C 只需要自己的 `lmdeploy-flashkda` 扩展和 LMDeploy 常规 CUDA 依赖，可以在没有旧 `flash_kda` wheel、没有 vLLM Python 包的环境运行。普通非 indexed 状态仍由 FLA 自己的开关控制。B 是性能实验中在 C 调用前复制 QKV 的对照组。

```bash
export LMDEPLOY_FLASH_KDA_LIB=1
python -m pytest -q tests/pytorch/kernel/test_flashkda_prefill.py
```

自备兼容二进制时，`LMDEPLOY_FLASH_KDA_LIB_PATH=/absolute/path/_flashkda_C.abi3.so` 可覆盖安装路径。沿用旧配置、只设置该路径也会启用 C；显式设置 `LMDEPLOY_FLASH_KDA_LIB=0` 则关闭 C。旧版的开关名 `LMDEPLOY_GLM53_FLASHKDA` 和路径名 `LMDEPLOY_GLM53_FLASHKDA_LIBRARY` 仍然可用；同一配置同时设置新旧名称时，优先使用新名称。变更选项后重启 worker。下文性能测试所用参考二进制的 SHA-256 为 `108f236bf5732ab1a643cb2ede54003d0d8a282c89e0f9a3c6b355daa23db250`。

拆分后的代码已在 H200 上运行上述四个 provider 用例，覆盖带 stride 的输入、非整块长度、空行、可复用的输入状态、末态及内部快照和 CUDA Graph 重放。此外在本分支的 compact backend 上跑通了实际 KDA 分派和状态别名回归。可沿 [KDA 后端入口](../../../lmdeploy/pytorch/backends/cuda/kda.py) 和 [FlashKDA 状态导出](../../../lmdeploy/pytorch/backends/cuda/flashkda.py) 阅读。

历史同配置 C32/MTP5 对照为 1,096.64 → 1,127.82 输出 tok/s。固定 64K 输入的 64 条样本中，27 条首 token 一致；算子允许的数值偏差和业务任务质量应分别验收。该性能数据来自历史集成部署，此次拆分复验的是算子与后端行为。[历史测量口径与数值对照](https://github.com/silencelamb/lmdeploy/blob/427c58e3486d8ed75f36197e035b0ba548d85542/docs/zh_cn/benchmark/glm53_tpot.md)

## H200 四组 prefill 对照

四组使用相同的 indexed 卷积、输入 state ID 和输出 state ID。A（FLA）调用原 `indexed_chunk_kda`。A（Docker FlashKDA）通过评测时的适配代码读写同一 indexed 状态池，整理 QKV 后以 `FLA_FLASH_KDA=1` 调用 FLA 0.5.2 的公开 `chunk_kda`，确认命中 [#5073](https://github.com/InternLM/lmdeploy/pull/5073) 固定的 `d7e3b3a` wheel。B 和 C 使用本文的 `9d9e928e` provider，B 在计时内复制三份 QKV，C 直接读原视图。

| 范围                            |   A (FLA) | A (Docker FlashKDA) | B (contiguous) | C (strided) | Docker → C |  B → C | FLA → C |
| ------------------------------- | --------: | ------------------: | -------------: | ----------: | ---------: | -----: | ------: |
| 8K 单层 KDA 递推，含状态读写    |  2.235 ms |            1.725 ms |       1.079 ms |    0.627 ms |     63.64% | 41.89% |  71.94% |
| 8K 第 20 层，卷积与递推         |  3.100 ms |            2.657 ms |       1.934 ms |    1.462 ms |     44.98% | 24.43% |  52.85% |
| 8K 第 20 层，完整 attention     |  6.344 ms |            5.890 ms |       5.218 ms |    4.823 ms |     18.10% |  7.55% |  23.97% |
| 8K 第 20 层，完整 decoder block | 14.504 ms |           13.932 ms |      13.320 ms |   12.986 ms |      6.79% |  2.51% |  10.47% |
| 64K 整模 prefill                |   5.590 s |             5.406 s |        5.291 s |     5.179 s |      4.19% |  2.11% |   7.35% |

整模在 8×H200 上以 DP8/EP8/TP1 运行，固定 DeepGEMM MegaMoE 和权重，每 rank 同时处理一个请求。每条 64K 输入按 8K 分八次前向，覆盖 34 个 KDA 层。八轮配对复用相同输入，预热和清空缓存位于计时之外，取每轮最慢 rank 耗时再求均值。第 20 层三行的测量边界逐层包含。仅测递推的一行使用一张 H200，64 个 128 维 head、BF16 激活和 FP32 状态，取 12 轮 CUDA Graph 计时中位数。Docker wheel 的对照只导出末态。计时使用集成提交 `cb2b9b53` 的固定形状基准程序，FlashKDA 适配器与本分支逐字节一致。在普通非 indexed 状态分支，直接切换 Docker wheel 的开关，另测得 64K 整模耗时为 5.539 → 5.361 s。

### 数值误差

相对 L2 以左侧参考张量的 L2 范数为分母。单层误差使用同一组 8K 合成激活。整模取 32 条不同的固定 64K prompt，按末位置全部词表的 logits 汇总，以 FP64 计算相对 L2、平均和最大绝对误差，首 token 使用贪心选择。每条 prompt 的重复运行只计一次。

| 参考 → 候选                   | 8K 递推输出相对 L2 | 8K 末态相对 L2 | 64K logits 相对 L2 | logits 平均绝对误差 | logits 最大绝对误差 | 首 token 一致 |
| ----------------------------- | -----------------: | -------------: | -----------------: | ------------------: | ------------------: | ------------: |
| A (FLA) → A (Docker FlashKDA) |          0.0058959 |      0.0046826 |            0.42487 |             0.74919 |             6.28125 |         10/32 |
| A (FLA) → B                   |          0.0058959 |      0.0046828 |            0.28439 |             0.50203 |             4.98438 |         10/32 |
| A (FLA) → C                   |          0.0058959 |      0.0046828 |            0.28439 |             0.50203 |             4.98438 |         10/32 |
| A (Docker FlashKDA) → B       |         2.6723e-05 |     2.7634e-05 |             0.4092 |             0.73285 |              7.5625 |          6/32 |
| A (Docker FlashKDA) → C       |         2.6723e-05 |     2.7634e-05 |             0.4092 |             0.73285 |              7.5625 |          6/32 |
| B → C                         |                  0 |              0 |                  0 |                   0 |                   0 |         32/32 |

B 和 C 在这组输入上的单层激活、递归末态和 32 条请求的末位置全词表 logits 均逐值一致。Docker FlashKDA 到 B 的比较同时改变 provider 版本和调用接口，B 到 C 仅改变 QKV 是否复制。这组固定输入的误差与业务任务质量需要分别解读。
普通状态入口与使用相同 Docker wheel 的 indexed 对照在这 32 条请求上的末位置 logits 也逐值一致。
