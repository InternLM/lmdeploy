# Mooncake Store：KV shard 与 R3 共用一个对象

## 问题：KV 命中，但返回了另一轮 forward 的路由历史

旧实现（`cbc6213ac`）用两个独立的 Store key 保存同一前缀的 KV 和路由专家 ID（R3）。问题不是“缺一个 key 也会命中”，而是**查询要求两者都存在，写入却只补缺少的 key**。同一前缀、权重版本和布局下，两个 forward（A、B）使用相同的 key：

1. A 保存 `KV-A` 和 `R3-A`。假设只有 `R3-A` 被淘汰，B 查询时会正确地 miss。
2. B 重算得到 `KV-B` 和 `R3-B`。保存时发现 KV 已存在，跳过 `KV-B`，仅写入 `R3-B`。
3. 下一次查询时两个 key 都在，旧实现会接受 `KV-A + R3-B`。若 A、B 实际选中的专家不同，返回的路由历史就不再对应所恢复的 KV。反过来，单独丢失 KV 也会产生同类问题。

真实 TCP Store 故障注入已复现：手动删除 R3 key，让 A、B 写入可区分的值，旧实现成功加载了 `(KV=5, R3=3)`。这证明混配路径可达，不代表已观测到线上自然淘汰频率或真实模型的路由差异率。

## 修复范围

仅改变启用 `store_routed_experts` 的读写。一个对象表示一个前缀 block 的一个 KV-head shard：原有 KV fragments，最后追加本地完整的 uint16 R3 block。对象不存在时写整个对象；存在时跳过，不覆盖。淘汰、查询和读取的单位一致。

- 各 attention TP rank 收集本地路由并预留 block pool；只有输出 rank 向 API 返回历史。保留 replicated KV 原有的按 block 选择 writer 的规则。
- 在 worker 注册时将 R3 加为最后一行，复用已有 scatter/gather、完整字节数校验和失败重算路径；不拼接 GPU tensor，不再查询、保存或读取独立 sidecar。
- 组合 key 使用新的 wire schema，区分格式、block size、层数、top-k 和 TP；不读旧格式。不开启 R3 时维持原有 key 和数据布局。独立的 recurrent state 保持原有规则。
- 不改权重更新、scheduler 或跨 rank completion 协议。不引入 Store reset、覆盖写或 producer ID。不同 shard **不是**一个原子对象，不承诺跨 forward 的整组一致性。代价是每 rank 的 R3 显存和每个独立 KV shard 的 R3 存储、传输。
- 验证：旧 key 隔离、一次 lookup、组合对象写入/跳过/淘汰/重存、短读拒绝、TP 分片和复制、非 R3 回归；用两个新启动的 TP2 服务验证各 rank 的路由和跨实例恢复。

## 本地验证结果

基线为 PR 提交 `cbc6213ac`。CPU 回归 737 passed、13 skipped，pre-commit 通过。

- 独立 TCP Store：先保存 (KV=5, R3=5)，重存不会覆盖；删除唯一组合 key 后 lookup 和 load 均 miss，再存得到 (3,3)。
- 两个独立启动的 Qwen3.5-35B-A3B TP2 服务（H200、MTP3、ReplaySSM、TCP）：冷端写入，热端实际恢复 512/513 个输入 token；8 个输出 token 和完整 R3 与冷端一致。
- 独立读取冷端写出的 16 个组合对象：8 个 block 各有两个 TP shard，同一 block 的 R3 尾段逐字节相同，且与 API 返回的前缀路由匹配。此结果覆盖本次模型和拓扑，不推断跨节点 RDMA 或所有 EP 配置。
- 单 shard 淘汰 E2E：使用同一个 TCP Store、依次启动四个全新的 TP2 服务。冷写、热读、手动删除首块 rank 1 的组合 key、补齐后再读，实际复用 token 依次为 **0 → 512 → 0 → 512**。rank 0 的对象仍在；缺失阶段不读取残缺前缀，只由 rank 1 补写。各阶段输出 token 和完整 R3 均与冷端一致。
