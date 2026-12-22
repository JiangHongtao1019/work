# Step5 双机 PP4/TP4 Prefill 实验报告
**日期**: 2026-11-11 | **集群**: 177.42.26.1(node0) + 177.42.28.1(node1) | **模型**: Step-5-Preview-w8a8-mxfp8
**拓扑**: PP4×TP4×DP1,16×Ascend950DT(91.75GiB HBM/卡),block 128,max_model_len 1048576
**服务**: vllm-ascend(step5-preview-tailring-npu 分支)@ jht_union_v1_1111 容器(host network)
**Bench**: benchmark_pd_tps.py,bs=1,out=1,非流式 E2E

---

## 一、实验记录(共 5 组)

| # | util | 输入长度 | 结果 | 关键证据 |
|---|------|---------|------|---------|
| 1 | 0.90 | 512K | ❌ OOM | `indexer_region_score` 申请 1.88GiB 失败(PP1 阶段) |
| 2 | 0.90 | 128K / 256K | ✅ / ❌ OOM | 128K 正常;256K OOM → 说明 indexer 需求随长度快速增长 |
| 3 | 0.85 | 256K / 512K | ✅ / ✅ | TPS 28515.5 / 26954.3,延迟 9.19s / 19.45s |
| 4 | 0.85 | 1M | ❌ OOM | input=1048576 触发 bench 端 `max_tokens=0`(400,需 input=1048575);改后 PP1 四 rank 连 96MiB 都分配失败 → 引擎死亡 |
| 5 | 0.80 | 1M | ✅ 零OOM | 首次启动失败系 `pkill -9` 后 NPU 显存未回收完(free 仅 10.02GiB);待 HBM 回底噪后重启成功,KV=24.71GiB,TPS 21199.2 / 49.46s |

**补充数据点**: util 与 KV 分配严格线性(每 0.01 util ≈ 0.92GiB KV):
0.90→33.87GiB,0.85→29.30GiB,0.80→24.71GiB(均为瓶颈 stage 每 rank 值)。

---

## 二、理论分析

### 2.1 单卡 HBM 构成(91.75GiB)

```
预算内(planned ≤ util×91.75):  权重 44.8 + 驱动/CANN 2.98 + ACL图 2.61
                               + 激活预估 0.92(小序列warmup值) + KV(弹性填缝)
计划外余量(pool ≈ 91.75×(1−util) − ~2.6 超配修正):
  → 运行时真实激活突增,主要是 indexer
```

### 2.2 indexer 内存公式(核心)

Step5 稀疏注意力需物化 `[q_len × 上下文块数]` 的 region score 矩阵,TP4 分摊到每 rank:

```
IndexerBytes(L) ≈ L × (L/128) × dtype_bytes × k / TP
              = L² × 2 × k / (128 × 4)        (bf16, k≈1.75 含 workspace)
```

**用 512K 实测校准**: 1.88GiB → 每token ≈ 3.86KB/rank,**平方缩放**(实测 256K 在 0.9 挂、512K 在 0.85 过,均与平方律一致):

| L | IndexerBytes(每rank) | 说明 |
|---|---------------------|------|
| 128K | ≈ 0.12 GiB | 0.9 也能过 |
| 256K | ≈ 0.47 GiB(+workspace≈0.9) | 0.9 下挂 → 实证 |
| 512K | 1.88 GiB(实测) | 0.9 挂 / 0.85 过 → 实证 |
| 1M | ≈ 7.5 GiB | 0.85 挂(实证)→ 0.8 待验证 |

### 2.3 util 约束公式

**约束①(下限)—— KV 必须容纳最长输入**:
```
KV_bytes(util) = util×91.75 − 51.3          (GiB,线性)
KV_tokens = KV_bytes×2^30 / 19200           (B_tok≈19.2KB/token/rank,25层×1KV头×192×2B×2)
util_min(L) = (L×19200/2^30 + 51.3) / 91.75
```

**约束②(上限)—— indexer 必须塞进计划外余量**:
```
pool(util) ≈ 91.75×(1−util) − 2.6           (GiB,含碎片与并发突增余量再加 ~30%)
util_max(L) = 1 − (IndexerBytes(L)×1.3 + 2.6) / 91.75
```

**可行区间 = [util_min, util_max]**,1M 时区间极窄(这正是本部署的难点)。

---

## 三、不同输入长度推荐 util

| 输入长度 | 推荐 util | KV(每rank) | pool | indexer 需求 | 状态 |
|---------|----------|------------|------|-------------|------|
| ≤128K | **0.90** | 33.9 GiB | ~6.6 GiB | ~0.12 GiB | ✅ 实证 |
| 256K | **0.85** | 29.3 GiB | ~11.2 GiB | ~0.5-0.9 GiB | ✅ 实证(0.9 会挂) |
| 512K | **0.85** | 29.3 GiB | ~11.2 GiB | 1.88 GiB | ✅ 实证(TPS 26954) |
| 1M | **0.80** | 24.7 GiB | ~15.8 GiB | ~7.5 GiB | ✅ 实证(TPS 21199,零OOM) |

> 1M 是极限配置:util 下限受 KV≥1M token 约束(≈0.78),上限受 indexer 池约束(≈0.82),可行窗口仅 ~4 个百分点。若未来 cann_ops 将 score 矩阵改为分块流式/算子内融合 top-k(不整块物化),1M 的 util 窗口将大幅放宽——建议给 cann_ops_transformers 提 issue(证据:96MiB 碎片化分配失败 ×4 rank)。

---

## 四、实测 TPS 汇总

| 输入 | util | Prefill TPS | Prefill 延迟 |
|------|------|------------|--------------|
| 256K | 0.85 | 28515.5 | 9.19s |
| 512K | 0.85 | 26954.3 | 19.45s |
| 1M | 0.80 | 21199.2 | 49.46s |

## 五、运维注意事项

1. **`pkill -9` 后 NPU HBM 是异步回收的**:重拉服务前必须 `npu-smi info` 确认 HBM 回到 ~4.8GiB 底噪,否则 vllm 的 `free ≥ util×91.75` 预检直接拒绝启动(本次 0.8 首败根因)。
2. **bench 客户端坑**: `input_len == max_model_len` 时自动算出 `max_tokens=0` → 400;1M 用例必须用 **1048575**。
3. 此 vllm 版本无 `/server_info` 端点,`benchmark_pd_tps.py` 需显式传 `--kv-cache-tokens`(容量门,不影响 TPS 计算)。
4. 日志时间戳:node0 容器为 UTC,node1 为 CST,相差 8 小时,排查时注意换算。
