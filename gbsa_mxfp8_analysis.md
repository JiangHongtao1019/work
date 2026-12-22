# Step5 GBSA MXFP8 接入与性能分析报告

> **分析对象**：Step5 / vLLM-Ascend / Ascend 950DT，128K 输入、16384 输出、DP15、15 并发请求。  
> **对比基线**：`step5_mxfp8_baseline_no_gbsa_dp15_g15_out16384_dp15_d0_rank0_profiling`（GBSA `quant_mode=9`，KV_FP8_PSEUDO）。  
> **新路径**：`step5_mxfp8_013afa0f_alias_dp15_g15_out16384_dp15_d0_rank0_profiling`（GBSA `quant_mode=6`，MXFP8）。  
> **代码依据**：本地补丁 `step5-gbsa-mxfp8-test.patch`（11 files, +618/−32）与 CANN ops-transformer `generic_block_sparse_attention` 的 mode-6 实现。  
> **报告日期**：2026-12-07。

---

## 0. 结论摘要

### 0.1 一句话结论

**GBSA 主算子本身确实变快了：单次调用从 153.0 µs 降到 139.2 µs（−9.0%），每 step 23 次调用合计从 3.52 ms 降到 3.20 ms（−9.05%）。但这次 profile 不能证明端到端变快：两次采样的 step period 分别为 609.5 ms 和 646.0 ms，新 run 还包含一个 3.15 s 的 host 同步异常；同时 MXFP8 接入新增的量化、scatter 和页管理辅助算子约 1.6 ms/step，足以抵消 0.32 ms 的 GBSA 收益。**

因此，本报告的结论应分成两层：

1. **算子级收益成立**：mode-6 MXFP8 主算子的延迟下降稳定，分布几乎不重叠。
2. **端到端收益未成立**：当前采样不足以证明 serving 吞吐/TPOT 改善，且接入开销与通信波动可能把收益吃掉。下一步必须做控制变量、多次重复的端到端 benchmark。

### 0.2 关键数字

| 指标 | Baseline（mode 9） | New（mode 6） | 变化 | 说明 |
|---|---:|---:|---:|---|
| GBSA 调用次数 | 138（6 step × 23） | 115（5 step × 23） | — | 每个 forward step 固定 23 次 |
| GBSA 单次均值 | **152.995 µs** | **139.218 µs** | **−13.78 µs / −9.0%** | 主算子 kernel-only |
| GBSA 单次中位数 | 156.084 µs | 140.529 µs | −15.56 µs / −10.0% | 分布明显下移 |
| GBSA 单次 P10 / P90 | 141.247 / 161.685 µs | 132.844 / 145.590 µs | 两端均下降 | 新分布上限低于基线中位数 |
| GBSA 每 step 合计 | **3.5206 ms** | **3.2020 ms** | **−0.3185 ms / −9.05%** | 23 次调用求和 |
| IndexerRegionScore 每 step | 1.4558 ms | 1.4592 ms | +0.0034 ms / +0.23% | 基本不变 |
| Attention 路径（GBSA+Indexer） | 4.9764 ms | 4.6612 ms | −0.3152 ms / −6.33% | 不含 Q/KV 量化与页管理 |
| DynamicMxQuant 每 step | 0.5127 ms | 0.6818 ms | +0.1691 ms | 调用数 85→117/step，需关注 |
| 新增 KV quant + scatter | 0 | 约 0.115 ms | +0.115 ms | `_scatter_gbsa_mxfp8` + `AscendQuantV2` |
| 新增页管理辅助算子 | 0 | 约 1.652 ms | +1.652 ms | PadV3/Index/NonZero/Sort/UniqueConsecutive，归因待确认 |
| 稳态 step period | 609.5 ms | 646.0 ms | +36.5 ms / +6.0% | 受通信/调度差异影响，不能归因 GBSA |
| 异常 step | 无 | 3.82 s（含 3.15 s host sync） | — | 应从稳态统计剔除 |
| GBSA 占 step 比例 | 约 0.58% | 约 0.50% | — | 即使 GBSA 归零，端到端上限也很小 |

### 0.3 结论分级

| 结论 | 证据强度 | 置信度 | 说明 |
|---|---|---|---|
| mode-6 GBSA 主算子更快 | 138 vs 115 次调用，均值/中位数/P90 一致下降 | **高** | 分布几乎不重叠；新 run 最大 149.9 µs < 基线中位数 156.1 µs |
| 每 step GBSA 总时间下降约 9% | 23 次/step 固定，6 vs 5 step 归一化 | **高** | 新 run 单 step 最大 3257.7 µs < 基线最小 3509.7 µs |
| Attention 路径整体变快 | GBSA −0.319 ms + Indexer 基本不变 | **中高** | 尚未计入 Q 量化、KV 量化、scatter、页管理 |
| 端到端变快 | 无干净 benchmark；step period 反而更长；含 3.15 s 异常 | **不成立** | 不能宣称 TTFT/TPOT/吞吐提升 |
| KV 内存不增加（相对普通 16-bit cache） | 代码使用现有 16-bit backing，不额外分配 shadow K/V | **高** | 但相对 baseline FP8 cache 逻辑占用约 1.96× |
| KV 内存下降 | 第一版仍使用完整 16-bit 页面 | **不成立** | 1,536 B/page 是 scale 字节，不是总增量 |
| 精度可接受 | 只有小规模合成 e2e 测试；无真实 128K 精度对比 | **未验证** | V scale 默认 127 的模型精度需单独评估 |

---

## 1. 测试配置与可比性

### 1.1 环境

| 项 | 值 |
|---|---|
| 模型 | Step5（DSA / GBSA 稀疏注意力） |
| 硬件 | Ascend 950DT / A5 |
| CANN | 9.2.0 |
| torch_npu | 2.10.0.post4 |
| 采样场景 | DP15，15 并发请求，128K 输入，16384 输出 |
| Profile 阶段 | Decode（仅截取若干 step） |
| Q token 数 | 60 = 15 requests × 4 MTP tokens |
| Attention 头 | Q heads = 16，KV heads = 1（GQA group size 16） |
| Head dim | 192 |
| Page size | 128 tokens |
| 稀疏块 | `block_shape=[1,8]` |
| 索引容量 | `sparseBlockIdx=[1,60,513]`，即 512 个 topK 槽位 + 当前 region 槽位（按形状推断） |
| 调用密度 | 每个 forward step 23 次 GBSA 主算子 |

### 1.2 两条路径的关键差异

| 项 | Baseline | New |
|---|---|---|
| GBSA quant mode | `9`（`KV_FP8_PSEUDO`） | `6`（`MXFP8`） |
| Q dtype | BF16 | **E4M3FN**（动态 MX 量化） |
| K / V dtype | E4M3FN | E4M3FN |
| Q scale | 无 | **E8M0**，按 32 通道分组 |
| K scale | FP32，每 `(token, kv_head)` 一个 | **E8M0**，按 32 通道分组 |
| V scale | FP32，每 `(token, kv_head)` 一个 | **E8M0**，每 KV head / channel 一个静态系数 |
| Cache 组织 | FP8 payload + 独立 FP32 scales | 16-bit backing 内打包 FP8 payload + E8M0 scale bytes |
| 页数（profile） | 18,857 | 18,362 |
| 输出 dtype | BF16 | BF16 |
| Softmax 精度 | FP32（mode 9 强制 0） | FP32（mode 6 强制 0） |
| 捕获 step 数 | 6 | 5 |

**对齐得较好的部分**：同一模型、同一硬件/软件、同一 Q/KV 形状、同一 page size、同一 `block_shape`、同一 indexer、同一 23 次/step 调用密度、同为 FP32 softmax。因此 **GBSA 单算子与每 step GBSA 总时间可以直接比较**。

**不能直接比较的部分**：两次 run 的捕获 step 数不同（6 vs 5）、页数不同（18,857 vs 18,362）、MoE/通信状态差异很大、新 run 含 3.15 s 异常。因此 **原始总时长、step_trace 总时长、端到端 step period 都不能直接当作 GBSA 的收益**。

### 1.3 为什么 raw total 会误导

| 口径 | Baseline | New | 表面变化 | 问题 |
|---|---:|---:|---:|---|
| GBSA 总时长 | 21,113.343 µs | 16,010.115 µs | −24.2% | baseline 多捕获 1 个 step（138 vs 115 次） |
| GBSA 单次均值 | 152.995 µs | 139.218 µs | −9.0% | **正确口径** |
| GBSA 每 step 合计 | 3,520.6 µs | 3,202.0 µs | −9.05% | **正确口径** |

> 结论：报告中的性能提升一律使用 **单次均值/中位数** 或 **每 step 归一化**，不使用 raw total。

### 1.4 端到端指标说明

提供的 profile 只覆盖 decode 阶段的若干 step，没有 serving benchmark 的 TTFT、TPOT、吞吐汇总，也没有完整的请求完成时间。因此：

- **TTFT 不能从该 profile 推导**；
- **TPOT 不能直接用 step period 代替**（step 内含 4 个 MTP token 和完整模型前向）；
- **吞吐不能从 15 个请求 × 5/6 个采样 step 推导**；
- 需要单独的 serving benchmark 日志（固定输入/输出长度、固定并发、固定 warmup、多次重复）才能给出端到端结论。

---

## 2. 端到端观察：为什么不能宣称加速

### 2.1 每 step GBSA 时间

按每 23 次调用归组（profile 中每个 step 固定 23 次）：

| Step | Baseline GBSA (µs) | New GBSA (µs) |
|---|---:|---:|
| 1 | 3,523.18 | 3,194.81 |
| 2 | 3,517.32 | 3,199.81 |
| 3 | 3,517.44 | 3,206.34 |
| 4 | 3,532.67 | 3,151.46 |
| 5 | 3,509.73 | 3,257.69 |
| 6 | 3,513.01 | — |
| **均值** | **3,520.56** | **3,202.02** |
| **变化** | — | **−318.54 µs / −9.05%** |

新 run 单 step 最大值 3,257.69 µs，仍低于 baseline 最小值 3,509.73 µs，说明每 step 层面的 GBSA 收益是稳定的。

### 2.2 Step period

用相邻 step 首次 GBSA 调用的时间差近似 step period：

| 指标 | Baseline | New（稳态） |
|---|---:|---:|
| Step period 样本 | 607.52, 613.50, 603.59, 599.20, 623.59 ms | 650.52, 641.99, 645.39 ms |
| 均值 | **609.5 ms** | **646.0 ms** |
| 变化 | — | **+36.5 ms / +6.0%** |
| 异常 period | 无 | 3,819.9 ms（含 3.15 s host sync） |

**解释**：

- 这并不说明 GBSA 让端到端变慢；它说明两次 run 的 **非 GBSA 部分差异很大**。
- 新 run 的 MoE dispatch/combine 设备时间在剔除异常后反而明显低于 baseline（dispatch 约 48 ms/step vs baseline 212 ms/step；combine 约 42 ms/step vs baseline 149 ms/step），但 step period 仍更长，说明其他计算、host gap、调度或通信重叠方式发生了变化。
- 因此 **step period 不能作为 GBSA 的因果结论**，只能作为端到端收益未得到证明的证据。

### 2.3 3.15 s 异常

新 run 中有一个明显的 host 同步异常：

| 事件 | 时间 | 说明 |
|---|---:|---|
| `aten::index` | 3,147,904.27 µs | host 侧调用 |
| `aclnnNonzeroV2` | 3,147,699.59 µs | host 侧 API |
| `aclrtSynchronizeStream` | 3,147,573.25 µs | host 同步等待 |
| `NonZero` 设备 kernel | 3.229 µs | 设备实际计算极小 |
| `MoeDistributeDispatchV3` 单次 | 3,150,249.875 µs | 同 step 的通信 kernel 也出现超长等待 |

**判断**：这是一次 **host `nonzero`/`index` 后的 stream 同步等待**，不是 GBSA 计算变慢。它把 step 4 的 GBSA active span 拉到 3.78 s，并污染了 raw total / op_statistic 比例。报告中的稳态统计均已剔除该异常。

---

## 3. 算子级 profiling

### 3.1 GBSA 主算子

| 指标 | Baseline | New | 变化 |
|---|---:|---:|---:|
| 调用数 | 138 | 115 | — |
| 总时长 | 21,113.343 µs | 16,010.115 µs | −24.2%（不可直接比） |
| 均值 | **152.995 µs** | **139.218 µs** | **−13.777 µs / −9.0%** |
| 中位数 | **156.084 µs** | **140.529 µs** | **−15.555 µs / −10.0%** |
| P10 | 141.247 µs | 132.844 µs | −8.4% |
| P90 | 161.685 µs | 145.590 µs | −9.9% |
| 最小值 | 121.189 µs | 104.074 µs | −14.1% |
| 最大值 | 166.320 µs | 149.938 µs | −9.9% |
| 标准差 | 9.234 µs | 7.772 µs | 更集中 |

**分布判断**：新 run 的最大值 149.938 µs **低于** baseline 的中位数 156.084 µs；baseline P10 141.247 µs 与新 run P90 145.590 µs 只有很小重叠。单次调用层面的收益非常明确。

> 统计口径说明：同一 step 内的 23 次调用存在相关性，因此不能把 138/115 当作完全独立样本；但新分布整体下移这一结论不受影响。

### 3.2 输入契约与 dtype

| 项 | Baseline | New |
|---|---|---|
| Q shape / dtype | `60,16,192` / BF16 | `60,16,192` / **E4M3FN** |
| K/V shape / dtype | `18857,128,1,192` / E4M3FN | `[18362,128,1,192]` / E4M3FN（profiler 把 cache view 显示成地址，见下） |
| Q scale | 无 | `60,16,3,2` / E8M0 |
| K scale | `18857,128,1` / FLOAT | `18362,128,1,3,2` / E8M0 |
| V scale | `18857,128,1` / FLOAT | `18362,2,1,192,2` / E8M0 |
| 输出 | `60,16,192` / BF16 | `60,16,192` / BF16 |

> **Profiler 显示异常**：新版 CSV 中 K/V 的 `Input Shapes` 记录为 `1031899136;1031874560`，两者差值 24,576 B，正好等于单页 K 或 V 的 E4M3 宽度（128×1×192）。这看起来是 profiler 对 `as_strided` cache view 的地址/容量显示问题；实际 Python 契约是 `[pages,128,1,192]`，page 数由 scale shape 的 18,362 印证。

### 3.3 每 step 的 attention 路径

| 项 | Baseline | New | 变化 |
|---|---:|---:|---:|
| GBSA | 3.5206 ms | 3.2020 ms | −0.3185 ms |
| IndexerRegionScore | 1.4558 ms | 1.4592 ms | +0.0034 ms |
| **合计** | **4.9764 ms** | **4.6612 ms** | **−0.3152 ms / −6.33%** |

Indexer 基本不变，GBSA 是 attention 路径的主要优化点。但 Indexer 仍占 attention 路径约 31%，后续若只优化 GBSA，整体 attention 收益会继续被 Indexer 稀释。

### 3.4 AIC / AIV 利用率

| 指标（主算子均值） | Baseline | New | 解读 |
|---|---:|---:|---|
| AIC MAC ratio | **15.57%** | **8.66%** | 新路径实际 MAC 占比更低，计算不再是瓶颈 |
| AIC MTE2 ratio | **0.53%** | **77.17%** | 新路径明显转为 **AIC MTE2 数据搬运受限** |
| AIV vec ratio | **27.07%** | **10.03%** | 向量计算占比下降 |
| AIV MTE2 ratio | **58.22%** | **31.89%** | AIV 侧搬运压力下降 |
| Cube utilization | **89.30%** | **86.39%** | 仍高，但不代表有效 MAC 利用率 |
| AIC time | 152.617 µs | 138.866 µs | 下降 9.0% |
| AIV time | 136.651 µs | 120.569 µs | 下降 11.8% |

**关键判断**：mode-6 把瓶颈从 vector/scale 处理推向 AIC MTE2 搬运。这解释了为什么 FP8/E8M0 能降低延迟，也说明下一阶段的优化重点不是继续堆算力，而是：

- 降低 K/V/scale 的搬运字节数；
- 提高 sparse gather 的地址局部性；
- 把 scale load 与 data load 合并/预取；
- 增大 tile、双缓冲、减少重复的 V scale 恢复。

### 3.5 Indexer / Metadata / DynamicMxQuant

| 算子 | Baseline | New | 说明 |
|---|---:|---:|---|
| IndexerRegionScore 单次 | 63.245 µs | 63.440 µs | 基本不变 |
| IndexerRegionScore 每 step | 1.4558 ms | 1.4592 ms | 基本不变 |
| GBSA Metadata 单次 | 80.836 µs | 79.856 µs | 基本不变 |
| GBSA Metadata 调用数 | 6（1/step） | 5（1/step） | 每 step 一次，23 层共享 |
| DynamicMxQuant 单次 | 6.032 µs | 5.817 µs | 单次略快 |
| DynamicMxQuant 每 step | 0.5127 ms | 0.6818 ms | **调用数 85→117/step，总量 +0.169 ms/step** |

> `DynamicMxQuant` 的增量不一定全部来自 Q 量化，但新路径 `gbsa_mxfp8_from_query()` 会在每次 GBSA 前对 Q 做一次 `npu_dynamic_mx_quant`，因此它是必须计入的接入成本。

### 3.6 新增辅助算子（新 run 有、baseline 无）

| Kernel | 调用数 | 总时长 (µs) | 单次 (µs) | 折算每 step (µs) | 备注 |
|---|---:|---:|---:|---:|---|
| `_scatter_gbsa_mxfp8` | 46 | 306.945 | 6.673 | 61.4 | KV FP8 行 scatter |
| `AscendQuantV2` | 46 | 266.424 | 5.792 | 53.3 | V 静态量化 |
| `PadV3` | 528 | 2,725.146 | 5.161 | 545.0 | 页管理/索引路径（待确认） |
| `Index`（新增部分） | 490 | 2,727.872 | 5.567 | 545.6 | baseline 也有 180 次旧 Index，已扣除 |
| `NonZero` | 230 | 714.611 | 3.107 | 142.9 | 页管理/索引路径（待确认） |
| `Sort` | 161 | 1,060.011 | 6.584 | 212.0 | 页管理/索引路径（待确认） |
| `UniqueConsecutive` | 161 | 459.510 | 2.854 | 91.9 | 页管理/索引路径（待确认） |
| **合计** | — | **8,260.519** | — | **约 1,652** | 是 GBSA 节省的 5.2 倍 |

**重要限定**：

- `_scatter_gbsa_mxfp8` 和 `AscendQuantV2` 可以直接归因于 MXFP8 cache 写入路径；
- `PadV3`、`Index`、`NonZero`、`Sort`、`UniqueConsecutive` 在最小补丁中没有直接调用，疑似来自部署分支的页管理/索引整理路径，或 profiler 采集差异；
- 由于 baseline 完全没有这些算子，它们仍应计入本次接入的实际增量成本，但在做源码级归因前不要声称全部由 GBSA 引入；
- 这些辅助算子合计约 1.65 ms/step，已经超过 GBSA 的 0.319 ms 节省。如果它们在关键路径上，**接入后端到端可能净变慢**。

### 3.7 收益瀑布（按每 step 估算）

| 项目 | 估算 (µs/step) | 说明 |
|---|---:|---|
| GBSA 主算子节省 | **−318.5** | 23 次调用，已确认 |
| Q 动态量化增量 | **+169.1** | DynamicMxQuant 按 step 归一化的总量差，归因待细化 |
| KV 量化 + scatter | **+114.7** | `_scatter_gbsa_mxfp8` + `AscendQuantV2` |
| 小计（不含页管理） | **−34.7** | 仅剩约 1% 的 attention 收益 |
| 页管理辅助算子 | **+1,652.1** | PadV3/Index/NonZero/Sort/UniqueConsecutive，归因待确认 |
| **合计（若全部在关键路径）** | **+1,617.4** | 端到端可能净变慢 |

> 这张表是量级分析，不是严格因果分解。它说明：**GBSA kernel 的 9% 收益很容易被接入路径的额外算子吃掉**，这也是当前 profile 不能证明端到端加速的核心原因。

---

## 4. 算子包修改：GBSA mode-6 MXFP8

### 4.1 新增 quantType=6

CANN `generic_block_sparse_attention` 在原有 `quantType=0/4/5/7/8/9` 之外新增：

```cpp
constexpr int64_t GBSA_QUANT_TYPE_MXFP8 = 6;
```

Tiling 的合法模式列表变为：

```text
0 (none)
4 (A5 A4C4 CX)
5 (FP8 full)
6 (A5 MXFP8)
7 (A2/A3 INT8)
8 (A5 A8C4)
9 (A5 FP8 KV pseudo)
```

mode-6 的核心语义：

- **Q/K**：E4M3FN 数据 + E8M0 动态 MX scale，按 32 通道分组；
- **V**：E4M3FN 数据 + 每个 KV head / channel 一个静态 E8M0 scale；
- **Q/K/V 的 scale 以 E8M0 字节存储**，不是 FP32；
- **layout**：`layoutQ="TND"`，`layoutKv="PA_BBND"`；
- **mask**：`causal=1`，`pattern=4`，`isPackedGQA=1`；
- **softmax**：`softmaxPrecision=0`（FP32 scores），mode-6 强制；
- **metadata**：`aclnnGenericBlockSparseAttentionMetadata` 生成 1024 个 INT32（4 KB），每次调用前重新生成/校验；
- **输出**：BF16 或 FP16，dtype 由调用方显式指定。

### 4.2 Scale 形状（PA_BBND）

以 `D=192`、`Hkv=1`、page=128 为例：

| Scale | 形状 | 字节数/page | 说明 |
|---|---|---:|---|
| Q scale (TND) | `[totalQ, Hq, ceil(D/64), 2]` | — | 每个 Q token/head 6 字节 |
| K scale (PA_BBND) | `[pages, 128, Hkv, ceil(D/64), 2]` | **768 B** | 每 token 6 字节 |
| V scale (PA_BBND) | `[pages, 2, Hkv, D, 2]` | **768 B** | 2 个 64-token 组 × 每 channel 2 个 E8M0 lane |
| **K+V scale 合计** | — | **1,536 B / 逻辑 page** | 与补丁 README 的 1,536 B 一致 |

> 注意：这里的 `1,536 B` 是 **scale 字节**，不是相对 baseline 的总内存增量。第一版仍使用完整 16-bit cache 页面，见 5.4 的页预算。

### 4.3 Tiling / kernel 侧的可见改动

从 `013afa0f` 源码与 tiling 实现可以确认 mode-6 增加了专门的调优路径：

| 组件 | 改动/常量 | 作用 |
|---|---|---|
| `Mxfp8Descriptor` | `KV_TILE=512`，`MAX_GROUP_SIZE=64`，`WORKSPACE_SLOTS=12` | MXFP8 专用的 KV tile 与 descriptor 工作区 |
| `QueryTile(group)` | 32 或 64 | 根据 group size 选择 Q tile；Q=60 时走 Q64 capacity |
| `KvTile(group)` | 512 或 256 | KV tile 随 group size 调整 |
| `Rows(dim,paged)` | 128 / 256 | `D=192` 的 paged 路径走 128 行 |
| `GroupWords/TileWords` | 8-word header + 4-word capacity records | 稀疏 KV gather 的 descriptor 布局 |
| Tiling key | `GBSA_MXFP8_TND_PA_BBND_BF16 = 9250002900000053` | TND + PA_BBND + BF16 输出 |
|  | `GBSA_MXFP8_TND_PA_BBND_FP16 = ...52` | FP16 输出 |
|  | `Q64` offset `200`，residual offset `100` | Q 容量 / residual block 调度分支 |
| `CheckSoftmaxPrecision` | mode 6 必须 `softmaxPrecision=0` | 保证 FP32 scores |
| `CalculateWorkSpace` | mode 6 不走通用 descriptor workspace | 使用 MXFP8 自己的 ring / scale pipeline |
| `ValidateMetadata` | signature 纳入 `quantType`，且要求 `fdStaticEnabled` | 防止 metadata 与 tiling 配置错配 |
| `Mxfp8Full::KernelParams` | q/k/v、idx/count、metadata、cu_seq、seqused、block_table、q/k/v scale、p_scale、out、lse、workspace | mode-6 全量参数 |

**推断**：本 profile 的 Q token 数为 60（>32），因此很可能走 **Q64 capacity** 的 MXFP8 dispatch。这是性能收益的一个可能来源，但需要看实际 tiling key 才能确认。

### 4.4 算子约束

mode-6 的额外约束（部署时必须满足）：

- 仅 Ascend 950（A5）支持；
- `softmaxPrecision=0`；
- `layoutQ="TND"`，`layoutKv="PA_BBND"`；
- page size = 128；
- `D=192` 或 `256`；
- packed MXFP8 要求 K/V 页内连续、`stride0 == pageElems`；ACLNN 入口对非连续页会做归一化，测试覆盖了独立 stride 的语义，但生产上要确认没有隐式 `contiguous` 拷贝；
- `block_shape=[1,8]`（本 Step5 配置）；
- `isPackedGQA=1`，Q heads 必须是 KV heads 的整数倍；
- 输出只能是 BF16/FP16；
- metadata 必须与本次输入/tiling 配置匹配，不能跨配置复用。

---

## 5. 框架接入：vLLM-Ascend 补丁

### 5.1 文件清单

本地补丁 `step5-gbsa-mxfp8-test.patch` 共 11 个文件、+618/−32：

| 文件 | 类型 | 作用 |
|---|---|---|
| `csrc/attention/generic_block_sparse_attention/gbsa_mxfp8_torch_adpt.h` | 新增 | ACLNN mode-6 metadata/attention C++ 适配 |
| `csrc/torch_binding.cpp` | 修改 | 注册 `gbsa_mxfp8_metadata` / `gbsa_mxfp8` 两个 torch op |
| `vllm_ascend/models/step5/generic_block_sparse_attention.py` | 修改 | mode-6 路由、Q 动态量化、metadata wrapper |
| `vllm_ascend/models/step5/gbsa_mxfp8_cache.py` | 新增 | 16-bit backing 页视图、KV 量化、scatter |
| `vllm_ascend/attention/fp8_kv_quant_kernel.py` | 修改 | Triton `_scatter_gbsa_mxfp8` |
| `vllm_ascend/models/step5/dsa_attention.py` | 修改 | `regular_gbsa` / `gbsa_quant_mode` 注入；softmax_precision=0 |
| `vllm_ascend/models/step5/model.py` | 修改 | 开关、校验、V scale buffer、cache 写入 |
| `tests/e2e/pull_request/one_card/test_step5_gbsa_mxfp8.py` | 新增 | 双页、反向 block table、精确输出测试 |
| `tests/ut/models/step5/test_step5_dsa_contract.py` | 修改 | mode-6 路由/契约单测 |
| `csrc/attention/generic_block_sparse_attention/README.md` | 修改 | 接入说明、限制、测试命令 |
| `release_notes/fragments/step5-gbsa-mxfp8.yaml` | 新增 | 发布说明 |

### 5.2 调用链

```text
AscendStep5DSAAttention.forward
  └─ 写 KV cache
       ├─ 普通路径: quantize_and_scatter_kv_fp8 (mode 9)
       └─ MXFP8 路径:
            cache_views(kv_cache, v_cache_scale)      # 只建一次
            write_cache(k, v, views, slots, ...)
              ├─ npu_dynamic_mx_quant(k) -> k8, ks
              ├─ npu_quantize(v, reciprocal, ...) -> v8
              └─ scatter_gbsa_mxfp8_rows(k8, v8, ks, ...)
  └─ GBSA attention
       ├─ gbsa_sparse_attention_metadata(..., quant_mode=6)
       │    └─ torch.ops._C_ascend.gbsa_mxfp8_metadata(...)
       └─ gbsa_mxfp8_from_query(query, ...)
            ├─ npu_dynamic_mx_quant(query) -> q8, q_scale
            └─ gbsa_mxfp8_sparse_attention(q8, ...)
                 ├─ _append_current_region(...)
                 └─ torch.ops._C_ascend.gbsa_mxfp8(...)
```

### 5.3 C++ binding

新增两个 torch op：

```text
gbsa_mxfp8_metadata(
  Tensor idx, Tensor counts, Tensor cu_q, Tensor used_kv,
  int max_q, int max_kv, int heads, int kv_heads, int dim,
  int[] block_shape
) -> Tensor

gbsa_mxfp8(
  Tensor q, Tensor k, Tensor v, Tensor idx, Tensor counts, Tensor metadata,
  Tensor q_scale, Tensor k_scale, Tensor v_scale, Tensor? p_scale,
  Tensor block_table, Tensor cu_q, Tensor used_kv,
  int[] block_shape, float scale, ScalarType output_dtype
) -> Tensor
```

实现要点：

- `metadata` 输出 `at::empty({1024}, int32)`；
- `attention` 输出 `at::empty_symint(q.sym_sizes(), q.options().dtype(output_dtype))`；
- `output_dtype` 只允许 BF16/FP16；
- `p_scale` 为 optional，当前传 `None`；
- `lse` 为空 tensor，`no_lse=0`；
- 注册 `torch::kPrivateUse1` 和 `torch::kMeta`，便于 fake tensor / compile；
- 常量：`pattern=4, causal=1, quant_mode=6, fp32_softmax=0, disabled_window=-1, no_residual=0, variable_topk=false, metadata_size=1024`。

### 5.4 Cache 打包与页预算

第一版实现的核心是 **复用现有 16-bit K/V backing，不额外分配 shadow K/V**：

```python
packet = raw.as_strided((pages, 2 * width), (raw.stride(0), 1))
data = packet[:, :width].view(pages, tokens, heads, dim).view(torch.float8_e4m3fn)
scales = packet[:, width:width + scale_bytes].view(pages, *scale_shape).view(torch.float8_e8m0fnu)
```

以 `page=128, Hkv=1, D=192` 计算一个逻辑 page 的 K+V：

| 项目 | 字节数 | 说明 |
|---|---:|---|
| K E4M3 payload | 24,576 | 128×1×192 |
| V E4M3 payload | 24,576 | 128×1×192 |
| K E8M0 scale | 768 | 128×1×(192/64)×2 |
| V E8M0 scale | 768 | 2×1×192×2 |
| **已用合计** | **50,688** | 51.6% of 98,304 |
| 16-bit backing（K+V） | **98,304** | 2×128×1×192×2 |
| 空闲/保留 | **47,616** | 48.4% |
| 相对普通 BF16 cache | **1.00×** | 不额外分配 shadow |
| 相对 baseline FP8 cache（逻辑） | **约 1.96×** | baseline 约 50,176 B/page pair |

> **结论**：当前第一版是 **不增加 shadow 分配**，不是 **KV 内存下降**。如果部署是 KV capacity 受限，这一版可能降低最大并发/上下文；profile 中新 run 页数 18,362 vs baseline 18,857（−2.6%），与该方向一致，但不能单独作为因果证据。

### 5.5 V scale 校准与加载

- `register_buffer("v_cache_scale", torch.full((kv_size,), 127, dtype=torch.uint8), persistent=False)`；
- `127` 是 E8M0 的 scale=1；
- checkpoint 中 `layers.<i>.self_attn.v_cache_scale` 或 `layers.<i>.self_attn.attn.v_cache_scale` 会被优先消费，按本地 TP heads 切分；
- `0` 视为 ModelSlim zero-channel sentinel，替换为 `127`；
- `255` 是 E8M0 NaN code，直接报错；
- `reciprocal = 2^(127 - raw_scale)`，转成 activation dtype，要求正且有限；
- 没有校准文件时使用默认 127，**模型精度未验证**。

### 5.6 Cache 写入细节

`write_cache()`：

1. `npu_dynamic_mx_quant(key.contiguous(), dst_type=float8_e4m3fn)` 得到 K8 和 K scale；
2. `npu_quantize(value.reshape(tokens, -1), reciprocal, None, float8_e4m3fn, -1, False)` 得到 V8（`div_mode=False`，即乘 reciprocal）；
3. Triton `_scatter_gbsa_mxfp8`：

   - 每个 program 处理一个 token；
   - `slot // 128` 得到 page，`slot % 128` 得到 row；
   - 写 K/V 行；
   - 写 K scale 行（`WIDTH//32` 字节）；
   - 当 `row == 0` 时，从 `channel_scale` 恢复该 page 两组、两 lane 的 V scale，处理 scheduler 回收 page 后 scale 被清零的情况。

### 5.7 测试

新增 `test_step5_gbsa_mxfp8.py` 覆盖：

- 两个 TND 请求；
- 两块 **独立 stride** 的 PA_BBND backing；
- 反向 block table；
- 手工构造 V 值，检查存储的 FP8 V 字节；
- 检查 page recycle 后 V scale 恢复；
- 与原始 V 的 causal attention 输出逐元素比较；
- 跳过非 Ascend 950 环境。

这是一个数值/契约 smoke test，**不是** 128K 真实模型精度评测。

### 5.8 开关与校验

`additional_config["enable_step5_gbsa_mxfp8"]` 必须是 JSON boolean。启用时要求：

- regular local BLNHC；
- `head_dim == 192`；
- 128-token pages；
- 无 KV transfer；
- 无 HiSparse；
- 无 Union sparse；
- 无已有 FP8 KV spec；
- cache dtype 为 FP16/BF16；
- 输出 dtype 为 FP16/BF16。

任一条件不满足直接 `ValueError`，避免静默走错 cache contract。

---

## 6. 性能提升来源与上限

### 6.1 收益来源

| 来源 | 证据 | 贡献判断 |
|---|---|---|
| mode-6 专用 MXFP8 kernel/tiling | 单次 −9.0%，AIC MTE2 占比 77% | **主因** |
| Q 从 BF16 变 FP8 | Q 数据量减半 | 次要，但减少 Q load/MMA 输入 |
| K scale 从 FP32/token 变 E8M0/32-channel | K scale 字节数显著下降 | 中等 |
| V scale 从 FP32/token 变静态 E8M0/channel | 去掉 per-token V dequant | 中等 |
| Q64 capacity / 512-token KV tile | Q=60，推断走 Q64；descriptor ring 12 slots | 可能 |
| cache view 只建一次 | `_gbsa_mxfp8_backing is not kv_cache` | 避免重复 Python 视图开销 |
| metadata 每 step 一次、23 层共享 | 1 次/step | 小 |
| 16-bit backing 复用 | 无 shadow K/V | 内存不额外增长，但不是速度主因 |

### 6.2 Amdahl 上限

- Baseline GBSA 3.52 ms / step period 609.5 ms ≈ **0.58%**；
- New GBSA 3.20 ms / step period 646.0 ms ≈ **0.50%**；
- 即使 GBSA 完全归零，端到端理论收益也只有 **约 0.5%**；
- 9% 的 GBSA 收益对应的端到端理论收益约 **0.05%**。

这与 step period 没有变快并不矛盾：**GBSA 不是当前 Step5 decode 的主瓶颈**。真正的瓶颈在 MoE/通信/其他大算子；GBSA 优化是正确的局部优化，但不能单独支撑端到端卖点。

### 6.3 当前瓶颈

- **AIC MTE2 77%**：K/V/scale 数据搬运是主瓶颈；
- **随机 sparse gather**：18K pages、512 个 8-token 稀疏块，地址局部性差；
- **多次小 kernel**：Q quant、K quant、V quant、scatter 分开启动；
- **页管理辅助算子**：PadV3/Index/NonZero/Sort/UniqueConsecutive 合计约 1.65 ms/step；
- **host sync 风险**：3.15 s 异常说明 nonzero/index 后同步可能挂住整个 step。

---

## 7. 风险与问题

| 风险 | 严重度 | 可能性 | 说明 / 缓解 |
|---|---|---|---|
| V 默认 scale=127 的精度 | 高 | 中 | 无校准 checkpoint 时 scale=1；必须在真实 128K 任务上对比 |
| 页内 scale alias 冲突 | 高 | 低-中 | 复用 16-bit 页面空闲字节；任何其他消费者写 spare bytes 都会破坏 scale |
| 相对 baseline FP8 内存约 1.96× | 中-高 | 高 | 当前第一版用完整 16-bit 页面；KV capacity 受限时会掉并发 |
| 页回收后 scale 丢失 | 高 | 低 | 仅在 `row==0` 恢复 V scale；若首个写入不是 page 首行，存在风险 |
| 非连续 page stride 触发隐式拷贝 | 中 | 中 | mode-6 tiling 要求 packed 页连续；测试覆盖独立 stride，但生产需确认 ACLNN 未做 contiguous copy |
| 辅助算子吃掉收益 | 高 | 高（已观察） | 1.65 ms/step > 0.319 ms 节省；需定位并融合/消除 |
| host sync 3.15 s 异常 | 中-高 | 中 | `nonzero/index` 后 `aclrtSynchronizeStream`；需查调用栈和通信 straggler |
| 单次 run / 5 vs 6 step | 高 | 高 | 统计功效不足；需 3 次以上重复、固定步数、剔除 warmup/异常 |
| 算子 revision 不一致 | 中 | 中 | 补丁 README 目标 `ea1046aee`，采样包为 `013afa0f`；部署需 pin 同一 revision 并验 ABI |
| profiler cache shape 显示异常 | 低 | 高 | K/V `Input Shapes` 显示为地址；以 Python 契约和 scale shape 为准 |
| 输出/精度只做了合成测试 | 高 | 高 | 需要真实模型 logits/任务指标对比 |
| `enable_step5_gbsa_mxfp8` 非 bool | 低 | 低 | 已做类型校验 |

---

## 8. 后续优化建议

### P0：先证明端到端，不被局部收益误导

1. **固定 5 个 step、重复 3 次以上**，每次记录 step period、TTFT、TPOT、吞吐、峰值内存；
2. 关闭/开启 MXFP8 各跑一组，其他配置完全一致；
3. 剔除 warmup 和 3 s 级异常，报告中位数/P95，不只报均值；
4. 同时采集 serving 侧指标，不只看 kernel profile。

### P1：把接入开销压下去

1. **融合 Q quant + GBSA**：当前 `npu_dynamic_mx_quant(Q)` 是独立 kernel；可让算子接受 BF16 Q 并在内部量化，或做 fused QKV quant；
2. **融合 K/V quant + scatter**：当前 K quant、V quant、scatter 三个 kernel；可合成一个 Triton/AIC kernel；
3. **消除/下沉页管理辅助算子**：定位 `PadV3/Index/NonZero/Sort/UniqueConsecutive` 的来源；能缓存就缓存，能每 step 一次就不要每层一次；
4. **避免 `nonzero/index` 后同步**：把 page/block table 的整理放到异步流或 CPU，避免 `aclrtSynchronizeStream`；
5. **V scale 恢复只做一次/page 分配**，不要在每次 row 0 写入时重复；
6. **K/V scale 与 data 合并搬运**：利用 16-bit 页面空闲区，按 128B/256B 对齐，减少 MTE2 小事务。

### P2：继续优化 MXFP8 主算子

1. 针对 **AIC MTE2 77%** 做双缓冲/预取/更大 KV tile；
2. 对 sparse block index 做局部性排序（若 indexer 输出未排序），减少随机 page 访问；
3. 评估 `block_shape` 从 `[1,8]` 到更大 region 的收益/精度权衡；
4. 评估 Q64 vs Q32 dispatch 的边界，确认 Q=60 时 Q64 是否最优；
5. 对 K/V scale load 做向量化/合并，减少每 token 6 字节 K scale 的碎片访问；
6. 评估 `p_scale`、不同 softmax 精度、FP16 输出的取舍。

### P3：内存优化（后续设计，不在当前补丁）

现有 `GBSA-MXFP8-接入与优化说明.html` 描述了更激进的 **复用旧 FP8 payload、只增加 1,536 B/page scale 数据** 的方案。该方案不在 `step5-gbsa-mxfp8-test.patch` 中，应作为后续方向：

- 复用 baseline 的 FP8 K/V 数据页；
- 只为 scale 分配/预留 1,536 B/page；
- 目标是把逻辑占用从当前约 1.96× 降到接近 1.03×；
- 需要重新定义 cache contract、页生命周期、prefix cache/COW/KV transfer 兼容性。

---

## 9. 复现与验收

### 9.1 算子包

```bash
git clone https://gitcode.com/cann/ops-transformer.git
cd ops-transformer
git checkout --detach 013afa0f163efbc8c57104f44db786f1970db622
source /usr/local/Ascend/cann-9.2.0/set_env.sh
bash build.sh --pkg --soc=ascend950 --vendor_name=gbsa_mxfp8 \
  --ops=generic_block_sparse_attention,generic_block_sparse_attention_metadata \
  --ccache off -j24
```

安装时必须同时安装：

- AI Core 主算子 `GenericBlockSparseAttention`；
- AICPU 调度算子 `GenericBlockSparseAttentionMetadata`；
- 对应的 `libcust_opapi.so` / Python wheel；
- 设置 `ASCEND_CUSTOM_OPP_PATH`、`LD_LIBRARY_PATH`、`PYTHONPATH`。

### 9.2 vLLM-Ascend

```bash
git apply step5-gbsa-mxfp8-test.patch

# 重新编译 vllm_ascend_C 扩展
```

启动参数：

```bash
--additional-config '{"enable_step5_gbsa_mxfp8":true}'
```

> 必须与已有 `additional_config` 合并，不能覆盖其他键。

### 9.3 设备 smoke test

```bash
python -m pytest -q tests/e2e/pull_request/one_card/test_step5_gbsa_mxfp8.py
```

### 9.4 验收清单

- [ ] GBSA 单次 P50 ≤ 145 µs（当前 140.5 µs）；
- [ ] 每 step GBSA ≤ 3.3 ms（当前 3.20 ms）；
- [ ] 新增辅助算子 ≤ 0.3 ms/step（当前约 1.65 ms，需优化）；
- [ ] 端到端 TPOT/吞吐相对 baseline 不回归；
- [ ] 真实 128K 精度在可接受范围内（V scale 有/无校准都要测）；
- [ ] KV capacity 不下降，或明确接受 1.96× 逻辑占用；
- [ ] page recycle、prefix cache、chunked prefill、多请求、不齐长度、MTP4 全部通过；
- [ ] 无 3 s 级 host sync / straggler；
- [ ] 固定算子 revision，ABI/接口一致。

---

## 10. 附录

### 10.1 原始数据来源

| 文件 | 用途 |
|---|---|
| `.../baseline.../ASCEND_PROFILER_OUTPUT/base-line-1205.csv` | baseline kernel 明细 |
| `.../new.../ASCEND_PROFILER_OUTPUT/mxfp8-gbsa-d.csv` | new kernel 明细 |
| `.../api_statistic.csv` | host API 统计 |
| `.../op_statistic.csv` | 按算子类型聚合 |
| `.../operator_details.csv` | 算子明细 |
| `.../task_time.csv` | task 时间线 |
| `.../step_trace_time.csv` | 聚合 stage 时间（不用于本报告结论） |
| `.../trace_view.json` | 事件时间线 |
| `D:\agent\算子接入测试\step5-gbsa-mxfp8-test.patch` | 框架接入补丁 |
| `D:\agent\算子接入测试\GBSA-master-013afa0f-Ascend950\接入指导.md` | 算子包构建/安装说明 |

### 10.2 术语

| 术语 | 含义 |
|---|---|
| GBSA | Generic Block Sparse Attention，按块稀疏的注意力 |
| MXFP8 | Micro-scaling FP8，E4M3 数据 + E8M0 分组 scale |
| E8M0 | 8-bit exponent-only scale，值域为 2^(e−127) |
| PA_BBND | Paged Attention，布局 `[numBlocks, blockSize, numHeads, headDim]` |
| TND | `[totalTokens, numHeads, headDim]` |
| MTP | Multi-Token Prediction，本 profile 中每请求 4 个 token |
| AIC / AIV | AI Core（cube）/ AI Vector Core |
| MTE2 | 片上/片外数据搬运引擎，GM→L1/UB |
| FD schedule | Metadata 生成的 fast dispatch 调度信息 |

### 10.3 关键结论复述

1. **GBSA 主算子 −9.0% 是真实的、可复现的局部收益。**
2. **每 step GBSA −9.05% 是真实的，但只占 step 的约 0.5%。**
3. **端到端加速未被证明；当前接入辅助开销约 1.65 ms/step，足以抵消 0.319 ms 的收益。**
4. **当前第一版不是内存优化版：相对 baseline FP8 cache 逻辑占用约 1.96×；只有后续复用 FP8 payload + 1,536 B/page scale 的设计才接近 1.03×。**
5. **下一步优先级：压掉 Q/KV 量化与页管理开销、证明端到端、再做 MXFP8 主算子微调。**

---

## 参考链接

- 框架接入 PR：`https://github.com/stepfun-ai/vllm-ascend-internal/pull/7`
- 算子包：`https://gitcode.com/cann/ops-transformer/tree/master/attention/generic_block_sparse_attention`
- 采样算子 revision：`013afa0f163efbc8c57104f44db786f1970db622`
- 本地补丁：`D:\agent\算子接入测试\step5-gbsa-mxfp8-test.patch`
