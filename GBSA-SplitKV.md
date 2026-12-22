# GBSA SplitKV 性能评估

**2026-11-23 · Ascend 950DT · Step-5 Union8**

合成输入验证了 SplitKV 的收益，Cube L2 读命中率提高 **12.42 个百分点**，GBSA 耗时下降 **16.1%**。真实 213K 输入回放的基线读命中率已达 **99.59%**，两版耗时持平。服务端 128K、256K 和 1M 三组压测未观察到 Prefill TPS 提升。

## 1. 简述 SplitKV 方案

Union8 每 8 个 Q token 生成一份候选 KV region 列表，exact mask 记录每个 Q 能看哪些 KV。基线按 Q 组处理，每个任务遍历该组的全部候选 region。SplitKV 先按 **逻辑 KV region ID** 划段，同一个 Q 组的候选列表也随之划开，每个子任务只读落在当前段的候选 KV。

```text
基线       Q 组 0 算完整并集 → Q 组 1 算完整并集 → …
SplitKV    Q 组 0 算第 0 段 → Q 组 1 算第 0 段 → …
           Q 组 0 算第 1 段 → Q 组 1 算第 1 段 → …
```

这表示任务编号的顺序，各核并行推进。假如两组都选了 region `100`，按段调度会让它们在第 0 段那批任务里先后访问它。前一组按需读进 L2 的 K/V，后一组更有机会在缓存行被换出前复用。[按段排任务](D:/code_dir/ops-transformer_gbsa_splitkv/attention/generic_block_sparse_attention/op_kernel/arch35/generic_block_sparse_attention_kernel_arch35_union.h:221)

以 128K KV 合成测试为例，调度按约 **64 MiB** 的 K+V 预算切第一段。每个 region 有 8 个 KV token，单卡 1 个 KV head，维度 192，BF16 的 K+V 合计每 region **6 KiB**。

| 分段 | Region ID 范围 | 覆盖的 K+V |
| --- | --- | ---: |
| Split 0 | `0–10921` | 约 64 MiB |
| Split 1 | `10922–16383` | 约 32 MiB |

切段在 **一次 GBSA 调用**内完成。各子任务沿用 exact mask，写出部分 Attention 输出和 Softmax 统计量。所有子任务完成后，Vector 核用这些统计量恢复各段在全局 Softmax 中的权重，再合成每个 Q 的最终输出。方案省的是重复从显存取 K/V 的时间，同时会增加部分结果的读写和合并开销。V9 Metadata 会按 KV 长度、候选数估算和 workspace 容量决定是否启用切段，所以实测需要核对实际调度。[切段条件](D:/code_dir/ops-transformer_gbsa_splitkv/attention/generic_block_sparse_attention_metadata/op_kernel_aicpu/generic_block_sparse_attention_metadata_scheduler.h:387) · [部分结果写回与合并](D:/code_dir/ops-transformer_gbsa_splitkv/attention/generic_block_sparse_attention/op_kernel/arch35/generic_block_sparse_attention_kernel_arch35_union.h:544)

## 2. 单算子测试

基线用 GBSA + Metadata V8（`0e84ff57f`），SplitKV 用 GBSA + Metadata V9（`cf4d9b54d`），编译环境均为 CANN 9.2.0。单算子测试分两组。合成输入用来观察切段调度对 L2 的影响，真实请求回放用来判断同一优化在服务输入上还有多少余量。

### 2.1 合成输入验证切段机制

单卡运行，Q 长 **16,384**，累计 KV 长 **131,072**，固定 Union8。Q 为 `[16384, 16, 192]`，分页 K、V 各为 `[1024, 128, 1, 192]`，均为 BF16。用固定种子构造 2,048 个 Q 组，每组随机抽取 2,047 个历史 region 并加入当前 region，令并集长度固定为 2,048。历史 region 的 mask 随机分配可见性，当前 region 使用因果 mask。两版共用同一份 Q/K/V、region ID 和 mask，直接调用 Metadata 和 GBSA。[测试脚本](D:/agent/GBSA优化/artifacts/gbsa-l2-profile/source/test_gbsa_l2.py)

- **调度核对**　V9 返回 `split_policy=3`、每请求分两段，2,048 个基础任务展开成 4,096 个子任务。
- **耗时口径**　每版预热后用 NPU Event 计时 7 次，取中位数。
- **命中率口径**　每版采集 3 次 GBSA 主核的 `L2Cache.csv`。Cube 和 Vector 分别汇总所有核与采样的计数。分子为 `hit`，分母为 `hit + miss + victim`，`close` 和 `far` 两类计数一起累加。

| 指标 | 基线 V8 | SplitKV V9 | 变化 |
| --- | ---: | ---: | ---: |
| GBSA NPU Event 耗时 | 14.69 ms | 12.33 ms | **−16.1%** |
| Cube L2 读命中率 | 84.25% | 96.67% | **+12.42 个百分点** |
| Cube L2 读总计数 | 610,291,891 | 612,816,276 | +0.4% |
| Cube L2 读未命中计数（含 victim） | 96,093,593 | 20,394,294 | **−78.8%** |
| Vector L2 读命中率 | 50.35% | 24.61% | −25.74 个百分点 |
| Vector L2 写命中率 | 88.44% | 70.03% | −18.41 个百分点 |

Cube 的读请求总量接近，显著变化在于更多请求由 L2 命中。Vector 侧的读请求计数约为基线的 **2.43 倍**，和部分输出及 Softmax 统计量需要额外读写的实现相符。在这个输入上，Cube 侧的收益盖过了 Vector 侧新增的代价。[逐次计数](D:/agent/GBSA优化/artifacts/gbsa-l2-profile/results/l2-by-launch.csv) · [原始采集包](D:/agent/GBSA优化/artifacts/gbsa-l2-profile/l2-profile-capture.tar.gz)

### 2.2 真实 213K 输入回放

取真实请求 **第 3 层最后一个满 chunk**，Q 对应 position `204800–212991`，实际 Q 长 **8,192**，`seqused_kv=212992`。用同一份 dump 做 A/B，并为每个 vendor 重新生成 AICPU Metadata，避免跨 V8/V9 复用调度张量。回放墙钟为 6 次均值，GBSA Task Duration 和流水比例来自 profiler。

| 指标 | 基线 V8 | SplitKV V9 |
| --- | ---: | ---: |
| 回放墙钟 | **3.699 ms** | **3.699 ms** |
| GBSA Task Duration | 2.806 ms | 2.771 ms |
| Cube L2 读命中率 | **99.59%** | **99.59%** |
| Vector L2 命中率（原采集口径） | 88.69% | 89.00% |
| Cube `mac_ratio` | 0.785 | 0.780 |
| Vector `vec_ratio` | 0.727 | 0.722 |
| `mte2` 全局读搬运比例 | 0.833 | 0.836 |

Task Duration 相差约 **35 μs**，回放均值和 Cube L2 命中率在报告精度内持平，主要流水比例也接近。**基线已命中 99.59%**，Cube L2 读命中率距 100% 只剩 **0.41 个百分点**。原始摘要记录了 V9 vendor 和 Metadata 重建，具体 split 开关与实际段数还缺采集。

### 2.3 为什么合成输入和真实输入表现不同

这里的 **K/V 工作集** 是一次 GBSA 调用里，所有 Q 组选中的 region 跨组去重后对应的 K+V 字节量。每组平均并集反映单组的访问量，跨组去重数量反映整次调用实际触及的范围。

| 输入 | 每组并集均值 / P50 / 最大值 | 去重 region 数 | 实际触及 KV token 数 | K+V 工作集 | 平均每个 region 被引用次数 |
| --- | --- | ---: | ---: | ---: | ---: |
| 合成 128K | 2,048 / 2,048 / 2,048 | 16,384 | 131,072 | **96.0 MiB** | 256 |
| 真实 213K | 1,061 / 1,031 / 1,586 | 6,576 | 52,608 | **38.5 MiB** | 约 165 |
| 真实 1.04M 拼接样本 | 1,242 / 1,207 / 2,042 | 12,425 | 99,400 | **72.8 MiB** | 约 102 |

合成输入的 region 均匀抽样，所有 Q 组加起来覆盖了整段 128K KV。真实 213K 样本只触及约 **24.7%** 的上下文，所以尽管上下文更长，它的工作集只有合成输入的 **约 40%**。合成输入的平均引用次数甚至更高，但基线命中率更低。这个对比说明，平均引用次数要结合**访问分布和两次复用之间隔了多少访存**一起看。

1.04M 行来自四条 trace 拼接后最后一个满 chunk 的 dump。它提供了工作集统计，**该输入上的 L2 命中率、GBSA 耗时和实际切段数仍待采集**。服务端 2 并发 × 1M 的 TPS 是另一项实测。

## 3. 端到端实测

### 3.1 服务配置与 A/B 隔离

Step-5 W4A8，单机 8 卡 Ascend 950DT，**TP4 × PP2**，镜像 `agentx-step5`。Prefill chunk 为 **8,192 token**，`max-num-seqs=8`，`max-model-len=1,048,576`，引擎日志记录的 KV 池容量为 **3,033,994 token**。两组固定 `step5_union_size=8`，使用同一 vLLM-Ascend 代码、UnionSparseGen 包和 IndexerRegionScore（`5ecec0e0`）。

| 隔离检查 | 结果 |
| --- | --- |
| Python wheel 解包内容 | 两组一致 |
| IndexerRegionScore 的 9 个 `.o` | MD5 全部一致 |
| GBSA 的 8 个 `.o` | MD5 全部不同 |
| 运行时 vendor | 通过 `/proc/*/maps` 确认各自加载对应 GBSA vendor |
| 最小 vendor 集 | 去掉额外的 `step5_ops_transformer` 后服务仍正常 |

### 3.2 官方脚本 Prefill TPS

用 `ci/benchmark/benchmark_pd_tps.py`，`--prefill-only --output-lens 1`。128K、256K 各在 1 次 warmup 后记录 3 轮。1M 场景输入为 **1,048,575 token／请求**，两组各记录一轮，耗时均约 **131.0 s**。汇总 TPS 沿用原压测记录。

| 场景 | 版本 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 汇总 TPS | SplitKV 变化 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8 并发 × 128K | 基线 | 25,915.71 | 25,902.56 | 25,899.78 | **25,906.01** | |
| 8 并发 × 128K | SplitKV | 25,887.13 | 25,868.93 | 25,870.92 | **25,875.66** | −0.12% |
| 8 并发 × 256K | 基线 | 23,428.37 | 23,417.30 | 23,394.47 | **23,413.38** | |
| 8 并发 × 256K | SplitKV | 23,413.03 | 23,394.86 | 23,373.79 | **23,393.89** | −0.08% |
| 2 并发 × 1M | 基线 | 16,008.61 | | | **16,008.61** | |
| 2 并发 × 1M | SplitKV | 16,010.79 | | | **16,010.79** | +0.01% |

### 3.3 单请求 trace 回放

使用 `cc-traces-weka-062126` 的确定性输入，生成 1 个 token，单请求 Prefill TPS 按 **prompt token 数 ÷ TTFT** 计算。这个口径观察单请求首 token 延迟对应的吞吐，官方脚本观察并发请求整体的 Prefill 吞吐。

| 场景 | 基线 TPS | SplitKV TPS | 变化 |
| --- | ---: | ---: | ---: |
| 160K，样本 18 | 24,403 | 24,346 | −0.23% |
| 262K，样本 14 | 23,218 | 23,151 | −0.29% |
| 10 样本，131K–262K，每样本 3 次取中位数 | 23,863 | 23,845 | −0.08% |
| 262K，最小 vendor 集，反向顺序复测 5 次 | 23,158 | 23,146 | −0.05% |

并发压测和单请求回放方向一致，**未观察到 Prefill TPS 提升**。反向顺序复测仍接近持平。现有重复次数和差值支持上述判断，小幅波动本身不足以量化性能回退。[端到端原始记录](C:/Users/MECHREVO/Downloads/splitkv_summary_20261123.md)

## 4. 总结

1. **合成测试验证了 SplitKV 能降低 L2 未命中。** 合成 128K 测试确认 SplitKV 实际启用。Cube 读总量近似持平，未命中计数少了 78.8%，GBSA NPU Event 耗时下降 16.1%。
2. **真实 213K 回放的基线已经高命中。** 真实并集去重后的 K/V 只有 38.5 MiB，基线 Cube 读已经有 99.59% 命中，两版回放均为 3.699 ms。上下文长度衡量序列规模，GBSA 的有效工作集取决于 Indexer 实际选中的 region。
3. **当前服务未观察到 Prefill TPS 提升。** 128K、256K、1M 官方压测的变化为 **−0.12% 到 +0.01%**。213K 回放提供了一个基线高命中的实例，现有采样还缺各层和各 chunk 的切段记录，因此结论适用于这次实测配置和输入。
4. **后续对照的关键数据**是每次调用实际选中的 K/V 工作集、基线 Cube 读未命中计数，以及 V9 的 split 开关和段数。尤其是 1M 级输入，目前有端到端 TPS 和独立 dump 的工作集统计，仍缺对应的单算子采样来判断是哪一环限制了收益。

### 数据与复现

- 合成输入、计时与 L2 采集见 [本地原始采集包](D:/agent/GBSA优化/artifacts/gbsa-l2-profile/l2-profile-capture.tar.gz)。
- 真实 213K 的 profiling 在服务机 `/home/jht_test/gbsa_prof2/`，并集分析使用 `/home/jht_test/union_big_analysis.py`。
- 官方压测和 trace A/B 的原始数据在服务机 `/home/jht_test/probe/out/`。原始总结记录了各子目录和复现命令。
