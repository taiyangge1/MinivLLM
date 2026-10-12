# Prefill 公平调度与在线负载对照

模型为本地 Qwen3-0.6B，RTX 4060 Laptop GPU，BF16。输入为 16/128 token 的
长短混合请求，每个请求强制生成 8 token；KV 为 64 个 16-token 块，最多 4 个
运行请求，未完成请求容量 32。关闭 prefix cache，使用固定长度合成 token。

此次完成 **32 轮 GPU 负载**：配置到达率 8/24 req/s，泊松到达，各重复两轮；
四种 prefill 策略分别在 eager 与 CUDA Graph 配置下运行，每轮 24 请求。
匹配轮次使用相同输入与到达 seed（42、43），轮间逆转策略执行顺序。
每轮单独启动引擎，初始化和预热不计时，吞吐计入最终排空时间。

策略定义：

- `full`：完整 prefill，预算至少为模型长度，此次实际为 136。
- `fifo`：原 chunked FIFO，单步预算 32，不额外限制单请求 chunk。
- `capped`：FIFO，预算 32，每请求 chunk 上限 8。
- `fair`：同样预算和 chunk 上限，增加短请求优先、轮转和 4 步老化阈值。

因此 `capped` 与 `fair` 才是隔离公平排序作用的对照；`full` 的预算和内核路径不同。
Graph 只捕获纯 decode，混合批次仍走 eager。

## 配置 24 req/s 的结果

以下为两轮统计量的中位数；延迟是各轮 p95 的中位数，不是合并样本的 p95。
完整轮次范围和原始逐请求数据保存在汇总 JSON 与 trials 目录。

| 策略 | 执行 | 完成 token/s | 短 TTFT p95 ms | 长 TTFT p95 ms | SLO 达标比例 |
| --- | --- | ---: | ---: | ---: | ---: |
| fifo | eager | 78.81 | 1350.84 | 1497.16 | 66.7% |
| capped | eager | 62.21 | 1714.18 | 2101.15 | 43.8% |
| fair | eager | 66.32 | 1530.72 | 1909.71 | 52.1% |
| fifo | graph | 109.13 | 844.76 | 954.80 | 97.9% |
| capped | graph | 66.56 | 1635.88 | 2021.70 | 52.1% |
| fair | graph | 71.21 | 1505.88 | 1846.00 | 52.1% |
| full | eager | 114.55 | 795.86 | 783.85 | 81.2% |
| full | graph | 199.14 | 197.02 | 196.26 | 100.0% |

在相同 chunk 上限的 eager 对照中，fair 的短 TTFT p95 比 capped 低约 **10.7%**，
完成 token 吞吐高约 **6.6%**。但 fair 仍弱于不限制 chunk 的原 FIFO：小 chunk
增加模型步数和启动开销，较好的分配顺序不能保证抵消这些成本。
这组数据不支持宣称“公平策略总体优于 FIFO”，因此保留 FIFO 为默认值。
两轮小样本也不足以把这些百分比作为稳定收益承诺。

延迟目标为 TTFT <=1000ms、单请求最大 ITL <=100ms、端到端 <=10000ms，且必须
完整生成 8 token；达标比例以全部提交尝试为分母。容量筛选要求每轮均有至少 95%
请求达标，并要求提交偏差 p95 <=10ms。此次 fifo/graph 和 full/graph 在 24 req/s
点合格，其余配置最高合格实测点为 8 req/s。只测试了两个到达率，不外推中间点或
稳定生产容量；泊松短样本的实际到达率与配置期望值不同，实际值见各轮 JSON。

32 轮均无失败，结束时没有残留请求或占用 KV 引用，每个正常结束请求的流式 token
数与最终结果一致。计数已扣除预热请求。

## 调度行为与边界

CPU 回归：预算 2，先执行 8-token 长 prompt 的首 chunk，再加入 1-token 短请求，
FIFO 在第 5 步生成短请求首 token，fair 在第 2 步生成。
GPU 集成测试使用 16-token 长 prompt，在首 chunk 完成时提交短请求，断言 FIFO
第 9 步、fair 第 2 步生成短请求首 token。这验证的是调度机会，不是延迟加速倍率。
另有持续短请求到达时的老化测试、相同长度的轮转测试、小 KV 压力下的随机进度
测试，以及混合批次/前缀共享/取消回收的真实 GPU 测试。

Decode 保持优先，fair 只能竞争剩余预算和可用槽位；KV 过量承诺时会回退到原运行
请求顺序，避免多个部分 prefill 互相抢占重算。共享块按历史需求计数时可能保守地
提前触发回退。这些条件下不承诺固定等待上界。

## 复现

```bash
uv run python benchmarks/benchmark_online_sweep.py \
  --model /home/jyp/huggingface/Qwen3-0.6B \
  --requests 24 --rates 8 24 --repeats 2 \
  --modes full fifo capped fair --executions eager graph \
  --short-len 16 --long-len 128 --max-tokens 8 \
  --token-budget 32 --max-sequences 4 --capacity 32 --kv-blocks 64 \
  --prefill-chunk 8 --aging-steps 4 \
  --output benchmarks/results/fairness_online_sweep.json
```

[完整汇总表](fairness_online_sweep.md)、[CSV 曲线数据](fairness_online_sweep.csv)、
[JSON 汇总与逐轮数据](fairness_online_sweep.json)。
