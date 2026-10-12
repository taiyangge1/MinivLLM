# Runner 优化实测

硬件：RTX 4060 Laptop 8GB；模型：本地 Qwen3-0.6B（不是 Qwen3.5）；
PyTorch 2.9.1+cu128，BF16，单卡。优化前源码保存到临时快照，通过 PYTHONPATH
运行相同测试脚本；优化后使用工作区源码。快照是本次修改前版本，不是上游原始版本。

## 消除无用 logits

中间 chunk 仍执行模型 backbone、写入 KV；仅完成当前上下文的请求进入 LM Head 和
采样。无请求需要采样时完全跳过 LM Head；混合批次只投影需要的 hidden 行。
因此不会改变 chunk 数量、调度或正常采样次数。

同一 interleaved 负载（2 个短请求 128 token、2 个长请求 1024 token，
每请求生成 32 token，chunk 预算 128，预热 2 次）共 54 步：

| 指标 | 修改前 | 修改后 |
| --- | ---: | ---: |
| 必需 logits 行数 | 128 | 128 |
| 实际投影行数 | 145 | 128 |
| LM Head 调用次数 | 54 | 54 |
| 创建/传输元数据张量次数 | 418 | 381 |

每步仍有 decode 请求需要 logits，所以这个混合负载没有省掉整个 LM Head 调用。
全是未完成 chunk 的路径另由单元测试确认不调用 LM Head 和 sampler。

## CPU 与输入 profiling

修改后平均 CPU wall time：调度 0.035ms；prefill 输入准备 0.565ms；decode 输入
准备 0.378ms。输入准备包含张量创建和 H2D 提交，扣除这些已测子阶段后，分别为
0.072ms 和 0.034ms。在此负载下，CPU 调度不是首要耗时。

测量会受 profiler 开销影响；阶段 inclusive 时间有重叠，不能直接相加。
CUDA Event span 包含提交间隔与流空闲，不能当成纯 kernel 时间。
算子设备时间和 Chrome trace 用于定位实际 GPU 执行。

原始小型统计：
[修改前](runner_before_summary.json)、[修改后](runner_after_summary.json)；
算子表：[修改前](runner_before_operators.txt)、[修改后](runner_after_operators.txt)。
原始大体积 trace 由脚本生成，默认不纳入 Git。

## 不带 profiler 的性能对照

相同硬件、精度、输入和固定 KV 容量；预算 128，预热 2 次，重复 3 次，
每请求生成 64 token，eager。数字为脚本汇总的中位数。

| 场景 | 修改前 TPS | 修改后 TPS | 修改前短请求最大 ITL | 修改后短请求最大 ITL |
| --- | ---: | ---: | ---: | ---: |
| batch / full prefill | 161.8 | 158.4 | 28.78ms | 28.00ms |
| interleaved / full prefill | 149.3 | 145.0 | 130.24ms | 131.28ms |
| batch / chunk 128 | 126.6 | 122.9 | 31.02ms | 30.16ms |
| interleaved / chunk 128 | 118.2 | 114.7 | 32.23ms | 31.59ms |

这轮没有测出吞吐量提升；full 对照也下降，存在运行波动，但没有足够证据把差异
完全归因于波动。应表述为减少无用词表投影，不能宣称 TPS 提升。
完整数据：[修改前](runner_before_benchmark.json)、[修改后](runner_after_benchmark.json)。

## 显存预热

预热覆盖 token 密集、采样行数密集、最长上下文 decode、中间 chunk、混合批次，
按多个峰值中的最大值预留激活，再确定真实 KV 容量。临时 KV 每层仅一个物理块，
逻辑块复用，只读且禁止写入；临时 KV 大小从激活预留中扣除。

上述 4 请求 profiling 配置中，采样密集预热峰值约 1180.79MiB，高于单请求
token 密集预热的 1151.28MiB；激活预留 33.51MiB。旧的单一形状无法覆盖这个峰值。
16 请求同时采样的 GPU 压力测试使用 36.64MiB 激活预留，实际运行增量为 4.80MiB。

CUDA Graph 不能仅由 eager decode 峰值估算。初始化先在临时 KV 上实际捕获、测量
峰值并释放，再按预留分配真实 KV，重新捕获正式 Graph。这增加启动成本。
测试比较正式 Graph 分配量与测量预留，另外保留 2MiB 分配器差异容忍量。
代表形状测量不是任意模型/负载的最坏情况证明；多卡 TP 未在本机验证。

## 复现

```bash
uv run python benchmarks/profile_engine.py \
  --model /home/jyp/huggingface/Qwen3-0.6B --budget 128 \
  --output benchmarks/results/profile_engine
MINIVLLM_TEST_MODEL=/home/jyp/huggingface/Qwen3-0.6B \
  uv run python -m unittest discover -s tests -p test_chunked_gpu.py -v
```
