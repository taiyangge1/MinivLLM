# 采样与停止功能性能实测

## 条件与方法

模型：本地 Qwen3-0.6B，BF16；GPU：RTX 4060 Laptop GPU。
每条请求输入 32 token、输出 64 token，temperature=1（greedy 为 0），ignore_eos=True。
关闭 prefix cache 和 trace；chunked prefill 开启、token 预算 64；固定足够的 KV 容量。
各配置独立进程；每个采样路径预热 2 次、测量 7 次，每轮打乱路径顺序。
计时包含 prefill、decode、采样和最终文本解码，排除初始化和预热。
全部 196 次计时试验都满足固定输出长度，结束后无活动 KV 引用。

文本 stop 使用不会命中的标记，防止用提前结束冒充加速。
seed=42，top_k=40，top_p=0.9。这里只测离线批次，不是在线 SLO/服务容量测试。

## 中位数吞吐（生成 token/s）

| 路径 | eager B1 | eager B8 | Graph B1 | Graph B8 |
|---|---:|---:|---:|---:|
| 原始采样器 | 40.2 | 306.6 | 156.2 | 926.1 |
| 当前默认采样 | 42.2 | 311.1 | 154.5 | 926.3 |
| Greedy | 41.2 | 309.5 | 154.9 | 934.7 |
| 请求 seed | 41.8 | 309.9 | 154.9 | 923.4 |
| top-k/top-p | 40.0 | 289.2 | 148.8 | 815.6 |
| top-k/top-p + seed | 40.3 | 283.7 | 149.9 | 809.7 |
| 文本 stop（未命中） | 41.8 | 308.3 | 154.9 | 895.1 |

## 相对当前默认采样的吞吐变化

| 路径 | eager B1 | eager B8 | Graph B1 | Graph B8 |
|---|---:|---:|---:|---:|
| 原始采样器 | -4.73% | -1.42% | +1.11% | -0.02% |
| Greedy | -2.29% | -0.52% | +0.27% | +0.91% |
| 请求 seed | -0.74% | -0.37% | +0.21% | -0.31% |
| top-k/top-p | -5.00% | -7.02% | -3.67% | -11.95% |
| top-k/top-p + seed | -4.31% | -8.81% | -3.02% | -12.58% |
| 文本 stop（未命中） | -0.82% | -0.88% | +0.23% | -3.36% |

## 结论与范围

- 没有测出新增功能带来明显、稳定的端到端性能提升。Greedy 的中位数变化为 -2.29% 到 +0.91%，试验耗时范围重叠，不能宣传为稳定加速。
- 请求 seed 的变化约 -0.74% 到 +0.21%，本负载下开销较小；这不能外推更大 batch、更多请求或更小模型。
- top-k/top-p 吞吐下降约 3.67% 到 11.95%；叠加 seed 时下降约 3.02% 到 12.58%。排序开销在 Graph B8 下更明显。
- 文本 stop 未命中时 Graph B8 下降约 3.36%；每步历史解码有 CPU 成本，64-token 结果不能外推长生成。
- 当前默认采样与原始采样器在 Graph B8 几乎相同（约 926 token/s），未见明显吞吐退化；其余配置的小差异不能视为已证实收益。
- 原始采样器只是在当前引擎中重放原始数学实现，保留原始 dtype/in-place 行为；不是整个项目旧版本与新版本的比较。
- Graph 与 eager 的差别来自已有 CUDA Graph 执行路径，不能算作这次生成参数功能的收益。
- Greedy 和随机采样生成内容不同，比较控制计算形状和长度，不能说明它们具有相同生成质量。
- 七轮试验中位数用于本机探索，没有给出统计显著性或生产容量承诺；原始文件保留每轮耗时、范围和显存峰值。

## 复现

```bash
uv run python benchmarks/benchmark_sampling.py \
  --model /home/jyp/huggingface/Qwen3-0.6B \
  --prompt-len 32 --max-tokens 64 --warmup 2 --repeats 7
```

脚本：[benchmark_sampling.py](../benchmark_sampling.py)。
原始数据：[sampling_features.json](sampling_features.json)。
