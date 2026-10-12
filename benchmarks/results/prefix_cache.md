# Prefix cache 实测

RTX 4060 Laptop 8GB，本地 Qwen3-0.6B，PyTorch 2.9.1+cu128，BF16，eager。
单请求 prompt 1025 token，完整 KV 块 16 token，生成 8 token；负载预热 2 轮，
重复 3 轮，下表为中位数。冷缓存指清除前缀索引，不重新加载模型或编译 kernel。
输入使用预先 tokenized 的 ID，TTFT 包含调度、输入准备和模型执行，开启相同 trace
回调计时。每轮冷请求后立即执行同一热请求，在同一个引擎内测量。

| 模式 | 冷 TTFT | 热 TTFT | 冷总耗时 | 热总耗时 | 冷计算 token | 热计算 token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 完整 prefill | 67.67ms | 28.23ms | 258.38ms | 234.08ms | 1032 | 8 |
| chunk 128 | 225.59ms | 24.94ms | 393.50ms | 191.39ms | 1032 | 8 |

热请求命中 1024 token，计算只剩最后一个 prompt token 和 7 个 decode token。
KV 命中优化的是 prefill，不省略正常 decode。所有基准轮次冷热生成 token 一致
（随机种子固定），但统计样本小，不能将这些收益推广到随机前缀或线上流量。
缓存默认关闭；需要公共前缀且能以完整块保留在当前引擎中，才有命中收益。

原始记录：[完整 prefill](prefix_cache_full.json)、[chunk 128](prefix_cache_chunk128.json)。

GPU 回归另外使用 FP16、argmax 采样，覆盖完整 prefill、chunked prefill、
CUDA Graph、块对齐与非对齐 prompt、并发共享前缀及私有尾块。
冷热 logits 的相对 L2 误差小于 1%，确定性生成 token 一致。
例如 13-token prompt 命中 12 token，生成 4 token 时总计算从 16 降为 4；
12-token 对齐 prompt 保留最后完整块重算，命中 8 token，总计算从 15 降为 7。

CPU 回归覆盖链式标识、仅成功提交后发布、引用计数、LRU 淘汰、重复 miss、
清缓存、抢占重算、调度预算和随机小容量负载下的所有权与活性。
本机只验证单卡，多卡 TP 未验证。

```bash
uv run python benchmarks/benchmark_prefix_cache.py \
  --model /home/jyp/huggingface/Qwen3-0.6B \
  --output benchmarks/results/prefix_cache_full.json
uv run python benchmarks/benchmark_prefix_cache.py \
  --model /home/jyp/huggingface/Qwen3-0.6B --chunked-prefill --budget 128 \
  --output benchmarks/results/prefix_cache_chunk128.json
MINIVLLM_TEST_MODEL=/home/jyp/huggingface/Qwen3-0.6B \
  uv run python -m unittest discover -s tests -v
```
