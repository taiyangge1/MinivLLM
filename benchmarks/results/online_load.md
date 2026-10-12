# 连续批处理与请求生命周期实测

本地 Qwen3-0.6B，短/长输入 32/128 token，最多生成 16 token，单步预算 32，
batch 最多 4 请求，KV 为 64 个 16-token 块。启用 chunked prefill、eager 执行，
关闭 prefix cache。每组 24 请求，代表输入预热后计时，吞吐包含最后排空请求的时间。
GPU、PyTorch 版本与完整配置见对应 JSON。这是进程内在线到达负载，不包含 HTTP。

| 场景 | 完成 | 主动取消 | 超时 | 拒绝 | 完成 token/s | 完成请求 TTFT p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 泊松到达，配置 20 req/s | 24 | 0 | 0 | 0 | 115.98 | 2085.53 ms |
| 突发，未完成请求容量 4 | 4 | 0 | 0 | 20 | 105.23 | 246.83 ms |
| 泊松 + 主动取消 + 超时 | 12 | 6 | 6 | 0 | 107.53 | 666.02 ms |

三组均没有失败，结束时 `unfinished=0`、`used_kv_blocks=0`。
正常完成的流式 token 数与最终结果一致，所有 `max_tokens` 请求生成了完整的 16 token。
取消请求保留部分结果；超时请求可以在首 token 前结束。

这是单轮小样本验证，不能作为稳定吞吐或尾延迟承诺。固定种子的这组泊松到达实际
提交窗口约 0.80 秒，短样本的实际到达率约 29.84 req/s，与配置的期望 20 req/s 不同。
泊松场景 TTFT 均值约 1083 ms、p95 约 2086 ms，包含真实排队时间。比较其他配置时
必须保持到达种子、输入长度、输出长度和 KV 容量一致，重复多轮。

复现公共参数：

```bash
uv run python benchmarks/benchmark_online.py \
  --model /home/jyp/huggingface/Qwen3-0.6B \
  --requests 24 --rate 20 --short-len 32 --long-len 128 \
  --max-tokens 16 --token-budget 32 --max-sequences 4 --kv-blocks 64 \
  --output benchmarks/results/online_poisson.json
```

突发组额外加 `--arrivals burst --capacity 4`；生命周期组额外加
`--cancel-every 3 --timeout-every 4 --request-timeout 0.05`，分别改输出文件名。
同时触发主动取消和超时的请求以实际生效的结束原因为准。

原始逐请求数据：[泊松](online_poisson.json)、[突发](online_burst.json)、
[生命周期](online_lifecycle.json)。
