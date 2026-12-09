# MiniVLLM

面向长上下文与显存受限场景的轻量多模态推理框架。在文本推理引擎上适配 Qwen3-VL，结合 AWQ W4A16 权重量化、KIVI INT4 KV Cache、分页缓存、分块预填充与连续批处理，研究量化容量、抢占重算和吞吐的关系。

在 RTX 4060 Laptop 8GB、相同 85% 总显存预算下，AWQ＋KIVI4 支持 32K 输入与 512 token 输出，纯 AWQ 因单请求 KV 容量不足无法运行；同时保留安全并发对照，明确组合方案的容量收益与吞吐代价。详见[长上下文实验报告](benchmarks/multimodal/results/capacity_quantization.md)与[简历项目介绍](docs/resume.md)。

框架支持 Qwen3、Llama、自写 Triton 注意力内核、前缀共享、重算抢占、张量并行与可选 CUDA Graph。

## 安装

需要 Linux/WSL2、Python 3.11 和 NVIDIA CUDA GPU。在项目根目录执行：

```bash
uv sync
```

## 推理

```python
from myvllm import LLM, SamplingParams

with LLM({
    "model_name_or_path": "Qwen/Qwen3-0.6B",
    "max_model_length": 2048,
    "max_num_batched_tokens": 4096,
    "max_num_sequences": 16,
    "enforce_eager": True,
}) as engine:
    result = engine.generate(["Hello"], SamplingParams(max_tokens=32))
    print(result["text"][0])
```

模型路径也可以是本地 checkpoint 目录，模型结构参数从 checkpoint 读取。Llama 的受限权重需要相应 Hugging Face 访问权限。将 `enforce_eager` 设为 `False` 可启用 CUDA Graph。

`generate()` 接受字符串或 token ID 列表，返回 `text`、`token_ids`、`finish_reasons` 和
`stop_reasons`，仅包含生成部分，顺序与输入一致。聊天输入请先显式应用 tokenizer 的
聊天模板；字符串编码使用 `add_special_tokens=False`。使用 `with` 自动释放 GPU 资源和工作进程。

## 采样与停止条件

```python
# Greedy：直接取原始 logits 最大值，忽略 top-k/top-p，不抽取随机数。
greedy = SamplingParams(temperature=0, max_tokens=32)
# 随机采样：temperature -> top-k -> top-p -> categorical。
sampled = SamplingParams(temperature=0.8, top_k=40, top_p=0.9, seed=42,
                         max_tokens=64, stop=["\n用户：", "<END>"],
                         stop_token_ids=[1234])
```

`top_k=-1` 关闭 top-k，正整数超过词表大小时按词表大小处理；`top_p` 在 `(0,1]`，
`1` 关闭 nucleus 过滤。过滤顺序、top-k 平分阈值和 top-p 累计概率边界与安装的
Transformers logits warper 对照测试。温度必须有限且非负。

请求级 `seed` 为 `[0, 2**63)` 整数，`None` 保留默认随机采样。每个采样步的随机数
由 seed 和该请求的 completion token 序号确定，不依赖请求 ID、batch 行号或其他
请求的加入/取消；中间 chunk 和抢占重算不会多抽随机数。Sequence/IPC 不保存 GPU
generator，种子状态随完整 token 历史恢复。相同 seed 不意味着与 Transformers 的
随机输出逐 token 相同，两者采样实现不同；也不承诺跨设备/精度或不同数值 logits
的输出完全一致。模型数值路径可能在接近决策边界时影响结果。

默认按模型 EOS 停止，`ignore_eos=True` 仅忽略模型 EOS，自定义 stop token/string
仍然生效。`stop` 可为一个字符串或字符串列表，匹配跳过特殊 token 后的**生成文本**，
不匹配 prompt。支持跨 token 的停止字符串、单 token 内的停止字符串和尾部多余字符。
同次解码多个匹配取最早位置，位置相同按配置顺序处理。默认去除匹配的停止字符串及
其后内容；`include_stop_str_in_output=True` 保留停止字符串。自定义 stop token
本身不进入可显示文本。特殊结束标记请用 token ID 或 EOS，不依赖解码后的字符串。

新增结束原因为 `stop_token` 和 `stop_string`，`stop_reason` 给出触发的 token ID
或字符串；EOS 的 stop reason 是 EOS token ID。同一步先检查 EOS/自定义 stop token，
再检查文本停止，最后检查生成长度/上下文上限。原始 `token_ids` 保留实际采样历史，
包括触发停止的 token；若字符串结束在 token 内，文本和 raw token 解码可能不同。

后台流式请求的 `TokenEvent.text_delta` 是可直接显示的增量文本。它暂存可能构成
停止字符串的尾部，以及尚未完整解码的 UTF-8 字节，避免泄露停止标记或输出临时乱码。
终止事件也可能含有 text delta，用于取消/超时/长度上限时补齐未匹配的尾部，因此请
消费到终止事件。正常完成和取消时，所有 delta 拼接等于 `RequestResult.text`。
raw token 事件用于调试，直接解码它们不能保证隐藏停止标记。

```python
handle = manager.submit("Hello", sampled, stream=True)
for event in handle:
    print(event.text_delta, end="", flush=True)
print(handle.result().finish_reason, handle.result().stop_reason)
```

文本停止与文本流目前每步重新解码生成历史，保证 tokenizer 边界正确性，长输出下
有额外 CPU 成本；top-k/top-p 的排序及请求级随机数也有成本，本次不宣称性能提升。

采样功能的端到端性能对照可单独运行：

```bash
uv run python benchmarks/benchmark_sampling.py \
  --model /home/jyp/huggingface/Qwen3-0.6B --repeats 7
```

固定输入与生成长度，关闭前缀缓存和 trace，比较默认采样、greedy、请求 seed、
top-k/top-p 及不会命中的文本停止条件；覆盖 eager/Graph 与 batch 1/8。各路径先预热，
测量顺序打乱，保存所有试验和中位数。额外保留原始采样器数学实现，在当前引擎中
运行以隔离采样器变化；这不是整个项目旧版本与新版本的性能对比，也不测在线服务容量。
当前版本的精选质量和性能结果统一见 [基线报告](benchmarks/results/README.md)。

### 独立参考模型对齐与 CI

`validate_reference.py` 独立加载同一 checkpoint 的 Transformers eager 实现。
先沿参考模型生成的固定历史做 teacher-forcing，逐步比较完整词表 logits；再单独运行
自由 greedy 生成并记录首次 token 分叉。低精度下不会将不同历史的后续 logits 混在一起比较。

`smoke` 使用 5/11/48-token 输入；`extended` 增加分页块及 32/64-token tile 边界、
512/1024-token 输入和接近 2048 的上下文，始终为生成留出位置。六种执行模式覆盖
full、chunked、动态 mixed、纯 decode Graph、prefix 命中和小容量重算抢占。
验证检查路径实际执行及 KV 引用回收，不能仅靠配置开关声称覆盖。
FP32 要求 logits 对齐且自由 greedy token 全部一致；低精度的 token 分叉单独报告，
具体 logits 容差及通过结果保存在 JSON，未通过时退出非零。

```bash
# 单个模型／精度的快速验证：
uv run python benchmarks/validate_reference.py \
  --model /home/jyp/huggingface/Qwen3-0.6B --dtype float32 --suite smoke
# 完整 GPU 回归＋两个模型、三种精度的扩展矩阵：
uv run python scripts/validate_gpu.py \
  --models /home/jyp/huggingface/Qwen3-0.6B \
           /home/jyp/huggingface/TinyLlama-1.1B-Chat-v1.0 \
  --output /tmp/minivllm-validation.json
# CPU 检查：
uv run ruff check .
uv run python -m unittest discover -s tests -v
```

GPU 入口先检查 CUDA 和本地 checkpoint；GPU 回归有任何跳过项也会失败。
每项 GPU 测试及每个模型／精度使用独立进程，避免编译缓存保留显存影响后续检查。`--skip-regression` 仅用于
单独运行矩阵，报告明确记录回归未运行。

[CPU CI](.github/workflows/ci.yml) 每次 push／PR 自动运行 Ruff、固定数据完整性检查和测试。
[GPU CI](.github/workflows/gpu-validation.yml) 手动触发，需要配置带
`self-hosted, linux, x64, gpu` 标签的 runner，并指定 runner 上的两个模型路径；
输出作为 artifact 上传。性能数字不作为 CI 硬性门槛。

本机的第二个 checkpoint 为公开的 [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)，
使用 Llama 架构、默认 RoPE、2048 位置上限；这不等于验证了 Meta Llama-3.2 的 llama3
RoPE 路径。模型权重存于仓库外，不加入 Git。最新结果与验证边界见
[当前基线报告](benchmarks/results/README.md)。

### 固定的小规模质量评测数据

已准备 [minivllm-small-v1 数据集合](benchmarks/data/README.md)：WikiText-2 test 32 篇文章片段、
ARC-Easy test 64 道选择题、CMRC2018 dev 32 道中文阅读题，共 128 条评测样本；另从训练划分
保留 32 条无标签校准文本。仅两个 JSONL 数据文件，合计约 407 KiB，来源版本、抽样规则和哈希
见 `benchmarks/data/manifest.json`。

```bash
# 离线验证数据完整性、原始标签及校准／评测分离：
uv run python scripts/prepare_eval_data.py
```

CPU CI 同时执行此检查。`evaluate_quality.py` 在固定 token 历史下评估中英文正文 NLL/PPL、
ARC 完整选项概率／准确率和 CMRC 参考答案条件 NLL，独立 Transformers eager 作为对照。引擎使用固定 128-token 分块、实际读写分页 KV 缓存。
这些是自定义子集结果，不是完整官方 benchmark 成绩；既有合成长度参考对齐继续用于实现回归。

## 连续批处理

`ContinuousBatching` 持有一个长期运行的引擎。多个客户端线程可随时提交请求；后台线程
在每个模型步之间接收新请求，已完成请求立即退出 batch 并释放 KV 引用，无需等待
同批其他请求完成。开启 chunked prefill 后，新请求的 prefill 可以与已有 decode 混合。

```python
from myvllm import ContinuousBatching, SamplingParams

with ContinuousBatching({
    "model_name_or_path": "/home/jyp/huggingface/Qwen3-0.6B",
    "max_model_length": 512,
    "max_num_batched_tokens": 16,
    "max_num_sequences": 4,
    "enable_chunked_prefill": True,
    "enforce_eager": True,
}, max_pending_requests=128, max_buffered_tokens=64) as manager:
    first = manager.submit("Explain KV cache.", SamplingParams(max_tokens=64))
    second = manager.submit("Hello", SamplingParams(max_tokens=16), stream=True,
                            request_timeout=30)
    for event in second:
        if not event.finished:
            print(event.token_id)
    print(second.result().text)
    first.cancel()
    print(first.result().finish_reason)
    print(manager.stats())
```

`submit()` 返回 `RequestHandle`，不等待生成完成；可指定唯一 `request_id`。
`result(timeout=...)` 只限制客户端等待时间，`request_timeout` 从提交时开始计算，
到期会取消请求。取消返回部分生成结果，结束原因包括 `cancelled`、`timeout`、
`shutdown` 和 `slow_consumer`；正常结束为 `eos`、`max_tokens` 或 `max_model_length`。
输入校验或执行失败由 `result()` 抛出 `RequestFailed`，流的终止事件也包含错误信息。

异步客户端可使用 `await handle.async_result()` 或 `async for event in handle`；
取消异步等待会同时请求取消生成。`stream=True` 必须持续消费事件，token 缓冲区达到
`max_buffered_tokens` 后会取消该慢消费者，避免阻塞其他请求。仅要最终结果时保持
默认的 `stream=False`。终止事件 `finished=True`、`token_id=None`。

`max_pending_requests` 限制所有未完成请求（包含等待和运行中的请求），达到上限时
立即抛出 `RequestQueueFull`。`max_num_sequences` 则限制每个 GPU batch 的请求数量。
`stats()` 提供等待/运行数量、生成 token 数、完成/取消/失败数量和 KV 块占用；
`trace_callback` 继续使用调度 trace，并增加 `cancel` 事件。

`close()` 默认停止接收并等待请求完成；`close(drain=False)` 取消剩余请求。
取消、超时和关闭在模型步边界生效，正在执行的 GPU 步可能再产生一个 token。
当前注意力上下文是进程级状态，每个进程只允许一个后台 GPU manager，也不要同时
运行另一个同步 `LLM` 引擎。引擎初始化、tokenization、调度和释放由同一后台线程负责。
此接口可接入 Python 服务，但项目尚未提供 HTTP 服务端。

`handle.snapshot()` 返回不可变的请求生命周期快照。`state` 依次为 `queued`（管理器
队列）、`admitted`（已进入引擎，可能仍在等待或计算 prefill）、`generating`（已经产生
首 token），最后进入 `completed`、`cancelled` 或 `failed`。取消排队请求可以直接
从 `queued` 进入 `cancelled`；超时、慢消费者和关闭取消通过 `finish_reason` 区分。
快照包含提交、进入引擎、首 token、结束时间及已生成 token 数，时间使用同一进程的
`perf_counter` 单调时钟，不是 UTC 时间。`TokenEvent.generated_at` 记录后台模型步
完成时间，可用于测量生成间隔，避免将客户端读取缓冲的延迟误算为模型延迟。

本地示例会在第一个请求生成期间加入第二个请求，读取第二个请求的 token 流，然后取消第一个：

```bash
uv run python examples/continuous_batching.py --model /home/jyp/huggingface/Qwen3-0.6B
```

## 在线到达负载测试

`benchmarks/benchmark_online.py` 使用后台 manager，以固定间隔、泊松到达或突发方式
持续提交长短请求，不等待前一个请求完成。它测试进程内请求管理与 GPU 调度，不包含
HTTP 网络开销。初始化和代表形状的预热不计入测量；测试结束等待所有已接收请求终结。

```bash
# 混合长短请求，以平均 20 req/s 泊松到达：
uv run python benchmarks/benchmark_online.py \
  --model /home/jyp/huggingface/Qwen3-0.6B \
  --requests 24 --rate 20 --short-len 32 --long-len 128 \
  --max-tokens 16 --token-budget 32 --max-sequences 4 --kv-blocks 64 \
  --output benchmarks/results/online_poisson.json
# 突发过载：容量不足的请求立即拒绝。
# 在上面命令后加 --arrivals burst --capacity 4，并更换 --output。
# 生命周期压力：加 --cancel-every 3 --timeout-every 4 --request-timeout 0.05。
```

JSON 保存每个请求的到达时间、提交偏差、生命周期时间、生成数量、结束原因和延迟。
汇总提供完成/取消/失败/拒绝数量，完成请求的 TTFT、端到端延迟、ITL、TPOT 的
mean/p50/p95/p99，以及包含排空时间的请求与 token 吞吐。没有样本的指标为 `null`。
正常完成的 token 吞吐和包含取消请求已生成 token 的吞吐分别报告；拒绝与取消不会
混入正常完成请求的延迟分布。工作负载计数扣除预热请求，结束时检查没有残留请求或
占用 KV 引用。客户端主动取消在读取第二个 token 后发起，实际取消时机受线程调度影响。

测试使用固定长度合成 token、关闭 prefix cache、忽略 EOS，衡量调度和计算成本，
不衡量回答质量。`--no-chunked` 可用同样到达序列测试完整 prefill；此时预算至少为
模型长度，实际预算会写入 JSON。比较时固定模型、KV 容量、到达种子与生成长度，
另存结果并重复多轮；少量样本的 p99 只作排障参考。脚本最多 200 请求，每个已接收
请求一个消费线程，查看提交偏差以判断负载发生器是否跟得上预定到达率。

在线负载脚本用于另行测量服务调度；当前精选基线采用固定批次的引擎延迟和吞吐，见
[基线报告](benchmarks/results/README.md)。

### 多档负载与多轮对照

`benchmark_online_sweep.py` 顺序运行各配置，每轮使用新的子进程和引擎，保证 GPU
测试不并发。匹配轮次使用相同输入/到达 seed，轮间改变 seed，并交替策略执行顺序。
测量前还会执行突发混合输入预热，计数扣除所有预热请求。支持四种策略：`full`、
原始 `fifo`、只加相同 chunk 上限的 `capped`、以及启用轮转和老化的 `fair`。
纯 decode 可使用 CUDA Graph；混合批次仍是 eager，因此 `graph` 不代表整个负载
都在 Graph 中执行。`full` 预算至少覆盖模型长度，实际预算保存在各轮 JSON 中。

```bash
uv run python benchmarks/benchmark_online_sweep.py \
  --model /home/jyp/huggingface/Qwen3-0.6B \
  --rates 4 8 16 24 --repeats 3 --requests 80 \
  --modes full fifo capped fair --executions eager graph \
  --short-len 16 --long-len 128 --max-tokens 8 \
  --token-budget 32 --prefill-chunk 8 --aging-steps 4 \
  --max-sequences 4 --kv-blocks 64 \
  --ttft-slo-ms 1000 --itl-slo-ms 100 --e2e-slo-ms 10000 \
  --output benchmarks/results/online_sweep.json
```

输出逐轮数据、汇总 JSON、可绘制曲线的 CSV 和 Markdown 表。
每个负载点分别统计长短请求的延迟；汇总给出各轮指标的 median/min/max。
“p95 中位数”是多轮 p95 的中位数，不是合并请求样本后的 p95。

`first_scheduled_at` 是请求首次获得 KV 槽位、准备执行模型的时间。单请求 TTFT 拆为：
提交到进入引擎（包含接收和 tokenization）、进入引擎到首次调度、首次调度到首 token。
第三段包含中间 chunk 之间的等待与可能的重算，不是纯 GPU 时间。
snapshot 在模型步提交后更新首次调度时间，trace 在实际调度时记录该时间。

SLO 达标需完整生成指定长度，并同时满足首 token、最大 token 间隔和端到端延迟目标；
达标比例以全部提交尝试为分母，拒绝、取消、失败和输出截断不算成功。
`goodput_requests_per_second` 只统计达标请求。`tested_capacity` 给出每种配置在
全部重复轮次中均达到 `--required-slo-fraction`（默认 95%）的最高**实测**到达率，
且要求提交偏差 p95 不超过 `--max-submission-lag-ms`（默认 10ms）。
未合格时返回 `null`，不外推未测试的负载；小样本验证不能当作稳定服务容量承诺。

当前基线固定 FIFO、chunk 上限 128 和关闭 prefix cache；公平调度需要按上述脚本另行做配对实验。

## 调试入口与请求追踪

`main.py` 是独立运行入口。使用本地 Qwen3 或 Llama checkpoint：

```bash
uv run python main.py --model /home/jyp/huggingface/Qwen3-0.6B \
  --prompt "请解释 KV Cache" --prompt "什么是分页缓存？" --max-tokens 32
# 无 GPU 也能观察真实调度逻辑（模拟 token，不调用模型）：
uv run python main.py --scheduler-demo
# 终端只看请求 0；JSONL 文件仍记录所有请求：
uv run python main.py --scheduler-demo --trace-seq 0
# 分块模式：每步最多处理 8 个 token，prompt 可以比预算长：
uv run python main.py --model /home/jyp/huggingface/Qwen3-0.6B \
  --chunked-prefill --max-num-batched-tokens 8 \
  --prompt "请详细解释 KV Cache 和分页缓存的作用" \
  --prompt "你好" --trace-file traces/chunked.jsonl
# 无 GPU 查看分块和抢占：
uv run python main.py --scheduler-demo --chunked-prefill
```

模型兼容性按 `config.json` 的 `model_type` 判断，当前仅支持 `qwen3` 和
`llama`，不能把其他架构的模型通过改名变成 Qwen3。

默认写入 `traces/requests.jsonl`，每次运行覆盖；可用 `--trace-file` 指定新文件。
每行记录事件、调度步、单调时钟时间、waiting/running 队列、空闲/占用块数及
请求快照。`enqueue` 表示入队，`before_schedule` 是调度前状态，`scheduled`
表示 KV 槽位已预留但当前步尚未计算；`prefill_chunk` 表示中间分块计算完成，
只更新 KV 进度；`token` 表示计算成功并加入采样 token；
`preempt` 表示释放 KV 后回到等待队列，`finish` 表示请求结束且块已回收。

`num_tokens` 包含 prompt 和生成部分；`num_cached_tokens` 是已经计算 KV 的
token 数。因此 `token` 事件中通常有 `num_tokens = num_cached_tokens + 1`：
新采样的 token 要等下一次 decode 才计算 KV。抢占/结束后 cached 归零。
`num_scheduled_tokens` 是本步需要计算的新 token 数，在 `scheduled` 事件中查看；
`phase=mixed` 表示 decode 请求和 prefill chunk 共享同一个批次。
`block_table[i]` 将逻辑块 i 映射到物理块；位置 t 的物理槽位为
`block_table[t // block_size] * block_size + t % block_size`，只适用于已分配的位置。
追踪文件包含完整 token ID；终端和磁盘同步记录会影响性能，不能用于性能基准。

现有调用也可通过 `LLM(config, trace_callback=callback)` 启用相同追踪，callback
接收一条独立字典快照，默认不启用。CPU 验证：

```bash
uv run python -m unittest discover -s tests -v
```

## Chunked prefill

默认保留完整 prefill 优先模式。配置 `enable_chunked_prefill=True` 后，调度器先
安排运行中的 decode，再用剩余 `max_num_batched_tokens` 预算安排未完成的
prefill 和新请求。预算统计实际计算的 query token 数，包含 decode token。

### Prefill 公平调度

默认 `prefill_scheduler="fifo"` 保留原策略，便于对照。选择 `"fair"` 后，运行中
未完成的 prefill 与等待请求共同竞争剩余预算；近期刚计算过 chunk 的请求让出一轮，
其余候选按剩余计算量和等待步数排序，让短 prompt 更早得到首 token。
等待达到 `prefill_aging_steps` 的请求优先于未达到阈值的请求，且更久未服务者优先，
避免持续到来的短请求一直压住长 prompt。等待权重使用调度步数，保持可复现性。

`max_prefill_chunk_tokens` 限制每个请求每步的 prefill 计算量，包括抢占后的重算；
默认 `None` 表示只受总预算限制。它也可以与 FIFO 配合使用，隔离 chunk 上限自身的
影响。Decode 每个请求仍只计算一个 token，并且保持优先。示例：

```python
config = {
    "model_name_or_path": "/home/jyp/huggingface/Qwen3-0.6B",
    "max_model_length": 512,
    "enable_chunked_prefill": True,
    "max_num_batched_tokens": 32,
    "prefill_scheduler": "fair",
    "max_prefill_chunk_tokens": 8,
    "prefill_aging_steps": 4,
}
```

公平性依赖可用的 token 预算、请求槽位和 KV 容量，不承诺固定等待上界，也不会为了
接收新请求抢占已调度 decode。运行请求的总历史块需求超出 KV 总容量时，prefill
回退到原运行请求优先顺序，避免轮转时互相抢占导致反复重算；trace 的
`kv_pressure_fallback` 标识这次回退。较小 chunk 上限会增加模型步数，单个长请求
可能无法用满总预算，因此不能保证吞吐提升。

CPU 回归复现：预算 2，先计算 8-token 长 prompt 的首 chunk，再加入 1-token 短
prompt，FIFO 在第 5 步生成短请求首 token，fair 在第 2 步生成。
该测试验证调度顺序，不等价于 GPU 加速倍率。本地 trace 可加
`--chunked-prefill --prefill-scheduler fair --prefill-chunk 8 --aging-steps 4`。

每个请求用 `num_cached_tokens` 记录进度，用 `num_scheduled_tokens` 表示当前
chunk 大小；只为 chunk 结束位置预留 KV 块。`ModelRunner` 只打包未缓存的
token，保留绝对 RoPE 位置。Triton 分页 prefill 内核读取历史缓存及当前 chunk，
以绝对 query 位置施加因果掩码。中间 chunk 返回 `None`，不采样、不增加生成
token 数；全部已有 token 的 KV 算完后才采样。被抢占时保留完整 token 历史，
重新分块计算。纯 decode 仍可使用 CUDA Graph，分块及混合批次使用 eager。

例如一个 20-token prompt，在只有该请求且预算为 8 时，按 8、8、4 计算：

```text
prefill_chunk: num_tokens=20, cached=8,  generated=0
prefill_chunk: num_tokens=20, cached=16, generated=0
token:         num_tokens=21, cached=20, generated=1
```

开启方式：

```python
with LLM({
    "model_name_or_path": "/path/to/Qwen3-0.6B",
    "enable_chunked_prefill": True,
    "max_num_batched_tokens": 64,
    "max_model_length": 2048,
}) as engine:
    result = engine.generate(["Hello"], SamplingParams(max_tokens=32))
```

分块放宽的是单步计算预算，单个请求仍受模型长度和物理 KV 总容量限制。
未保证在线负载下的延迟或吞吐提升，需要另行测量。

GPU 数值测试覆盖不同精度、GQA、非连续物理块和带历史偏移的因果掩码。
设置本地模型路径后还会比较完整/分块 prefill 的 logits 与测试用确定性生成，
并验证混合批次、抢占和 CUDA Graph：

```bash
MINIVLLM_TEST_MODEL=/path/to/Qwen3-0.6B \
  uv run python -m unittest discover -s tests -v
```

## Prefix cache

设置 `enable_prefix_caching=True`（默认关闭），即可在同一个引擎内复用重复请求、
公共 system prompt 或抢占请求的已计算前缀。完整 prefill 和 chunked prefill 都支持。

```python
with LLM({
    "model_name_or_path": "/home/jyp/huggingface/Qwen3-0.6B",
    "enable_prefix_caching": True,
    "block_size": 16,
}) as engine:
    params = SamplingParams(max_tokens=32)
    cold = engine.generate(["Explain paged KV cache in detail."], params)
    warm = engine.generate(["Explain paged KV cache in detail."], params)
    print(engine.prefix_cache_stats())
    engine.clear_prefix_cache()
```

只共享已经计算完成的完整块。块标识由前一个块的 SHA-256 标识和本块 token ID
共同生成，因此相同 token 块出现在不同历史中不会错误复用。多个请求引用同一块时
增加引用计数；未满尾块独占，不需要复制 KV 或写时复制。相同批次中同时发生的 miss
允许重复计算，各自保留块；后续请求才能命中新发布的缓存。

请求结束或抢占后，引用归零的完整块保留内容；这些块仍属于可分配空闲容量。
分配优先使用无缓存内容的块，再按最后释放顺序淘汰空闲缓存块，正在使用的块不淘汰。
命中只扫描连续前缀，遇到缺块即停止。模型步成功提交 KV 后才发布完整块。
缓存只在当前引擎有效，不跨模型、进程重启或独立引擎共享。

即使 prompt 全部命中，也至少保留一个 token 重算以获得 logits；如果 prompt 正好
对齐块边界，会重算最后一整块。命中的 token 不消耗调度 token 预算，但共享块仍占
实际 KV 容量。trace 新增 `prefix_cache` 事件和 `num_prefix_cached_tokens`；
`free_blocks` 包含可以被淘汰的空闲缓存块，不等于“没有 KV 内容”的块。
统计中的 `lookups` 是成功进入运行态的请求次数，`hits` 是命中过至少一块的次数，
`hit_tokens` 累计包括抢占重算的命中。清缓存只删除缓存标识，不释放运行中请求的块，
也不重置统计。

本地入口可直接观察第二轮命中：

```bash
uv run python main.py --model /home/jyp/huggingface/Qwen3-0.6B \
  --prefix-cache --repeat 2 --block-size 16 \
  --prompt "请详细解释大语言模型推理时 KV Cache 和分页缓存的区别。"
uv run python benchmarks/benchmark_prefix_cache.py \
  --model /home/jyp/huggingface/Qwen3-0.6B --chunked-prefill --budget 128
```

当前基线的数值矩阵覆盖 prefix 命中；性能基线关闭 prefix cache，避免复用收益掩盖计算成本。

## 代码目录

- `src/myvllm/config.py`：运行配置和模型元数据校验。
- `src/myvllm/engine/`：请求、调度、分页缓存、GPU 执行和进程管理。
- `src/myvllm/models/`：Qwen3、Llama、共享 MLP 和模型工厂。
- `src/myvllm/layers/`：注意力内核、张量并行层、RMSNorm、RoPE 和采样。
- `src/myvllm/utils/`：执行上下文和权重加载。
- `benchmarks/`：prefill、decode 和端到端吞吐测试。

## Benchmark

在项目根目录执行：

```bash
uv run python benchmarks/benchmark_prefilling.py
uv run python benchmarks/benchmark_decoding.py --batch-sizes 1 8 --seq-lens 128 512
uv run python benchmarks/benchmark_tps.py --backend minivllm
# 可选：安装 vLLM，对比三个后端，各自独立进程运行。
uv sync --extra vllm
uv run python benchmarks/benchmark_tps.py --backend all
```

内核基准引用框架实现并检查数值结果，也保留朴素和旧版实现作为对照。吞吐测试统一输入 token、精度与生成长度，仅统计生成 token，计时包含 prefill、排除模型加载和预热。性能需要在相同硬件条件下实测。

### 当前优化版的固定基线

配置锁定于 [`baseline_config.json`](benchmarks/baseline_config.json)：两份本地 checkpoint 的
revision／权重和 tokenizer 元数据哈希、三精度质量计分、FP16/BF16 性能、上下文／缓存／调度配置。
一键运行全部回归、独立参考、质量和七轮性能；每个 GPU 工作单元使用独立进程：

```bash
uv run python scripts/run_baseline.py \
  --output /tmp/minivllm-baseline.json --work-dir /tmp/minivllm-baseline-workers
```

源码、配置和数据哈希在运行前后校验；运行中不能修改这些文件。质量评测采用 1024-token 窗口、
stride 512，每个正文目标 token 只计分一次，文章分别计分。每个窗口经固定 128-token 分块的
分页 attention，真实写入并读取 KV 缓存；问答条件序列上限 2048。
ARC 同时报告原始与 continuation-token 长度归一化准确率，后者不冒充 harness 的其他归一化定义；
CMRC 记录首个参考答案的条件 NLL，未测生成式 EM/F1。上下文和答案分别 tokenize 后拼接，
不使用 chat 模板或隐式 BOS/EOS，所有规则都记录在配置中。

性能使用自然英文文章前缀，固定 128／1024 token 和 batch 1／8／4，生成 64 token，
关闭 prefix cache、开启 chunked prefill 和 decode CUDA Graph。预热两轮后测七轮；
TTFT／TPOT 使用同步后的每步完成时间，计时包含调度、采样与观测开销，排除初始化和入队。
显存报告 PyTorch allocated／reserved、权重及固定 KV 容量，不混称为驱动总 VRAM。

基线“完整运行”与“严格参考对齐”分别报告。Qwen3 低精度的已知差异继续记录为失败；
用于误差定位的慢速替换算子不会混入生产基线。模型／dtype／配置不同的结果不能直接相减得出优化收益。

### 实验记录格式

所有 benchmark 使用同一 schema v1：`metadata`、`engine_config`、`workload`、
`measurement`，以及各实验的原始 trial 和汇总。元数据包含 Git commit／dirty、实际源码
SHA-256、Python／依赖／CUDA／GPU、模型 revision 与本地权重内容 SHA-256。
元数据收集及权重哈希在计时区间之外；远程模型 ID 不做额外网络查询，revision 未知则
明确保留 null，正式实验建议使用固定 revision 的本地 checkpoint。

TPS 基准预热后默认测量 7 轮，保存每轮和中位数。跨后端隔离进程、统一输入／精度／
输出长度；调度预算仍按实际后端配置记录，不能据此声称所有内部参数相同。
新实验默认作为本地产物忽略；精选结果合并后再保留。结果目录仅保留
[当前基线说明](benchmarks/results/README.md) 和 `baseline.json`，包含完整回归／参考矩阵、质量结果和性能原始轮次。

### Chunked prefill 性能对照

```bash
uv run python benchmarks/benchmark_chunked_prefill.py \
  --model /home/jyp/huggingface/Qwen3-0.6B \
  --budgets 64 128 256 --warmup 1 --repeats 3 \
  --output benchmarks/results/chunked_prefill.json
```

脚本依次比较未分块模式（预算至少 4096）与指定的分块预算，每个模式独立进程。
使用相同精度、输入 token、生成长度、并发上限及固定 KV 容量，关闭 CUDA Graph
和 trace，实际负载先预热再计时。输出 token 数必须一致，否则测试报错。
默认输入是 2 条 128-token 短请求和 2 条 1024-token 长请求，各生成 64 个 token。
输入是精确长度的合成 token，不用于评价回答质量。

两类场景：`batch` 是所有请求同时入队；`interleaved` 是短请求开始 decode、
各生成至少 4 个 token 后再插入长请求。可用 `--scenario` 单独选择，用
`--short-len`、`--long-len`、`--num-short`、`--num-long` 和 `--max-tokens` 改变负载。
这是通过离线 `add_prompt()` / `step()` 驱动的受控调度实验，不含 HTTP/网络开销，
也不是固定到达率的在线压测。

- TTFT：从请求入队到第一个生成 token 的时间，包含排队和 prefill。
- TPOT：每条请求从首 token 到末 token 的平均生成间隔。
- ITL P95/max：相邻生成 token 的间隔，用于观察 decode 停顿。
- TPS：总输出 token 数除以整体耗时，包含 prefill，不包含模型加载及预热。

终端显示各轮指标的中位数；JSON 保存每一轮、每个请求的 token 时间和显存峰值。
尤其看 `interleaved` 的短请求最大 ITL，以及长请求 TTFT 和总吞吐量之间的取舍。
只插入一次长请求时，停顿可能少于所有间隔的 5%，P95 未必能体现这次停顿。
默认请求数少，P95 仅供探索；增加请求数、预热次数与重复次数后再作稳定性判断。
本实验固定足够的 KV 容量以排除抢占影响，显存不足时会报错，需要缩小负载。

### CPU / CUDA profiling 与显存预热

```bash
uv run python benchmarks/profile_engine.py \
  --model /home/jyp/huggingface/Qwen3-0.6B --budget 128 \
  --output benchmarks/results/profile_engine
```

实际负载预热后，分别记录调度、prefill/decode 输入准备、张量创建及 H2D 提交、
模型执行、LM Head、采样和提交结果。输出 `_summary.json`、`_operators.txt` 和
可在 Perfetto 中打开的 `_trace.json`。CPU 的 `wall_ms` 包含子阶段，
`self_wall_ms` 扣除已测量的子阶段；这些嵌套时间不能直接相加。
CUDA Event 的 span 包含 GPU 流中的空闲/提交间隔，算子表另提供 kernel 设备时间。
Profiler 本身会影响性能，应使用前面的独立 benchmark 判断吞吐量和延迟收益。

LM Head 只为当前步可以采样的请求投影词表：中间 chunk 不计算 logits，混合批次
只选择需要采样的 hidden 行；所有 TP rank 使用一致的选择，避免无用的 logits
通信。summary 中 `projected_logit_rows` 应等于 `required_logit_rows`。

初始化时的显存预热覆盖最大 token 批次、最大请求/采样行数、最长上下文 decode、
中间 chunk 和混合批次，以及最大采样行数下 top-k/top-p 和请求级 seed 的临时空间。
使用每层一个只读零值临时 KV 块，逻辑块可以映射到该块，
并禁用所有写入，避免为了预热分配完整长上下文 KV。临时 KV 的内存不计入激活预留。
启用 CUDA Graph 时先用临时 KV 实际捕获并测量 Graph 峰值，释放后再分配真实 KV、
重新捕获正式 Graph；这会增加初始化耗时，但避免用 eager 峰值低估 Graph 内存。
Graph 最大 batch 不超过单步 token 预算。profiling summary 的 `memory_profile` 保存各个预热形状的峰值、
激活预留、Graph 预留与实际初始化分配，便于核对；多种代表形状的预热不能替代
针对实际负载的显存压力测试。

当前版本仅保留优化后基线，没有把历史优化前后的差值当作本次测量的加速比。

## 功能边界

- 支持 default 和 llama3 RoPE，不支持量化、MoE 或在线服务 API。
- 未启用 chunked prefill 时，`max_num_batched_tokens` 必须不小于 `max_model_length`；启用后允许更小的单步预算。
- query/KV 头数和 MLP 中间维度必须能被张量并行的 `world_size` 整除。
- `gpu_memory_utilization` 是总显存预算，包含模型与计算峰值；CUDA Graph 需要额外余量。
- 模型权重使用 safetensors，加载时检查缺失参数和维度不匹配。

### KIVI 风格分页 KV 量化

支持 4-bit / 2-bit 打包缓存、K 按通道与 V 按 token 分组仿射量化、有限浮点残余池，以及融合反量化的 paged decode / chunked prefill。默认关闭；算法、配置、与论文的分页调度差异和验证方法见 [KIVI 文档](docs/kivi.md)。固定实验协议见 [kivi_config.json](benchmarks/kivi_config.json)。 注意力采用来源专用读取、FP16 prefill tile优化，以及基于在线softmax状态合并的split-KV decode；提供独立参考、配置消融与GPU时间线复核，结果见 [实验报告](benchmarks/results/README.md)。浮点基线仍由 `baseline-optimized-v1` 固定，新实验使用同配置浮点对照，不覆盖旧基线。

### RTN W4A16 权重量化

单 GPU FP16 模式下可设置 `weight_quantization="rtn"`、`weight_group_size=128`，将 QKV/O 与 MLP 投影转为真正打包的 INT4 权重；embedding、LM Head 与 Norm 保留浮点。提供融合 GEMV/GEMM，按 batch 选择向量归约或 FP16 Tensor Core 路径，按 tile 解包并计算，无完整浮点权重影子，可与 KIVI KV 量化组合。当前先加载浮点模型再转换，不降低初始浮点加载峰值。使用与验证见 [RTN 文档](docs/rtn.md)，固定协议见 [rtn_config.json](benchmarks/rtn_config.json)，实测结论集中在[实验报告](benchmarks/results/README.md)。

AWQ 本地对称／非对称编码变体支持独立训练集校准通道缩放与权重裁剪，使用 `weight_quantization="awq"` 和 `awq_checkpoint` 加载本地产物（由产物格式选择编码，非对称 zero point 按 U4 打包）；输入缩放优先融合进 RMSNorm/激活的输出，剩余路径使用专门调优的线性内核。实现差异、产物验证和复现见 [AWQ 文档](docs/awq.md)。 已完成 Qwen3-1.7B 的 FP16／对称／非对称迁移对照，并针对大 prefill 引入最多 48 MiB 的共享反量化工作区、小批量 decode 引入选择性 split-K，分别检查吞吐、额外显存与同权重误差；新模型可通过 `scripts/run_awq_model.py` 复用固定协议并重新校准，结果见[实验报告](benchmarks/results/README.md)。


## 多模态适配（独立实验）

新增每请求单图的Qwen3-VL-2B FP16入口，支持多请求批处理、chunked prefill和有界视觉特征LRU；复用视觉编码器并由自有引擎执行文本解码、
Interleaved-MRoPE、DeepStack、Paged KV与CUDA Graph。配置、图片样例与报告独立于
文本模型；范围、使用及验证见[多模态文档](docs/multimodal.md)和
[多模态结果](benchmarks/multimodal/results/README.md)。

多模态步骤5–6的多请求调度、跨图像token分块、动态batch Graph与有界视觉特征缓存，见[独立扩展报告](benchmarks/multimodal/results/batching.md)。

多模态步骤7新增真实图像校准的文本解码器AWQ、KIVI 2/4bit及视觉patch路径的profiler优化，见[独立量化报告](benchmarks/multimodal/results/quantization.md)。
