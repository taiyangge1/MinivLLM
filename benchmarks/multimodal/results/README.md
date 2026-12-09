# Qwen3-VL 单图适配：步骤 1–4

步骤5–6的多请求、分块预填充与视觉缓存扩展单独记录在[扩展报告](batching.md)，步骤7的真实图像AWQ/KIVI与profiler优化见[量化报告](quantization.md)。下文保留步骤1–4的历史结果。

batch1/2/4/8及不同长度、同批长短图文混合的四方案对照，另见[混合请求量化报告](mixed_quantization.md)。该报告同时记录吞吐、TTFT/TPOT、实际KV容量、显存和质量，保留上述历史报告。

本轮完成独立多模态入口、原生语言解码器、Interleaved-MRoPE、DeepStack、Paged KV 与单请求 decode CUDA Graph。视觉编码器和 merger 复用 Transformers。固定官方 `Qwen/Qwen3-VL-2B-Instruct`，FP16，单图/单活跃请求，上下文 1024，图片最大面积 448×448。原文本模型结果保留在[原目录](../../results/README.md)，本轮没有覆盖其中任何文件。

全部正式结果、输入/模型/源码哈希、原始重复测量、参考张量清单、诊断脚本快照和执行日志收敛在 [baseline.json](baseline.json)。实现和复现命令见[使用文档](../../../docs/multimodal.md)；固定参数见[config.json](../config.json)。本轮是工程正确性基线，不是通用视觉问答准确率评测。

## 完成内容与验证

| 步骤 | 实现及证据 |
|---|---|
| 1：独立基线 | 下载官方固定 revision `89644892e4d85e24eaac8bacfd4f463576704203`；主权重 SHA256 对照官方 LFS，所下载配置/分词/processor 文件对照官方 Git blob；完整 HF 模型分进程运行作为独立参考 |
| 2：图文输入 | 本地图片/PIL 与问题经过 processor；校验占位符数量后替换 embedding；HF 仅负责视觉，语言生成使用本项目 decoder、调度器与内核 |
| 3：位置与融合 | 独立实现三轴 Interleaved-MRoPE；KV 物理位置与 MRoPE 位置分离；DeepStack 在正确残差边界注入；流式映射 QKV/GateUp 并检查缺失权重 |
| 4：运行时 | 复用 Triton 分页注意力；Graph 每步更新三轴位置、rope delta、页表与长度；覆盖 EOS、stop、上下文上限、取消、重新使用和页引用回收 |

四张合成图片包括横图、竖图、形状/文字图片及同网格改色反例，另有一条纯文本请求。原生 eager 与 Graph 分别通过：

- 5 个样例的位置一致，16 个视觉/DeepStack 特征张量逐位一致；视觉部分复用同一 HF 实现，此项主要验证输入与融合接口。
- 每个样例比较 prefill 加 8 步固定历史 decode，共 45 行 logits；每行 argmax 一致。两种模式的最大相对 L2 均为 **0.00437624**，通过固定的 **0.005** 门槛。选定层 hidden states 最大相对 L2 为 0.00426728。
- 每个样例的 32-token 贪心输出与 HF SDPA 一致，预热与 3 次正式重复均一致。图片颜色反例回答 red，原蓝色图片回答 blue；同网格蓝→红→蓝回归通过，未复用陈旧特征。
- 每条 32-token Graph 请求实际 replay 31 次；eager/Graph 的额外 8-token 回归覆盖不同图片网格及纯文本。

这些结论限定于固定样例和所测后端，不代表任意 prompt 的逐位一致。

## 显存与耗时

GPU：RTX 4060 Laptop 8GB；Torch 2.9.1、Transformers 4.57.3、CUDA 12.8。KV 显式限制为 32 页×32 token，FP16 KV **112 MiB**，不按空闲显存铺满。原生权重占用约 4057.95 MiB；加载峰值 4059.47 MiB；Graph 初始化后分配约 4187.72 MiB，正式生成最高约 **4202.24 MiB（4.10 GiB）**。这是 PyTorch allocated，不是驱动层总占用；512 MiB 激活预算是预留额度，不能再当作已用显存重复相加。

以下为预热 1 次、测量 3 次的中位数，固定输出 32 token。端到端计时含图片/文本预处理、传输、视觉编码、prefill、decode 和完成结果物化；含图像 token 的输入长度不同，不能把各行当作相同长度的负载。

| 输入 | HF SDPA 端到端 s | 原生 eager s | 原生 Graph s | eager TPOT ms | Graph TPOT ms |
|---|---:|---:|---:|---:|---:|
| 图形与文字 | 2.957 | 3.285 | 2.683 | 33.43 | 16.19 |
| 同网格红色反例 | 3.075 | 3.315 | 2.677 | 34.55 | 16.30 |
| 横图文字 | 3.058 | 3.243 | 2.735 | 35.15 | 16.26 |
| 竖图颜色 | 3.124 | 3.439 | 2.891 | 39.86 | 16.19 |
| VL checkpoint 的纯文本输入 | 0.926 | 1.281 | 0.535 | 39.80 | 16.06 |

TPOT 是首 token 之后每 token 的同步完成耗时。`vision_ms` 是含传输/特征替换的同步主机阶段时间，图片请求约 2 秒，不能解释为 GPU kernel 的 profiler 占比。Graph 对 decode 的帮助明显，但端到端仍主要受当前视觉路径影响；本阶段没有优化视觉编码器。三次重复、未锁频、顺序进程测量，只作为当前环境的描述性基线，不宣称生产吞吐或跨硬件收益。吞吐与 TTFT 的每次原始数据均在 JSON 中。正式性能测试忽略 EOS 以保证等长；自然 EOS 由独立回归验证。

## 定位并处理的问题

**processor 图片上限未生效。** Transformers 4.57.3 的 fast image processor 未按传给 AutoProcessor 的 min/max 参数覆盖实际 `size`，可能导致意外的大图展开和显存增长。检查实际网格后改为显式设置 `shortest_edge/longest_edge`，并在视觉前向前再次检查 patch 面积。CPU 用正方形、横竖图检查实际约束。

**MRoPE 精度与 Graph 状态。** RoPE 系数保持 FP32，在模型迁移到 FP16 GPU 后安装，避免系数提前截断；decode 采用本请求的 rope delta，而 KV 槽位保持物理 token 序号。Graph 回放更新完整三轴位置，借不同网格、纯文本、取消后复用验证偏移没有残留。

**DeepStack 与权重融合边界。** 对 embedding、视觉输出、DeepStack、文本层 0/1/2/13/27 和最终 norm 分层取证；保留 HF 的 FP16 残差加法边界，在完整 decoder layer 后注入 DeepStack。权重加载逐项校验未知、缺失及融合分片完整性。

**HF eager 浮点参考未通过原门槛，保留为失败诊断。** v1 横图 prefill 的 logits 相对 L2 为 **0.00802141 > 0.005**。逐投影、归一化、SiLU 和注意力舍入路径消融后，全部替换为 HF eager 算子路径时，从 embedding 到 28 层和 logits **逐位一致**；仅替换注意力时为 0.00359987。这在该失败样例上定位到浮点算子/融合舍入路径，而不是位置或权重映射错误。独立 HF SDPA 与 HF eager 首步自身相差 **0.00605367**。

因此 v2 **明确改用 HF SDPA 参考**，保留相同 0.005 门槛，未修改原生 kernel 来迎合参考；上面的正式通过结论只针对 v2。不能将旧 HF eager 门槛标为通过，也不能据一次消融推断所有误差都无害。诊断数据及可复现脚本快照保存在 JSON。

**参考生成默认值覆盖。** 首轮发现 Transformers 会用模型默认值覆盖 GenerationConfig 中的采样/EOS 设置，导致输出长度不同。现将 `do_sample=False`、`eos_token_id=None` 和 `use_model_defaults=False` 显式传给 `generate()`，并断言输出固定长度和多次重复一致。作废测量没有进入正式性能表。

## 回归范围与文本隔离

本轮 CPU discover 共发现 156 项，**114 项通过、42 项因 GPU/模型条件跳过**；多模态 GPU 5 项通过；原 Qwen3-0.6B 文本生成 GPU 3 项通过，包括 FP32 下 full/chunked/Graph 的独立 HF 参考检查。

额外运行旧 TinyLlama 前缀缓存测试时，原测试失败记录保留：其控制字符 token 序列得到全零 logits，HF FP16 参考同样全零，测试用 `norm(a-b)/norm(a)` 得到 0/0。后续子项出现显存不足。临时诊断副本加入有限值检查，并仅对零范数分母使用 `clamp_min(1e-12)` 后，full/chunked/Graph 的冷/热前缀、共享后缀、输出与回收均通过，未再出现显存错误。另以自然文本运行原独立 HF 参考脚本，TinyLlama FP32 的 full/chunked/Graph 均通过，最大绝对 logits 误差为 1.53e-5。没有把原测试标为通过，也没有修改旧文本实现或旧测试。显存问题仅在失败的连续子项进程中出现，未进一步证明其内部资源持有原因。

旧文本结果目录 6 个文件与任务开始时 SHA256 一致，上一轮 AWQ 记录的 8 个实现文件也保持一致。完整失败与诊断日志均保存在本报告 JSON，与多模态通过项分开。

## 可用于简历的表述

> 在自研推理引擎中适配 Qwen3-VL-2B，复用视觉编码器并实现原生 Interleaved-MRoPE、DeepStack 融合与分页 KV，接入单请求 CUDA Graph；建立按层特征、固定历史 logits、生成和缓存生命周期的独立 HF 对照，定位浮点融合路径造成的参考偏差，在 RTX 4060 Laptop 上完成单图 FP16 推理与回归验证。

简历若写性能，应限定为本轮单请求负载的 decode TPOT 约 16 ms；若写显存，应注明上下文/图片预算与 allocated 口径。后续多请求调度、chunked prefill、视觉特征缓存、视频和多模态量化仍需单独实现和评测。
