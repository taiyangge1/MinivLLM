---
title: MiniVLLM：面向长上下文与显存受限场景的轻量多模态推理框架
subtitle: 项目技术报告
author: 蒋炎培
date: 2026 年 11 月
---

# 摘要

本项目在自研轻量推理引擎上适配 Qwen3-VL-2B-Instruct，面向 8 GB 消费级 GPU 的长图文推理。工作覆盖三部分：分页 KV Cache、分块 Prefill、连续批处理与 CUDA Graph 构成的调度执行层；RTN、AWQ W4A16 权重量化与 KIVI INT4 KV 量化的实现、融合算子与对照实验；以及视觉编码复用、Interleaved-MRoPE 与 DeepStack 的多模态接入。在 RTX 4060 Laptop 8 GB、85% 总显存预算下，AWQ 与 KIVI4 组合把 KV 容量由 FP16 的 10,400 个 token 槽位提升到 65,536，使 32K 输入加 512 token 输出从初始化拒绝变为可运行。容量受限的 4K、并发 8 负载中，组合相对过载纯 AWQ 提升 2.24 倍，但收益来自避免 1,456 次抢占与 977,152 个 token 重算，而非内核普遍加速。

**关键词**：轻量推理引擎；Qwen3-VL；AWQ；KIVI；分页 KV Cache；连续批处理

# 1 项目概述

MiniVLLM 是一个面向教学与实验的轻量 LLM 推理框架，目标是在消费级显卡上跑通长上下文和多模态的完整闭环，而不是复刻生产级服务。项目在自研文本引擎之上适配 Qwen3-VL-2B-Instruct，用 AWQ 压缩文本解码器权重、用 KIVI 压缩 KV Cache，并以分页缓存、分块 Prefill、连续批处理和 CUDA Graph 支撑批处理执行。代码规模约 8.5 千行（src）、11.5 千行（benchmarks），测试 47 个文件、约 6 千行；实验平台为 RTX 4060 Laptop 8 GB。

# 2 整体架构与调度

引擎自下而上分为四层。ModelRunner 是唯一的 GPU 执行者：rank 0 负责采样，张量并行 worker 由子进程启动并经 NCCL 通信，控制消息走带 4 字节长度前缀的共享内存与 pickle。Scheduler 以 token 为单位组批，BlockManager 管理物理页，LLMEngine 与 ContinuousBatching 对外提供同步生成和流式接口。

请求依次经历入队、准入、prefill、decode、采样与结束。prefill 可分块推进，中间块只写入 KV 并返回已计算长度，不产生 token；decode 每步为每个请求取一个 token。分页 KV 将各层缓存放在统一大张量中，逻辑块经 block table 映射到物理块，写入位置为 block_id × block_size + offset。前缀缓存用链式 SHA-256 标识完整块，按引用计数共享；只复用完整块，不做写时复制，未命中时允许重复计算。

调度默认 full prefill，严格 FIFO；chunked 模式优先 decode，并按 token 预算装入 prefill 块，可混合多个请求。prefill 策略另有 fair 模式，用 aging 防止长请求饿死。KV 不足时执行 recompute 抢占：释放受害请求的 KV，保留完整 token 历史，之后重新 prefill。连续批处理在后台线程推进，请求状态为 queued、admitted、generating、completed、cancelled 或 failed；输出以 text_delta 流式返回，队列、结果缓冲与超时共同构成背压。CUDA Graph 只捕获 decode，按 1、2、4、8 等 batch 档位共享内存池；prefill 和混合批次仍走 eager。

表 1 主要模块与职责

| 模块 | 职责 | 关键实现 |
|---|---|---|
| LLMEngine / ContinuousBatching | 生命周期、流式输出、取消与背压 | 后台线程 + 请求状态机 |
| Scheduler | 组批、token 预算、抢占 | full / chunked，FIFO / fair |
| BlockManager | 分页 KV 分配与前缀复用 | 链式 SHA-256、引用计数 |
| ModelRunner | GPU 执行、张量并行、Graph | rank 0 采样、共享内存 RPC |
| 量化层 | W4A16 与 KV 压缩 | RTN / AWQ / KIVI Triton 内核 |

# 3 量化实现与实验

量化分两条线。权重侧实现 RTN 与 AWQ 两种 W4A16。RTN 采用 group=128 的对称 INT4，scale 为 absmax/7，nibble 以偏移二进制存放，反量化与 GEMV/GEMM 融合，推理时常驻显存中不再保留 FP16 权重影子，但加载阶段仍需先载入浮点权重。AWQ 离线用 32 条训练文本校准，先按 20 个候选搜索逐通道缩放系数，再按 10 个候选搜索裁剪阈值；支持对称与 U4 非对称（带 zero point）两种编码。输入缩放被折叠进 RMSNorm、SiLU 与 attention epilogue，推理时不再单独计算；在 Qwen3-1.7B 上反量化使用 48 MiB 共享 workspace。KV 侧实现 KIVI：K 在页内沿 token 分组，V 在 token 内沿特征分组，支持 2/4 bit，近期 token 保留在浮点残余池；注意力内核融合反量化，decode 采用 split-KV 在线 softmax 归并，并支持直接写入压缩页。

表 2 四方案容量与吞吐（Qwen3-VL-2B）

| 方案 | KV 槽位 | 32K 输入 + 512 输出 | 4K / batch 8（tok/s） |
|---|---:|---|---:|
| FP16 | 10,400 | 初始化容量拒绝 | 29.02 |
| AWQ | 28,352 | 初始化容量拒绝 | 52.52 |
| KIVI4 | 30,880 | 初始化容量拒绝 | 45.79 |
| AWQ + KIVI4 | 65,536 | 59.92 / 60.24 秒 | 117.61 |

相同 85% 总显存预算下，四种方案分别获得表 2 中的 KV token 槽位；组合受 2,048 页协议上限约束，该数字不是硬件极限。32K 输入加 512 输出时，前三种方案在初始化阶段因容量不足被主动拒绝，不是 CUDA OOM；只有组合完成，显式预热后纯文本与图文分别耗时 59.92 与 60.24 秒，零抢占、零重算。首次调用耗时 475.51 秒，定位为 block-table 宽度变化触发的 JIT 长度特化，本轮未修复。

4K 输入、batch 8、512 输出的 64 条请求中，四种方案吞吐为 29.02、52.52、45.79 与 117.61 tok/s，组合相对过载纯 AWQ 为 2.24 倍。这个倍数必须谨慎解读：纯 AWQ 发生 1,456 次抢占和 977,152 个 token 重算，组合均为 0，收益主要来自容量改善与避免重算；同等 16 条 4K 请求下，把 AWQ 并发降到 6 后为 140.21 tok/s，组合并发 8 为 124.23 tok/s，组合反而慢 11.39%。因此常规场景优先纯 AWQ，组合用于单请求放不下或需要更多常驻 KV 的场景。等 KV 容量实验中，KIVI4 在 batch 1/8 的吞吐分别为 FP16 的 0.972 与 0.896 倍，其价值同样是容量而非速度。

AWQ 的相对收益还随负载变化：batch 1 的长短混合负载为 1.557 倍，batch 8 回到 1.005 倍，单请求收益主要来自 4-bit 权重降低读带宽（权重由 4,057.95 降至 2,063.60 MiB）；输入从 native 增至 1,536 token 时，相对收益由 1.475 倍降至 1.091 倍，因为 prefill 与视觉计算占比上升。

表 3 408 条真实图文样本质量对照

| 方案 | VQAv2 | TextVQA | ARC | 逐 token 一致 |
|---|---:|---:|---:|---:|
| FP16 | 75.30 | 68.30 | 100.00 | 408/408 |
| AWQ | 71.45 | 65.90 | 100.00 | 233/408 |
| KIVI4 | 75.95 | 67.95 | 100.00 | 378/408 |
| AWQ + KIVI4 | 70.95 | 65.30 | 100.00 | 234/408 |

质量对照见表 3：AWQ 使 VQAv2 与 TextVQA 分别下降 3.85 与 2.40 个百分点，KIVI4 为 +0.65 与 −0.35 个百分点，组合为 −4.35 与 −3.00 个百分点；逐 token 一致数说明 AWQ 改变了生成轨迹，KIVI 基本保持。RTN 的质量损失更明显：Qwen3-0.6B 的 WikiText PPL 由 18.79 升至 27.31，TinyLlama 由 7.86 升至 8.62。AWQ 在 Qwen3-1.7B 上把权重由 3,281.74 降至 1,287.39 MiB，英文 PPL 由 14.64 升至对称 16.47、非对称 15.45。KIVI 4-bit 的 PPL 为 18.813667 到 18.813585，几乎无损；2-bit 升至 20.1223，故推荐 4-bit。算子层面，RTN 的分派与 Tensor Core 分块使 batch 8 吞吐提升 93.2%/127.4%，KIVI 注意力优化在 1024 token、batch 4 的 4-bit 场景提升 20.2%/16.6%，AWQ 非对称执行优化使 long_b4 提升 9.6% 且 PPL 变化小于 0.01%。

# 4 多模态适配

多模态适配选择 Qwen3-VL-2B-Instruct，每个请求一张图。视觉编码器与 merger 直接复用 Transformers 实现，文本解码、调度、分页 KV 与采样全部走自有引擎。位置编码采用 Interleaved-MRoPE：时间、图像高度、图像宽度三轴分别旋转，线性位置与物理 KV 槽位解耦；旋转角与乘积在 FP32 中计算，并按 FP16 舍入边界写回。DeepStack 在指定 decoder 层之后按视觉 token 的 span 注入多尺度特征。工程上支持多请求批处理、跨图像 token 的 chunked prefill、动态 batch 的 CUDA Graph，以及按处理后像素内容寻址的视觉特征 LRU；缓存同时受字节数与条目数限制，默认关闭，最大 256 MiB。

正确性上，单请求路径与独立 Transformers SDPA 参考对齐：prefill 加 8 步固定历史共 45 行 logits，最大相对 L2 为 0.00437624，低于 0.005 门槛，32 token 贪心输出一致；纯文本输入下 Graph decode 的 TPOT 约 16 ms。多请求与分块路径的功能回归、请求生命周期和缓存淘汰测试通过，但严格 logits 门槛实测为 0.00609043 与 0.00743388，仍高于 0.005，报告保留为未通过，未放宽阈值；现有证据指向浮点算子路径差异，而非图片串样或 KV 地址错误。视觉 LRU 只对重复图片有效：5 条请求的多请求分块组由无缓存的 10.354 秒降至热缓存的 1.434 秒，约 7.22 倍，新图片仍需完整视觉前向。

# 5 工程与复现

工程上以可复核为约束。测试共 47 个文件、约 6 千行；CPU CI 在无 GPU 环境执行 Ruff、固定评测数据准备与 unittest，GPU 回归由手动触发的工作流单独运行。参考实现使用独立 Transformers eager/SDPA，与引擎解码路径分离。所有基准共用 schema v1 报告信封，包含 metadata、engine_config、workload 与 measurement；记录源码、权重与数据的 SHA-256、固定上游 revision，以及是否包含初始化、prefill、HTTP 与 warmup。四个配置文件固定模型、质量窗口、性能负载与量化参数，run_baseline.py、run_kivi.py、run_rtn.py 与 run_awq.py 提供一键入口。仓库也明确记录边界：未锁 GPU 频率、小规模固定子集、单机结果，不把进程内延迟当作服务 SLO。

# 6 结论与局限

本项目的主要结论是：在 8 GB 级显卡上，权重与 KV 两级量化配合分页调度，可以把单请求 32K 上下文从容量拒绝变为可运行，并在容量受限的批处理中消除抢占重算；但在容量充足时，组合并不比纯 AWQ 更快。局限包括：不支持 MoE、HTTP 服务与 W4A16 多卡；RTN 仅验证 FP16 模型；32K 首次调用的 JIT 特化问题尚未修复；质量结论基于 408 条工程子集，不是官方全量成绩。

# 参考文献

[1] W. Kwon, et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP 2023.

[2] J. Lin, et al. AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration. MLSys 2024.

[3] Z. Liu, et al. KIVI: A Tuning-Free Asymmetric 2-bit Quantization for KV Cache. ICML 2024.

[4] Qwen Team. Qwen3 Technical Report. arXiv:2505.09388, 2025.

[5] Qwen Team. Qwen3-VL Technical Report. 2025.

[6] P. Tillet, et al. Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations. MAPL 2019.

[7] T. Dao, et al. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS 2022.
