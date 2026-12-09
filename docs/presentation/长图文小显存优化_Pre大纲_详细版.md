---
title: 小显存上的长图文推理
subtitle: MiniVLLM 的权重与 KV 两级量化｜CIE6053 Final Project Presentation Outline
author: 第 __ 组
date: 2026 年 11 月
---

# 封面

## 小显存上的长图文推理：MiniVLLM 的权重与 KV 两级量化

**CIE6053 AI Chips and Applications · Final Project Presentation Outline**

组号：第 __ 组

成员：__________　__________　__________　__________

日期：2026 年 11 月

> **一句话主线**：8 GB 消费级显卡上，长图文推理先撞显存容量墙；AWQ 压权重、KIVI 压 KV，让 32K 上下文从“初始化拒绝”变为“可运行”，但速度收益只在容量过载时出现。

> **这份文档怎么用**：这不是逐字稿，而是“每页讲什么、放什么图、用什么数字、数字从哪来”的制作说明。做 PPT 的队友只需要按第 1 节的 9 张卡片排版；不熟悉项目的队友先看第 2、3 节的图解释；答辩前看第 7 节 Q&A 和第 10 节“禁止过度声称”。

<!-- pagebreak -->

# 文档地图与数据口径

## 文档地图

<!-- widths: 2.2,7.0,7.4 -->

| 章节 | 内容 | 什么时候看 |
|---|---|---|
| 0 | 课程要求、三个主题、叙事策略 | 第一次开会，确定主线 |
| 1 | 5 分钟主线的 9 页卡片 | 做 PPT 时逐页照做 |
| 2 | 图 1：请求生命周期讲解卡 | 讲 prefill/decode 前 |
| 3 | 图 2：decoder 结构与 4 处红标；图 3：GPU 流程 | 讲“优化落在哪”前 |
| 4 | 三个课程主题与证据的对照表 | 核对是否满足 PDF 要求 |
| 5 | 表 A/B/C/D 与粗算卡 | 做数据页、核对数字 |
| 6 | 4 人 / 3 人分工模板 | 分工与 PPT 贡献页 |
| 7 | 10 个 Q&A 备用答案 | 答辩前 1 天 |
| 8 | 术语速查 | 队友第一次接触项目 |
| 9 | PPT 制作规范 | 排版与配色 |
| 10 | 禁止过度声称清单 | 每次改稿后自检 |
| 11 | 下一步 | 分工会后 |

## 数据口径（先读这一段，避免数字打架）

- 平台：RTX 4060 Laptop 8 GB；模型：Qwen3-VL-2B-Instruct；预算：总显存的 85%。
- 主实验分两套协议，不能混着引用：
  - **容量受限协议**：四方案各自用满 85% 预算，KV 页数随压缩变化；主测 4K 输入、batch 8、512 输出、64 条请求；32K 单请求另测。来源：`benchmarks/multimodal/results/capacity_quantization.md`。
  - **等 KV 容量协议**：四方案统一 448 个 KV 页、零抢占；用于回答“排除了容量差异后，量化本身快不快”。来源：`benchmarks/multimodal/results/mixed_quantization.md`。
- 质量：408 条真实图文样本（VQAv2 / TextVQA / ARC / 描述），是工程子集，不是官方全量成绩。
- 三个“不是”：
  - 65,536 个 KV token 槽位是 2,048 页协议上限，**不是**硬件极限。
  - FP16/AWQ/KIVI4 的 32K 结果是**初始化容量拒绝**，不是 CUDA OOM。
  - 2.24× 是“容量过载、相对纯 AWQ”的端到端吞吐比，**不是**内核普遍加速。
- 内核级数字的模型口径：
  - 线性层占 GPU 内核时间 89.8% / 92.6% / 93.4%：Qwen3-1.7B 文本模型 profile，用于说明“线性层是主耗时”，不是 Qwen3-VL-2B 的逐层占比。
  - KIVI attention +20.2% / +16.6%：Qwen3-0.6B / TinyLlama-1.1B 的 1024 token、batch 4、4-bit 微基准，用于说明内核优化方向，不是 Qwen3-VL-2B 的端到端提升。
  - AWQ 非对称 long_b4 +9.6%：Qwen3-1.7B。
- KIVI residual 口径：本轮 Qwen3-VL 多模态实验用 residual=64；早前 Qwen3-0.6B / TinyLlama 基准用 residual=128，两个数字不要混用。

<!-- pagebreak -->

# 0｜课程要求与叙事策略

## 0.1 PDF 要求清单

`artifacts/docs/Final Project Guideline(1).pdf` 的硬性要求：

- 3–4 人小组，group presentation。
- 5 分钟展示 + 3 分钟 Q&A。
- 全体成员到场。
- PPT 必须明确写出每位成员的贡献。
- 至少覆盖课程 10 个主题中的 3 个。

> **注意**：这份 PDF 是 CIE6053 的 Final Project Guideline；不要引用另一门课的 individual report 要求。我们按“小组 pre”准备。

## 0.2 我们选的 3 个主题

| PDF 课程主题 | 我们怎么讲 | 主打证据 | 对应页 |
|---|---|---|---|
| **Memory Bottlenecks** | 权重占显存，KV Cache 随上下文和并发线性增长；容量不足触发抢占与重算 | 四种配置的 pages / slots、抢占次数、重算 token、32K 拒绝/完成 | 2, 5 |
| **Quantization** | AWQ 压权重，KIVI 压 KV；组合释放容量，让长上下文放得下 | 权重 4,058→2,064 MiB；KV 1,568→574 MiB；四组吞吐；32K 完成；408 条质量 | 6, 7 |
| **GPU/XPU for AI Acceleration** | 在 GPU 上用 Triton 做分页注意力与融合反量化；CUDA Graph 只捕获 decode | GPU 流程图；线性层占比；反量化耗时；KIVI 内核优化；端到端吞吐 | 8 |

## 0.3 叙事线：一个容量问题 → 两条量化路线 → 一个反直觉结论

1. **问题**：8 GB 卡上，FP16 权重 4.06 GiB，32K KV 3.5 GiB，加起来 7.56 GiB，超过 6.8 GiB 预算。不是算不动，是放不下。
2. **路线**：AWQ W4A16 压权重（4,058→2,064 MiB）；KIVI INT4 压 KV（1,568→574 MiB，2.73×）。两条路线分别对应 decoder 的 linear 和 attention。
3. **结论**：组合把 KV 槽位从 10,400 提到 65,536，32K 从“初始化拒绝”变为“可运行”；但常规可容纳场景，组合可能比纯 AWQ 慢 11.39%。所以“什么时候用”比“用了多快”更重要。

> **观众 5 分钟后应记住的 3 句话**
> 1. 32K 长图文在 8 GB 卡上原本放不下。
> 2. AWQ + KIVI 组合把 KV 槽位从 10,400 提到 65,536，32K 可运行。
> 3. 组合不是普遍更快；常规场景纯 AWQ，容量受限才用组合。

<!-- pagebreak -->

# 1｜5 分钟主线：9 页，290 秒 + 10 秒缓冲

## 1.1 总览表

<!-- widths: 1.0,5.2,1.3,1.3,7.8 -->

| # | 标题（写成结论） | 时间 | 主讲 | 核心证据 |
|---|---|---:|---|---|
| 1 | 封面与分工：我们解决什么问题 | 10s | A | 一句话主线 + 分工表 |
| 2 | 8 GB 卡上，长图文先撞“容量墙” | 35s | A | 4.06 GiB 权重 + 3.5 GiB KV > 6.8 GiB 预算；FP16 仅 10,400 槽位 |
| 3 | MiniVLLM 背景：一次请求怎样走完 | 45s | B | 图 1；约 8.5k 行源码；decode 每步读全部历史 KV |
| 4 | Decoder-only：优化只落在两处 | 25s | B | 图 2；AWQ 在 linear，KIVI 在 attention |
| 5 | Memory Bottlenecks：容量与抢占 | 35s | C | 四种配置 pages/slots、抢占、重算、32K 拒绝/完成 |
| 6 | Quantization：AWQ 压权重，KIVI 压 KV | 40s | C | 权重 4,058→2,064 MiB；KV 1,568→574 MiB（2.73×） |
| 7 | 结果：四组对照与一个反例 | 40s | D | 29.02/52.52/45.79/117.61 tok/s；2.24×；安全并发反例 −11.39% |
| 8 | GPU/XPU：Triton 如何把“压缩”变成“可计算” | 40s | D | 图 3；分页查表、反量化、online softmax、split-KV |
| 9 | 结论：能跑、为什么快、什么时候别用 | 20s | D | 3 条结论 + 边界 |

**时间合计**：10+35+45+25+35+40+40+40+20 = **290 秒**，留 10 秒缓冲，目标 4:50 内讲完。

## 1.2 第 1 页｜封面与分工：我们解决什么问题（10 秒，A）

**一句话结论**

> 8 GB 消费级显卡上，长图文推理先撞显存容量墙；我们用 AWQ 压权重、KIVI 压 KV，把 32K 上下文从“初始化拒绝”变成“可运行”。

**画面**

- 标题、组号、四位成员姓名。
- 右侧或底部放一张“分工表”：每人负责的页与一句话工作。
- 不放大图；封面保持干净。

**口播要点**

- 我们做的是“小显存长图文”，不是复刻 vLLM。
- 核心问题：32K 图文在 8 GB 卡上放不下。
- 核心手段：权重和 KV 两级量化。
- 核心结论：能跑，但不是全面加速。

**证据**

- 组合方案 KV 槽位 65,536；32K+512 预热后 59.92 / 60.24 秒，零抢占。

**数据来源**

- `docs/MiniVLLM项目技术报告.md` 摘要；`benchmarks/multimodal/results/capacity_quantization.md`。

**时间**：10 秒。

## 1.3 第 2 页｜8 GB 卡上，长图文先撞“容量墙”（35 秒，A）

**一句话结论**

> 不是算不动，是放不下：FP16 权重 4.06 GiB + 32K KV 3.5 GiB = 7.56 GiB，超过 85% 预算的 6.8 GiB。

**画面**

- 左侧放“粗算卡”（三行算式）。
- 右侧放一条容量条：4.06 GiB 权重 + 3.5 GiB KV，红色标出超出 6.8 GiB 的部分。
- 底部一行小字：FP16 只有 10,400 个 KV token 槽位。

**口播要点**

- 权重：4,057.95 MiB，约 4.06 GiB。
- KV：Qwen3-VL-2B 是 28 层 × 2 × 8 KV heads × 128 dim × 2 B = 112 KiB/token；32K token 就是 3.5 GiB。
- 预算：85% × 8 GB ≈ 6.8 GiB。
- 所以 FP16 在初始化阶段就主动拒绝，不是 CUDA OOM。

**证据**

- 权重 4,057.95 MiB；KV 112 KiB/token；32K KV 3.5 GiB；FP16 KV 槽位 10,400；32K 结果 `insufficient_kv_capacity`。

**数据来源**

- `benchmarks/multimodal/results/mixed_quantization.md` 显存表；`benchmarks/multimodal/results/capacity_quantization.md` 容量表；`artifacts/models/Qwen3-VL-2B-Instruct/config.json`。

**时间**：35 秒。

## 1.4 第 3 页｜MiniVLLM 背景：一次请求怎样走完（45 秒，B）

**背景（15 秒，先讲这段再放图）**

- **是什么**：MiniVLLM 是面向教学与实验的轻量推理引擎，目标是在 8 GB 消费级显卡上跑通长上下文 + 多模态的完整闭环，不是复刻生产级 vLLM。
- **已有什么**：约 8.5k 行源码、47 个测试文件；分页 KV、chunked prefill、连续批处理、CUDA Graph、AWQ/KIVI、Qwen3-VL 多模态接入都已跑通。
- **为什么自己写**：要能改调度器、block table 和 Triton 内核，才能做“同容量、同负载”的对照实验；这正是后面所有数字可信的前提。

**一句话结论**

> 长文本的代价不在 prefill 这一次性阶段，而在 decode 每步都要读全部历史 KV。

**画面**

- 图 1（`fig1-request-flow.png`）放左侧约 40% 宽度，右侧放六步解释。
- 六步：请求 → Tokenizer/Processor → LLMEngine → Scheduler/BlockManager → ModelRunner → Sampler → 追加 token/判断结束 → 汇总输出。

**口播要点**

- prefill 把输入（长文本可分块）算完，产出首 token 和 KV。
- decode 每步只算 1 个 token，但 attention 要读全部历史 KV。
- 图文请求在 Tokenizer 前多一个视觉编码分支；视觉 token 和文本 token 一起进 decoder。
- 图里的 “Scheduler: 追加 token, 判断是否结束” 是概念图；实现里 Scheduler 负责组批/抢占，LLMEngine 负责生命周期和汇总。

**证据**

- 图 1；代码路径 `src/myvllm/engine/llm_engine.py`、`block_manager.py`、`model_runner.py`。
- 约 8.5k 行源码、47 个测试文件（技术报告第 1、5 节）；纯文本 Graph decode 的 TPOT 约 16 ms，只作为“decode 是逐步循环”的佐证，不作为本次主结果。

**数据来源**

- `docs/presentation/figs/fig1-request-flow.png`；`docs/MiniVLLM项目技术报告.md` 第 1、2、5 节；`src/myvllm/engine/`。

**时间**：45 秒（背景 15 秒 + 图 30 秒）。

## 1.5 第 4 页｜Decoder-only：优化只落在两处（25 秒，B）

**一句话结论**

> 权重在 linear，KV 在 attention；两类量化正好对应 decoder 的两类内存。

**画面**

- 图 2（`fig2-decoder-annotated.png`）全宽。
- 4 处红标：① LayerNorm 输入缩放折叠；② QKV / O 投影；③ FFN gate/up/down；④ attention 的 KV 读取。
- 图下方一句 takeaway：**权重在 linear，KV 在 attention。**

**口播要点**

- ① AWQ 的输入缩放折叠进 RMSNorm，推理时不再单独算。
- ② QKV 和输出投影是 W4A16；本模型共 112 个逻辑线性投影。
- ③ FFN 的 gate/up/down 也是 W4A16；大 prefill 用 48 MiB 共享区反量化。
- ④ attention 里的 K/V 用 KIVI4 存储，Triton 内核边读边反量化。

**证据**

- 权重 4,057.95→2,063.60 MiB；KV 1,568→574.06 MiB（2.73×）。
- 未量化：视觉塔与 merger、LayerNorm 参数、残差、sampler、KV 近期残差窗口。

**数据来源**

- `docs/presentation/figs/fig2-decoder-annotated.png`；`docs/awq.md`；`docs/kivi.md`；`src/myvllm/layers/`。

**时间**：25 秒（只讲“红标在哪 + 各压什么”，细节留给第 3 节）。

## 1.6 第 5 页｜Memory Bottlenecks：容量与抢占（35 秒，C）

**一句话结论**

> 容量不足不会报 OOM，而是触发抢占和重算；四种配置的 KV 槽位从 10,400 到 65,536。

**画面**

- 表 A（容量与抢占）直接上屏，组合行浅蓝高亮。
- 右侧放一个小示意：KV 不足 → 释放受害请求 → 保留 token 历史 → 之后重新 prefill。

**口播要点**

- 四方案 pages：325 / 886 / 965 / 2,048。
- 槽位：10,400 / 28,352 / 30,880 / 65,536。
- 4K/b8/512 的 64 条请求里，抢占 11,334 / 1,456 / 883 / 0；重算 4,125,450 / 977,152 / 682,912 / 0。
- 32K+512 只有组合完成；65,536 是 2,048 页协议上限，不是硬件极限。

**证据**

- 表 A；32K 预热后 59.92 / 60.24 秒，零抢占、零重算。
- 首次 32K 调用 475.51 秒，原因是 block-table 宽度变化触发 JIT 长度特化；未修复，单独列为限制。

**数据来源**

- `benchmarks/multimodal/results/capacity_quantization.md`“实际可用容量”“32K 输入＋512 输出”“全部容量/吞吐单元”。

**时间**：35 秒。

## 1.7 第 6 页｜Quantization：AWQ 压权重，KIVI 压 KV（40 秒，C）

**一句话结论**

> AWQ 把权重从 4,058 MiB 压到 2,064 MiB；KIVI4 把 KV 从 1,568 MiB 压到 574 MiB（2.73×），合起来腾出 32K 的空间。

**画面**

- 左右两栏：左栏 AWQ（权重），右栏 KIVI（KV）。
- 中间放“容量账本”：FP16 4,058 + 1,568；组合 2,064 + 574。
- 底部一行：组合 KV 槽位 65,536，32K 可运行。

**口播要点**

- AWQ：激活感知的逐通道缩放；group=128；Qwen3-VL 产物用 64 张真实图像 + 4 条文本校准；20 个尺度 + 10 个裁剪候选；本模型 112 个逻辑投影；视觉塔保持 FP16。
- KIVI：K 在页内沿 token 轴分组，V 在 token 内沿特征轴分组；4-bit、group=32、FP16 残差窗口 64（本轮 Qwen3-VL 实验口径）。
- 组合：权重省约 2 GiB，KV 省约 1 GiB；32K 单请求从拒绝变为可运行。
- 注意：KIVI 的主要价值是容量，不是速度；等容量下它不一定更快。

**证据**

- 权重 4,057.95→2,063.60 MiB；KV 1,568.00→574.06 MiB（packed 392 + metadata 98.06 + residual 84）。
- 组合初始化后 allocated 4,437.42 MiB，预算未用满；65,536 是协议上限。

**数据来源**

- `docs/awq.md`；`docs/kivi.md`；`benchmarks/multimodal/results/mixed_quantization.md` 显存表；`capacity_quantization.md` 容量表。

**时间**：40 秒。

## 1.8 第 7 页｜结果：四组对照与一个反例（40 秒，D）

**一句话结论**

> 容量过载时组合相对纯 AWQ 2.24×；但容量充足时组合反而慢 11.39%，所以“什么时候用”比“用了多快”更重要。

**画面**

- 表 B（吞吐 + 质量）上屏；组合行浅蓝，拒绝/反例用红色。
- 右侧一个红色 callout：**安全并发反例**：AWQ 140.21 vs 组合 124.23 tok/s，组合慢 11.39%。

**口播要点**

- 4K/b8/512、64 条请求：29.02 / 52.52 / 45.79 / 117.61 tok/s。
- 组合相对过载 AWQ 2.24×；但 AWQ 发生了 1,456 次抢占、977,152 token 重算，组合为 0。
- 同 16 条 4K 请求，把 AWQ 并发降到安全的 6：140.21 tok/s；组合并发 8：124.23 tok/s，组合慢 11.39%。
- 质量：VQAv2/TextVQA 从 FP16 的 75.30/68.30 降到组合的 70.95/65.30；408 条子集，不是官方全量。

**证据**

- 表 B；2.24×；−11.39%；质量表；等容量表 C（0.867× batch8）。
- 结论：常规场景优先纯 AWQ；组合用于单请求放不下或需要更多常驻 KV 的场景。

**数据来源**

- `benchmarks/multimodal/results/capacity_quantization.md`；`mixed_quantization.md`。

**时间**：40 秒。

## 1.9 第 8 页｜GPU/XPU：Triton 如何把“压缩”变成“可计算”（40 秒，D）

**一句话结论**

> 压缩后的数据不能直接进 Tensor Core；Triton 内核在 GPU 上完成查表、解包、反量化、online softmax 和 split-KV 归并。

**画面**

- 图 3（`fig3-gpu-pipeline.png`）全宽。
- 从上到下：CPU Scheduler → GPU ModelRunner → ① AWQ GEMM/GEMV → ② Paged Attention → ③ Split-KV Merge → ④ KV Compress → ⑤ Sampler。
- 右侧 Memory 栏：W4 权重 + scales；KV packed + metadata + FP16 residual；48 MiB workspace。
- 底部三条证据卡。

**口播要点**

- CPU 只做控制面：组批、block table、slot mapping；不搬 K/V 数据。
- ① AWQ：packed W4 → 解包 → `code*scale+min` → FP16 GEMM/GEMV；大 prefill 用 48 MiB 共享区。
- ② Paged attention：block-table 查物理页 → 按来源选择 raw / FP16 residual / packed INT4 → 反量化 → QK^T → online softmax → PV；GQA 做 q_head / n_rep 映射。
- ③ Split-KV：长上下文切 256-token 段，每段保存 `(m, l, acc)`，最后归并；④ 完整页离开残差窗口后压成 INT4 写回。
- 证据：线性层占 GPU 内核时间 89.8–93.4%（Qwen3-1.7B profile）；KIVI attention 优化 +20.2%/+16.6%（0.6B/TinyLlama 微基准）；端到端 117.61 tok/s。

**证据**

- 图 3；`benchmarks/results/README.md` 的 Nsight 时间线；`src/myvllm/layers/kivi_attention.py`、`kivi.py`、`awq.py`。
- 必须说明：这些内核数字不是 Qwen3-VL-2B 的逐层占比，用于说明“线性层是主要 GPU 时间、反量化有成本”的方向。

**数据来源**

- `docs/presentation/figs/fig3-gpu-pipeline.png`；`benchmarks/results/README.md`；`src/myvllm/layers/`。

**时间**：40 秒。

## 1.10 第 9 页｜结论：能跑、为什么快、什么时候别用（20 秒，D）

**一句话结论**

> 组合的价值是“把放不下变成放得下”，不是“全面加速”；常规场景纯 AWQ，容量受限才用组合。

**画面**

- 三栏结论：**能跑** / **为什么快** / **什么时候别用**。
- 底部一行边界：32K 仅证明可运行；质量是 408 条子集；首次 475.51 秒 JIT 未修复；未测 XPU。

**口播要点**

- 能跑：65,536 槽位，32K 完成（59.92/60.24 秒，零抢占）。
- 为什么快：容量受限时避免 1,456 次抢占和 977,152 token 重算；不是内核普遍提速。
- 什么时候别用：常规可容纳场景，安全并发 AWQ 140.21 vs 组合 124.23 tok/s，组合慢 11.39%。

**证据**

- 65,536；零抢占；2.24×；−11.39%；表 C 的 0.867×。

**数据来源**

- 前 8 页；`capacity_quantization.md`；`mixed_quantization.md`。

**时间**：20 秒。

# 2｜图 1 讲解卡：一次请求的生命周期

## 2.0 读图前：图里没画、但实现里有的四件事

图 1 是概念流程图，为了不压字省略了四层实现细节；队友被问到时按下面回答：

- **分页 KV**：KV Cache 不是一整块，而是固定大小的物理页；block table 把逻辑块映射到物理页。图上的“读写历史 K/V”实际要先查这张表。
- **chunked prefill**：长输入可以分块推进，中间块只写 KV、不产 token；因此 prefill 可能调用多次模型前向，不是严格“一次”。
- **连续批处理**：Scheduler 每一步组一个 batch，多个请求的 prefill 与 decode 可以混跑。
- **CUDA Graph**：只捕获 decode；prefill 和混合批次仍走 eager。

> 讲图时一句话带过：“图上是一条请求的主链，真实引擎在这些箭头之间还有调度和分页。”

!image docs/presentation/figs/fig1-request-flow.png | 图 1：一次请求在 MiniVLLM 中的生命周期（用户提供原图） | 7.2

## 2.1 六步拆解

<!-- widths: 2.4,7.4,6.8 -->

| 步骤 | 发生了什么 | 对应代码/模块 |
|---|---|---|
| 1. 请求 | 用户提交文本或图文请求 | `LLMEngine` 对外接口 |
| 2. Tokenizer / Processor | 文本切 token；图片过视觉编码器，视觉 token 与文本 token 拼接 | `src/myvllm/multimodal/`；Processor |
| 3. LLMEngine / Scheduler | 请求入队、准入、组批；chunked prefill 按 token 预算装入 | `llm_engine.py`；Scheduler |
| 4. BlockManager | 逻辑块经 block table 映射到物理块；写入位置 = block_id × block_size + offset | `block_manager.py` |
| 5. ModelRunner | 逐层执行；attention 读 paged KV；采样在 rank 0 | `model_runner.py`；`layers/attention.py` |
| 6. Sampler / 汇总 | 采样下一个 token；追加到序列；判断 EOS/长度；流式返回 | Sampler；ContinuousBatching |

## 2.2 关键提醒

- **prefill 是一次性阶段，decode 是循环**：prefill 把输入（长文本可分块）算完；decode 每步只算 1 个 token，但 attention 要读全部历史 KV。长上下文的成本主要在 decode 的 KV 读取。
- **图文请求多一个视觉分支**：图片先过视觉编码器与 merger，视觉 token 和文本 token 一起进入 decoder；视觉塔在本项目保持 FP16。
- **图中的 Scheduler 是概念图**：实现里 Scheduler 负责组批、token 预算、抢占；LLMEngine 负责请求生命周期、流式输出和汇总。讲的时候不要把所有事情都归给 Scheduler。
- **KV Cache 读写贯穿 ModelRunner**：分页 KV 让逻辑块可以映射到不连续的物理块；KIVI 则把物理页里的 K/V 压成 INT4，attention 读的时候再反量化。

> **一句话 takeaway**：长文本的代价不在 prefill 这一次性阶段，而在 decode 每步都要读全部历史 KV。

<!-- pagebreak -->

# 3｜图 2 讲解卡：decoder-only 结构与 4 处红标

!image docs/presentation/figs/fig2-decoder-annotated.png | 图 2：decoder-only 前向结构与 4 处优化落点（红框为本项目补充） | 16.5

## 3.1 4 处红标逐条解释

<!-- widths: 1.0,3.6,5.4,6.6 -->

| # | 位置 | 含义 | 证据 / 讲法 |
|---|---|---|---|
| ① | 两个 LayerNorm 盒子 | AWQ 的输入缩放折叠进 RMSNorm | 推理时不再单独计算输入缩放；**RMSNorm 参数仍是 FP16**，不要说是“把 Norm 量化了” |
| ② | `Q,K,V投影` 与 `输出投影` | AWQ W4A16 的 QKV / O 投影 | 本模型 112 个逻辑线性投影；权重 4,058→2,064 MiB |
| ③ | FFN 的 `W_gate*x → Swish, W_up*x, 逐元素相乘 → W_down` | AWQ W4A16 的 gate/up/down | 大 prefill 用 48 MiB 共享区反量化 + FP16 GEMM；小 M 保留融合 GEMV/GEMM |
| ④ | `Masked Self-Attention` 盒子（红虚线） | KIVI4 KV + Triton 分页注意力 | KV 1,568→574 MiB（2.73×）；4-bit、group=32、FP16 残差窗口 64（本轮 Qwen3-VL 口径） |

## 3.2 图例怎么讲

- **红色实线** = AWQ 权重量化（W4A16, group=128）。
- **红色虚线** = KIVI KV 量化（INT4, group=32, FP16 残差窗口）。
- **未标红** = 保持 FP16：视觉塔与 merger、LayerNorm 参数、残差、sampler、KV 近期残差窗口。
- **红框是“优化落点”，不是“整个模块都被量化”**：① 只表示缩放折叠位置，RMSNorm 参数仍为 FP16；④ 标的是 attention 的 K/V 读写路径，不是把 attention 的权重也量化了。

## 3.3 没量化什么（答辩常被问）

- 视觉编码器与 merger：保持 FP16；权重节省只来自文本解码器。
- LayerNorm 参数、残差、sampler：保持 FP16。
- KV 的近期残差窗口：保持 FP16，用来保住最近 token 的质量。
- 权重加载：启动仍先加载 FP16 checkpoint，加载峰值没有因为量化而下降；量化省的是常驻显存，不是加载峰值。

> **一句话 takeaway**：权重在 linear，KV 在 attention；两类量化正好对应 decoder 的两类内存。

# 3.4｜图 3 讲解卡：一次 decode step 在 GPU 上做什么

!image docs/presentation/figs/fig3-gpu-pipeline.png | 图 3：一次 decode step 在 GPU 上的计算流程（本项目整理） | 16.5

## 3.4.1 五张卡片

<!-- widths: 1.0,3.6,7.4,4.6 -->

| # | 卡片 | 关键动作 | 一句话 |
|---|---|---|---|
| ① | AWQ W4 GEMM / GEMV | packed W4 → unpack nibble → `code*scale+min` → FP16 GEMM/GEMV；M≤2 走 GEMV，M≥3 走 GEMM；大 prefill 用 48 MiB 共享区 | 权重是压缩的，计算是 FP16 |
| ② | Paged Attention | block-table 查物理页；来源选择 raw / FP16 residual / packed INT4；反量化 → QK^T → online softmax → PV；GQA 做 q_head/n_rep 映射 | 边读边解压，不展开整张 KV |
| ③ | Split-KV Merge | 长上下文切 256-token 段；每段保存 `(m, l, acc)`；最后按 online softmax 归并 | 长序列分段算，结果等价 |
| ④ | KV Compress | 完整页离开 FP16 残差窗口后，求 min/max → scale/zero → pack 2×INT4/byte → 写回 paged KV | 新 token 先留 FP16，旧页再压缩 |
| ⑤ | Sampler (rank 0) | logits → next token；追加 token / 判断 EOS；循环回 Scheduler | decode 循环的出口 |

## 3.4.2 右侧 Memory 栏

- W4 权重 + scales：常驻显存，不再保留 FP16 权重影子。
- KV packed + metadata + FP16 residual：packed 392 MiB + metadata 98.06 MiB + residual 84 MiB = 574.06 MiB。
- 48 MiB shared workspace：大 prefill 反量化当前投影用，下一个投影覆写；不按层缓存反量化结果。
- CUDA Graph 只捕获 decode；prefill 和 chunked 走 eager。

## 3.4.3 三条证据怎么用

- **线性层占 GPU 内核时间 89.8% / 92.6% / 93.4%**（FP16 / 对称 AWQ / 非对称 AWQ，Qwen3-1.7B profile）：说明优化线性层是有意义的；不要把它说成 Qwen3-VL-2B 的逐层占比。
- **权重反量化 10.8–11.2 ms/prefill step**（Nsight 时间线）：说明反量化有成本，所以组合不是“免费加速”。
- **KIVI attention 内核 +20.2% / +16.6%**（Qwen3-0.6B / TinyLlama-1.1B，1024 token、batch 4、4-bit）：说明内核优化方向有效；不要把它说成 Qwen3-VL-2B 的端到端提升。

> **一句话 takeaway**：量化把数据变小，Triton 内核把“变小”变成“能算”；但反量化本身有成本，端到端是否更快取决于容量是否过载。

# 4｜三个课程主题与证据对照

## 4.1 对照表

<!-- widths: 3.4,5.2,5.6,2.4 -->

| PDF 课程主题 | 我们的讲法 | 展示的证据 | 对应页 |
|---|---|---|---|
| **Memory Bottlenecks** | 权重 4 GiB + KV 随上下文/并发线性增长；容量不足触发抢占/重算 | 四种配置 pages/slots、抢占次数、重算 token、32K 拒绝/完成 | 2, 5 |
| **Quantization** | AWQ W4A16 压权重；KIVI4 压 KV；组合释放容量 | 四组吞吐、32K 完成、408 条质量、等容量对照 | 6, 7 |
| **GPU/XPU for AI Acceleration** | 在 GPU 上用 Triton 实现分页注意力与融合反量化；CUDA Graph | GPU 流程图、内核占比、反量化耗时、端到端吞吐 | 8 |

## 4.2 如果老师问“你们到底覆盖了哪几个主题”

一句话回答：

> 我们以 **Memory Bottlenecks** 为主线，用 **Quantization** 作为手段，用 **GPU/XPU for AI Acceleration** 解释“压缩后的数据怎么在 GPU 上算”。三个主题不是并列的三块，而是“问题 → 手段 → 执行”的一条链。

## 4.3 每个主题的“最低证据包”

- Memory：表 A 的 pages/slots + 抢占/重算 + 32K 拒绝/完成。
- Quantization：权重/KV 显存账本 + 表 B 吞吐 + 408 条质量。
- GPU：图 3 + 线性层占比 + 反量化耗时 + KIVI 内核优化（注明模型口径）。

<!-- pagebreak -->

# 5｜核心数据卡

## 5.1 表 A：容量与抢占（4K/b8/512 输出，64 请求）

<!-- widths: 3.2,2.2,2.6,2.4,2.8,3.4 -->

| 配置 | KV pages | KV token 槽位 | 抢占次数 | 重算 token | 32K+512 |
|---|---:|---:|---:|---:|---|
| FP16 | 325 | 10,400 | 11,334 | 4,125,450 | 初始化拒绝 |
| AWQ | 886 | 28,352 | 1,456 | 977,152 | 初始化拒绝 |
| KIVI4 | 965 | 30,880 | 883 | 682,912 | 初始化拒绝 |
| AWQ+KIVI4 | 2,048 | 65,536 | 0 | 0 | 完成，59.92/60.24 s |

**读法**：pages 和 slots 是同一件事的两种单位（block=32 token）；抢占和重算是容量不足的后果。组合的 2,048 页是协议上限，不是硬件极限。

## 5.2 表 B：吞吐与质量

<!-- widths: 3.2,2.6,2.8,2.2,2.2,3.6 -->

| 配置 | 4K/b8 tok/s | 32K+512 秒 | VQAv2 | TextVQA | 逐 token 一致 |
|---|---:|---:|---:|---:|---:|
| FP16 | 29.02 | 拒绝 | 75.30 | 68.30 | 408/408 |
| AWQ | 52.52 | 拒绝 | 71.45 | 65.90 | 233/408 |
| KIVI4 | 45.79 | 拒绝 | 75.95 | 67.95 | 378/408 |
| AWQ+KIVI4 | 117.61 | 59.92 / 60.24 | 70.95 | 65.30 | 234/408 |

**读法**：吞吐是 64 条 4K 请求、batch 8、512 输出的端到端 tok/s；质量是 408 条真实图文子集。2.24× 只在“纯 AWQ 过载”这个对照下成立。

## 5.3 表 C：等 KV 容量对照（448 页、零抢占）

<!-- widths: 6.8,3.2,3.2,3.4 -->

| 负载 | AWQ | KIVI4 | AWQ+KIVI4 |
|---|---:|---:|---:|
| 长短混合 batch1 / 输出 64 | 1.557× | 0.972× | 1.504× |
| 长短混合 batch8 / 输出 64 | 1.005× | 0.896× | 0.867× |

**读法**：排除容量差异后，KIVI4 和组合都不比 FP16 快；组合在 batch8 只有 0.867×。这张表用来证明“组合的 2.24× 主要来自容量，不是内核普遍提速”。

## 5.4 表 D：内核级证据

<!-- widths: 4.2,4.4,8.0 -->

| 项目 | 数字 | 口径 |
|---|---:|---|
| 线性层占 GPU 内核时间 | 89.8% / 92.6% / 93.4% | FP16 / 对称 AWQ / 非对称 AWQ，Qwen3-1.7B profile |
| AWQ 权重反量化 | 10.8–11.2 ms/prefill step | Nsight Systems 时间线，Qwen3-1.7B |
| KIVI attention 优化 | +20.2% / +16.6% | 1024 token、batch4、4-bit；Qwen3-0.6B / TinyLlama-1.1B |
| AWQ 非对称 long_b4 | +9.6% | Qwen3-1.7B，两轮换序复测 |
| 峰值显存（混合 b8） | 5717 / 3763 / 4725 / 2771 MiB | FP16 / AWQ / KIVI4 / 组合 |

**读法**：这些是“方向性证据”，不是 Qwen3-VL-2B 的逐层占比。讲的时候必须带模型口径，否则会被追问。

## 5.5 粗算卡：为什么 32K 放不下

> **FP16**：4.06 GiB 权重 + 3.5 GiB KV = 7.56 GiB > 6.8 GiB 预算。
>
> **KIVI4**：约 41 KiB/token；32K KV ≈ 1.28 GiB；组合权重 2.06 GiB + KV 1.28 GiB ≈ **3.3 GiB**。
>
> 这是粗算，不含激活、视觉编码、CUDA Graph 和碎片；但足以解释方向。

## 5.6 数字一致性检查表

- 2.24× = 117.61 / 52.52（同一 64 条 4K/b8/512 主测）。
- −11.39% = (124.23 − 140.21) / 140.21（同 16 条 4K 请求，不同并发）。
- 2.73× = 1,568 / 574.06（KV 显存，不是速度）。
- 65,536 = 2,048 页 × 32 token/页（协议上限）。
- 112 KiB/token = 28 层 × 2 × 8 KV heads × 128 dim × 2 B。
- 41 KiB/token = 574.06 MiB / 14,336 token（448 页 × 32）。
- 32K 秒数：59.92（纯文本）/ 60.24（图文），均为显式预热后的 512 输出。

## 5.7 数据来源

- `benchmarks/multimodal/results/capacity_quantization.md`：容量、抢占、重算、32K、强基线。
- `benchmarks/multimodal/results/mixed_quantization.md`：等容量、显存、质量。
- `docs/MiniVLLM项目技术报告.md`：项目总览、结论、限制。
- `docs/awq.md`、`docs/kivi.md`：算法与实现细节。
- `artifacts/awq/qwen3-vl-2b/calibration.json`：Qwen3-VL-2B 的 AWQ 校准口径（64 张真实图像 + 4 条文本，112 层，group=128，scale_grid=20，clip_grid=10）。注意：`docs/awq.md` 的 32 条文本校准是 Qwen3-0.6B/1.7B/TinyLlama 的口径，不要混用。
- `benchmarks/results/README.md`：内核优化、Nsight profile、模型口径。
- `src/myvllm/layers/kivi_attention.py`、`kivi.py`、`awq.py`、`rtn.py`：内核实现。
- `src/myvllm/engine/block_manager.py`、`model_runner.py`、`llm_engine.py`：调度与执行。

# 6｜分工模板

## 6.1 4 人版

<!-- widths: 2.4,2.2,5.2,4.8,2.0 -->

| 成员 | 负责页 | 具体工作 | 代码/数据证据 | 口播时长 |
|---|---|---|---:|---:|
| A | 1–3 | 背景、容量墙、图 1 | 容量粗算、表 A 槽位、`llm_engine.py` | 80s |
| B | 4 | decoder 结构、图 2 | 112 个投影、权重/KV 账本、`awq.py`/`kivi.py` | 40s |
| C | 5–6 | Memory + Quantization 方法与实验 | 表 A/B、AWQ/KIVI 配置、408 条质量 | 75s |
| D | 7–9 | 结果、GPU 流程、结论 | 表 B/C/D、图 3、Q&A 主持 | 95s |

## 6.2 3 人版

- A：1–3（背景、容量墙、图 1），约 80s。
- B：4–6（decoder、Memory、Quantization），约 115s。
- C：7–9（结果、GPU、结论），约 95s。
- 3 人版里，结论页由 C 讲，但 Q&A 按页分流：A 接容量/调度，B 接量化/图 2，C 接结果/GPU。

## 6.3 可填写的贡献表（直接贴到 PPT 最后一页）

<!-- widths: 2.4,2.2,5.2,4.8,2.0 -->

| 成员 | 负责页 | 具体工作 | 代码/数据证据 | 口播时长 |
|---|---|---|---:|---:|
|  |  |  |  |  |
|  |  |  |  |  |
|  |  |  |  |  |
|  |  |  |  |  |

**填写要求**：每人至少写一条“可验证”的工作（例如“写了 KIVI 的 nibble 解包与 `code*scale+min` 反量化”“跑了 64 条 4K/b8 主测”“画了图 3 并核对数字”），不要只写“参与讨论”。

## 6.4 Q&A 分工

- D 主持，按页分流；不要四个人同时回答。
- 每人至少准备自己页面的 2 个问题（见第 7 节）。
- 遇到不会的：先说“这个数字的口径是……”，再说明边界；不要编数字。

<!-- pagebreak -->

# 7｜Q&A 备用答案（10 题）

## Q1. 2.24× 怎么来的？是内核更快吗？

不是。它是 4K/b8/512、64 条请求的端到端吞吐比：组合 117.61 tok/s，纯 AWQ 52.52 tok/s。纯 AWQ 在这组负载下发生 1,456 次抢占、977,152 token 重算；组合零抢占零重算。等容量、零抢占的对照里，组合 batch8 只有 0.867×。所以 2.24× 主要来自容量改善和避免重算，不能当作内核普遍提速。

## Q2. 为什么组合在常规场景反而慢？

反量化有计算和访存开销。同 16 条 4K 请求，把 AWQ 并发降到安全的 6，AWQ 是 140.21 tok/s；组合并发 8 是 124.23 tok/s，组合慢 11.39%。所以常规可容纳场景优先纯 AWQ；组合用于单请求放不下或需要更多常驻 KV 的场景。

## Q3. 为什么 KIVI 用 4-bit 不用 2-bit？

4-bit 的 PPL 几乎无损（18.813667→18.813585）；2-bit 升到 20.1223，质量代价明显。本轮主打 4-bit；2-bit 只作为诊断，不作为推荐配置。

## Q4. 32K 的质量如何？

只证明“可运行”，没有在 32K 上做质量评测。408 条质量样本是较短上下文；32K 的成功标准是完成、零抢占、零重算，不是答案质量等价。这个边界要主动说。

## Q5. 65,536 是硬件上限吗？

不是。它是 2,048 页 × 32 token 的协议上限；组合初始化后 allocated 4,437.42 MiB，预算还没用满。真实硬件极限没有测，也不宣称。

## Q6. 为什么不用 vLLM / llama.cpp？

我们需要一个可改调度、可分页、可写 Triton 内核的教学实验平台；复刻生产级服务不是目标。MiniVLLM 让我们能把 block table、抢占、KIVI 页、反量化内核都拆开做对照实验。

## Q7. 视觉编码器量化了吗？

没有。视觉塔与 merger 保持 FP16；权重节省只来自文本解码器。所以 4,058→2,064 MiB 是文本解码器的权重账本，不是整机所有模块。

## Q8. Novelty 是什么？

在 Qwen3-VL 多模态长图文上组合 AWQ + KIVI；设计了两套互补协议（容量受限、等 KV 容量）；实现了分页 KIVI 与融合反量化 Triton 内核。我们不声称提出了新量化算法，而是实现、组合、并做了公平评测。

## Q9. XPU 上跑过吗？

没有。只在 RTX 4060 Laptop 上验证。Triton 代码结构可移植，但没有 XPU 实测结果；课程主题里的 GPU/XPU，我们只讲 GPU 侧。

## Q10. 首次 32K 为什么 475 秒？

block-table 宽度随上下文变化，attention 把 table_width 设为 `tl.constexpr`，触发 JIT 长度特化；首次调用 475.51 秒，显式预热后 59.92/60.24 秒。这个问题未修复，单独列为限制。

## Q11（备用）. 408 条质量样本够吗？

它是工程子集，不是官方全量成绩。我们的用法是“相对比较”：同一批样本上比较 FP16/AWQ/KIVI4/组合的 VQAv2、TextVQA、ARC 和逐 token 一致数；不宣称绝对 SOTA。长上下文质量敏感性还需要更大、真实语义的长图文集确认。

## Q12（备用）. 为什么 AWQ 的逐 token 一致数只有 233/408？

AWQ 改变了生成轨迹：4-bit 权重带来小的数值差异，贪心解码会放大成不同的 token 选择。VQAv2/TextVQA 只下降 3.85/2.40 个百分点，说明答案大体还在；但“逐 token 完全一致”不能作为唯一质量指标。

# 8｜术语速查

<!-- widths: 3.2,7.4,6.0 -->

| 术语 | 一句话解释 | 在本项目中的位置 |
|---|---|---|
| Prefill | 把输入 prompt 一次算完，产出首 token 和 KV | 图 1；chunked prefill 可分块 |
| Decode | 每步生成 1 个 token，attention 读全部历史 KV | 图 1；CUDA Graph 只捕获 decode |
| KV Cache | 缓存每层 attention 的 K/V，避免重复计算 | 分页 KV；KIVI 压缩 |
| Paged KV / Block table | 把 KV 切成固定大小页，逻辑页经 block table 映射到物理页 | `block_manager.py` |
| Preemption / Recompute | KV 不足时释放受害请求的 KV，保留 token 历史，之后重新 prefill | 表 A 的抢占/重算 |
| W4A16 | 权重 4-bit，激活 16-bit | AWQ / RTN |
| Group-wise quantization | 每 128 个权重一组共享 scale（AWQ）；KV 每 32 个一组（KIVI） | `awq.py`；`kivi.py` |
| AWQ | 激活感知的权重量化：用校准数据搜索逐通道缩放，再量化 | 权重 4,058→2,064 MiB |
| KIVI | K 按通道、V 按 token 分组的 KV 量化，近期 token 保留 FP16 | KV 1,568→574 MiB |
| Online softmax | 分块计算 attention 时，用 running max/sum 逐步归一化 | Paged attention；split-KV |
| Split-KV | 长序列切成多段分别算，再归并 `(m,l,acc)` | 图 3 的 ③ |
| CUDA Graph | 把 decode 的固定内核序列捕获成图，减少 launch 开销 | 只捕获 decode；prefill 走 eager |
| TTFT / TPOT | 首 token 时间 / 每输出 token 时间 | 延迟指标；不是本次主图 |
| tok/s | 每秒生成 token 数，端到端吞吐 | 表 B |

# 9｜PPT 制作规范

## 9.1 版式

- 16:9，白底深字；一个主色（深蓝）+ 红色只做标注/警告。
- 标题写结论，不写主题：写“32K 从拒绝到可运行”，不要写“实验结果”。
- 每页最多 6 行正文；细节放 speaker notes。
- 字号：标题 28–32，正文 18–20，表格 14–16，图注 12；不要小于 12。

## 9.2 图片

- 图 1 放左侧约 40%，右侧放六步解释；图 1 是竖版，不要拉宽变形。
- 图 2、图 3 全宽；每图配一句 takeaway。
- 图 2 的红框不要被 PPT 裁掉；图 3 的底部证据卡如果太小，可以只保留“89.8–93.4% / +20.2%/+16.6% / 117.6 tok/s”三条。
- 所有图注写明“红框为本项目补充”“模型口径”等，避免观众误解。

## 9.3 表格

- 表 A/B 用浅蓝高亮组合行；红色只标“拒绝/反例”。
- 主幻灯片不放 408 条完整质量表，放备份页。
- 表格数字保留两位小数；单位写在表头或图注，不要每格重复。
- 表 C 是“反例表”，讲的时候明确说“这是为了排除容量差异，不是我们的主结果”。

## 9.4 排练

- 目标 4:50，留 10 秒缓冲；不要压到 5:00。
- 第一次按页计时；第二次只讲图 1、图 2、表 B，确保主线不断。
- Q&A 3 分钟按页分流；D 主持，不要抢答。

# 10｜禁止过度声称清单

<!-- widths: 7.2,9.4 -->

| 不要这样说 | 改成这样说 |
|---|---|
| 组合全面加速 2.24× | 4K/b8 容量过载场景，组合相对纯 AWQ 2.24× |
| KIVI 加速 | KIVI 主要省容量；等容量下 0.972×/0.896× |
| 32K 质量无损 | 32K 仅证明可运行；质量未在 32K 验证 |
| 65,536 是硬件极限 | 65,536 是 2,048 页协议上限 |
| FP16 OOM | FP16 是初始化容量拒绝，不是 CUDA OOM |
| 量化后加载更快 | 加载仍从 FP16 checkpoint 开始，加载峰值未降 |
| XPU 实测 | 只在 GPU 验证；Triton 可移植，但没有 XPU 结果 |
| 我们提出了新算法 | 我们实现、组合，并设计了公平评测协议 |
| 线性层占 93.4% 是 Qwen3-VL-2B 的数字 | 这是 Qwen3-1.7B profile，用于说明方向 |
| KIVI 内核 +20.2% 是 Qwen3-VL-2B 的提升 | 这是 0.6B/TinyLlama 微基准，用于说明内核优化方向 |

**自检方法**：每次改稿后，把 PPT 里所有“加速/无损/极限/全面”圈出来，逐个对照这张表。

# 11｜下一步

## 11.1 开会前

- 填组号、成员姓名、分工、日期（本文档占位符）。
- 确认展示日期和老师是否有额外模板要求。
- 确认是否放现场 demo；当前默认不放，只放结果截图。

## 11.2 做 PPT

- 按第 1 节的 9 张卡片做 9 页主 PPT。
- 备份页至少 4 页：408 条完整质量表、等容量全表、Q&A 数字卡、术语表。
- 用表 A/B/C/D 核对每个数字；用第 10 节清单自检措辞。

## 11.3 排练

- 第一次按页计时；第二次只讲图 1、图 2、表 B。
- Q&A 每人准备自己页面的 2 个问题；D 主持。
- 目标 4:50，留 10 秒缓冲。

## 11.4 交付清单

- [ ] 9 页主 PPT（16:9）
- [ ] 4 页备份
- [ ] 贡献页（每人一行可验证工作）
- [ ] 图 1 / 图 2 / 图 3 原图与图注
- [ ] 表 A/B/C/D 数字核对
- [ ] Q&A 10 题
- [ ] 第 10 节措辞自检

# 附录｜数据来源与重建命令

## A.1 关键文件

- 课程要求：`artifacts/docs/Final Project Guideline(1).pdf`
- 技术报告：`docs/MiniVLLM项目技术报告.md`
- 容量受限结果：`benchmarks/multimodal/results/capacity_quantization.md`
- 等容量结果：`benchmarks/multimodal/results/mixed_quantization.md`
- 内核与 profile：`benchmarks/results/README.md`
- AWQ 文档：`docs/awq.md`
- KIVI 文档：`docs/kivi.md`
- 引擎代码：`src/myvllm/engine/`
- 量化内核：`src/myvllm/layers/`

## A.2 重建图片

```bash
uv run --with pillow python scripts/annotate_presentation_figures.py
```

输出：

- `docs/presentation/figs/fig1-request-flow.png`
- `docs/presentation/figs/fig2-decoder-annotated.png`
- `docs/presentation/figs/fig3-gpu-pipeline.png`

## A.3 重建本文档

```bash
uv run --with python-docx --with pillow python scripts/build_presentation_outline_docx.py
```

输出：`docs/presentation/长图文小显存优化_Pre大纲.docx`

## A.4 版本

- 文档版本：v1（2026-11）。
- 数据冻结：以 `benchmarks/multimodal/results/` 下两份报告与技术报告为准。
- 如果后续重跑实验，先更新表 A/B/C/D，再改 PPT；不要只改 PPT 不改来源。
