# MiniVLLM 项目交接摘要

生成日期：2026-11-01（Asia/Shanghai）。这是根据当前可见对话和仓库文档整理的交接摘要，不代表之后仓库状态不会变化。继续工作前应先核对 `git status`、相关源码和报告，不要回滚、覆盖用户已有改动。

## 用户目标与偏好

- 用户希望将项目用于寻找推理框架／AI 系统方向实习，既展示推理工程基本功，也展示多模态、模型量化、KV Cache 量化和性能分析。
- 用户目前不打算做投机解码；希望基于现有项目进行多模态适配。用户有意将**算子优化作为另一个项目**，此项目的简历重点放在推理引擎、架构改造与量化运行时；可以在架构改造中提到算子，但不单开算子优化一项。
- 简历描述要突出项目特有的实现和难点，避免仅堆砌 Paged KV、Chunked Prefill 等通用功能；量化／优化的实际结果集中放在最后的质量与性能评测部分。不要把算子微基准收益写成整个模型的吞吐收益。
- 用户经常要求先定位问题、优化、测试并记录，重视可复现性、对照公平性和质量损失；喜欢精简但保留关键证据的报告。避免不必要重复报告、避免未经授权删除既有结果。
- 先前用户在聊天中提供过 sudo 凭据。本交接包已删除可识别的凭据；不要查找、复述或使用旧凭据。

## 项目与实现范围

- 根目录：`/home/jyp/projects/MinivLLM`。历史实验设备为 RTX 4060 Laptop、8GB 显存；当前设备／驱动需运行时再确认。
- 基础文本引擎支持 Qwen3、Llama、分页 KV、调度、分块预填充、前缀共享、抢占重算及可选 CUDA Graph；不要因此声称全部功能均已在多模态路径或多 GPU 上验证。
- Qwen3-VL-2B 路径复用视觉编码器，实现原生文本解码侧的 Interleaved MRoPE、DeepStack 注入、图文请求与混合批次支持；当前实现为单图／纯文本，不应称为视频或任意多图支持。
- `MultimodalLLM` 的实际边界应查 `src/myvllm/multimodal/engine.py` 和 `runner.py`。当前代码中多模态配置设 `enable_prefix_caching=False`；视觉特征缓存是另一机制。`generate_batch()` 会循环驱动 `step_batch()` 并汇总返回，不能不加核实地说它是生产服务的流式输出。多模态请求路径也不应直接说成具有 vLLM 同名的独立 EngineCore、Executor、Worker 进程。
- 量化包括 RTN／AWQ W4A16、KIVI 2/4 bit；真实图像参与多模态 AWQ 校准，视觉编码器与融合模块保留浮点。KIVI Key 按通道（在当前布局中沿 token 维分组），Value 按 token（沿 head dimension 分组）；有近期浮点窗口、压缩页及有界暂存池，混合批次保护未调度活跃请求的残留页。
- 在 Qwen3-VL 配置中 `awq_prefill_kernel` 当前默认为 `legacy`，`pipeline` 为显式可选；评测报告采用设置需要逐项核实。不要把历史某个实验开关当成全项目默认。

## 有效实验及重要边界

### 等 KV 容量的图文量化矩阵

报告：`benchmarks/multimodal/results/mixed_quantization.md`；原始数据及源身份在同名 JSON 和 `artifacts/experiments/mixed-quantization/`。

- 模型 Qwen3-VL-2B、batch 1/2/4/8、自然长度及约 512/1024/1536 输入 token、同批长短混合；固定输出 16 或 64 token；四种配置为 FP16、AWQ、KIVI4、AWQ+KIVI4。
- 性能单元的固定请求池为 2 文本、2 描述、2 VQA、2 OCR，6 条图文 + 2 条文本；每单元 1 轮预热、3 轮正式测量。408 条独立原始质量样本为 VQAv2 200、TextVQA 200、描述 4、ARC 文本 4；另用 24 条子集反复测试不同长度／batch，不能算成新增独立样本。
- 实际 KV 容量统一 448 块、每块 32 token、零抢占。起初仅设置相同上限但 FP16 实际被截到 325 块，导致测试不公平；那轮已作废，正式结果重跑。四方案顺序测试，末尾 5 组 FP16 回测漂移约 −3.1%～+3.5%，小幅差异不宜宣传为稳定加速。
- FP16 KV 存储 1568 MiB，KIVI4 约 574 MiB（packed 约 392 MiB、元数据／映射约 98 MiB、暂存约 84 MiB），有效约 2.73 倍。
- 长短混合、输出 64 token 时 AWQ batch1 吞吐为 FP16 的 1.557 倍，batch8 为 1.005 倍；KIVI4 batch8 为 0.896 倍，组合为 0.867 倍。该 batch8 下运行峰值 FP16/AWQ/KIVI4/组合分别 5717/3763/4725/2771 MiB；不是冷启动峰值。
- 408 条 batch8：FP16 VQAv2/TextVQA 75.30%/68.30%；AWQ 71.45%/65.90%；KIVI4 75.95%/67.95%；组合 70.95%/65.30%。这不是上游完整 benchmark 的分数。
- 24 条压力子集中只有 8 条 VQA，AWQ 在 1024/1536 填充输入下出现明显分数差异，提示需用更大的真实语义长图文数据继续验证，不可把该样本差值当成总体下降幅度。

### 容量受限长上下文对照

报告：`benchmarks/multimodal/results/capacity_quantization.md`。它与上述等容量实验有不同问题和协议：相同 85% 总显存预算，但允许各方案实际 KV 容量不同。

- 实测 FP16/AWQ/KIVI4/组合的 KV token 槽位为 10400/28352/30880/65536；组合受 2048 页协议上限限制，不是硬件极限。
- 64 条请求、4K 输入、batch8、512 输出：AWQ 52.52 tok/s 且有 1456 次抢占和 977152 token 重算；组合 117.61 tok/s、零抢占和零重算，约 2.24 倍。该收益主要来自避免容量过载和重算，不是量化内核普遍提速。
- 强基线：同 16 条 4K 请求，AWQ 安全并发6为 140.21 tok/s，组合并发8为 124.23 tok/s，组合慢约 11.39%。结合 7K 安全并发对照，常规可容纳场景不能简单声称组合更快。
- 32K 输入 + 512 输出：只有组合在本次容量协议下可运行；纯文本／真实图文各一条，显式预热后分别约 59.92／60.24 秒。其他方案为容量检查拒绝，不能称 CUDA OOM；只验证可运行，不证明长文质量等价。
- 首次 32K 约 475.51 秒，记录支持长度驱动的 Triton JIT 特化问题，但未完成修复，不应把整个差值全部归结为编译时间。

### 独立 W4 算子实验

报告：`benchmarks/operators/results/w4_prefill.md`。用户希望把算子工作单独作为另一个简历项目；如需证明，Down M128 在真实权重微基准中约降低 16.38% 延迟，寄存器 255→168，实际 occupancy 11.0%→19.64%。这是内核实验，不能写成整体模型同等加速。该策略未成为多模态默认。

### Profile 方法

`benchmarks/multimodal/benchmark_latency.py`：普通计时与阶段插桩分开；NVTX 标记 processor、视觉编码、输入打包、prefill、decode。阶段边界同步 GPU，测到的独占／包含时间用于诊断，不能当作无插桩的真实服务延迟。Nsight Systems 看 CPU/GPU 时间线与 Graph 节点；Nsight Compute 看单内核寄存器、实际 occupancy、Tensor 管线活动、访存和 shared bank 冲突。NCU replay 的耗时不是端到端延迟；Tensor 活动占比不是峰值 FLOPS 利用率。

## 代码与报告入口

- 项目概览：`README.md`。
- 多模态入口和调度：`src/myvllm/multimodal/engine.py`、`runner.py`、`inputs.py`、`model.py`、`config.py`。
- 文本调度与块管理：`src/myvllm/engine/scheduler.py`、`block_manager.py`、`sequence.py`。
- KIVI 页规划：`src/myvllm/engine/kivi_pages.py`；量化／注意力：`src/myvllm/layers/kivi.py`、`kivi_attention.py`、`kivi_reference.py`。
- AWQ 与 W4：`src/myvllm/layers/awq.py`、`rtn.py`；混合 benchmark：`benchmarks/multimodal/evaluate_mixed_quantization.py`。
- 模型量化报告：`benchmarks/multimodal/results/quantization.md`；基础多模态报告：`benchmarks/multimodal/results/README.md`；使用说明：`docs/multimodal.md`。
- 仓库中存在 `docs/resume.md`；该文件包含较早版本简历文字，使用前要与用户随后提出的“算子单独项目、突出引擎亮点”的要求核对。

## 最近对话与待续问题

最近用户在准备岗位面试，讨论了项目介绍、KV Cache 追问、profile 与 benchmark、岗位针对性面试题。

用户最后一个技术问题是：图文请求的执行流程，是否仍可按 vLLM 的入口、调度、KV 管理、执行、采样和输出等职责来解释。该问题的回复被中断；之后单独的 `1` 没有可确定含义。若用户回来继续，请读取实际多模态代码，区分“职责类比”和真实的类／进程边界；检查视觉编码实际在请求接入或执行中何时发生，说明多模态当前关闭前缀缓存、`step_batch()` 事件与 `generate_batch()` 汇总输出的区别，避免硬套 vLLM 同名组件或声称有完整流式服务。
