# 当前优化版基线：optimized-v1

仅保留 [baseline.json](baseline.json) 与本说明，不混用优化前、历史性能或替换算子诊断结果。
所有数值来自本次重新运行的优化后引擎，源代码／配置／数据的统一 SHA256 为
`f29762bb7b6eaab7366e629fd563034721c7953e7b99d6b82ed6a4e215b5032a`；实测源码提交 `4c8640928e35bb545dee38c7087f076d554ef8d6`，测量时工作区干净。
发布标签：`baseline-optimized-v1`（包含同一源码和本报告）。

配置见 [baseline_config.json](../baseline_config.json)，固定数据见 [data/README.md](../data/README.md)。
模型 revision、权重与 tokenizer 元数据哈希、依赖、CUDA／驱动、命令和逐样本／逐轮结果均在 JSON。
本次硬件为 RTX 4060 Laptop 8GB；不外推其他 GPU、模型、tokenizer 或多卡。

## 回归和独立参考

**91 项回归全部通过、无跳过**。两个模型 × 三精度 × 六模式，合计 2976 行完整词表 logits。
full、chunked、动态 mixed、decode CUDA Graph、prefix 命中、抢占重算均检查实际执行和 KV 引用回收。

| 模型 | 精度 | 严格对齐 | 对齐请求实例 | 最大绝对 logit 误差 | 自由 greedy 一致 |
| --- | --- | --- | ---: | ---: | ---: |
| Qwen3-0.6B | FP32 | 通过 | 62/62 | 0.00023675 | 62/62 |
| Qwen3-0.6B | FP16 | 未通过 | 10/62 | 0.591797 | 62/62 |
| Qwen3-0.6B | BF16 | 未通过 | 0/62 | 1.3125 | 62/62 |
| TinyLlama-1.1B | FP32 | 通过 | 62/62 | 3.82662e-05 | 62/62 |
| TinyLlama-1.1B | FP16 | 通过 | 62/62 | 0.0351562 | 62/62 |
| TinyLlama-1.1B | BF16 | 通过 | 62/62 | 0.375 | 62/62 |

Qwen3 FP16/BF16 的原容差仍未通过，没有放宽或改为通过。`complete=true`／`run_valid=true`
表示本次采集完整且结构性检查通过，**`strict_reference_passed=false`** 表示严格数值对齐未通过。
GPU CI 仍会在严格参考检查步骤失败并上传完整证据。其他已通过的参考组若回归，基线采集会中止。

## 固定质量基线

每组评估完整 128 个固定样本：WikiText 32 段英文文章、ARC-Easy 64 题、CMRC2018 dev 32 题。
正文 PPL 使用 1024-token 窗口、stride 512；文章分别计分，每个目标 token 恰好计一次。
引擎按 128-token query chunk **实际写入并读取分页 KV**，独立 HF eager 对相同 token 历史评分。
LM Head 每次投影 64 行，避免整个长序列 × 词表占满显存。质量计分不作为性能测量。

| 模型 | 精度 | 英文 PPL（引擎 / HF） | 中文正文 PPL（引擎 / HF） | ARC 原始正确数（引擎 / HF） | ARC token 归一化正确数（引擎 / HF） | CMRC 答案平均 NLL（引擎 / HF） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | FP32 | 18.7920 / 18.7920 | 32.2355 / 32.2355 | 42/64 / 42/64 | 40/64 / 40/64 | 1.5465 / 1.5465 |
| Qwen3-0.6B | FP16 | 18.7932 / 18.7922 | 32.2320 / 32.2386 | 42/64 / 42/64 | 40/64 / 40/64 | 1.5490 / 1.5498 |
| Qwen3-0.6B | BF16 | 18.7971 / 18.7860 | 32.2394 / 32.2686 | 40/64 / 42/64 | 39/64 / 40/64 | 1.5403 / 1.5335 |
| TinyLlama-1.1B | FP32 | 7.8611 / 7.8611 | 8.5488 / 8.5488 | 46/64 / 46/64 | 36/64 / 36/64 | 0.8720 / 0.8720 |
| TinyLlama-1.1B | FP16 | 7.8610 / 7.8613 | 8.5482 / 8.5478 | 45/64 / 46/64 | 36/64 / 36/64 | 0.8721 / 0.8719 |
| TinyLlama-1.1B | BF16 | 7.8602 / 7.8626 | 8.5454 / 8.5464 | 45/64 / 46/64 | 36/64 / 37/64 | 0.8714 / 0.8735 |

ARC 使用完整候选答案的条件 log-likelihood，同时报告原始分数和 continuation-token 数归一化；
保留每个选项分数、实际 token 数、预测及答案。后者是本项目的 token 归一化定义，不能冒充其他
harness 的 character 归一化或完整官方成绩。64 题每一道对应 1.5625 个百分点，不能据此证明微小差异。
CMRC 中文正文 PPL 与首个参考答案的条件 NLL 分别报告，**未测生成式 EM/F1**。
所有任务使用配置中的原始文本模板；context／continuation 分别 tokenize 后拼接，无 chat 模板或隐式 BOS/EOS。

正文每组记录 token 数、NLL、PPL、配对 ΔNLL、概率 KL／总变差、argmax 一致率和原 logits 容差比例。
这不是“量化精度已经可接受”的结论，未来量化需比较同模型／tokenizer／规则下的变化。
跨模型 PPL 因 tokenizer 不同不能直接横向排名。校准 32 条训练文本未参与评分或参数调优。
质量路径采用固定 identity 页映射，allocator／prefix／抢占生命周期由前述回归覆盖。

TinyLlama FP32 的两份完整模型超过 8GB 预算，独立参考用 CPU 保存层权重、逐层搬到 GPU
执行 eager 算子；未改 dtype、数学实现或标签。实际 placement 记录在各组 JSON，传输开销不进入性能结果。
滑动计分规则参考 [HF PPL 文档](https://huggingface.co/docs/transformers/perplexity)，
ARC prompt 参考 [lm-evaluation-harness ARC-Easy 定义](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/arc/arc_easy.yaml)。

## 当前引擎性能基线

自然英文前缀；每请求生成 64 token，greedy、ignore_eos=true，关闭 prefix cache。
固定 block 16、KV 容量 384 块、最大长度 2048、最大请求 8、单步预算 1024、FIFO chunk 上限 128；
启用 decode CUDA Graph。每模型／dtype／case 独立进程，预热两轮后测七轮。
下表为七轮中位数，括号为 min～max；TTFT／TPOT 先对当轮请求取中位数，再汇总七轮。

| 模型 | 精度 | 输入 token × batch | 吞吐 tok/s（范围） | TTFT ms | TPOT ms | peak allocated GiB |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | FP16 | 128 × 1 | 152.79（151.01～154.70） | 33.14 | 6.12 | 1.787 |
| Qwen3-0.6B | FP16 | 1024 × 1 | 97.71（97.08～98.64） | 215.70 | 6.97 | 1.787 |
| Qwen3-0.6B | FP16 | 128 × 8 | 1064.18（1061.78～1065.21） | 41.88 | 6.97 | 1.811 |
| Qwen3-0.6B | FP16 | 1024 × 4 | 323.98（321.97～326.09） | 270.19 | 8.24 | 1.797 |
| Qwen3-0.6B | BF16 | 128 × 1 | 154.56（148.02～155.42） | 27.74 | 6.16 | 1.787 |
| Qwen3-0.6B | BF16 | 1024 × 1 | 99.79（99.16～100.15） | 198.28 | 7.03 | 1.787 |
| Qwen3-0.6B | BF16 | 128 × 8 | 1061.18（1058.50～1064.77） | 41.99 | 6.99 | 1.811 |
| Qwen3-0.6B | BF16 | 1024 × 4 | 320.38（314.42～326.72） | 265.39 | 8.48 | 1.797 |
| TinyLlama-1.1B | FP16 | 128 × 1 | 105.11（104.66～105.45） | 16.55 | 9.39 | 2.203 |
| TinyLlama-1.1B | FP16 | 1024 × 1 | 83.38（82.84～83.76） | 132.43 | 10.07 | 2.203 |
| TinyLlama-1.1B | FP16 | 128 × 8 | 724.78（721.54～726.04） | 80.87 | 9.93 | 2.246 |
| TinyLlama-1.1B | FP16 | 1024 × 4 | 238.40（236.37～239.53） | 401.67 | 10.65 | 2.221 |
| TinyLlama-1.1B | BF16 | 128 × 1 | 105.17（104.53～105.33） | 16.41 | 9.41 | 2.203 |
| TinyLlama-1.1B | BF16 | 1024 × 1 | 83.04（79.74～83.55） | 134.62 | 10.12 | 2.203 |
| TinyLlama-1.1B | BF16 | 128 × 8 | 719.95（708.30～726.03） | 82.15 | 9.98 | 2.246 |
| TinyLlama-1.1B | BF16 | 1024 × 4 | 239.42（238.25～240.47） | 399.34 | 10.62 | 2.221 |

计时排除加载／编译／预热及请求构造入队，包含引擎调度、采样、逐步 CUDA synchronize 和时间戳观测。
吞吐为全部 completion token／完整批次耗时，包含 prefill；TPOT 为首 token 到末 token 的平均间隔。
原始七轮时间、每请求 TTFT／E2E／ITL、输出 token 数及 peak allocated／reserved 全部保留。
另记录权重 bytes、固定 KV 容量 bytes、预热／Graph 显存概要和运行前后的温度／频率／功率。
allocated／reserved 是 PyTorch 口径，**不是驱动总 VRAM**。GPU 未锁频，范围保留实际波动；
这些是固定批次、单机测量，不是 HTTP 服务容量或在线到达 SLO。
本次没有测旧实现，不能从该表宣称优化前后加速比。

## 复现与后续比较

```bash
uv sync --locked --group dev
uv run python scripts/prepare_eval_data.py
uv run python scripts/run_baseline.py \
  --output /tmp/minivllm-baseline.json --work-dir /tmp/minivllm-baseline-workers
```

可用 `--qwen-model`／`--llama-model` 指定同一 checkpoint 的其他本地位置，仍检查 revision、权重
和模型／tokenizer JSON 哈希。源代码、基线配置和两份数据文件的指纹在每个工作单元前后校验；
改变它们后应生成新的基线版本，不能覆盖此标签所指的标准。

后续按功能开关比较当前浮点基线／独立量化参考／实际量化实现；KV 量化需保留同样的分页质量路径。
投机解码还需新增多 token 验证、接受拒绝和缓存回滚检查，不能把短 greedy 一致当作随机分布证明。
结果比较固定模型、dtype、tokenizer、输入 token 哈希、计分策略、调度／缓存配置和计时边界。
