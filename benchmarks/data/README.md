# 固定的小规模评测与校准数据

集合版本：`minivllm-small-v1`。核心集合使用两个 JSONL 数据文件和一个来源清单，约 407 KiB
数据；另有 AWQ 独立诊断子集，见文末，不改变核心集合的固定样本。它用于比较本项目同一模型在优化／量化前后的变化，是自定义固定子集，**不等于完整
WikiText、ARC 或 CMRC 的官方成绩**。当前质量计分器及结果见 [优化后基线](../results/README.md)。

| 来源 | 评测 | 校准 | 用途 |
| --- | ---: | ---: | --- |
| [WikiText-2 raw v1](https://huggingface.co/datasets/Salesforce/wikitext) | test 32 篇文章片段 | train 16 篇文章片段 | 英文 NLL／困惑度、固定历史 logits、连续长文本 |
| [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc) | test 64 道科学选择题 | 0 | 选项概率／准确率，保留原始标签，包括数字标签 |
| [CMRC2018](https://github.com/ymcui/cmrc2018) | dev 32 道中文阅读题，独立上下文 | train 16 段无标签上下文 | 中文条件概率、阅读理解；上下文也可用于语言模型评估 |
| 合计 | **128** | **32** | |

## 文件和复现

- `evaluation.jsonl`：固定评测样本，有原始来源 ID、划分、文本／问题／选项及参考答案。
- `calibration.jsonl`：只含训练划分的文本，没有问题答案，用于后续量化参数校准。
- `manifest.json`：固定上游 commit、配置、原文件 SHA256、抽样规则、文件 SHA256、数量和许可。

读取 JSONL 使用标准库即可，不需要下载完整数据集或安装 `datasets`：

```python
import json
from pathlib import Path

rows = [json.loads(line) for line in Path("benchmarks/data/evaluation.jsonl").read_text().splitlines()]
english_texts = [row["text"] for row in rows if row["dataset"] == "wikitext2"]
```

离线校验，无额外依赖：

```bash
uv run python scripts/prepare_eval_data.py
```

从固定上游版本重建同样的数据（源文件缓存在 `/tmp`，不放进仓库）：

```bash
uv run --with pyarrow==22.0.0 python scripts/prepare_eval_data.py --rebuild
```

`pyarrow` 仅在重建时临时使用，没有加入推理引擎依赖。首次重建仅下载指定的 5 个数据文件，
共约 17.3 MiB；不会下载 WikiText-103、ARC-Challenge、其他数据划分或整套数据仓库。
可用 `--data-dir` 重建到另一个目录，再比较三个生成文件的哈希；`--cache-dir` 指定临时缓存位置。

## 选择规则

按 `SHA256("minivllm-small-v1:2026:" + 样本ID)` 排序取固定数量，规则不依赖模型输出或
评测分数。WikiText 按单层文章标题识别边界，拼接原始行、去掉外侧空白，保留文章开头：
16 个中等原文长度（2048～8191 字符）和 16 个长文章（至少 8192 字符），最多保留 8192
字符；校准各选 8 个，最多保留 4096 字符。每条记录注明是否截取及原始行范围。

CMRC 保留 128～4096 字符的完整上下文，答案必须与原文位置精确对应，按规范化上下文去重，
每个上下文最多一道题。ARC 保留原始问题、候选文本、候选标签和答案，不将标签强行映射为 A/B/C/D。

先选全部评测内容，再选训练划分校准内容；对空白规范化后的文本／上下文／问题做 SHA256
去重，所选校准与评测没有完全相同的内容。此检查不保证不存在近似重复文本，也不能证明这些
公开数据没有出现在模型预训练中。不得利用评测答案或评测结果调整校准参数、挑选样本。

## 后续评测约定

数据本身不绑定 tokenizer；当前基线锁定两个模型和具体计分规则于 `../baseline_config.json`。
扩展评测必须记录模型／tokenizer 版本、实际 token 数、上下文
窗口、stride、提示模板、采样参数和计分规则；中文与英文应分别报告结果。

- NLL／困惑度：评估正文 token，使用固定滑动 token 窗口；每个目标 token 只计分一次。
  WikiText 不同文章分别处理，不能假装这些字符截取片段是完整 WikiText-2 标准 token stream。
  CMRC 若测正文 PPL，只取上下文，不能把参考答案额外拼入正文。做条件答案 NLL 则单独报告。
- ARC：建议比较完整候选答案的条件对数似然，明确是否按长度归一化；不只观察模型生成的
  第一个字母。若采用字母标签选择，则应另行固定模板和计分方式。
- CMRC：做生成式 QA 时固定 chat 模板与答案规范化，并参照上游中文 EM/F1 计分；Qwen3
  是否启用 thinking 必须记录。正文 PPL 或答案 NLL 均不能冒充 QA EM/F1。
- 长上下文／KV 量化：使用原本较长的连续文章片段，记录实际 token 长度；达到 512／1024／2048
  的条件需按 tokenizer 检查，不能仅按字符数宣称覆盖。不可重复拼接测试文本来冒充自然长文。

用本机 Qwen3-0.6B tokenizer（revision `c1899de289a04d12100db370d81485cdf75e47ca`，
`add_special_tokens=False`）检查 WikiText 片段：622～2143 tokens，中位数 1784，30 条达到
1024 tokens，4 条达到 2048 tokens。超过引擎 2048 限制的片段需用滑动窗口，不能直接送入。
CMRC 的完整上下文为 195～568 tokens；这些统计不包括 chat 模板，并不对其他 tokenizer 作保证。

这个规模用于快速回归，64 道选择题每错一道就变化 1.5625 个百分点。少量题的准确率不足以
证明很小的质量差异；同时观察配对 NLL、概率变化和逐样本结果，较大的精度结论需扩大评测集。
可参考 [HF 困惑度评估说明](https://huggingface.co/docs/transformers/perplexity)。

## 归属、许可与修改说明

第三方数据保留其原许可，项目代码的许可不会覆盖这些数据。每条样本标注 `license`，详细归属
和固定来源 URL 见 `manifest.json`。本项目做的修改仅为确定性抽样、JSONL 字段整理、WikiText
文本拼接／字符截取，以及从训练数据移除问答标签；没有自行编造题目或答案。

- WikiText：Stephen Merity、Caiming Xiong、James Bradbury、Richard Socher／Salesforce；
  [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843)。上游声明 CC BY-SA 3.0／GFDL，
  本子集按 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) 提供。
- ARC：Peter Clark 等／Allen Institute for AI；[Think you have Solved Question Answering? Try ARC](https://arxiv.org/abs/1803.05457)。
  按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 提供。
- CMRC：Yiming Cui、Ting Liu、Wanxiang Che、Li Xiao、Zhipeng Chen、Wentao Ma、Shijin Wang、Guoping Hu；
  [A Span-Extraction Dataset for Chinese Machine Reading Comprehension](https://aclanthology.org/D19-1600/)。
  按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 提供。


## AWQ 独立诊断文本

`awq_validation.jsonl` 另保留 16 条训练划分文本（WikiText/CMRC 各 8），只用于固定量化产物的误差诊断，不参与校准或最终任务计分。`awq_validation_manifest.json` 固定来源 revision、上游 SHA256、抽样与去重规则。排除已有校准/评测的 ID、Wiki 标题及规范化文本/上下文精确重复，未使用测试分数选择记录。此检查不排除近似重复或预训练污染。

重建命令：`uv run --with pyarrow==22.0.0 python scripts/prepare_awq_validation.py`；只将小子集入库，上游文件留在 `/tmp/minivllm-awq-opt/upstream/`。许可、归属与前述同源数据一致，清单逐项保留来源信息。完整模块诊断见 [AWQ 文档](../../docs/awq.md#执行优化与独立诊断)。

## AWQ 冻结候选的独立质量评测集

`awq_independent.jsonl` 与 `awq_independent.manifest.json` 是新增480条独立质量评测，不覆盖核心集合或旧16条训练诊断。来源为同样固定版本的 WikiText-2 validation32篇、ARC-Easy test384题、CMRC dev64个独立上下文。Wiki许可为CC-BY-SA-3.0，ARC/CMRC为CC-BY-SA-4.0；作者、来源链接及许可归属沿用上文和清单中的datasets元数据。

选择发生在两模型的本地/参考非对称候选冻结之后，按固定SHA256排名，排除已有核心评测/校准/诊断ID、规范化正文/问题以及Wiki标题。CMRC为128..600字符且两模型条件窗口均不超过2048token；Wiki保留最多8192字符。它不证明没有近似重复或模型预训练污染。此集合现已用于评测，不能再当作后续调参的未见数据。

校验：`uv run python scripts/prepare_awq_independent.py`。重建需临时 `pyarrow==22.0.0` 和包含四个冻结候选哈希的清单，详见[实验报告](../results/README.md#本地非对称消融与新增独立评测)。公开原数据仍缓存在 `/tmp`，本仓库只保存子集和来源清单。
