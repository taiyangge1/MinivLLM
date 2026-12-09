# 分页 KIVI KV cache

基于 [KIVI 论文](https://arxiv.org/abs/2402.02750)的 K 按通道、V 按 token 分组仿射量化。支持真正打包的 4-bit / 2-bit，不训练码本，不改变模型权重。默认浮点后端保持不变。

性能问题的定位、优化前后数据与简历表述统一见[实验复盘](../benchmarks/results/README.md)；本文保留算法、实现约束与复现方法。

```python
from myvllm import LLM, SamplingParams

with LLM(dict(
    model_name_or_path="/home/jyp/huggingface/Qwen3-0.6B",
    dtype="float16",
    kv_cache_quantization="kivi",
    kv_cache_bits=4,
    kv_cache_group_size=32,
    kv_cache_metadata_dtype="float16",
    kv_cache_direct_write=True,
    kv_cache_residual_tokens=128,
    block_size=32,
    max_model_length=2048,
    max_num_sequences=8,
    max_num_batched_tokens=1024,
    max_prefill_chunk_tokens=128,
    enable_chunked_prefill=True,
    enforce_eager=False,
)) as engine:
    print(engine.generate(["请介绍 KV cache 的作用。"], SamplingParams(temperature=0))["text"])
    print(engine.model_runner.memory_profile)
```

## 算法与参数精度

K 在物理页内沿 token 轴分组，每个 KV head / channel 单独保存 min / scale。V 在每个 token / KV head 内沿 feature 轴分组。page 和 group 必须是 2 的幂，group>=8 且整除 page、head_dim。跨页量化组暂不支持。残余长度 R 是 page 的正整数倍；默认 R=256 兼容引擎默认 page=256，推荐上面的显式 page=32、R=128 配置。

`scale=(max-min)/(2**bits-1)`，`code=round((x-min)/scale)` 并裁剪，舍入到最近偶数。常数组 scale=1。重建为 `code*scale+min`，先在 FP32 分开乘加，再舍入到模型 dtype。4-bit / 2-bit 分别每字节打包两个 / 四个 code。

量化参数支持 FP16 或 FP32。FP16 时**先舍入 min / scale，再用这些实际存储参数编码**，避免编码与解码使用不同尺度；scale 下限为 FP16 最小正子正规数 `2**-24`，防止零尺度。参数的有限范围裁剪到 FP16 可表示范围；特别大的 FP32/BF16 KV 可选择 FP32 参数，质量代价需评测。独立 PyTorch 参考与 GPU 实现遵守同一规则。

完整页离开近期保留区后，K/V 一起压缩；部分尾页保持浮点。浮点尾部为 R 到 R+page-1 token。**这是分页 KIVI 风格变体**，与论文中 K 批量刷新、V 按 token 弹出的策略有区别。Full prefill 使用原始 K/V，chunked prefill 读取压缩历史与本步原始 K/V，两者量化时刻不同。

## 直接读取当前 K/V，缩小暂存池

优化版不把当前 prefill 批次先完整写入浮点池。一次模型步的顺序是：

1. CPU 规划旧页表与步后页表，GPU 建立物理槽到本步原始 K/V 行的映射。
2. 注意力直接读取本步 K/V；历史读取旧浮点尾页或压缩页。当前原始 K/V 已属于模型激活，不为它额外预留整批缓存。
3. 每一层注意力结束后，先压缩离开残余区的完整页。对于本步补齐的部分页，合并旧尾页与当前原始行。
4. 压缩完成后，该层才能把新残余写入复用的浮点槽，避免并行写覆盖旧页读取。
5. 所有层成功提交后，再发布步后页表。CUDA Graph 捕获固定上界的压缩、写入与注意力，padding 候选页为 -1；CPU 页规划在 Graph 外，计入性能时间。

浮点池上界改为 `max_sequences*(R/page+1)`，不再加 `ceil(token_budget/page)`。已压缩页没有完整浮点影子副本。压缩池仍对所有逻辑容量预分配，包含暂存页对应的暂未使用压缩槽；所有预留容量都计入显存统计。

共享前缀只发布已经压缩的旧完整页，避免对共享浮点页做有损原地转换。尾页私有。取消、完成、抢占后的浮点槽在下一步按 live pages 回收；新 owner 从 offset=0 写入时重置旧状态。未调度活跃请求的残余同样受保护。多卡沿用 head 分片与相同 CPU 计划，但仅有单卡实测，不声明 TP 验证通过。

## 实际内存构成

固定性能协议为 6144 token 缓存容量、最大 8 请求、单步 token budget=1024、R=128：

| Qwen FP16 KV 池 | 初版 4-bit（G=16） | 优化 4-bit（G=32） |
|---|---:|---:|
| 打包数据 | 168 MiB | 168 MiB |
| min / scale | 168 MiB（FP32） | 42 MiB（FP16） |
| 浮点暂存 | 252 MiB | 140 MiB |
| 页映射及工作索引 | 约 0.001 MiB | 约 0.025 MiB |
| 合计 | 588 MiB | 350 MiB |

优化版的浮点暂存页数为 40，而初版为 144；page 从 16 增到 32，因此暂存 token 容量从 2304 降到 1280。上述是完整预分配 KV 池，实际 CUDA 峰值还包括模型、激活和 Graph 池。实际负载下的性能结果以汇总报告为准，不从位宽推断速度。

`kv_cache_direct_write=False` 与 FP32 参数保留初版存储路径供消融对比；不推荐作为新配置。`benchmarks/kivi_config.json` 固定优化版 page=group=32、FP16 参数；float 对照同样 page=32，legacy4 对照 page=group=16、FP32 参数、旧暂存池，物理页数相应调整使 token 容量相等。不同布局的比较不是单一因素归因。

## 验证和复现

独立参考：`src/myvllm/layers/kivi_reference.py`。GPU 测试比较实际 packed bytes、min/scale 与独立参考，然后融合注意力对齐独立重建后的浮点分页注意力；量化损失不用于放宽内核阈值。覆盖两种位宽、两种参数精度、三种计算 dtype、非连续页、部分页补齐、旧残余槽复用、GQA、Graph padding。模型测试包含两种位宽的 eager/Graph、full/chunked、压缩前缀共享、取消、抢占和物理页复用。

```bash
uv run python -m unittest discover -s tests -p 'test_kivi*.py' -v
MINIVLLM_TEST_MODEL=/home/jyp/huggingface/Qwen3-0.6B \
  uv run python -m unittest discover -s tests -p 'test_kivi_engine_gpu.py' -v
uv run python scripts/run_kivi.py --output /tmp/kivi.json
```

完整实验对两种模型各跑 float、legacy4、kivi4、kivi2：每套质量使用固定 128 样本；四种性能负载均预热两轮、测七轮。每个模型/变体/负载独立进程，模型 pin、数据 hash 和源码指纹可核对。完整质量/性能目前为 FP16；BF16/FP32 已验证算子，不声称做过完整质量评测。质量报告保留独立 HF 浮点参考，量化版额外对比同源码浮点后端。

汇总只保留 `benchmarks/results/kivi.json`，旧调试结果放 `/tmp`；冻结的 optimized-v1 不覆盖。旧环境中关闭 KIVI 的 Qwen FP16/BF16 跨路径测试失败，已在冻结基线副本上复现相同结果，未放宽阈值；当前回归状态以新汇总为准。

## GPU 开销采集

使用 `torch.profiler` 的 CUPTI CUDA activity，直接统计原始 `kernel` 事件；不累加会重复计数的 PyTorch 父子算子时间。保留 decode CUDA Graph，并检查每个步骤都有完整的逐层注意力节点。CPU 阶段通过临时包装器标记，预热和 Graph 捕获后才安装，结束后恢复，不改变生产引擎。

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python benchmarks/profile_kivi.py \
  --model /home/jyp/huggingface/Qwen3-0.6B --variant kivi4 --case long_b4 \
  --repeats 3 --trace /tmp/minivllm-attention-after/qwen3-kivi4.json \
  --output /tmp/minivllm-attention-after/qwen3-kivi4-summary.json
```

以相同参数分别运行 `--variant float`；TinyLlama 仅替换模型路径及输出路径。该协议与固定性能评测使用相同自然文本、配置、两轮预热和逐步同步，每次先测三轮无 profiler 对照，再采集三轮。默认每轮为 8 个 prefill 步及 63 个 decode 步；4-bit 区分普通 decode 和真正触发压缩的 decode。`--variant kivi2` 可用于额外诊断，本次发布的采集范围是 float / kivi4。

GPU 百分比的分母是同一阶段所有内核时间之和。复制与 memset 另列；GPU busy 使用全部 GPU activity 的区间并集。整步 wall time 与 CPU 阶段会和 GPU 执行重叠，不能互相加总；wall 减 GPU busy 的间隙也不能直接称为纯 CPU 时间。CPU 标记阶段彼此按独占时间统计。优先用 CUPTI 发射 correlation ID 确定内核属于哪个步骤，保留完整内核时长；CPU/GPU 时钟边界的微秒级偏差单独记录，超过 50 微秒或缺失逐层注意力节点则拒绝发布。

解包、min/scale 加载、反量化和注意力在同一个融合内核中，本次不会虚构它们各自的百分比。寄存器、shared memory 和 local memory 来自实际已加载 Triton 内核；`local_bytes_per_thread` 是 CUDA local allocation，不能当成动态 spill 次数或流量。Kineto 导出的 occupancy 估计不用于性能结论，实际 DRAM 带宽和 achieved occupancy 仍需硬件计数器实验。

原始 Chrome trace 和中间汇总放 `/tmp/minivllm-attention-after`，不加入仓库；发布结果合入 `benchmarks/results/kivi.json` 的 `gpu_profile`，占比与结论见 [结果说明](../benchmarks/results/README.md)。本轮质量、性能和GPU采集均对最终源码重新运行；优化前证据独立标记在 `attention_optimization` 对照字段，不混作当前测试结果。

前一轮采集中，Nsight Systems 2023.3 在 CUDA driver 13.2 下无法解析 CUPTI activity，只能记录部分 API，当时改用已验证能记录 CUDA Graph 内核的 PyTorch 2.9.1 profiler。新版 Nsight 的补充对照见下文。

## 注意力瓶颈与执行优化

注意力优化保持 packed bytes、min/scale 精度、残余长度和页规划不变。实际采用的改动是：

- 按 query 的历史边界区分整个 tile 的 KV 来源。本步原始 K/V 直接按逻辑行读取；完全属于历史且页映射均为压缩态的 tile 只走 packed 读取。部分页边界与混合来源仍使用原始通用读取，保留对旧浮点槽的访问顺序。
- FP16、head_dim≤128 的直接读取路径使用一层流水，query chunk≥64 时采用64×64 tile，短 chunk 用32×32。其他精度和大 head_dim 保留原 tile/流水配置。具体选择以本机消融和整模型结果为依据，不宣称所有 GPU 上最优。
- 直接读取 decode 在表容量≥512 token、捕获 batch≤4 时分割历史 KV 范围。通常每段256 token，最多16段；每段并行计算在线 softmax 状态，再启动小归并内核。其余情形沿用单段路径。分段数取决于静态容量，实际 context length 在 GPU 内动态处理，适用于 Graph 回放和 padding。额外捕获短上下文的单段Graph，使用通用读取，按本步最大历史长度选择，省掉短请求的合并节点；混合批次中的短序列也会直接输出，跳过未使用的分段。两个Graph族共享输入缓冲与内存池，串行回放。

每段保存 FP32 的最大值 `m_s`、指数和 `l_s` 与未归一化加权和 `a_s`。归并计算 `m=max(m_s)`、`l=sum(exp(m_s-m)*l_s)`，最后输出 `sum(exp(m_s-m)*a_s)/l`。无效段每次覆盖指数和为零，归并据此屏蔽未写入的加权和；全空上下文输出零。临时状态包含 `head_dim+2` 个 FP32 元素/段，属于注意力工作区，不是持久 KV 副本，计入 CUDA 峰值内存。

量化解码仍遵守分开的 FP32 round-to-nearest 乘加，编码规则未改。注意力的 KV 分段及矩阵 tile 改变了归约次序，可能产生小幅浮点差异，因此另外检查独立重建参考、FP16/BF16/FP32、2/4-bit、部分页、空段、非二次幂分段、Graph 回放及完整模型质量。

消融可复现为：

```bash
uv run python benchmarks/benchmark_kivi_attention.py --ablation \
  --output /tmp/kivi-attention-ablation.json
uv run python -m unittest discover -s tests -p 'test_kivi_gpu.py' -v
uv run python scripts/run_kivi.py --output /tmp/kivi-attention-evaluation.json
```

微基准采用固定种子的随机张量、非连续物理页、实际压缩历史与浮点尾部，独立 FP32 注意力读取真实编码后的 KV。它包含十轮 CUDA event / Graph 测量，只隔离注意力，不代替模型质量或端到端吞吐。`--sweep` 可扫描原有 tile/warp/流水参数，`--split-sweep` 可扫描分段长度；`--ablation` 分别比较流水、来源专用加载和分段，并在末尾重复通用配置以观察漂移。最终结果与测试状态统一放在现有 KIVI 汇总中。

## Nsight Systems 对照采集

2026.5.1 已验证能记录本机预热后 CUDA Graph 的逐节点事件。默认 `nsys` 仍指向旧版，使用 `/opt/nvidia/nsight-systems/2026.5.1/target-linux-x64/nsys`。本轮不嵌套运行 PyTorch profiler 与 Nsight，避免两个 CUPTI 采集器干扰；用 `cudaProfilerStart/Stop` 排除初始化、编译和预热，NVTX 标记步骤及 CPU 阶段。

诊断脚本作为复现证据保存在现有 `kivi.json` 的 `nsight_diagnostics.reproduction.sources` 中，可提取后运行；不另外增加报告文件：

```bash
uv run python - <<'PY'
import json
from pathlib import Path
report = json.loads(Path("benchmarks/results/kivi.json").read_text())
root = Path("/tmp/minivllm-nsys-2bit")
root.mkdir(parents=True, exist_ok=True)
for name, source in report["nsight_diagnostics"]["reproduction"]["sources"].items():
    (root / name).write_text(source["text"])
PY
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  /opt/nvidia/nsight-systems/2026.5.1/target-linux-x64/nsys profile \
  --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true \
  --output=/tmp/minivllm-nsys-2bit/qwen3-kivi2 \
  .venv/bin/python /tmp/minivllm-nsys-2bit/runner.py \
  --model /home/jyp/huggingface/Qwen3-0.6B --variant kivi2 \
  --output /tmp/minivllm-nsys-2bit/qwen3-kivi2.json
/opt/nvidia/nsight-systems/2026.5.1/target-linux-x64/nsys export \
  --type=sqlite --force-overwrite=true \
  --output=/tmp/minivllm-nsys-2bit/qwen3-kivi2.sqlite \
  /tmp/minivllm-nsys-2bit/qwen3-kivi2.nsys-rep
uv run python /tmp/minivllm-nsys-2bit/analyze.py /tmp/minivllm-nsys-2bit/qwen3-kivi2
```

替换 `--variant` 为 `float` / `kivi4`，或替换模型与输出路径，进行同负载对照。脚本保留本机原始绝对路径；更换环境需调整脚本中的项目、模型及工具路径。`controls.py` 使用现有性能评测器，在无 profiler 的独立进程中执行 float 及两轮顺序反转的 4/2-bit 对照；采集期间不要并发运行其他 GPU 工作或分析进程。完整统计与决策见[实验复盘](../benchmarks/results/README.md#5-nsight-复核与-2-bit-取舍)。

硬件计数器探测使用 Nsight Compute 2023.3.1，实际返回 `ERR_NVGPUCTRPERM`，没有采集到带宽、实际 occupancy 或动态 spill 指标。[NVIDIA 文档](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)说明 WSL 需要在 Windows 主机的 NVIDIA Control Panel 开放 GPU Performance Counters 访问；该设置未修改。解决权限后仍需先验证工具与驱动兼容性，再对热点内核采集计数器，不能将这次权限失败解释为带宽瓶颈。
