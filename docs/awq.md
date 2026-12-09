# AWQ W4A16：对称与非对称编码变体

本项目已验证 Qwen3-0.6B、Qwen3-1.7B 与 TinyLlama-1.1B 的离线激活感知权重量化，单 GPU、FP16 激活。先在训练划分的固定校准集搜索，再保存真正打包的 INT4 权重；推理不运行校准，不保留逐层或整模型的浮点权重副本。大 prefill 可借用一个最多 48 MiB 的共享区反量化当前投影，执行后由下个投影覆写；该额外显存单独统计。KV 量化独立配置。

## 算法与实现范围

依据 [AWQ 论文](https://arxiv.org/abs/2306.00978)的激活感知通道缩放思路：将线性计算写成 `(X S^-1) (W S)^T`，用校准数据寻找更适合低位宽量化的通道尺度。参考[官方缩放搜索](https://github.com/mit-han-lab/llm-awq/blob/main/awq/quantize/auto_scale.py)及[裁剪搜索](https://github.com/mit-han-lab/llm-awq/blob/main/awq/quantize/auto_clip.py)，本地实现没有引入 AutoAWQ 依赖。

为了与 RTN 使用相同编码、分组和执行内核，此版有明确的取舍：

- 初版对称格式使用 group=128 INT4、FP16 scale，signed nibble 编码沿用 RTN，没有独立 zero point。新增本地非对称格式见文末；两者均不兼容外部 AutoAWQ checkpoint。
- 以输入通道 `mean(abs(X))^alpha` 搜索 20 个 alpha（0～0.95），用实际 FP16 缩放、量化重建后的融合投影输出 MSE 选择尺度。alpha=0 是原 RTN 候选。
- Q/K/V 与 gate/up 分别合并搜索，保证同一融合投影共用输入尺度。优化目标是每个融合线性层，而非官方某些路径的完整 attention/MLP 输出；不声称逐项复刻官方算法或其论文成绩。
- 对 O、gate/up、down 搜索每输出通道/组的权重裁剪，候选上限为 absmax 的 1.00、0.95、…、0.55。QKV 不裁剪。先用分组输出 MSE 选择边界，再以完整线性输出 MSE 检查是否接受，避免跨组误差相关导致回退。
- 输入倒数尺度另存 FP16 向量。QKV、gate/up 的缩放融合进前级 RMSNorm 输出，down 的缩放融合进 SiLU 乘法输出；O 投影保留线性内核中的缩放。producer 与线性层共享同一尺度 buffer，不增加持久副本。为保持原路径，先舍入原 producer 输出为 FP16，再做 FP32 乘法并舍入 FP16；没有直接修改 gamma、V/up 参数，也没有引入独立缩放 kernel 或完整中间激活张量。计算仍为 W4 存储、FP16 运算，并非 INT4 Tensor Core 运算。

M≤2 保留向量归约，M=3～8 使用 FP16 Tensor Core 分块。未命中下文大 prefill 分派、仍需 inline 缩放且 M≥128 时，使用 N/K tile=32/128、两级流水。非对称 group128 另按形状选择 tile、流水与 warp 数，见文末。输入缩放只在 AWQ 打开，RTN 和浮点路径保持独立。

## 校准数据与产物

仅使用 [calibration.jsonl](../benchmarks/data/calibration.jsonl) 的 32 条训练文本：16 条英文 WikiText、16 条中文 CMRC，无测试答案。每条取前 128 个 tokenizer token，在每个投影输入处均匀抽取最多 16 行，总计最多 512 行；裁剪使用其中均匀分布的最多 64 行。参考模型为独立 HF FP16 eager 原模型，所有层使用浮点 teacher 激活，不宣称使用量化模型逐层传播校准。没有使用评测分数挑选参数。

产物保存在 `artifacts/awq/{qwen3,tinyllama}/`，大文件由 Git 忽略，但留在本机：

- `weights.safetensors`：每层四个融合投影的 packed 权重、分组 scale、输入倒数 scale。
- `calibration.json`：校准文件与 token 哈希、模型身份、源码指纹、策略、逐层候选损失、裁剪接受情况、产物 SHA256 及耗时。

加载时检查原 checkpoint 的权重/tokenizer 元数据身份、产物 SHA256、所有 tensor 名称、形状、dtype、尺度有限且为正，再替换模型线性层。转换后释放浮点线性权重；当前仍先加载完整浮点模型，因此未降低初始浮点加载峰值。

## 使用与复现

```bash
# 同时校准两模型，只使用本机 checkpoint 和固定训练文本
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python scripts/run_awq.py \
  --phase calibration --output /tmp/awq-calibration.json --work-dir /tmp/awq-workers

# 使用相同源码生成的校准产物，重跑 float / rtn4 / awq4 全部质量与性能
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python scripts/run_awq.py \
  --reuse-calibration --output /tmp/awq-evaluation.json --work-dir /tmp/awq-workers
```

```python
from myvllm import LLM, SamplingParams

with LLM(dict(
    model_name_or_path="/home/jyp/huggingface/Qwen3-0.6B",
    dtype="float16",
    weight_quantization="awq",
    weight_group_size=128,
    awq_checkpoint="artifacts/awq/qwen3",
    block_size=32,
    max_model_length=512,
    max_num_sequences=2,
    max_num_batched_tokens=128,
    max_cached_blocks=64,
    enable_chunked_prefill=True,
    max_prefill_chunk_tokens=128,
)) as engine:
    print(engine.generate(["解释激活感知权重量化。"], SamplingParams(temperature=0))["text"])
```

可以单独运行 `scripts/calibrate_awq.py --model MODEL --output DIRECTORY`。完整对照策略固定于 [awq_config.json](../benchmarks/awq_config.json)。其中引擎配置是三方法共享的参数模板，`run_awq.py` 按具体模型与方法覆盖 `weight_quantization` 和 `awq_checkpoint`，不要将模板直接当作单模型 AWQ 加载配置。`run_awq.py` 默认要求复用产物的生成源码与当前源码一致。纯执行优化可用 `--calibration-source SHA256` 显式指定冻结产物的原生成源码，仍检查模型、数据、产物哈希，独立记录当前运行源码；不将旧产物重新标记为当前生成。此次优化沿用原量化产物，以隔离执行优化与校准算法变化。

## 验证边界

算子参考使用相同 packed 权重的独立 PyTorch 重建，再按存储的输入倒数尺度缩放激活；容差沿用 atol=0.002、rtol=0.003。模型参考沿用 6 个 query 末行、相对 L2<0.005、argmax 一致和有限值检查。量化对原模型的质量损失单独评估，不能借此放宽内核阈值。

```bash
uv run python -m unittest discover -s tests -p 'test_awq.py' -v
uv run python -m unittest discover -s tests -p 'test_awq_gpu.py' -v
MINIVLLM_TEST_MODEL=/home/jyp/huggingface/Qwen3-0.6B \
MINIVLLM_AWQ_CHECKPOINT=$PWD/artifacts/awq/qwen3 \
  uv run python -m unittest discover -s tests -p 'test_awq_engine_gpu.py' -v
```

TinyLlama 同样运行，将模型目录与产物目录替换即可。覆盖 eager/Graph、batch=3/4/7/8 padding、prefix、取消回收及 AWQ+KIVI 组合；主质量/性能比较固定浮点 KV。最终质量与性能见[实验报告](../benchmarks/results/README.md)，原始数据、校准摘要与回归证据统一保存为 [awq.json](../benchmarks/results/awq.json)，不覆盖此前 RTN 和 KIVI 实验。


## 执行优化与独立诊断

初版把输入缩放放进每个 GEMM tile，在输出通道间重复读取/转换；prefill 中出现额外 local allocation。当前先将三个单消费者路径的缩放移到 producer epilogue，再为剩余 O 投影调整 tile；保留原 FP16 舍入步骤，不通过修改 gamma 或穿过 SiLU/GQA 改变数值路径。验证范围包括 eager/Graph、动态输入、producer 与旧 inline 路径对照、独立重建权重参考以及模型生命周期。

另保留 16 条独立训练文本于 `benchmarks/data/awq_validation.jsonl`（英文/中文各 8），其来源与选择规则见 `awq_validation_manifest.json`。它与已有校准/评测记录分离，仅用于诊断，不修改固定量化权重。对原校准文本及该 holdout，在第 0/中间/末层的完整 attention、MLP 上比较 RTN/AWQ 浮点重建误差，输入固定为原 HF 模型的 teacher 输入：

```bash
uv run python benchmarks/diagnose_awq.py \
  --model /home/jyp/huggingface/Qwen3-0.6B \
  --artifact artifacts/awq/qwen3 --output /tmp/awq-module-diagnostic.json
```

诊断目标是检查线性层 MSE 与完整模块误差是否一致，不是新的模型质量成绩，也不能根据该诊断宣称所有层或任务改善。独立数据只排除所检查的精确重复/标题重复，不保证没有近似重复或预训练污染。数据重建可用 `uv run --with pyarrow==22.0.0 python scripts/prepare_awq_validation.py`；上游原文件仅保存在 `/tmp`。

AWQ Nsight 捕获使用 `benchmarks/profile_rtn.py --variant awq4 --awq-checkpoint artifacts/awq/qwen3`，其余步骤同 [RTN 采集说明](rtn.md#线性层瓶颈与消融复现)。最终端到端吞吐来自独立无 profiler 进程，不使用 Nsight 控制轮次计算正式加速比。对照、静态资源与原始事件完整性检查统一在实验报告中保留。

## 官方搜索配方与非对称质量对照

新增 `benchmarks/compare_awq_reference.py`：在相同 Transformers eager FP16 后端比较原 checkpoint、当前对称 AWQ 浮点重建、适配上游模块搜索＋现有对称编码、适配上游模块搜索＋官方非对称量化器。两模型各四组完整 128 样本，结果追加到 `benchmarks/results/awq.json.reference_comparison`，参见[结果与方法差异](../benchmarks/results/README.md#awq-参考搜索对照先分离算法质量与执行内核)。

参考源码固定提交并附 MIT 许可证，适配范围、对称分支处理、GQA 的 O 缩放限制及校准行数差异见[参考说明](../benchmarks/reference_awq/README.md)。这是独立离线质量诊断，不改变生产编码或现有校准产物；不支持加载外部非对称 checkpoint，该参考对照阶段未新增非对称执行内核或性能结论；实际部署见文末。

## 本地非对称消融与冻结候选独立评测

`benchmarks/validate_awq_candidates.py` 仅在校准期间替换原本地搜索的权重重建量化器，保留采样、融合投影和裁剪guard。对称控制要求每个投影与原产物逐位一致；非对称候选先保存为独立FP16重建状态，再在旧128条及新增480条上评测。候选含输入倒数尺度buffer，重载时恢复相同输入缩放。此文件不是生产非对称checkpoint。

完整对照、置信区间和复现步骤见[实验报告](../benchmarks/results/README.md#本地非对称消融与新增独立评测)，原始结果统一在 `awq.json.local_asymmetric_validation`。统计脚本 `benchmarks/analyze_awq_candidates.py` 提供文章/上下文/题目级的配对bootstrap及ARC精确McNemar检验，避免将token当作独立样本。

## 可部署的本地非对称 W4A16

`weight_quantization="awq"` 根据 `awq_checkpoint/calibration.json` 的format选择对称或非对称；默认量化仍关闭。非对称产物路径为 `artifacts/awq/qwen3-asymmetric` / `artifacts/awq/tinyllama-asymmetric`，格式 `minivllm-awq-asymmetric-v1`。每投影保存 `qweight`（U4输入通道打包）、`weight_scales`（FP16每输出/输入组）、`weight_zero_points`（U4每组打包）和 `input_scales`（FP16输入倒数）。偶数索引低nibble；每行zero point字节数为ceil(输入组数/2)。

`scripts/export_awq_asymmetric.py` 回放本地校准，逐位核对原冻结候选后导出真实q/scale/zero；不能把已反量化的候选权重再做一次min/max量化来冒充原候选。独立参考位于 `awq_asymmetric_reference.py`，共享 `rtn.py` 的GEMV/GEMM通过编译期分支选择 q-8 或 q-zero；计算仍是FP16，保留producer缩放的舍入步骤。不保留逐层或整模型的浮点权重副本；大 prefill 的有界共享区见下节，启动仍先加载原FP16模型。

非对称 group128 的进一步执行优化仅调整 GEMM 分派：小 M 的 O 投影及部分小 N/K 投影使用 BN16；大 M 的大 N 投影使用 BN64/BK128；长 K 下投影采用两级流水。其余形状保留原配置，M≤2 GEMV 不变。按实际耗时选择配置，不将寄存器或静态 spill 数单独最小化。未采用显式零点广播或 uint32 合并元数据候选，量化格式和常驻权重大小不变。

测试覆盖非对称数值、Graph动态buffer、原对称/RTN兼容及两模型生命周期；当前执行优化、质量、内存、同轮性能与原冻结候选差异见[部署报告](../benchmarks/results/README.md)。新增格式不代表TinyLlama中文条件答案质量回退已修复，选择配置应结合目标任务。


## 新模型的固定配方迁移测试

新增 `scripts/run_awq_model.py`，用于将同一校准配方迁移到新的本地 checkpoint。它分别重新校准对称和非对称 AWQ，再做算子/整模型回归、四种固定性能负载和三方法完整独立480样本评测。每个子进程独立记录执行源码、原模型和产物身份；两种量化的校准token历史必须相同。输出完整实验JSON，过程文件放在指定work-dir。本次1.7B的长期证据合并到[实验报告](../benchmarks/results/README.md)，不覆盖旧模型数据。

```bash
.venv/bin/python scripts/run_awq_model.py \
  --model artifacts/models/Qwen3-1.7B \
  --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
  --name qwen3-1.7b \
  --work-dir /tmp/minivllm-qwen17-repro \
  --output /tmp/minivllm-qwen17-repro/experiment.json
```

前提是将官方 `Qwen/Qwen3-1.7B` 上述固定版本下载到该目录，并保留 Hugging Face 下载revision记录。可通过 `huggingface_hub.snapshot_download` 的 `revision` 和 `local_dir` 指定；原始模型由Git忽略。无需从0.6B/TinyLlama复制任何学习到的参数。

单独导出新非对称产物可用 `scripts/calibrate_awq.py --model MODEL --output DIRECTORY --asymmetric`。搜索、两层裁剪guard和最终打包必须使用同一个量化器，导出逐投影核对重建一致性；不带该选项仍使用原对称配方。旧 `export_awq_asymmetric.py` 保留用于回放并核对原有冻结候选，两种入口的来源各自记录。


## 1.7B 执行优化：有界 prefill 工作区与选择性 split-K

Nsight Systems 的真实批处理时间线显示：每请求 chunk128 在 batch4/8 时，线性层实际 M 是512/1024。不能用 M128 的单算子结果代表这些负载。原融合GEMM会按M方向的tile重复读取并解包同一权重；在大M上，临时展开一次、复用成熟FP16 GEMM可抵消额外读写。小M仍需要保留融合路径，避免反量化整块权重的开销。当前 group128、N/K均至少2048的AWQ投影采用以下分派：

- M≥512，且该投影FP16权重可放入工作区时，Triton反量化一次当前投影，随后调用PyTorch/CUDA FP16 GEMM。输入inline缩放保持FP32乘法→FP16的原舍入步骤。
- M=3～8、N≤4096时，对称格式仅O投影、非对称格式仅QKV投影采用4路split-K，FP32部分和由独立内核归约，bias仅加一次。
- 其余形状继续使用原融合GEMV/GEMM；RTN没有分配该工作区，沿用原路径。

模型只注册一个不写入checkpoint的共享buffer，各层引用同一存储，容量取最大合格投影和48 MiB中的较小值。1.7B为48 MiB；不按层缓存反量化结果，也不改变INT4/scale/zero编码。工作区依赖引擎单stream的有序执行，不支持多stream并行写入同一个模型工作区。`memory_profile.weight_workspace_bytes`单独记录容量，`model_weight_bytes`仍只统计权重；计算实际模型常驻成本应加上工作区。KV自动预算读取分配后的实际GPU空闲量，不应再次扣减工作区。启动仍先加载FP16，加载峰值没有因此下降。

覆盖分派边界、奇数尾部、非连续行、bias、inline缩放、工作区不足回退、Graph动态输入/参数以及两个投影共享缓冲区。整模型另做M512/1024的同权重浮点重建参考；常规独立480样本评测保留chunk128，并额外在core128样本上以chunk512前后对照，显式覆盖新的大M路径。更广的split-K曾超过原0.005固定历史相对L2预算，最终按投影角色收窄分派，没有放宽容差。性能、质量与已拒绝候选统一记录在[实验报告](../benchmarks/results/README.md)。
