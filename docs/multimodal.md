# Qwen3-VL 单图请求适配：步骤1–7

多模态 API、配置、样例与结果独立于文本实验。目标 checkpoint 为官方
`Qwen/Qwen3-VL-2B-Instruct`，固定 revision
`89644892e4d85e24eaac8bacfd4f463576704203`。

## 执行边界

```mermaid
flowchart LR
  I[本地图片与问题] --> P[Transformers processor]
  P --> V[Transformers 视觉编码器与 merger]
  V --> E[图像 embedding 与 DeepStack 特征]
  E --> T[自有 Qwen3-VL 文本解码器与 Interleaved-MRoPE]
  T --> K[Triton Attention 与 Paged KV]
  K --> G[动态批大小 CUDA Graph decode]
  G --> O[文本输出]
```

视觉编码器复用 Transformers；文本前向、DeepStack 注入、Interleaved-MRoPE、分页
注意力、KV 生命周期及 decode Graph 由本项目执行。没有用完整 HF `generate()`
代替原生引擎；完整 HF 模型只用于独立参考。

步骤1–4的固定基线限定：单张图片（或纯文本）、单个活跃请求、单 GPU、FP16 权重与 KV、
贪心解码、完整 prefill、最大图片面积448×448。默认上下文1024 token，图片展开后的
token 也计入预算。图片按比例处理，最大面积并不意味着固定长宽。

步骤5–6新增多请求批处理、chunked prefill和视觉特征LRU，详见下文；默认仍为单请求、完整prefill、缓存关闭。
步骤7新增文本解码器AWQ与分页KIVI 2/4bit，视觉与融合模块保留浮点，详见文末。
当前不支持视频、音频、单请求多图、文本前缀缓存、RTN或多卡；未知选项不会静默忽略。
文本入口 `myvllm.LLM` 保持独立。

## 安装与模型

```bash
uv sync --locked --extra multimodal
```

依赖与本轮参考环境为 Torch 2.9.1、Transformers 4.57.3、TorchVision 0.24.1；其他
精确版本记录在锁文件与结果元数据中。

下载到Git忽略的本地模型目录：

```python
from huggingface_hub import snapshot_download

snapshot_download(
    "Qwen/Qwen3-VL-2B-Instruct",
    revision="89644892e4d85e24eaac8bacfd4f463576704203",
    local_dir="artifacts/models/Qwen3-VL-2B-Instruct",
    allow_patterns=["*.json", "*.safetensors", "*.txt"],
)
```

本轮下载的主权重SHA256为
`7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0`，
校验记录保存在独立多模态结果JSON内。

## 使用

```python
from myvllm import SamplingParams
from myvllm.multimodal import MultimodalLLM, MultimodalRequest

with MultimodalLLM("artifacts/models/Qwen3-VL-2B-Instruct") as engine:
    result = engine.generate(
        MultimodalRequest(
            text="What color is the circle?",
            image="benchmarks/multimodal/data/chart.png",
        ),
        SamplingParams(temperature=0, max_tokens=32),
    )
    print(result["text"])
    print(result["metrics"])
```

图片可以是本地路径或 PIL RGB 图像，省略 `image` 即为该VL模型的纯文本输入；这与
旧文本模型的 checkpoint 和评测不是同一基线。用 `enforce_eager=True` 关闭 decode Graph。

可通过 `add_request()`、`step()`、`cancel(request_id)` 执行和取消单个请求。
结束、EOS、stop token、上下文上限与取消都会释放分页引用；新请求会重新计算视觉
特征及位置偏移。`close()` 可重复调用，退出上下文会释放模型、Graph和KV。

## 位置、融合与内存

- KV物理索引保持0、1、2……；MRoPE的时间/高/宽位置独立计算，不能用视觉位置当KV槽位。
- 图像网格的高度/宽度经spatial merge后决定视觉token数；后续文本位置从三轴最大值继续。
- decode三轴位置为物理token索引加本请求的rope delta，Graph每步更新三轴输入缓冲。
- DeepStack特征在前几个解码层的完整残差相加后注入，保留FP16加法舍入边界。
- 模型权重流式加载并映射融合QKV/GateUp，缺少分片、未知权重或未初始化参数直接报错。
- KV容量显式限制为上下文所需页数，不填满显存；额外预留512 MiB瞬时激活预算和Graph余量。
  初次使用还会加载/编译CUDA内核，因此冷启动时间与预热后时间分别解释。

## 复现与结果

固定协议：[config.json](../benchmarks/multimodal/config.json)。工程样例含横图、竖图、
图形/文字图片及纯文本，全部本地合成，输入文件SHA固定。

```bash
.venv/bin/python benchmarks/multimodal/run.py --mode reference --work-dir /tmp/minivllm-vlm-repro
.venv/bin/python benchmarks/multimodal/run.py --mode eager --work-dir /tmp/minivllm-vlm-repro
.venv/bin/python benchmarks/multimodal/run.py --mode graph --work-dir /tmp/minivllm-vlm-repro

MINIVLLM_VLM_MODEL=artifacts/models/Qwen3-VL-2B-Instruct \
  .venv/bin/python -m unittest discover -s tests -p 'test_multimodal*.py' -v
```

三种模式顺序执行，避免8GB卡同时容纳两份模型。参考视觉后端为SDPA、参考文本后端为
HF SDPA；原生使用同一视觉组件和自有文本路径。逐项验证processor输入、视觉特征、
DeepStack、位置、选定层hidden states、固定历史logits及32-token贪心输出。

`relative_l2_budget=0.005` 在正式测量前固定；视觉特征和位置另要求严格一致。
合成图片不能证明通用VQA/OCR能力，本阶段未测AWQ质量、视觉基准准确率或生产吞吐。

结果单独保存在[多模态报告](../benchmarks/multimodal/results/README.md)，不覆盖
[文本模型报告](../benchmarks/results/README.md)。

### 浮点后端诊断

首轮v1使用HF eager文本参考，横图首步logits相对L2为0.00802，未通过0.005预算。
逐投影/归一化/注意力消融表明：全部使用HF eager的算子舍入路径时，28层prefill
与eager参考逐位一致；同一权重的HF SDPA与HF eager首步自身相差0.00605。
因此v2固定以HF SDPA为生产参考，预算仍为0.005，旧eager诊断独立保留。
这不宣称与任意浮点后端逐行一致，原eager门槛也不会被标为通过。


## 步骤5–6：多请求、分块与视觉缓存

```python
from myvllm import SamplingParams
from myvllm.multimodal import MultimodalLLM, MultimodalRequest

with MultimodalLLM(
    "artifacts/models/Qwen3-VL-2B-Instruct",
    max_model_length=256,
    max_num_sequences=4,
    max_pending_requests=16,
    enable_chunked_prefill=True,
    max_num_batched_tokens=31,
    max_prefill_chunk_tokens=17,
    vision_cache_bytes=16 * 1024**2,
    vision_cache_entries=8,
) as engine:
    requests = [
        MultimodalRequest("What color is the circle?", "benchmarks/multimodal/data/chart.png"),
        MultimodalRequest("Read the text.", "benchmarks/multimodal/data/wide.png"),
        MultimodalRequest("Reply hello."),
    ]
    results = engine.generate_batch(
        requests, SamplingParams(temperature=0, max_tokens=32)
    )
    print([result["text"] for result in results])
    print(engine.cache_stats())
```

每个请求仍只含一张图片；可混合不同图片尺寸和纯文本。`max_num_sequences`支持1–8，
本轮固定测试4；它限制正在运行的请求数。默认KV页数按每个活跃请求的完整上下文预算
相加；可显式设置`max_cached_blocks`减少容量，但至少容纳一条完整请求。低容量下沿用
原调度器的重算抢占，图像特征保留到请求结束/取消，以便重建正确KV。

`add_request()`提交；`step_batch()`返回本步的事件列表，可在步边界继续提交或取消。
中间prefill块的`token_id=None`，不采样、不增加输出token。`pop_result(id)`取得并移除
已结束或已取消的结果。`max_pending_requests`同时限制等待、运行和未取走结果；未取走
的取消结果也计入上限。`generate_batch()`按输入顺序返回结果；某个输入无效时清理本次
已经提交的请求。`generate()`/`generate_batch()`要求没有其他正在执行的请求。
`step()`在默认单请求模式保留原来的单事件返回值，多请求配置返回列表。

这是单线程、显式驱动的连续批处理，没有后台服务线程或HTTP接口。图片预处理在提交时
完成；多请求模式把视觉编码延后到首次调度，取消尚未调度的请求不会计算视觉特征。
视觉编码仍串行执行并同步，会影响同一步的decode延迟；没有实现异步视觉流水线。

### 分块正确性

三轴位置、rope delta和特征由请求ID分别管理。chunk以物理token区间切片；图片token
可以在任意位置跨块，每个query仅接收当前区间的视觉embedding和DeepStack。
混合批次中的decode行没有DeepStack，LM Head只处理已完成prefill的请求。
被抢占的请求从保留的图像特征和完整token历史重算，包含已经生成的文本位置。

纯decode按1/2/4/8及配置上限捕获Graph；回放前重置所有padding槽位、长度和三轴位置，
不让上一个较大batch的车道写入当前请求KV。混合与prefill批次使用eager分页注意力。

### 缓存身份、容量与生命周期

- 缓存键包含处理后pixel tensor的内容、形状、dtype和图像网格，并带有当前引擎的模型/
  视觉后端/精度/图片预算命名空间。缓存不跨引擎共享；模型权重在引擎存活期间保持不变。
- 同图不同问题可复用image embedding和三个DeepStack特征；每个请求的文本embedding、
  位置、rope delta和KV仍单独计算。同路径文件发生变化会重新处理像素并生成不同键。
- `vision_cache_bytes=0`关闭；最大允许256 MiB。缓存同时受字节数和条目数限制，按LRU
  淘汰，过大单条绕过缓存。保存拥有独立存储的tensor副本，避免视图暗中保留更大的中间张量。
- 活跃请求可持有已被淘汰/清空的特征引用，保证继续执行正确。因此`cache_stats()["bytes"]`
  只表示LRU持有的特征，并非所有活跃请求的总显存。请求负载由运行/入队上限约束，完成、
  取消和close后释放；完成结果只保留CPU数据。`clear_vision_cache()`不会取消活跃请求。
- 缓存命中仍执行processor和内容哈希。没有缓存原始文件读取、processor结果或文本KV。

### 独立评测

[batch_config.json](../benchmarks/multimodal/batch_config.json)固定五组对照：逐请求完整
prefill、多请求完整prefill、多请求分块无缓存、分块冷缓存和分块热缓存。读取步骤1–4
留存的HF SDPA参考张量，重新验证45行固定历史logits、每个块的位置/DeepStack切片及
32-token输出，阈值仍为0.005。热缓存仅代表重复图片流量，不能外推唯一图片流量。

从项目根目录，每组单独进程顺序执行，例如：

```bash
.venv/bin/python -m benchmarks.multimodal.run_batch \
  --variant batch_chunk_warm_cache --output /tmp/vlm-warm.json
MINIVLLM_VLM_MODEL=artifacts/models/Qwen3-VL-2B-Instruct \
  .venv/bin/python -m unittest discover -s tests -p 'test_multimodal*.py' -v
```

参考张量目录为`artifacts/multimodal/qwen3-vl-2b/`，其身份记录在步骤1–4的
`baseline.json`。全新环境先按前文生成HF reference，运行扩展评测时追加
`--reference-dir /tmp/minivllm-vlm-repro`，即可使用新参考及其实际哈希，无需编辑旧报告。
步骤5–6的原始测量与限制见
[独立扩展报告](../benchmarks/multimodal/results/batching.md)。

性能脚本在整轮计时开始前重置显存峰值，运行时不再按每张图片重置，以免丢失早前混合批次的峰值。
`vision_peak_allocated_bytes`记录到视觉结束时的累计水位，并非视觉阶段单独增加的显存。

批处理对照保留逐行0.005的严格浮点门槛，并单独报告它与位置/特征、argmax、自由生成和生命周期
验证的结果。SiLU等路径消融未稳定解决所有配置的门槛问题，最终保留原共享算子；不得用功能
测试通过代替严格logits对齐。数值诊断和未通过项见扩展报告。

## 步骤7：真实图像 AWQ、KIVI 与 profiler 优化

量化选项仅作用于原生文本解码器。`weight_quantization="awq"`量化28层的112个
QKV/O/GateUp/Down投影，group128、对称W4A16；embedding、LM head、归一化、
整个视觉编码器、最终merger与三个DeepStack merger仍为FP16。加载时验证模型身份、
权重artifact哈希、真实图片校准范围、校准JSONL及实际图片哈希；不能直接加载文本模型的
AWQ参数。参数需在本模型的图文输入上重新校准。

```bash
.venv/bin/python -m benchmarks.multimodal.prepare_real_data
.venv/bin/python -m benchmarks.multimodal.calibrate_awq
.venv/bin/python -m benchmarks.multimodal.run_quantization \
  --variant awq_kivi4 --output /tmp/vlm-awq-kivi4.json
```

校准使用独立HF FP16 SDPA的真实图文激活，含参考回答；每条最多采样16行，其中图文
样本显式覆盖8个图像位置。20点通道缩放、10点group裁剪，QKV不裁剪，保留identity和
全收集行MSE退化保护。默认artifact为`artifacts/awq/qwen3-vl-2b/`，不会覆盖文本artifact。
固定数据集的来源、去重、划分、哈希与指标局限见[数据说明](../benchmarks/multimodal/data_real/README.md)。

```python
with MultimodalLLM(
    "artifacts/models/Qwen3-VL-2B-Instruct",
    weight_quantization="awq",
    awq_checkpoint="artifacts/awq/qwen3-vl-2b",
    kv_cache_quantization="kivi",
    kv_cache_bits=4,
    kv_cache_group_size=32,
    kv_cache_residual_tokens=64,
    block_size=32,
    max_model_length=512,
    max_num_sequences=2,
    max_cached_blocks=32,
    enable_chunked_prefill=True,
    max_prefill_chunk_tokens=128,
    max_num_batched_tokens=256,
) as engine:
    result = engine.generate(
        MultimodalRequest("Describe this image.", "example.jpg"),
        SamplingParams(temperature=0, max_tokens=32),
    )
```

KIVI复用分页2/4bit实现：K沿token维度分组，V沿通道分组，group32、FP16仿射参数；
最近64token及当前未满页保留有界浮点暂存。历史页直接压缩，注意力按需读取packed数据，
不保留完整浮点KV影子。调度器将未被本轮调度的运行/等待请求页也纳入保护，避免混合
prefill/decode、取消和抢占重算时覆盖邻居暂存页。默认不启用任何量化。

视觉patch embedding的优化保留原Conv3d参数和GEMV舍入路径，通过一次广播初始化偏置，
消除慢速Conv3d逐patch、逐通道的设备标量复制。视觉和融合模块仍为浮点。
复现优化前路径可在实验脚本中指定`--patch-backend conv3d`；默认`gemv`。
普通GEMM替代方案未通过原数值检查，已弃用，具体诊断保留在第七步报告。

GPU回归：

```bash
MINIVLLM_VLM_MODEL=artifacts/models/Qwen3-VL-2B-Instruct \
MINIVLLM_VLM_AWQ=artifacts/awq/qwen3-vl-2b \
  .venv/bin/python -m unittest discover -s tests -p 'test_multimodal*.py' -v
```

本机实际使用`/opt/nvidia/nsight-systems/2026.5.1/target-linux-x64/nsys`。
以下`nsys`应指向该版本，两个backend分别采集，trace路径可自行替换：

```bash
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
  --force-overwrite=true -o /tmp/vlm-profile \
  .venv/bin/python -m benchmarks.multimodal.profile_quantization \
  --variant awq_kivi4 --patch-backend gemv --output /tmp/vlm-profile-record.json
nsys export --type=sqlite --output=/tmp/vlm-profile.sqlite /tmp/vlm-profile.nsys-rep
.venv/bin/python -m benchmarks.multimodal.profile_quantization \
  --sqlite /tmp/vlm-profile.sqlite --output /tmp/vlm-profile-summary.json
```

Profiler按processor、视觉与传输、prefill、decode标注，GPU百分比按事件耗时之和计算。
阶段末同步帮助归因，但会扰动流水和耗时；性能结论使用独立未插桩的重复测量。
当前上下文和KV容量固定，不按量化后空闲显存扩容，才能直接比较内存与吞吐。
完整质量、数值验证、内存拆分、优化前后测量及取舍见
[第七步报告](../benchmarks/multimodal/results/quantization.md)。


### 扩展问答评测与校准

当前固定评测为VQAv2、TextVQA各200题，均直接调用版本固定的官方评分；COCO描述和
ARC-Easy保留各4题作为冒烟检查。校准为64张真实图片（COCO/TextVQA train各32张）
加4条文本。问答两任务各200个不同图片ID，校准与评测按图片ID和像素哈希去重。

官方代码及许可证保存在`benchmarks/multimodal/official`，VQA只做Python3 print兼容，
不改变原来的归一化条件；TextVQA使用MMF原版处理器。最终报告区分官方子集准确率和
描述/纯文本的辅助指标，不再使用旧的共识代理分数。

运行扩展后的固定评测：

```bash
.venv/bin/python -m benchmarks.multimodal.run_quantization \
  --variant float --output /tmp/vlm-float.json
.venv/bin/python -m benchmarks.multimodal.run_quantization \
  --variant awq --output /tmp/vlm-awq.json
.venv/bin/python -m benchmarks.multimodal.summarize_quantization \
  --reference /tmp/vlm-float.json --candidate /tmp/vlm-awq.json \
  --output /tmp/vlm-paired-comparison.json
```

其余variant为`kivi4`、`awq_kivi4`、`awq_kivi2`。每次一个进程、顺序占用GPU。
默认仅保存紧凑的逐题NLL和输出，避免为400道问答保存大量全词表logits；确需诊断时
增加`--save-logits`。算子正确性测试仍显式捕获logits，与独立反量化参考比较。
辅助NLL在GPU上按FP32计算，避免逐token传输全词表至CPU。

校准使用独立浮点HF视觉/文本模型，视觉patch采用已验证等价的GEMV路径加速；每张校准图
额外比较前4个patch与原HF Conv3d逐位一致，未通过即中止。其余视觉模块、融合及校准解码器
仍为FP16，量化参数全部重新生成。最终推理只量化原生文本投影，范围不变。

配对比较按同一图片ID对齐，使用固定seed的10000次bootstrap给出分数差区间和逐题
改善/退化数。这是当前固定窗口抽样子集上的描述性不确定性，不是完整数据集总体置信保证，
区间包含0也不能证明质量等效。最新结果直接覆盖原来的小子集量化报告，视觉慢路径优化
的历史证据单独标明当时的校准/评测范围。

### 阶段延迟诊断与 MRoPE 优化

阶段诊断和性能测量分开执行：普通性能测量默认预热2次、重复7次；另用一轮同步插桩
分解processor、视觉patch、其余视觉编码、视觉传输/融合、prefill、decode及输入打包。
嵌套阶段使用exclusive耗时避免重复相加。视觉传输/融合阶段还包含几何计算等主机工作，
实际GPU拷贝耗时通过Nsight事件单独汇总，不能把整个阶段都算成数据传输。

```bash
.venv/bin/python -m benchmarks.multimodal.benchmark_latency \
  --variant awq --output /tmp/vlm-latency.json
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
  --force-overwrite=true -o /tmp/vlm-latency \
  .venv/bin/python -m benchmarks.multimodal.benchmark_latency \
  --variant awq --capture --repeats 1 --output /tmp/vlm-latency-profile.json
nsys export --type sqlite --force-overwrite=true \
  -o /tmp/vlm-latency.sqlite /tmp/vlm-latency.nsys-rep
.venv/bin/python -m benchmarks.multimodal.profile_quantization \
  --sqlite /tmp/vlm-latency.sqlite --output /tmp/vlm-latency-gpu.json
.venv/bin/python -m benchmarks.multimodal.verify_latency_quality \
  --variant awq --output /tmp/vlm-latency-quality.json
```

语言解码器现在每次forward只生成一份共享MRoPE系数，并以单个Triton kernel执行Q/K旋转。
显式保留FP16乘法舍入边界且关闭乘加融合；共享表是forward内局部变量，不跨请求缓存。
CPU/其他dtype保留原算式；视觉编码器、量化参数和原文本模型路径不变。
最新分阶段实测与输出一致性检查统一保存在原[量化报告](../benchmarks/multimodal/results/quantization.md)
的延迟优化部分，不另建平行报告。

报告JSON还内嵌了旧decoder源码与同进程ABBA对照脚本；在本机复现该历史对照时，先恢复
它们（只写`/tmp`，无需回退当前实现），再执行：

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
p = json.loads(Path("benchmarks/multimodal/results/quantization.json").read_text())["latency_optimization"]
work = Path("/tmp/minivllm-vlm-latency")
work.mkdir(exist_ok=True)
(work / "model-before.py").write_text(p["paired_runtime"]["legacy_source"])
(work / "paired_runtime.py").write_text(p["paired_runtime_source"])
PY
.venv/bin/python /tmp/minivllm-vlm-latency/paired_runtime.py
```

ABBA脚本同时驻留两套Graph，仅用于相同权重下的时间对照，不能比较其显存与单套Graph正式测量。

### W4 prefill 与全部固定数据评测

旧融合/分派实验默认`awq_prefill_optimized=False`。该轮全部408条同引擎ABBA仅约+0.35%，
长上下文结果有正有负，Nsight整体持平；未建立稳定加速证据，候选不默认采纳。
评测命令显式选择backend，不受此默认值影响。

`awq_prefill_optimized=True`启用Qwen3-VL-2B的注意力输出缩放融合：在原FP16输出
舍入后直接乘O投影的AWQ inverse，线性层消费已缩放输入，避免重复通道缩放。
浮点KV与KIVI的prefill、decode和split归约出口均覆盖，inverse复用原buffer。
匹配的对称group128形状还启用Down投影129行反量化切换及128行QKV窄N tile；
融合后的O投影保持512行切换，GateUp保持原路径。公共文本默认没有注意力输出缩放，
线性VL开关也默认关闭。`awq_prefill_optimized=False`对照原VL分派，无需重新量化。

早期仅按GPU Graph微基准把O切换点降至128行的方案，完整负载未获得稳定收益；
其反量化/缩放/GEMM额外调用增大了eager发射开销，作为未采纳消融记录。

```bash
.venv/bin/python -m benchmarks.multimodal.benchmark_prefill_linear \
  --output /tmp/vl-w4-linear.json
.venv/bin/python -m benchmarks.multimodal.evaluate_prefill \
  --variant awq --backend legacy --patch-backend gemv --legacy-inputs \
  --output /tmp/vl-w4-before.json
.venv/bin/python -m benchmarks.multimodal.evaluate_prefill \
  --variant awq --backend optimized --patch-backend gemv --legacy-inputs \
  --output /tmp/vl-w4-after.json
```

独立矩阵微基准显式传入input scales，记录的是未与attention融合的算子消融；
最终融合收益以完整evaluate_prefill结果与同进程交替测试为准。

variant还包括`float`、`awq_cal12`、`kivi4`、`awq_kivi4`、`awq_kivi2`。
质量与NLL遍历当前全部408条；VQA/TextVQA各200题，COCO/ARC各4题仍为冒烟检查，
这个范围是已保留的固定子集，不是上游数据集全量。质量使用单请求、正常EOS上限；
性能对每个任务全部样本分成四请求批次，固定每请求16token，先完整预热一遍，再完整测量一遍。
TTFT的P95仅描述固定子集内的输入/入队差异，不能解释为在线服务SLA。

另以显式无关文本填充构造约1K/1.5K token上下文，测试纯文本/图文、batch1/4，
每组预热一次、固定32token输出并测量三次。填充压力负载不计入官方质量分数。
所有配置固定2048上下文上限、256页×32token的KV池、chunk128、每轮budget512，
关闭视觉缓存；不能将其显存或吞吐直接与先前512上限/双图负载混合比较。

`--profile-only`使用四类代表输入与长图文batch1/4作为单独Nsight诊断负载；全408条的
普通性能不插入阶段包装。正式测试串行占用GPU。最新结果仍写入同一份量化报告。

全子集同引擎ABBA的脚本随当前量化JSON保存为源码快照，包含两组独立decode Graph、
各自预热和旧/新/新/旧顺序。可以提取后复跑；该进程的双Graph显存不作生产显存比较：

```bash
python3 - <<'PY'
import json
from pathlib import Path
report = json.loads(Path("benchmarks/multimodal/results/quantization.json").read_text())
work = Path("/tmp/vl-w4-paired")
work.mkdir(exist_ok=True)
source = report["w4_prefill_optimization"]["helper_sources"]["paired_v2.py"]
source = source.replace("/home/jyp/projects/MinivLLM", str(Path.cwd()))
source = source.replace("/tmp/minivllm-w4-prefill/v2-runs/paired-full.json", str(work / "paired.json"))
source = source.replace("awq_prefill_optimized=False)", "awq_prefill_optimized=False, vision_patch_backend='gemv', optimize_inputs=False)")
(work / "paired.py").write_text(source)
PY
.venv/bin/python /tmp/vl-w4-paired/paired.py
```

### Patch GEMM、调度与输入路径（2026-10-18）

当前默认`vision_patch_backend="gemm"`、`optimize_inputs=True`。
视觉权重与输出接口仍为FP16，patch矩阵乘加临时采用FP32，以减小FP16 GEMM相对原GEMV的
舍入偏差；没有常驻FP32权重副本。本轮验证的float32 matmul精度模式为`highest`。
新GEMM不满足旧视觉逐位一致合同，部分视觉特征也超过探索性的0.005阈值，失败记录保留。
独立HF固定历史logits仍使用0.005门槛与argmax检查，再结合全部固定集官方质量判断取舍。
历史`run.py`、`run_batch.py`显式选择GEMV/旧输入，保持其原参考协议；当前GEMM回归入口为
`test_multimodal_pipeline_gpu.py`。

输入清理包括：SDPA网格保留CPU以避免逐层标量D2H同步；复用入队时验证的MRoPE几何；
prompt embedding直接从payload填充，仅重算生成token；复用带拷贝事件保护的pinned/device
输入槽位。采样`.tolist()`已有完成屏障时移除重复同步，中间prefill chunk仍同步，
`prepare()`阶段计时的同步保留。CPU/GPU网格输出与输入路径开关分别检查逐元素一致。
缓冲复用遵循引擎单流顺序，退出时等待拷贝并释放。

扫描六组`chunk={128,256,512}`、`budget={512,1024}`，均遍历全部408条并测试八组长上下文。
同引擎复核发现256/512降低TTFT却增加TPOT，因此保留均衡评测配置128/512；它不是所有
请求形状的最优值。原W4 prefill实验仍默认关闭，`--backend legacy`在下列命令中只表示
W4线性分派，不表示关闭新的视觉/输入优化。

```bash
.venv/bin/python -m benchmarks.multimodal.benchmark_pipeline \
  --mode patch --output /tmp/vl-patch.json
.venv/bin/python -m benchmarks.multimodal.benchmark_pipeline \
  --mode sweep --output /tmp/vl-sweep.json
.venv/bin/python -m benchmarks.multimodal.benchmark_pipeline \
  --mode abba --chunk 128 --budget 512 --output /tmp/vl-pipeline-abba.json
.venv/bin/python -m benchmarks.multimodal.benchmark_pipeline \
  --mode quality-batch --chunk 128 --budget 512 --output /tmp/vl-pipeline-batch-quality.json
.venv/bin/python -m benchmarks.multimodal.evaluate_prefill \
  --variant awq --backend legacy --patch-backend gemm --chunk 128 --budget 512 \
  --output /tmp/vl-pipeline-awq.json
```

最后一条对`float/awq_cal12/awq/kivi4/awq_kivi4/awq_kivi2`分别运行，即当前六套完整质量、NLL、
全部固定样本性能与长上下文协议。加`--patch-backend gemv --legacy-inputs`可运行原输入/视觉
控制路径。各模式初始化后会按实验阶段显式切换配置，初始分配参数与实际阶段参数分别记录。

Profiler入口为`benchmark_pipeline --mode profile --setting baseline|all`，使用相同代表输入与
长上下文；完整408条性能不插入阶段包装。原始结果、逐题输出、源码、失败消融与复现辅助
脚本统一索引于[当前量化报告](../benchmarks/multimodal/results/quantization.md)及其JSON。
历史完整报告压缩保存到`artifacts/experiments/vl-pipeline/before.json.gz`，路径和SHA同时记录，
不再新增并列Markdown结果报告。

本轮还观测到笔记本GPU的功率上限由约80W降至55W；未修改硬件设置。报告将两段功率
条件分开，六套当前性能均在后续观测期重新独立预热/测量，并另做同引擎新旧ABBA。
完整硬件快照、连续功率/温度/频率采样及performance-only辅助脚本保存在量化JSON，
避免把功率变化解释为量化或校准的速度收益。KIVI2出现的质量回退单独列出，并通过
全408条batch4输入路径隔离检查；它仍作为实验配置，旧GEMV可显式选择。

### W4 权重布局实验（2026-10-18）

`awq_weight_layout`为显式运行时实验开关，默认`"row"`。候选`"n8k128"`、`"n32k128"`
把packed bytes按输出通道和128个输入通道分块；`"n32"`在32个输出通道间交错输入字节。
这些是存储排列，既不重新量化，也不改变FP16 scales、AWQ inverse或非对称zero point。
AWQ artifact仍使用原格式并核验SHA，加载后、CUDA Graph捕获前逐层替换packed buffer；
保留一份W4权重，不建立常驻FP16权重副本。运行时blocked buffer不能当作原格式checkpoint
导出；重新启动仍从canonical artifact加载。视觉编码器和融合模块不变。

GEMV、融合GEMM、split-K与共享workspace反量化均按同一布局读取；分块布局的反量化
采用8×128读取tile，并按原输出顺序写回workspace。格式标记不匹配会导致错误结果，
因此只通过构造参数选择，不允许引擎初始化后直接修改字符串或重新排列已捕获的buffer。

```bash
.venv/bin/python -m benchmarks.multimodal.benchmark_w4_layout \
  --output /tmp/vl-w4-layout-screen.json
.venv/bin/python -m benchmarks.multimodal.benchmark_w4_layout \
  --layouts row n8k128 --rounds 4 --output /tmp/vl-w4-layout-confirm.json
.venv/bin/python -m benchmarks.multimodal.benchmark_w4_layout_engine \
  --layout n8k128 --variant awq --output /tmp/vl-w4-layout-paired.json
.venv/bin/python -m benchmarks.multimodal.evaluate_prefill \
  --variant awq --backend legacy --weight-layout n8k128 \
  --output /tmp/vl-w4-layout-full.json
```

最后一条改为`--weight-layout row`运行独立原版对照；两者覆盖全部保留408条的batch1质量、
参考答案NLL、batch4固定输出性能和八组压力输入。paired脚本在同一引擎中保留两套packed权重和独立捕获的Graph，
共享视觉模块、KV池、inverse scales和workspace，先各完整预热，再按row/new/new/row测量，
另外检查全部408条batch4正常EOS输出是否逐题一致；其双权重测试显存不作为部署显存。启动重排时间不计入稳态吞吐，单引擎
显存和启动重排时间分别记录；重排时间不含checkpoint加载、首次JIT和Graph捕获。最新采用结论及失败/回退形状见同一份量化报告。

### 独立 W4 算子流水线实验

新的`awq_prefill_kernel="pipeline"`只调整对称group128、row布局、输入scale已在生产者融合的
Qwen3-VL-2B MLP：GateUp M128–511使用双阶段流水线，Down M64–128组合BN32与双阶段，
Down从M129开始在已有workspace内逐次反量化后调用FP16 GEMM。没有新增常驻浮点权重。
该开关与旧的`awq_prefill_optimized`独立；完整复现旧策略应显式设置
`awq_prefill_kernel="legacy", awq_prefill_optimized=False`。

诊断、失败的反量化消融、普通计时、NCU资源指标及完整408例的batch1/batch4质量和端到端
验收集中在[独立算子记录](../benchmarks/operators/results/w4_prefill.md)，保留原模型量化报告。
复现入口见[算子项目说明](../benchmarks/operators/README.md)。算子延迟收益与模型吞吐分开报告，
GPU未锁频；不将缓存热的单层指标外推为完整模型的DRAM行为。

### 混合图文、请求长度与量化矩阵

[混合请求量化报告](../benchmarks/multimodal/results/mixed_quantization.md)单独对照FP16、AWQ、KIVI4及组合。
覆盖batch1/2/4/8、自然长度和约512/1024/1536输入token，以及同批长短混合；
性能单元含6条真实图文请求和2条纯文本请求，混合组另外测试16/64输出token。
质量包括全部408条原始样本的batch8生成，以及24条固定压力子集的长度/批大小矩阵，使用正常EOS和官方VQA/OCR评分。

```bash
.venv/bin/python -m benchmarks.multimodal.evaluate_mixed_quantization \
  --variant awq --output /tmp/vl-mixed-awq.json
```

`--variant`可选`float/awq/kivi4/awq_kivi4`。本协议统一实际448个KV块、图容量8、chunk128、
每步512token预算，关闭视觉缓存，MLP策略保持legacy；GPU预算上限设为95%，并断言分配未被缩减及全程零抢占。
`max_cached_blocks`只是容量上限，不能仅凭请求配置相同认定实际容量相同。
每个性能单元预热1轮、测3轮，四方案结束后再回测5组浮点负载检查漂移。
长上下文由背景文字填充，属于工程压力测试；与真实语义长图文质量评测区分。

### 长输出与显存容量受限对照

[容量受限量化报告](../benchmarks/multimodal/results/capacity_quantization.md)补充同85%总显存预算下的
FP16、AWQ、KIVI4与组合对照，保留上述等448页实验和原质量报告。
[固定请求池](../benchmarks/multimodal/data_capacity/README.md)包含32条纯文本、32条真实单图复合请求，
提供1K/4K/7K/32K及批内异长版本。4K主测覆盖全部64条、并发8、每条512输出；
其他单元使用明确记录的固定前缀。来源文章会跨请求复用，五种长度不计作五倍独立样本。

```bash
.venv/bin/python -m benchmarks.multimodal.prepare_capacity_data
PYTHONPATH=. .venv/bin/python artifacts/experiments/capacity-quantization/run_suite.py
PYTHONPATH=. .venv/bin/python artifacts/experiments/capacity-quantization/finish_suite.py
PYTHONPATH=. .venv/bin/python artifacts/experiments/capacity-quantization/record_report.py
PYTHONPATH=. .venv/bin/python artifacts/experiments/capacity-quantization/validate_results.py
```

组合在4K并发8时避免抢占重算，64条吞吐117.61 tok/s；但纯AWQ按容量调整为并发6后，
同16条补测140.21 tok/s，高于组合124.23 tok/s。因此不能用过载AWQ基线宣称普遍吞吐收益。
32K输入、512输出的单请求是更直接的容量边界：只有组合能在该预算下初始化并完成，
预热后的纯文本/图文各约60秒；其他方案为运行时KV容量检查拒绝，不是CUDA OOM。
85%预算并非进程硬配额，加载仍经历浮点checkpoint，不能据此保证更小显卡的冷启动。

报告区分180秒批次超时、部分完成和初始化容量不足，记录TTFT/TPOT、活跃页、抢占、精确重算token、
Graph覆盖、原始输出和源码/输入SHA。另保留32K首次长度特化/JIT问题证据及显式预热复测，未声称已修复。
此协议验证容量与性能；固定输出不代表长文事实质量，质量取舍仍参考原408例正常EOS评测。
