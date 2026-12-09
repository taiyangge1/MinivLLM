# RTN W4A16 模型权重量化

首版支持 Qwen3 / Llama 架构的单 GPU FP16 推理。RTN 无需校准或训练；本版实现分组对称 INT4 权重、FP16 激活和融合反量化线性层。默认关闭，独立于 KIVI 的 KV 量化开关。

```python
from myvllm import LLM, SamplingParams

with LLM(dict(
    model_name_or_path="/home/jyp/huggingface/Qwen3-0.6B",
    dtype="float16",
    weight_quantization="rtn",
    weight_bits=4,
    weight_group_size=128,
    block_size=32,
    max_model_length=512,
    max_num_sequences=2,
    max_num_batched_tokens=128,
    max_cached_blocks=64,
    enable_chunked_prefill=True,
    max_prefill_chunk_tokens=128,
    enforce_eager=False,
)) as engine:
    print(engine.generate(["请解释模型权重量化。"], SamplingParams(temperature=0))["text"])
    print(engine.model_runner.memory_profile["weight_quantization"])
    print(engine.model_runner.memory_profile["model_weight_bytes"])
```

## 编码与加载

权重保持 `[output, input]` 逻辑排列，沿 input 轴分组，支持 group=32/64/128。尾组补零。每组采用 `scale=max(abs(weight))/7`；全零组 scale=1。scale 裁剪到 FP16 有限正范围后存为 FP16，**用实际存储的 scale 编码**：`q=clip(round(weight/scale), -8, 7)`，舍入到最近偶数。scale 下限为 `2**-24`，避免 FP16 下溢为零。

每个有符号整数存为 `q+8` 的 nibble，偶数 input 位置存低 4 位，奇数位置存高 4 位。运行时重建 `(nibble-8)*scale` 并舍入为 FP16。无独立 zero-point 或 min 数组。group=128 时每组 128 个权重需要 64 bytes 数据和 2 bytes scale，即 4.125 bit/权重；不含尾组 padding。

现有严格 checkpoint loader 先完成 Q/K/V、gate/up 合并及形状检查，再转换 `LinearBase`：QKV、O、gate/up、down 共每层 4 个模块；embedding、LM Head、Norm、bias 保留浮点，词嵌入绑定不变。转换后删除线性层浮点 `weight` 参数，packed 权重与 scale 注册为 buffer，无常驻完整浮点影子。`model_weight_bytes` 同时计入浮点参数和量化 buffers；不能仅统计 `model.parameters()`。

**当前加载峰值仍包含完整浮点模型**：先加载再逐模块转换，仅保证转换后的持久权重减少；尚未实现流式量化加载或预量化 checkpoint 导入，不适合直接加载浮点权重超过本机显存的 8B 模型。`dense_checkpoint_load_peak_bytes` 保留加载阶段观测，和稳态推理峰值分开。

## 执行与边界

- M≤2、K≤16384 保留融合 GEMV：每个 program 处理一行激活、一个输出通道，直接解包、重建并归约。
- M=3～8 使用 FP16 Tensor Core 融合 GEMM，在多个请求间复用解包权重，M tile=16；N≥4096 时 N/K tile=64/128、2 级流水，其他输出使用 32/64、1 级流水。大 M 保留原 prefill 配置：M tile=16～128、N/K tile=64/64、1 级流水。FP16 输入与重建权重参与 `tl.dot`，FP32 累加；不生成完整浮点权重矩阵。设计参考 [Triton 分块矩阵乘教程](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)。
- 内核不改变权重的量化值；tile 与归约路径可能产生浮点差异。矩阵内核性能依赖形状，不把权重位宽或算子微基准倍数当作端到端加速比。
- 首版只支持单 GPU、FP16 激活，不声明 BF16/FP32、TP、AWQ/GPTQ 或 INT4 Tensor Core 计算支持。W4A16 在本版是 INT4 存储、FP16 运算。
- 可以同时开启 `kv_cache_quantization="kivi"`，两者压缩不同的数据；组合路径已做模型生命周期测试，本轮主质量/性能实验固定浮点 KV，避免混入 KV 量化影响。

## 验证与复现

`rtn_reference.py` 用 PyTorch 实现打包和独立重建；CPU 测试另用标量循环检查 nibble 与实际存储尺度。GPU 测试将融合内核与重建权重的 `F.linear` 比较，覆盖 group=32/64/128、GEMV/GEMM 分界、奇数维度、非连续行、零组、bias、无效布局及 Graph 输入变化。算子容差为 atol=0.002、rtol=0.003，**不以原模型的量化损失放宽内核阈值**。

整模型另用同一组重建权重替换线性计算，检查固定历史的 6 个 query 末行 logits（分块长度 16/4/8/31/4/1），最大相对 L2 阈值为 0.005，并检查 argmax；这是内核路径回归，不是完整 HF 严格对齐证明。同时检查有限值；全零参考向量的分母下限为 1e-12，避免测试指标出现 0/0，保持误差阈值不变。另测 batch=3/4/7/8 的 eager/Graph 与 padding 生命周期，以及 prefix/取消/页回收、RTN+KIVI 组合。原 checkpoint 的质量变化通过完整 128 样本评测独立报告。

```bash
uv run python -m unittest discover -s tests -p 'test_rtn.py' -v
uv run python -m unittest discover -s tests -p 'test_rtn_gpu.py' -v
MINIVLLM_TEST_MODEL=/home/jyp/huggingface/Qwen3-0.6B \
  uv run python -m unittest discover -s tests -p 'test_rtn_engine_gpu.py' -v
MINIVLLM_TEST_MODEL=/home/jyp/huggingface/TinyLlama-1.1B-Chat-v1.0 \
  uv run python -m unittest discover -s tests -p 'test_rtn_engine_gpu.py' -v
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python scripts/run_rtn.py \
  --output /tmp/rtn-evaluation.json --work-dir /tmp/rtn-workers
```

固定配置见 [rtn_config.json](../benchmarks/rtn_config.json)。两模型分别对 float / rtn4 运行完整 128 样本（WikiText 32、ARC-Easy 64、CMRC2018 32）；四种性能负载各预热 2 轮、测 7 轮，逐步同步、启用 decode CUDA Graph，包含 prefill、调度及采样，不含加载/转换/编译/预热。模型、输入、缓存容量、页大小和计时边界一致，每个工作单元独立进程，校验模型与源码/配置/数据指纹。

最终只发布一份 [rtn.json](../benchmarks/results/rtn.json)，质量、性能、回归证据统一收录；结论见[实验报告](../benchmarks/results/README.md)。已有 KIVI 和冻结浮点历史证据保留原源码指纹，不冒充本次新增结果。

完整质量评测显示 RTN 有明显损失，因此补做每模型 12 个固定样本的同量化权重 Transformers 诊断（每数据集 4 个）：独立 HF loader 加载原 checkpoint，再分别重建其七个投影的 RTN 权重。引擎与 HF 的 Wiki PPL 分别为 Qwen 23.9682/23.9757、TinyLlama 9.17000/9.16990，正文 ΔNLL 很小，支持主要损失来自当前 RTN 算法；严格逐行 logits 容差状态仍照实保留。诊断保存在 `rtn.json`，本轮非连续行覆盖已纳入正式 GPU 测试；独立 HF 诊断脚本可从 `same_weight_reference_diagnostics.reproduction_sources` 提取复现，不是完整 128 样本评测的替代品。

## 线性层瓶颈与消融复现

使用 [算子消融脚本](../benchmarks/benchmark_rtn_linear.py) 比较原 GEMV 分派、当前分派与同一组重建权重的 FP16 `F.linear`。固定种子 939，覆盖两模型真实投影形状及 M=1/4/8/128/512/1024；每项计时先热身，末尾重复原配置暴露时钟漂移。CUDA Graph 微基准使用热缓存合成输入，其倍数不能替代模型吞吐。

```bash
uv run python benchmarks/benchmark_rtn_linear.py --output /tmp/rtn-linear-ablation.json
NSYS=/opt/nvidia/nsight-systems/2026.5.1/target-linux-x64/nsys
$NSYS profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none \
  --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop \
  --output=/tmp/rtn-profile .venv/bin/python benchmarks/profile_rtn.py \
  --model /home/jyp/huggingface/Qwen3-0.6B --variant rtn4 --case short_b8 \
  --output /tmp/rtn-profile.json
$NSYS export --type=sqlite --output=/tmp/rtn-profile.sqlite /tmp/rtn-profile.nsys-rep
uv run python benchmarks/profile_rtn.py --analyze /tmp/rtn-profile \
  --output /tmp/rtn-profile-summary.json
```

采集范围排除加载、编译与预热，逐步检查注意力、RTN 四投影及 Graph 节点数量。分类时间累加原始 GPU kernel，不累加父子算子；CPU 与 GPU 可重叠。Nsight 采集有扰动，正式吞吐来自独立无 profiler 进程。[Nsight Systems 采集参数](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)与原始证据见报告中的 `optimization`。当前 Nsight Compute 返回 `ERR_NVGPUCTRPERM`，未取得 DRAM 带宽、实际 occupancy 或动态 spill 指标；不能仅凭静态资源分配断言这些瓶颈。
