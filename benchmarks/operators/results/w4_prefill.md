# W4A16 prefill 算子优化

已完成流水线与tile优化、框架接入及完整固定子集验收。当前`awq_prefill_kernel`默认值为`legacy`；显式设置`awq_prefill_kernel="pipeline"`启用新策略。旧的`awq_prefill_optimized`仍关闭，不开启其attention scale fusion。报告与文本／多模态量化报告分开，后两者未覆盖。

## 本次实现与边界

- GateUp [12288,2048]：M128–511采用原数学内核的双阶段流水线；M<128保留原策略，M512以上继续原bounded dense路径。
- Down [2048,6144]：M64–128组合BN32与stages2；M≥129在已有workspace内每次反量化后做FP16 GEMM。scratch不足时使用窄tile融合回退，M512以上保留原回退。
- 新策略仅作用于VL模块显式标记、对称group128、row布局、输入scale已在生产者融合的上述MLP形状。没有新增常驻FP16权重，量化权重和校准参数未变；通用文本调用默认关闭该标记。

## 四轮普通计时

真实第13层packed权重；7个M、2个角色、4候选，共56个独立数值检查通过。正反交错4轮，包含每次dense反量化开销，GPU未锁频。仅比较本轮配对数据，不能拿旧报告的绝对延迟跨运行相除。

| 角色 | M | 原融合 ms | 本次选择 ms | 延迟下降 | 选择 |
|---|---:|---:|---:|---:|---|
| gate_up | 64 | 0.2356 | 0.2356 | 0.00% | baseline |
| gate_up | 128 | 0.3548 | 0.3399 | 4.21% | stages2 |
| gate_up | 129 | 0.6737 | 0.6336 | 5.95% | stages2 |
| gate_up | 192 | 0.7048 | 0.6730 | 4.51% | stages2 |
| gate_up | 256 | 0.7439 | 0.7022 | 5.61% | stages2 |
| gate_up | 384 | 1.1254 | 1.0609 | 5.74% | stages2 |
| down_proj | 64 | 0.1591 | 0.1467 | 7.76% | bn32_stages2 |
| down_proj | 128 | 0.2632 | 0.2201 | 16.38% | bn32_stages2 |
| down_proj | 129 | 0.4036 | 0.3661 | 9.28% | dense |
| down_proj | 192 | 0.4233 | 0.3867 | 8.63% | dense |
| down_proj | 256 | 0.4335 | 0.4152 | 4.21% | dense |
| down_proj | 384 | 0.5874 | 0.5751 | 2.10% | dense |

## 硬件指标验证

| 内核 | 实际占用率 | Tensor活动 | eligible warp/scheduler | local L1 sector流量 | shared bank conflicts |
|---|---:|---:|---:|---:|---:|
| gate_up M256 baseline | 16.29% | 37.73% | 0.476 | 0 B | 0 |
| gate_up M256 stages_2 | 16.54% | 40.81% | 0.522 | 0 B | 22743 |
| down_proj M128 baseline | 11.00% | 21.83% | 0.328 | 0 B | 0 |
| down_proj M128 half_n_stages2 | 19.64% | 30.05% | 0.538 | 0 B | 32981 |

NCU为预热后的独立kernel replay，L2命中约99%；Tensor活动占比不等于峰值FLOPS利用率，local sector流量不等于DRAM spill字节，profiler内耗时不作为普通计时结果。

Down组合把寄存器255→168、理论占用率16.7%→25%，同时消除BN64/stages2候选的8B静态local分配和约6.29MB/调用动态sector流量。shared冲突仍存在，已记录，不能宣称所有访存问题均解决。GateUp仍为255寄存器，收益来自重叠与调度，不能写成“降低寄存器实现加速”。

半精度位操作解包／scale广播未采纳：GateUp stages2组合出现最高208B/线程local分配并变慢；Down部分编译过慢已主动中止，结果标记未完成。相关代码仅保留在benchmark实验文件，不进入生产。

## 完整质量验收

固定子集为VQAv2 200、TextVQA 200、COCO描述4、ARC文本4；不是完整上游数据集。batch1比较参考答案NLL及正常EOS生成，batch4另做正常EOS质量比较以覆盖dense分派。VQA/OCR继续使用既有官方评分器。

| 配置 | batch1 token完全相同 | 最大参考NLL绝对差 | batch4 token完全相同 |
|---|---:|---:|---:|
| awq | 408/408 | 0 | 406/408 |
| awq_kivi4 | 408/408 | 0 | 408/408 |

batch4 AWQ两条输出变化：`vqa-238302`由2变1、`ocr-1a8746200ed47472`由old town变为空格开头的同词，两条官方分数均保持0；其余输出一致。逐层参考与logits诊断见`difference-probe.json`。两组真实输入的Down相对L2差为0.000322–0.000324，新dense路径与独立FP16参考逐值一致；GateUp两路径逐值一致。VQA首token原top2差0.015625，新路径成为并列；OCR原top2已并列，新路径差0.015625。证据支持融合Triton与FP16 GEMM的归约舍入路径差异，未发现解包/布局错误；这不是全模型逐值正确性的证明。不能宣称batch4逐token无损。

| 配置 / batch | VQAv2 原→新 | TextVQA 原→新 |
|---|---:|---:|
| awq / 1 | 0.7145 → 0.7145 | 0.6590 → 0.6590 |
| awq / 4 | 0.7145 → 0.7145 | 0.6590 → 0.6590 |
| awq_kivi4 / 1 | 0.7095 → 0.7095 | 0.6585 → 0.6585 |
| awq_kivi4 / 4 | 0.7095 → 0.7095 | 0.6515 → 0.6515 |

## 端到端性能

同一模型实例切换唯一MLP策略标记；decode图的M≤4不受新分派影响，不需要保留两套图。每套先完整warmup一遍，再按legacy/pipeline/pipeline/legacy测4遍。每遍408请求、batch4、固定16输出token，vision cache关闭；以下每个backend汇总两遍。正常EOS质量评测与固定token性能评测分开。

| 配置 | 原吞吐 tok/s | 新吞吐 tok/s | 吞吐变化 | 原TTFT中位 ms | 新TTFT中位 ms |
|---|---:|---:|---:|---:|---:|
| awq | 109.34 | 109.62 | +0.25% | 332.07 | 331.27 |
| awq_kivi4 | 106.34 | 106.66 | +0.31% | 335.13 | 333.33 |

| 配置 | 长上下文负载 | 原TTFT ms | 新TTFT ms | TTFT下降 |
|---|---|---:|---:|---:|
| awq | text_1024_b1 | 315.43 | 307.31 | +2.57% |
| awq | mixed_1024_b1 | 355.64 | 350.97 | +1.31% |
| awq | text_1024_b4 | 875.15 | 875.91 | -0.09% |
| awq | mixed_1024_b4 | 992.02 | 995.09 | -0.31% |
| awq | text_1536_b1 | 471.79 | 462.63 | +1.94% |
| awq | mixed_1536_b1 | 511.87 | 502.62 | +1.81% |
| awq | text_1536_b4 | 1357.03 | 1358.84 | -0.13% |
| awq | mixed_1536_b4 | 1485.28 | 1478.47 | +0.46% |
| awq_kivi4 | text_1024_b1 | 379.69 | 335.48 | +11.64% |
| awq_kivi4 | mixed_1024_b1 | 384.19 | 369.32 | +3.87% |
| awq_kivi4 | text_1024_b4 | 870.61 | 874.50 | -0.45% |
| awq_kivi4 | mixed_1024_b4 | 995.38 | 998.73 | -0.34% |
| awq_kivi4 | text_1536_b1 | 494.41 | 488.20 | +1.26% |
| awq_kivi4 | mixed_1536_b1 | 537.73 | 529.56 | +1.52% |
| awq_kivi4 | text_1536_b4 | 1396.75 | 1399.66 | -0.21% |
| awq_kivi4 | mixed_1536_b4 | 1517.06 | 1514.06 | +0.20% |

AWQ+KIVI4的text1024 batch1单点TTFT下降11.64%，其余batch1约1–4%；样本少且未锁频，不能据此宣称稳定两位数收益。各任务吞吐、TTFT/TPOT、8组1024/1536-token的text/mixed与batch1/4压力负载、peak allocated均在JSON。压力集是合成padding场景，和官方质量分开；每backend仅2次压力测量，不报告p95。笔记本未锁频，只读记录温度、功耗与时钟；小幅端到端差异不能解释成稳定普遍提升。

完整batch4质量运行的首层MLP覆盖99次M512及104次M129–511，未覆盖M64–128，因此Down M128约16%算子收益没有直接作用于本轮batch4负载。峰值allocated显存AWQ前后均3071.80MiB，AWQ+KIVI4前后均2497.84MiB；没有新增常驻FP16副本。

## 测试、复现与简历表述

GPU回归14项及159子项通过，覆盖独立dense参考、边界、stride、bias、scratch不足、动态权重/scale、CUDA Graph、inline scale及非对称回归。CPU配置／指标检查7项通过、1项GPU相关跳过。原`_gemm/_gemv/_dequantize_weight`函数体与优化前逐字相同。

```bash
.venv/bin/python -m benchmarks.operators.optimize_w4_prefill --names baseline,stages2,bn32_stages2,dense --rows 64,128,129,192,256,384,512 --rounds 4 --output /tmp/w4-confirm.json
.venv/bin/python -m benchmarks.operators.collect_w4_ncu --suite pipeline --replay-mode kernel --output-dir artifacts/profiles/w4-prefill-pipeline/ncu
.venv/bin/python -m benchmarks.operators.evaluate_pipeline --mode quality --variant awq --output /tmp/w4-quality.json
.venv/bin/python -m benchmarks.operators.evaluate_pipeline --mode batch-quality --variant awq --output /tmp/w4-batch-quality.json
.venv/bin/python -m benchmarks.operators.evaluate_pipeline --mode performance --variant awq --output /tmp/w4-performance.json
```

可用于简历：以NCU和SASS定位W4A16 GEMM低并发与加载依赖，组合N tile和双阶段流水线，将Down M128寄存器255→168并消除候选spill；真实权重微基准取得约16%延迟下降，并完成408例、两种batch及AWQ/KIVI组合质量与官方评分验收。端到端数字应按上表单列，不把内核收益等同于模型吞吐。

所有原始运行及压缩归档位于`artifacts/experiments/w4-prefill-pipeline`，优化前源码与报告在其`before`目录；NCU报告及PTX/CUBIN/SASS在`artifacts/profiles/w4-prefill-pipeline`。SHA、实际运行源码身份、选用与拒绝方案见当前JSON的`optimization`。

## 采用结论与基线归档

保留legacy默认，新策略显式启用。内核收益明确，但完整固定子集batch4吞吐变化约0.3%，尚不足以认定普遍端到端收益；batch1长上下文TTFT改善见JSON。原诊断全文和源码已归档到`artifacts/experiments/w4-prefill-pipeline/before`，当前JSON保留原诊断字段及新optimization字段。

压力测试中AWQ+KIVI4原进程在第三个负载前CPU空转，已停止，具体根因未确认，新实例未复现停滞；完整408例性能pass保留，剩余压力项在新实例续测，详见stress_resume与resume-stress.log。各阶段的实际源码快照分别保存在quality-stage-sources和acceptance-stage-sources；最终仅将默认配置改回legacy，验收始终显式创建legacy并切换模块标记。
