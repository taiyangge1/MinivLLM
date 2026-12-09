# W4A16 prefill 算子：资源与流水线诊断

已完成寄存器溢出、实际占用率、Tensor管线活跃度和访存指标采集。结论：默认融合内核受寄存器限制，并存在加载／执行依赖；优先改GateUp的流水线，以及Down小M的tile和网格并行度。默认内核没有测到local读写，本轮预热缓存条件也不支持DRAM带宽饱和的判断。

本记录独立于文本及多模态模型报告。使用Qwen3-VL-2B AWQ第13层真实权重；生产内核、默认分派和校准参数均未修改。本文完成诊断与方向选择，尚未实现新的优化内核或取得新的模型端到端加速。

## 实测硬件指标

完整采集14组、16个kernel，并对3组关键结果补充application replay验证。下表为NCU kernel replay数据；原始指标名称、单位及全部候选保留在JSON。Tensor列为相对elapsed cycles的管线活动比例，不代表FLOPS达峰率。

| 角色 / M | 候选 | 实际占用率 | Tensor活动 | eligible warp / scheduler | 发射活动 | L2命中 | local L1 sector流量 |
|---|---|---:|---:|---:|---:|---:|---:|
| gate_up / 128 | baseline | 16.62% | 39.78% | 0.501 | 42.64% | 99.956% | 0.000 MB |
| gate_up / 256 | baseline | 16.30% | 37.80% | 0.475 | 40.50% | 99.081% | 0.000 MB |
| down_proj / 128 | baseline | 11.01% | 21.88% | 0.329 | 30.26% | 99.965% | 0.000 MB |
| down_proj / 256 | baseline | 14.17% | 28.99% | 0.399 | 34.19% | 99.973% | 0.000 MB |
| gate_up / 256 | stages_2 | 16.57% | 40.73% | 0.523 | 44.85% | 99.968% | 0.000 MB |
| gate_up / 256 | half_n | 24.37% | 36.79% | 0.596 | 44.12% | 99.986% | 0.000 MB |
| down_proj / 128 | half_n | 19.86% | 27.85% | 0.498 | 39.03% | 99.750% | 0.000 MB |
| down_proj / 128 | stages_2 | 11.24% | 26.61% | 0.348 | 32.13% | 99.993% | 6.287 MB |
| down_proj / 256 | half_n | 26.07% | 31.82% | 0.595 | 41.59% | 100.006% | 0.000 MB |

所有已测默认融合形状的local load/store请求和sector均为0，与静态local 0B及无LDL/STL一致；不能把255寄存器直接解释成溢出。Down M128 stages2的L1 local sector流量约6.29MB/调用，application replay测得约6.29MB，说明8B/线程静态分配可在循环中反复产生动态流量。这不是新增6.29MB显存占用，也不能等同于6.29MB DRAM流量。

GateUp M256：baseline实际占用率16.30%，接近16.67%的资源上限；stages2为16.57%，Tensor活动37.80%→40.73%，发射活动40.50%→44.85%，long-scoreboard/issue-active比值0.795→0.304。application replay交叉验证为占用率16.28%→16.55%、Tensor活动37.62%→40.65%、long-scoreboard比值0.793→0.304，支持加载与计算重叠方向。

Down M128：baseline网格只有32个CTA，GPU有24个SM，有限网格和尾波进一步压低实际占用率。BN32使CTA数增为64，实际占用率11.01%→19.86%，Tensor活动21.88%→27.85%，支持先解决小矩阵并行度。stages2也有收益线索，但新增local流量；下一阶段应验证tile与流水线组合、缩短中间值生存期并消除spill。

部分kernel replay的L2派生比率略超过100%（如100.020%），属于多轮采集／比率的测量波动，保留原值并标记范围告警，没有截断或用它作精确比较。关键application replay案例约为100%。GPU未锁频，GateUp M256 BN32采样时钟也较低，因此不使用NCU时长决定候选胜负。

## 访存与指令证据

| 角色 / M | 候选 | global load requests | global load L1 sector字节 | 执行指令数 |
|---|---|---:|---:|---:|
| gate_up / 256 | baseline | 3.539 M | 301.99 MB | 53.17 M |
| down_proj / 128 | baseline | 0.885 M | 75.50 MB | 12.89 M |
| gate_up / 256 | stages_2 | 3.539 M | 301.99 MB | 54.30 M |
| gate_up / 256 | half_n | 3.932 M | 503.32 MB | 59.74 M |
| down_proj / 128 | half_n | 0.983 M | 125.83 MB | 15.16 M |
| down_proj / 128 | stages_2 | 0.885 M | 75.50 MB | 13.50 M |

GateUp BN32虽提高实际占用率，但L1 global-load sector工作量约增加67%，执行指令也增加；此前普通四轮计时仍慢于baseline。因此不能只追求更高occupancy。sector/request从2.667变为4只是访问粒度，不能直接换成合并访存效率百分比。

所有默认融合形状的shared bank-conflict计数为0，但候选不能一概而论：GateUp M256 stages2为24724，Down M128 stages2为2453，Down M256 BN32为360238。后续设计还需检查shared布局、ldmatrix访问和bank conflict；不能仅凭占用率提高就将BN32推广到全部Down形状。计数是本次kernel总量，不是延迟占比。

默认GateUp/Down的L2命中率约99%，DRAM读取接近0；这只说明缓存热的单层微基准没有把DRAM读取带宽打满，完整模型跨层、冷缓存和更大权重仍需独立测量。global访问和long-scoreboard依然存在，不能据此说访存没有代价。

对GateUp M256 baseline导出SASS与PC采样关联：math-pipe-throttle采样6906，其中6248落在HMMA指令（约90.5%）；long-scoreboard采样5180，其中2502落在STS.128（约48.3%），另有LOP3/IADD3等消费加载数据的指令。支持检查加载→解包→shared→MMA之间的依赖和调度，而不是把所有math throttle都归咎于反量化ALU。wait采样也分布在寄存器移动、HMMA和解包等指令。采样分布不是各指令的墙钟耗时占比。

## 固定条件与正确性

- RTX4060 Laptop，WSL2；group128对称W4、row布局；GateUp [N,K]=[12288,2048]，Down=[2048,6144]。MLP inverse在生产者融合，算子不再重复缩放。
- 同一seed1939、FP16随机输入×0.1和真实packed权重；六个形状、六个融合候选，共36组独立FP16反量化矩阵乘参考，relative L2门槛维持0.005；另验证6组dense结果逐元素相同。
- 每个形状先编译所有候选，再统一Graph预热1秒，正反顺序共4轮；各轮保留10个事件样本，统计轮中位数的中位数。首轮探索的漂移结果保留，不混作确认值。GPU未锁频，所有结果属于warm-cache算子微基准。
- M128/256的生产路径为融合W4 GEMM，M512为每次反量化到共享workspace再FP16 GEMM。表中M512强制融合是消融，布局、参数和调度开关保持原基准。

## 编译资源与理论占用率

以下列M128代表值；本轮同角色三个M的资源统计一致。local字节来自CUDA函数属性；Triton n_spills为该字节数除以4。SASS与PTX/CUBIN及SHA均已保留。

| 角色 | 候选 | BM/BN/BK/stages/warps | 寄存器/线程 | local B/线程 | shared KiB/CTA | CTA/SM上限 | 理论占用率 |
|---|---|---|---:|---:|---:|---:|---:|
| gate_up | baseline | 128/64/64/1/4 | 255 | 0 | 24 | 2 | 16.7% |
| gate_up | half_m | 64/64/64/1/4 | 255 | 0 | 16 | 2 | 16.7% |
| gate_up | half_n | 128/32/64/1/4 | 168 | 0 | 20 | 3 | 25.0% |
| gate_up | stages_2 | 128/64/64/2/4 | 255 | 0 | 24 | 2 | 16.7% |
| gate_up | k_128 | 128/64/128/1/4 | 183 | 0 | 48 | 2 | 16.7% |
| gate_up | warps_8 | 128/64/64/1/8 | 167 | 0 | 24 | 1 | 16.7% |
| down_proj | baseline | 128/64/64/1/4 | 255 | 0 | 24 | 2 | 16.7% |
| down_proj | half_m | 64/64/64/1/4 | 166 | 0 | 16 | 3 | 25.0% |
| down_proj | half_n | 128/32/64/1/4 | 128 | 0 | 20 | 4 | 33.3% |
| down_proj | stages_2 | 128/64/64/2/4 | 255 | 8 | 24 | 2 | 16.7% |
| down_proj | k_128 | 128/64/128/1/4 | 183 | 0 | 48 | 2 | 16.7% |
| down_proj | warps_8 | 128/64/64/1/8 | 128 | 0 | 24 | 2 | 33.3% |

GateUp把warps增加到8后，每线程寄存器降为167，但每CTA总寄存器增加，驻留CTA从2变成1，活跃warp上限仍为8，理论占用率不变。BN32虽把理论占用率提高到25%，算子却变慢；tile变小会改变复用和工作分解，因此占用率不能单独作为选择标准。

Down stages2的8B local分配伴随SASS中的LDL/STL指令，本轮已确认产生动态local流量（见上文）；其延迟仍下降，不能仅凭存在少量local分配就排除该方案。

## 四轮确认计时

单位ms，包含完整dense路径每次反量化及GEMM；不保留每层FP16权重副本。完整七组候选、逐轮样本及硬件状态在JSON。

| 角色 | M | 生产路径 | 原融合 | BN32 | stages2 | dequant+FP16 GEMM |
|---|---:|---|---:|---:|---:|---:|
| gate_up | 128 | baseline | 0.2767 | 0.3240 | 0.2747 | 0.5133 |
| gate_up | 256 | baseline | 0.5749 | 0.6288 | 0.5398 | 0.6817 |
| gate_up | 512 | dense | 1.1361 | 1.2365 | 1.0979 | 1.1049 |
| down_proj | 128 | baseline | 0.2363 | 0.2150 | 0.2036 | 0.2145 |
| down_proj | 256 | baseline | 0.3611 | 0.3639 | 0.3778 | 0.3202 |
| down_proj | 512 | dense | 0.6665 | 0.6515 | 0.5743 | 0.5448 |


## 算子项目的优先方向

1. **GateUp先改计算流水线。** 围绕异步加载、解包与MMA交错、寄存器生存期做设计；stages2是有效线索。寄存器降下来后是否值得增加驻留CTA，要连同复用和指令开销验证，不先全局缩BN或增加warps。

2. **Down小M先改tile与网格，再组合流水线。** 以BN32提升并行度作为起点，同时保留stages2作为对照；组合方案必须检查local动态流量。原普通计时BN32约降9%、stages2约降14%，NCU下两者排序不同，尚不能宣布哪个组合最终最快。

3. **反量化策略作为流水线内的针对性优化。** 优先检查重复scale加载／解包、FP16转换和中间值复用，需用SASS与动态指令数验证。现有证据不支持直接全量缓存FP16权重或再次盲改权重布局。

M512继续以生产dequant+FP16 GEMM路径验收。NCU分别采到GateUp dequant/GEMM约256/901μs、Down约111/446μs，仅用于分解kernel构成；重放得到的分离时长之和不含CPU和launch间隙，不能替代原普通计时或模型吞吐。

下一阶段验收：独立数学参考及边界形状、寄存器/local/占用率/访存指标、普通计时的重复与时钟状态；最后接回框架跑固定质量集和端到端负载。当前可用于简历的表述是“基于NCU、编译资源及SASS关联定位W4A16 GEMM的寄存器并发限制与加载／执行依赖，通过tile和流水线消融确定优化方向”；不把候选微基准改善写成新模型加速。

## 采集条件与复现

RTX4060 Laptop、WSL2、NCU2023.3.1。Windows允许所有用户访问性能计数器后，重新启动会话的最小探测成功。本轮无sudo、无驱动配置或GPU时钟修改。完整9个section采用预热后的kernel replay（每kernel约35 passes），关键7项指标另做3组application replay。两种方式均cache-control=none、clock-control=none；只在Profiler API区间采集。此前因权限失败或主动中止的application replay不算有效数据。

```bash
.venv/bin/python -m benchmarks.operators.collect_w4_ncu --suite focus \
  --replay-mode kernel --output-dir artifacts/profiles/w4-prefill-operator/ncu-kernel
.venv/bin/python -m benchmarks.operators.summarize_w4_ncu \
  --index artifacts/profiles/w4-prefill-operator/ncu-kernel/index.json \
  --output artifacts/profiles/w4-prefill-operator/ncu-kernel/summary.json
```

指标含义与重放限制按[NVIDIA Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)解释：occupancy与Tensor活动不同；stall仅在发射不足时结合分析，PC采样位置也不能直接视为耗时归属。[WSL权限要求](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/system-requirements.html)由Windows主机控制。

## 文件与来源

- [诊断与消融](../profile_w4_prefill.py)、[NCU采集器](../collect_w4_ncu.py)、[指标归一化](../summarize_w4_ncu.py)、[项目入口](../README.md)。解析器支持真实NCU横向CSV和纵向CSV，指标缺失保留null。
- `w4_prefill.json`保存原四轮计时及源码快照、本轮实际指标、交叉验证和SASS采样分布。原静态资源里的achieved occupancy=null表示当时未采集；本轮实际值在hardware_counters.summary。
- 原始`.ncu-rep`、CSV、日志、index、单位归一化summary和PC关联在`artifacts/profiles/w4-prefill-operator/ncu-kernel`；交叉验证及运行脚本在`ncu-validation`。SHA和压缩索引见JSON。PTX/CUBIN/SASS保持原档。
- 静态／普通计时、NCU完整采集、交叉验证分别保留实际源码身份；新增解析与汇总不改数学内核。生产rtn.py、量化权重及原多模态／文本结果文件SHA验证一致，原报告未覆盖。
