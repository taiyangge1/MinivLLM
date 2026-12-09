# W4A16 prefill 算子项目

本项目以group128对称W4A16矩阵乘为主体，使用Qwen3-VL-2B AWQ第13层真实权重作为固定输入。
模型提供真实矩阵形状和后续接入验收；算子的资源分析、微基准、数学参考与设计结论独立记录。

已完成资源诊断、tile/流水线组合、受控框架接入及固定子集验收，记录见[W4 prefill算子优化](results/w4_prefill.md)。
`MultimodalLLM(..., awq_prefill_kernel="pipeline")`启用新MLP策略；`legacy`保留原路径。
该策略与旧的`awq_prefill_optimized`融合开关独立，当前实验固定后者为False。
默认保留legacy：内核收益明确，batch4模型吞吐差异较小，结果仅在本机验证。

## 范围

- GateUp `[N,K]=[12288,2048]`、Down `[2048,6144]`，`M=128/256/512`。
- 原始row权重布局，MLP input inverse已在生产者融合；不重新搜索量化参数。
- 第一阶段单变量对照BM、BN、BK、num_stages、num_warps；第二阶段验证组合及反量化改写。
- legacy路径M128/256为融合W4 GEMM，M512为逐次反量化后FP16 GEMM。
  pipeline采用GateUp M128–511双阶段、Down M64–128 BN32/双阶段，Down M≥129使用bounded dense。
  scratch不足、其他group/布局/形状与inline scale保留适用的回退路径。
- 理论占用率由CUDA occupancy API读取。实际占用率、Tensor管线活跃度、缓存和访存事务来自NCU，缺失时保留null。

## 复现

从仓库根目录运行，不需要再次下载模型或校准。

```bash
.venv/bin/python -m benchmarks.operators.optimize_w4_prefill \
  --names baseline,stages2,bn32_stages2,dense --rows 64,128,129,192,256,384,512 \
  --rounds 4 --output /tmp/w4-prefill-confirm.json
.venv/bin/python -m benchmarks.operators.evaluate_pipeline \
  --mode quality --variant awq --output /tmp/w4-quality.json
.venv/bin/python -m benchmarks.operators.evaluate_pipeline \
  --mode batch-quality --variant awq --output /tmp/w4-batch-quality.json
.venv/bin/python -m benchmarks.operators.evaluate_pipeline \
  --mode performance --variant awq --output /tmp/w4-performance.json
```

`--variant awq_kivi4`验证KV组合。质量覆盖全部408条及官方评分；性能每套完整预热，再ABBA各测两遍，
另测8组长上下文。性能为固定输出长度，质量为正常EOS。普通计时不在profiler下运行。
NCU前后对照：

```bash
.venv/bin/python -m benchmarks.operators.collect_w4_ncu --suite pipeline \
  --replay-mode kernel --output-dir artifacts/profiles/w4-prefill-pipeline/ncu
```

原诊断阶段的完整候选入口仍保留：

```bash
.venv/bin/python -m benchmarks.operators.profile_w4_prefill \
  --rounds 4 --output /tmp/w4-prefill-diagnostic.json
.venv/bin/python -m benchmarks.operators.collect_w4_ncu --suite focus \
  --replay-mode kernel --output-dir artifacts/profiles/w4-prefill-operator/ncu-kernel
.venv/bin/python -m benchmarks.operators.summarize_w4_ncu \
  --index artifacts/profiles/w4-prefill-operator/ncu-kernel/index.json \
  --output artifacts/profiles/w4-prefill-operator/ncu-kernel/summary.json
```

采集器默认支持application replay；本轮完整指标采用预热后的kernel replay，并对关键指标补充application replay交叉验证。
每次程序先预热，再在Profiler API区间采集；不强制清空缓存、不锁定时钟，保存每个kernel的原始CSV、日志和`.ncu-rep`。
这是warm-cache算子实验，不能直接外推为完整模型的DRAM行为，NCU耗时不能替代普通计时。
解析器同时支持NCU纵向与横向CSV，并保留供应商原始指标名称和单位。

## 当前WSL2权限条件

最初NCU返回`ERR_NVGPUCTRPERM`，主机设置应用并重启WSL后已成功取得计数器。
内核为WSL2，GPU工具来自`/usr/lib/wsl/lib`。
[NVIDIA的WSL要求](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/system-requirements.html)
规定应在Windows主机的NVIDIA控制面板开放GPU性能计数器。

管理员打开Windows NVIDIA控制面板，在“桌面”菜单启用“开发者设置”，随后到
“开发者 → 管理GPU性能计数器”允许所有用户访问并应用。
[官方操作说明](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters)。
完成后重跑上面的NCU采集命令；不需要将密码放进脚本，也不需要修改WSL的驱动模块配置。

## 下一阶段

继续围绕寄存器生存期、shared布局与加载/MMA重叠设计，避免新增local流量或以更高占用率换来过多指令和sector工作量。
失败的半精度解包与scale广播实现仅留在`experimental_w4.py`，不会由生产推理导入。
每次改动都应重复独立数学参考、资源指标、普通计时及完整质量/端到端验收，不按NCU耗时选择默认值。
