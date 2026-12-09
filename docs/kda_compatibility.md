# KDA 与本机 MoE 项目的兼容性检查

检查日期：2026-10-20。结论：**可以使用 KDA 的实验流程和部分辅助工具，但需要针对 SM89、Nsight 路径及条件图采集进行适配，不能直接照搬 SM100 示例。** 本次只检查工具与最小样例，没有重新评测 MoE 性能，也没有修改 MoE 后端及其验收结果。

检查对象为 `/home/jyp/projects/moe_kernels/kda`，提交 `ef6ce617693ef0782b3ecb9f37e39bbf10226a90`。CUDA 基础样例来自 `/home/jyp/projects/kda-vector-add/vector_add.cu`。

## 环境与实测结果

本机 RTX 4060 Laptop 8GB，SM89、24 SM；Python 3.11.16，PyTorch 2.9.1+cu128，Triton 3.5.1，nvcc 12.3，Nsight Systems 2026.5.1。PyTorch 使用的 CUDA runtime 12.8 与系统 nvcc 12.3 是不同组件。

| 检查项 | 结果 | 使用限制或适配方法 |
| --- | --- | --- |
| KDA 实验流程 | 可采用 | 使用独立候选目录、正确性与性能门槛，保留现有验收基线 |
| CUDA SM89 样例 | 通过 | 用 `-arch=sm_89` 编译；9/9 用例通过，最大绝对误差 0 |
| KernelWiki 查询工具 | 通过 | `grouped gemm` 查询前 3 条指向 SM100/SM90；不能把这些实现直接用于 SM89 |
| Nsight Compute 2023.3.1 | 普通 kernel 通过 | full 采集成功，报告含 832 个指标；不据此推断支持 CUDA 12.8 条件图 |
| Nsight Compute 2026.1.1 | 普通 kernel 通过，需调整路径 | Windows 安装自带的 Linux target 复制到无空格目录后，full 采集成功，报告含 1748 个指标 |
| KDA 报告解析脚本 | 配置后通过 | 默认导入失败；显式设置旧版 Linux `ncu_report` 路径后，新旧 vector-add 报告均解析成功 |
| Nsight Systems 2026.5.1 | 通过 | CUDA 时间线生成成功，stats 提取出 888 次 vector-add launch |
| CUDA 12.8 条件 SWITCH 图 | 独立运行通过 | 最小样例在 GPU 设置条件句柄，选择分支，连续 replay 3 次并校验输出 |
| NCU 采集条件句柄设置节点 | 未通过 | 2026.1.1 节点级采集出现 `LaunchFailed`，报告为失败过程的部分产物 |
| NCU 仅采集条件分支计算节点 | 通过 | 按 kernel 名过滤 `branch`，采集成功，运行时输出校验通过 |

上述条件图验证使用独立最小样例，并未覆盖完整 MoE 后端的多层嵌套 IF/SWITCH、多 stream 和 cuBLAS 子图。PM Sampling、全部 KDA 示例、第三方搜索/人性化工具也不在本次已验证范围内。

## 必须处理的兼容点

1. **GPU 架构。** KDA 的 NCU harness 编译注释使用 `compute_100/sm_100`，本机应改为 `sm_89`。KernelWiki 主要面向 Blackwell/Hopper；tcgen05、TMEM、TMA、WGMMA 等相关实现不能直接用于本机。可参考通用的分块、访存、融合、调度思路，再用本机数据验证。
2. **Triton 版本。** 当前为 3.5.1，知识库跟踪的资料包含 3.6.0；引用示例前检查所用 API，不能将查询成功等同于代码兼容。本次没有为此升级依赖。
3. **实际 NCU 版本与路径。** 默认 `ncu` 仍为 `/usr/local/cuda-12.3/bin/ncu`（2023.3.1）。新版 Linux 可执行文件位于 Windows 安装的 `target/linux-desktop-glibc_2_11_3-x64/ncu`，虽然 `--version` 能运行，但直接采集报错：`The installation directory must not contain whitespace characters on this platform.` 将该 target 目录和对应 `sections` 保持相对层级复制到无空格目录后解决。本次仅在 `/tmp` 验证，没有更改全局 PATH。
4. **Python 报告库发现。** KDA 自动搜索逻辑未覆盖本机 `/opt/nvidia/nsight-compute/2023.3.1/extras/python`。显式设置 `PYTHONPATH` 后，旧版 Linux API 能读取本次 2023.3.1 和 2026.1.1 报告；这是已测报告的兼容结果，不保证新版全部 API。Windows 安装里的 `_ncu_report.pyd` 不能直接作为 Linux Python 扩展使用。
5. **指标列表及多 kernel 覆盖。** KDA 的 `B200_KEY_METRICS` 不能当作完整 SM89 指标规范。本次新版 full 报告中，100 个预选指标有 3 个缺失，包括一个 Tensor active 百分比、一个特定 BF16 Tensor 指标、一个 shared 指令汇总项。缺失不等于数值为 0，应查询对应设备指标并使用适当替代项。该脚本只提取第一个 range 的第一个 action，多 kernel MoE 链路需要遍历所有 action 或分别采集。
6. **条件图采集方式。** 同一最小条件图直接运行通过，而 NCU 采集 `choose` 节点时失败，内部日志包含 `No shaders found in pre-pass`。因此这是采集兼容性问题的证据，不能据此判定 MoE 计算有 bug。过滤掉设置条件句柄的节点后，`branch` 成功采集。当前可用路径是 Systems 看完整执行链，再用 NCU 按名称采集计算节点；若完整后端仍失败，抽取保持相同数据布局及形状的独立 kernel harness。节点级采集会扰动并发和缓存状态，端到端性能仍须在 profiler 外验证。

向量加法不使用 Tensor Core，其 Tensor 指标为 0 不能用于判断 MoE GEMM 的 Tensor Core 利用率。本次测试只证明相关采集链路可用，没有得到新的 MoE 算子瓶颈结论。

## 复现方式

本次临时目录为 `/tmp/kda-compat-20261020`。新版工具临时复制到该目录的 `ncu2026/target/linux-desktop-glibc_2_11_3-x64/`，对应 sections 在 `ncu2026/sections/`。

```bash
cd /tmp/kda-compat-20261020
/usr/local/cuda-12.3/bin/nvcc -O3 -std=c++17 -lineinfo -arch=sm_89 vector_add.cu -o vector_add
./vector_add

# 只采集最后一组 N=4194304 的一次 launch；先前每组有 111 次 launch。
./ncu2026/target/linux-desktop-glibc_2_11_3-x64/ncu \
  --set full --kernel-name regex:vector_add_kernel \
  --launch-skip 777 --launch-count 1 --force-overwrite -o modern ./vector_add

PYTHONPATH=/opt/nvidia/nsight-compute/2023.3.1/extras/python \
PYTHONDONTWRITEBYTECODE=1 /home/jyp/projects/MinivLLM/.venv/bin/python \
  /home/jyp/projects/moe_kernels/kda/skills/ncu-report-skill/helpers/analyze_reports.py \
  --run-dir modern-analysis --report modern.ncu-rep --tag sm89

nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --force-overwrite=true -o systems ./vector_add
nsys stats --report cuda_gpu_kern_sum,cuda_api_sum --format csv systems.nsys-rep

# 条件图样例使用与现有 MoE bridge 相同的编译器/runtime 组合。
/usr/local/cuda-12.3/bin/nvcc -O3 -lineinfo -arch=sm_89 --cudart=none \
  -I/home/jyp/projects/MinivLLM/.venv/lib/python3.11/site-packages/nvidia/cuda_runtime/include \
  conditional.cu \
  -L/home/jyp/projects/MinivLLM/.venv/lib/python3.11/site-packages/nvidia/cuda_runtime/lib \
  -l:libcudart.so.12 -Xlinker -rpath -Xlinker \
  /home/jyp/projects/MinivLLM/.venv/lib/python3.11/site-packages/nvidia/cuda_runtime/lib \
  -o conditional
./conditional
./ncu2026/target/linux-desktop-glibc_2_11_3-x64/ncu \
  --set basic --graph-profiling node --kernel-name regex:branch \
  --launch-count 1 --force-overwrite -o conditional-branch ./conditional
```

复现实测失败路径：将最后一条命令中的 `--kernel-name regex:branch` 去掉，设置 `--launch-count 2`，输出到另一报告名。本机该路径在采集 `choose` 时失败，不能把产生的部分报告计为通过。

## 证据与后续使用

证据目录：[artifacts/profiles/kda_compatibility_20261020](../artifacts/profiles/kda_compatibility_20261020/)。保存源代码、成功/失败日志、NCU/Systems 原始报告、指标 JSON/CSV 与 `metadata.json`，不保存复制的工具二进制。临时目录可清理，持久记录可以保留；复现时需重新准备无空格目录下的工具。

建议后续为 MoE 建立单独的 KDA 实验任务，固定 `SM89 / FP16 / 当前精度门槛 / 当前稳定后端`，先定位一条具体 kernel 路径，再提交候选。KDA 用于组织假设、证据和验收，不意味着应重新实现已完成的整个后端，也不预设还能获得明显加速。
