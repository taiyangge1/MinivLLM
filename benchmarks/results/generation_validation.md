# 生成正确性验证

本地 checkpoint：`/home/jyp/huggingface/Qwen3-0.6B`；GPU：RTX 4060 Laptop；
PyTorch 2.9.1+cu128；Transformers 4.57.3。

## 独立参考模型

Transformers eager attention 使用自身 KV cache，Mini-vLLM 分别运行完整 prefill、
chunked/mixed prefill、纯 decode CUDA Graph。模型精度为 FP32。
三个输入分别为 5、11、48 个 token，每个生成 8 个 token：总计比较 72 行完整词表
logits，所有 greedy token 一致，最大绝对误差约 `4.27e-5`。
原始逐请求数据、配置、容差和通过标记见 [reference_alignment.json](reference_alignment.json)。

该验证发现并修复完整 prefill 在 FP32 下默认 TF32 点积导致的误差；现在点积显式
使用 IEEE 精度。未通过放宽容差解决问题。

## 请求与停止语义

CPU 测试覆盖参数校验、top-k/top-p 与 Transformers warper 的边界一致性、greedy
不消耗随机数、请求 seed 与 batch 顺序隔离、重算/序列化后采样步一致，以及跨 token
停止字符串、单 token 内截断、UTF-8 部分字节、停止 token、取消和慢消费者的文本一致性。

真实 GPU 测试覆盖同 seed 请求在单独运行、混合批次、batch 顺序变化、前缀缓存命中和
在线邻居请求加入/取消时的输出一致性，并验证同步/流式停止与最终文本一致。
同 seed 不承诺与 Transformers 随机生成的 token 相同，也不承诺不同设备或精度一致。

完整 CPU/GPU 回归运行 76 项测试，全部通过；Ruff 检查通过。
初始化预热额外覆盖最大采样行数的 top-k/top-p/seed 临时空间，GPU 测试检查实际
采样峰值不超过激活预留和引擎显存预算。超大 top-k 在张量打包前截到词表大小，
另有 CPU 参数打包回归检查。

## 范围

这是上述 checkpoint、短输入和 FP32 参考对齐的实测结论，不代表所有支持模型、
长上下文或低精度均已与参考模型对齐。本次没有采样性能提升的结论：词表排序、
请求级随机数以及流式文本的历史解码都会带来额外成本。
