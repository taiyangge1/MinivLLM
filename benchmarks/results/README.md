# 当前优化版基线

本目录仅保留当前优化版的 `baseline.json` 和本说明。旧基线、历史试验和诊断反事实结果已移出，
不与当前质量／性能测量混用。固定配置见 [baseline_config.json](../baseline_config.json)，
模型／数据／源码身份和完整逐轮结果包含在合并报告中。

```bash
uv run python scripts/run_baseline.py --output /tmp/minivllm-baseline.json \
  --work-dir /tmp/minivllm-baseline-workers
```

报告区分 `complete`／`run_valid` 与 `strict_reference_passed`；已知低精度参考差异不转成通过。
正式实测完成后，本说明的结果表与 `baseline.json` 同步发布。
