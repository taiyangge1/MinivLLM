# 固定图文量化子集与官方评分

当前协议为 `vl-quantization-official200-v2`。评测共408条：VQAv2 validation 200条、TextVQA validation 200条，以及保留的COCO validation描述4条、ARC-Easy test纯文本4条。两个问答任务各200张不同图片、每图只选一道问题，每题保留全部10个人类答案；COCO/ARC仅作为冒烟检查。

校准扩展到68条：COCO train描述32张、TextVQA train文字读取问答32张，加独立文本train 4条。当前默认AWQ由这64张真实图片重新校准；12图旧校准版本只用于同一扩展评测集上的校准消融。

样本沿用首轮少量案例，再扩充：固定seed939，在固定revision的整个split范围抽取24个100行窗口，窗口内候选按确定性哈希排序，去重后选择。它是可复现的窗口抽样，不是完整官方划分分数或严格均匀的独立总体抽样。选择规则在模型运行前固定，未按模型结果筛选。

按数据集图片ID、跨数据集COCO ID、解码RGB内容哈希全局去重；校准/评测不重叠。尤其COCO2017 train和VQAv2的COCO2014 validation来源可能交叉，不能仅靠split名称判断不重叠，必须检查实际图片ID。来源、窗口offset、revision、行号、图片字节/像素SHA256均在[manifest.json](manifest.json)和JSONL。

只下载所选468张图片，不下载完整parquet。图片保存在被git忽略的`artifacts/multimodal/real_data`，保留原始来源和COCO license ID，图片权利遵循原始来源，不随项目重新分发。

来源：

- [COCO](https://huggingface.co/datasets/phiyodr/coco2017)
- [VQAv2](https://huggingface.co/datasets/lmms-lab-encoder/VQAv2)
- [TextVQA](https://huggingface.co/datasets/lmms-lab-encoder/textvqa)

## 官方评分

VQAv2直接调用固定commit的[官方VQAEval](../official/vqa.txt)，仅把两处Python2 print改为Python3语法；TextVQA直接调用固定commit的[官方MMF TextVQAAccuracyEvaluator](../official/textvqa.txt)。源代码逐字保存，附原许可证和[sources.json](../official/sources.json)中的commit、URL、SHA256。

保留两个实现各自的数字、缩写、标点、冠词及归一化条件，未将两者强制统一。按10个标注员留一法计算soft accuracy，1/2/3/至少4个匹配者通常对应0.3/0.6/0.9/1.0信用。具体以原实现为准。未经额外语义改写、答案截取或人工修正；例如`crossing`和`crossing the street`仍可能得分不同。

这些是**固定子集上使用官方规则得到的分数**，不是官方全量排行榜成绩。OCR仅指自然场景文字读取问答，不代表文档OCR。COCO描述继续使用token F1，非官方CIDEr；ARC继续计算选项准确率。固定参考答案的条件NLL仅作辅助，不是通用语料PPL。

## 下载与扩展

新检出项目先执行：

```bash
.venv/bin/python -m benchmarks.multimodal.prepare_real_data
```

已有manifest时，脚本按固定revision/行号恢复缺失图片并校验，不重抽样，不覆盖已有但SHA不符的文件。恢复器按100行分页定位任意原始行号，不再只支持前50行。

从旧16条版本升级时依次执行以下命令；已达到目标数量时不会再次扩样：

```bash
.venv/bin/python -m benchmarks.multimodal.prepare_real_data --expand-evaluation
# 先评测浮点与12图旧AWQ，完成后再扩校准，避免改变旧artifact的数据身份。
.venv/bin/python -m benchmarks.multimodal.prepare_real_data --expand-calibration
.venv/bin/python -m benchmarks.multimodal.calibrate_awq
```

固定校准与参数搜索不读取evaluation.jsonl。扩大校准不改变group128、20点缩放搜索、10点裁剪、每条最多16个激活采样等超参数，也不根据评测分数重新挑选图片。
