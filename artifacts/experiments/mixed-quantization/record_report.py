"""Consolidate mixed batch/length quantization results without changing older reports."""
import gzip
import hashlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from myvllm.utils.experiment import source_fingerprint

ROOT=Path.cwd();base=ROOT/'artifacts/experiments/mixed-quantization';out=ROOT/'benchmarks/multimodal/results'
variants=['float','awq','kivi4','awq_kivi4']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
source=read(base/'sources.json')
prior_operator=read(ROOT/'benchmarks/operators/results/w4_prefill.json')
assert sha(ROOT/prior_operator['checkpoint']['path'])==prior_operator['checkpoint']['sha256']
quantization_identity=dict(checkpoint=prior_operator['checkpoint'],calibration_sha256=sha(ROOT/'artifacts/awq/qwen3-vl-2b/calibration.json'))
runs={v:read(base/f'{v}.json') for v in variants}
assert all(r['complete'] for r in runs.values())
assert source['source_sha256']==source_fingerprint()
assert all(sha(ROOT/p)==h for p,h in source['preserved_reports'].items())
assert len({r['workload']['prepared_sha256'] for r in runs.values()})==1
reference=runs['float'];comparisons={};quality={}
for v,r in runs.items():
 assert r['kv_blocks']==448 and r['actual_engine_config']['max_cached_blocks']==448 and r['preemptions']==0
 assert len(r['performance'])==24 and len(r['quality'])==21
 assert r['metadata']['source_sha256']==source['source_sha256']
 comparisons[v]={}
 for key,row in r['performance'].items():
  a=reference['performance'][key]['summary'];b=row['summary']
  assert b['requests']==24 and b['output_tokens']==24*row['output_tokens']
  assert len(row['rounds'])==3
  comparisons[v][key]=dict(**row['summary'],speedup=b['tokens_per_second']/a['tokens_per_second'],ttft_change_percent=(b['ttft_median_ms']/a['ttft_median_ms']-1)*100,tpot_change_percent=(b['tpot_median_ms']/a['tpot_median_ms']-1)*100,memory_saved_mib=a['peak_allocated_mib']-b['peak_allocated_mib'],round_throughput_min=min(t['tokens_per_second'] for t in row['rounds']),round_throughput_max=max(t['tokens_per_second'] for t in row['rounds']))
 quality[v]={}
 for key,row in r['quality'].items():
  a=reference['quality'][key];assert [x['id'] for x in a['records']]==[x['id'] for x in row['records']]
  assert len(row['records'])==(408 if key=='full_native/b8' else 24)
  groups={}
  for task,g in row['groups'].items():
   groups[task]=dict(**g,delta_vs_float={k:val-a['groups'][task]['scores'][k] for k,val in g['scores'].items()})
  quality[v][key]=dict(groups=groups,cases=len(row['records']),exact_token_agreement_vs_float=sum(x['token_ids']==y['token_ids'] for x,y in zip(a['records'],row['records'])),changes=[dict(id=x['id'],task=x['task'],float_text=x['text'],candidate_text=y['text'],float_scores=x['scores'],candidate_scores=y['scores']) for x,y in zip(a['records'],row['records']) if x['token_ids']!=y['token_ids']])
batch_consistency={}
for v,r in runs.items():
 batch_consistency[v]={}
 for profile in ['native','512','1024','1536','heterogeneous']:
  a=r['quality'][profile+'/b1']['records'];batch_consistency[v][profile]={}
  for batch in [2,4,8]:
   b=r['quality'][profile+f'/b{batch}']['records']
   assert [x['id'] for x in a]==[x['id'] for x in b]
   batch_consistency[v][profile][str(batch)]=dict(cases=len(a),tokens_equal=sum(x['token_ids']==y['token_ids'] for x,y in zip(a,b)))
raw={}
for p in sorted(base.glob('*.json')):
 target=p.with_suffix('.json.gz')
 with gzip.GzipFile(str(target),'wb',mtime=0) as f:f.write(p.read_bytes())
 raw[str(p.relative_to(ROOT))]=dict(sha256=sha(p),gzip=str(target.relative_to(ROOT)),gzip_sha256=sha(target))
anchor_path=base/'reference-anchor.json'
anchor=read(anchor_path) if anchor_path.exists() else None
if anchor:assert anchor['complete']
dataset_identity={name:sha(ROOT/'benchmarks/multimodal/data_real'/name) for name in ['manifest.json','evaluation.jsonl','calibration.jsonl']}
invalid_prior={str(p.relative_to(ROOT)):sha(p) for p in sorted((base/'invalid-capacity-v1').glob('*')) if p.is_file()}
result=dict(memory={v:r['memory_profile'] for v,r in runs.items()},compressed_pages={v:r.get('compressed_pages',0) for v,r in runs.items()},excluded_invalid_prior=invalid_prior,batch_consistency=batch_consistency,dataset_identity=dataset_identity,quantization_identity=quantization_identity,reference_anchor=anchor,complete=True,created_utc=datetime.now(timezone.utc).isoformat(),source_sha256=source['source_sha256'],protocol='mixed-quantization-v2-fixed-capacity',model='Qwen3-VL-2B-Instruct',configuration=reference['engine_config'],prepared_sha256=reference['workload']['prepared_sha256'],performance=comparisons,quality=quality,raw_artifacts=raw,preserved_reports=source['preserved_reports'],sources={'benchmark':source['source'],'report_builder':Path(__file__).read_text(),**{name:(base/name).read_text() for name in ['run_matrix.py','reference_anchor.py','validate_results.py','preflight.py']}},limitations=['Single laptop GPU, clocks not locked, sequential variant order; small timing differences are not established wins.','24 stress quality cases are reused across lengths and batches; padding does not create independent samples.','Performance cells each reuse 8 requests; 3 rounds do not justify population p95/p99.','Batch size is submitted closed-loop concurrency, not continuous production arrival.','All variants use 448 KV blocks and graph capacity8; peak allocated includes common reserved capacity.'])
(out/'mixed_quantization.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
lines=['# 混合图文、混合长度与批大小量化对照','',f'完成日期：{result["created_utc"]}。模型Qwen3-VL-2B-Instruct；本报告比较量化方案，不改变AWQ校准参数。原模型量化和算子报告均保留。','', '## 协议修正', '', '首轮请求max_cached_blocks512，但该配置只是封顶值，浮点实际被显存预算限制为325块，最长batch8出现缓存压力风险。该轮数据全部作废，归档invalid-capacity-v1，不参与本报告。正式重测统一实际448块，在初始化和最终校验中断言实际容量与零抢占；未改动生产调度/分配逻辑。', '', '## 协议与覆盖','', '- 对照：FP16、AWQ W4A16、KIVI4、AWQ+KIVI4。视觉编码器及融合模块保持FP16；AWQ为既有真实图像校准的对称group128 W4A16。KIVI的K/V均4bit、group32、residual64、量化元数据FP16；本轮不测试KIVI2。', '- 批大小1/2/4/8；自然长度、约512/1024/1536输入token，以及批内长短混合。输入长度包含图像占位token；长上下文由无关背景文字填充，原真实图像、问题与答案保留。实际长度在JSON逐条列出。', '- 每个性能单元8条固定请求：纯文本、图像描述、VQA、OCR各2条，6图文+2纯文本。batch4/8每批含四类任务；batch2为文本+VQA或描述+OCR；batch1仅表示跨请求混合。长短混合组batch2/4/8具有批内长度差异，batch1是串行不同长度请求。', '- 每单元完整warmup一遍、测3轮，交替正反批次顺序。共24个单元：20个批大小×长度组合输出16token，加4个长短混合组合输出64token。强制固定输出，仅性能使用ignore_eos。', '- 质量：全部408条原始样本按任务交错后batch8正常EOS生成；另24条固定压力子集（文本4、描述4、VQA8、OCR8），在5长度×4batch下各测一次。每方案888次质量生成，独立原始样本仍为408条。统一max_tokens48，不使用固定长度性能输出评分。', '- 各方案均2048最大上下文、448个KV块、block32、图容量8、chunk128、每步512token预算，vision cache关闭，MLP策略legacy。实际分配448块并逐方案断言，GPU预算上限95%；全程抢占计数必须为0。容量足以容纳本轮最长batch8，不以不同容量制造量化优势。所有batch均共用图容量8，因此batch1显存不是专为单并发缩减配置的最低显存；每方案单实例顺序执行，显存含此前负载留下的可复用缓存。','', '## 吞吐：全部24个单元','', '吞吐包含图像预处理、数据搬运、视觉编码、prefill及decode；×表示相对同单元FP16，非相对旧报告。','', '| 输入类型 | batch | 输出token/请求 | FP16 tok/s | AWQ × | KIVI4 × | AWQ+KIVI4 × |','|---|---:|---:|---:|---:|---:|---:|']
for key,row in reference['performance'].items():
 vals=[comparisons[v][key] for v in variants]
 lines.append(f'| {row["profile"]} | {row["batch"]} | {row["output_tokens"]} | {vals[0]["tokens_per_second"]:.2f} | {vals[1]["speedup"]:.3f} | {vals[2]["speedup"]:.3f} | {vals[3]["speedup"]:.3f} |')
lines+=['', '## TTFT与TPOT','', '以下为实际请求TTFT/TPOT中位数（ms），不把吞吐倒数当作请求延迟。长短混合时TPOT包含其他请求prefill的干扰，并非隔离的decode内核耗时。完整数据在JSON；此表列batch1/8边界及混合输出长度。','', '| 负载 | FP16 TTFT / TPOT | AWQ | KIVI4 | AWQ+KIVI4 |','|---|---:|---:|---:|---:|']
for key,row in reference['performance'].items():
 if row['batch'] not in (1,8):continue
 cells=[f'{comparisons[v][key]["ttft_median_ms"]:.2f} / {comparisons[v][key]["tpot_median_ms"]:.2f}' for v in variants]
 lines.append('| '+key+' | '+' | '.join(cells)+' |')
lines+=['','## 显存','', '峰值为每个单元重置计数后的torch CUDA allocated；包含模型、KV容量、图和临时张量，不等于KV有效载荷或nvidia-smi总占用。checkpoint加载峰值和初始化后分配见原始memory_profile；运行峰值不能当作完整冷启动峰值。','', '| 配置 | 模型权重MiB | KV存储MiB | 自然长度 b1 峰值MiB | 1536 b8 峰值MiB | 混合 b8 输出64 峰值MiB |','|---|---:|---:|---:|---:|---:|']
for v in variants:lines.append('| '+v+f' | {runs[v]["memory_profile"]["model_weight_bytes"]/2**20:.2f} | {runs[v]["memory_profile"]["kv_bytes"]/2**20:.2f} | '+' | '.join(f'{comparisons[v][key]["peak_allocated_mib"]:.2f}' for key in ['native/b1/out16','1536/b8/out16','heterogeneous/b8/out64'])+' |')
kv=runs['kivi4']['memory_profile']
lines+=['', f'KIVI4 KV细分：packed数据{kv["kv_packed_bytes"]/2**20:.2f}MiB、元数据/映射{kv["kv_metadata_bytes"]/2**20:.2f}MiB、浮点暂存{kv["kv_staging_bytes"]/2**20:.2f}MiB；合计{kv["kv_bytes"]/2**20:.2f}MiB，相对FP16 KV有效压缩{runs["float"]["memory_profile"]["kv_bytes"]/kv["kv_bytes"]:.2f}倍。相比小容量旧负载，本轮448块使KV节省接近1GiB；整机降幅仍受浮点模型权重影响。', '']
lines+=['','## 全部408条原始样本：batch8质量','', '| 配置 | VQAv2官方分数 | TextVQA官方分数 | ARC准确率 | 描述token F1 | 与FP16 token完全一致 |','|---|---:|---:|---:|---:|---:|']
for v in variants:
 q=quality[v]['full_native/b8'];g=q['groups']
 lines.append(f'| {v} | {g["vqa"]["scores"]["official_accuracy"]:.4f} | {g["ocr"]["scores"]["official_accuracy"]:.4f} | {g["text"]["scores"]["option_accuracy"]:.4f} | {g["caption"]["scores"]["caption_token_f1"]:.4f} | {q["exact_token_agreement_vs_float"]}/408 |')
lines+=['','408条中只有4条纯文本和4条描述，后续batch大多是VQA/OCR图文请求；不能称每个batch都有纯文本。描述token F1仅为代理指标；VQA/OCR调用既有官方评分实现，但子集不是官方完整集成绩。','', '## 长短混合压力子集的质量','', '各单元仅24条，其中VQA/OCR各8条，评分粒度粗；只用于检查批大小和上下文变化，不能据此证明量化质量普遍等价。以下每格为VQA / OCR官方评分。','', '| 长度 / batch | FP16 | AWQ | KIVI4 | AWQ+KIVI4 |','|---|---:|---:|---:|---:|']
for key in reference['quality']:
 if key=='full_native/b8':continue
 cells=[f'{quality[v][key]["groups"]["vqa"]["scores"]["official_accuracy"]:.4f} / {quality[v][key]["groups"]["ocr"]["scores"]["official_accuracy"]:.4f}' for v in variants]
 lines.append('| '+key+' | '+' | '.join(cells)+' |')
lines+=['','## 批大小变化的输出一致性', '', '下表为同方案、同压力输入的batch8相对batch1完全相同token序列的数量（24条）。batch2/4结果亦存JSON。不同矩阵归约可能改变近似并列token，因此不能仅凭输出不一致认定缓存错误。', '', '| 输入类型 | FP16 | AWQ | KIVI4 | AWQ+KIVI4 |', '|---|---:|---:|---:|---:|', *['| '+profile+' | '+' | '.join(str(batch_consistency[v][profile]['8']['tokens_equal'])+'/24' for v in variants)+' |' for profile in ['native','512','1024','1536','heterogeneous']], '', '## 取舍与统计限制','', '取舍见开头实测结论。每个单元仅8条固定请求、3个计时轮次；JSON保留每轮吞吐范围。未锁频且方案顺序执行，小幅差异不能认定稳定提升。填充文字会影响浮点模型本身的答案，应在同一输入长度、同一batch下比较量化与FP16，不能将相对原短输入的变化都归因于量化。','', '这里是闭环批请求测试，不包含随机到达、排队SLO或开放式服务负载；batch8通过只说明支持范围内本组配置可运行，不代表测出了显存或并发上限。','', '## 浮点回测与运行顺序漂移', '', *([f"- {key}：末尾浮点回测吞吐相对首轮{c['throughput_drift_percent']:+.2f}%。" for key,c in anchor['cells'].items()] if anchor else ['尚无末尾浮点回测，方案顺序执行的漂移限制仍适用。']), '', '回测不混入首轮FP16汇总；只用于检查跨方案计时的可比性。', '', '## 复现与原始证据','', '```bash', 'PYTHONPATH=. .venv/bin/python artifacts/experiments/mixed-quantization/run_matrix.py', 'PYTHONPATH=. .venv/bin/python artifacts/experiments/mixed-quantization/record_report.py', '```','', '原始输入、逐请求输出与分数、计时轮次、硬件遥测、源码身份和SHA索引在`artifacts/experiments/mixed-quantization`及同名JSON。既有报告SHA已经验证未变。']
lead=['## 实测结论', '', '本轮96个性能单元、3552次正常EOS质量生成均完成；独立原始质量样本为408条。所有正式结果实际448个KV块、零抢占。', '']
for v in variants[1:]:
 a=comparisons[v]['heterogeneous/b1/out64'];b=comparisons[v]['heterogeneous/b8/out64']
 full=quality[v]['full_native/b8']['groups'];baseq=quality['float']['full_native/b8']['groups']
 vd=(full['vqa']['scores']['official_accuracy']-baseq['vqa']['scores']['official_accuracy'])*100
 od=(full['ocr']['scores']['official_accuracy']-baseq['ocr']['scores']['official_accuracy'])*100
 lead.append(f'- {v}：长短混合、输出64token时，batch1吞吐{a["speedup"]:.3f}×、batch8吞吐{b["speedup"]:.3f}×；batch8运行峰值{b["peak_allocated_mib"]:.1f}MiB。全部原始样本VQA/OCR相对FP16分别{vd:+.2f}/{od:+.2f}个百分点。')
lead+=['', 'AWQ适合作为本轮低并发生成的性能/显存选项，需要接受质量损失；batch4/8和长输入负载没有普遍的端到端吞吐收益。KIVI4主要提供KV容量/显存收益，当前实现有时延代价；与AWQ叠加进一步省显存，但不保证速度叠加。是否启用应按目标负载与可接受质量损失选择，不修改项目浮点默认值。', '', '24条压力子集中，AWQ在1024/1536输入下VQA为0.5375，FP16为0.7750（均仅8条VQA）；各batch一致。该现象提示长上下文质量敏感性，需要用更大、真实语义的长图文集确认，并评估长图文校准，不能据8条样本认定总体下降23.75个百分点。KIVI4在原始200条VQA上的小幅上浮也不代表量化普遍提高质量。', '']
i=lines.index('## 协议修正');lines[i:i]=lead
(out/'mixed_quantization.md').write_text('\n'.join(lines)+'\n')
print('RECORDED mixed_quantization.md/json')
