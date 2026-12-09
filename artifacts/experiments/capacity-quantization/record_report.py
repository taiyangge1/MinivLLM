"""Consolidate capacity evidence, censored outcomes and safe-admission baselines."""
import gzip
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path
from myvllm.utils.experiment import source_fingerprint

root=Path.cwd();base=root/'artifacts/experiments/capacity-quantization';out=root/'benchmarks/multimodal/results'
variants=['float','awq','kivi4','awq_kivi4']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
source=read(base/'sources.json');assert source_fingerprint()==source['source_sha256']
regular={v:read(base/f'capacity-{v}.json') for v in variants}
hard={v:read(base/f'hard-{v}.json') for v in variants}
safe4k={v:read(base/f'safe4k-{v}.json') for v in ['awq','awq_kivi4']}
warmed=read(base/'hard-warmed-awq_kivi4.json')
cold=read(base/'cold-cache-evidence.json')
assert all(r['complete'] for r in [*regular.values(),*hard.values(),*safe4k.values(),warmed])
for r in [*safe4k.values(),warmed]:assert r['metadata']['source_sha256']==source['source_sha256']
assert all(t['counters']['preemptions']==0 for r in safe4k.values() for t in r['trials'])
assert all(sha(root/p)==h for p,h in source['preserved_reports'].items())
assert len({r['workload']['prepared_sha256'] for r in [*regular.values(),*hard.values()]})==1
for r in [*regular.values(),*hard.values()]:assert r['metadata']['source_sha256']==source['source_sha256']
for v,r in regular.items():
 assert len(r['cells'])==7 and all(c['complete'] for c in r['cells'].values())
 assert r['engine_config']['gpu_memory_utilization']==.85
 assert r['cells']['cliff_4k_b8_o512']['planned_requests']==64
 for c in r['cells'].values():
  for t in c['trials']:
   if t['outcome']=='completed':assert all(len(s['token_ids'])==c['output_tokens'] for s in t['requests'])
  if c['summary']['deadline_batches']:assert c['summary']['tokens_per_second'] is None
 assert r['cells']['long_7k_safe_o512']['summary']['counters']['preemptions']==0
 if 'kivi' in v:assert r['compressed_pages']>0
raw={}
for p in sorted(base.glob('*.json')):
 target=p.with_suffix('.json.gz')
 with gzip.GzipFile(str(target),'wb',mtime=0) as f:f.write(p.read_bytes())
 raw[str(p.relative_to(root))]=dict(sha256=sha(p),gzip=str(target.relative_to(root)),gzip_sha256=sha(target))
data_path=root/'benchmarks/multimodal/data_capacity/manifest.json';data=read(data_path)
with gzip.GzipFile(str(base/'manifest.json.gz'),'wb',mtime=0) as f:f.write(data_path.read_bytes())
graph_coverage={v:{key:dict(graph_token_steps=sum(o['metrics'].get('graph_replays',0) for t in cell['trials'] for o in t['requests']),decode_token_steps=sum(max(0,len(o['token_ids'])-1) for t in cell['trials'] for o in t['requests'])) for key,cell in r['cells'].items()} for v,r in regular.items()}
result=dict(graph_coverage=graph_coverage,safe4k=safe4k,hard_warmed=warmed,cold_jit_evidence=cold,complete=True,created_utc=datetime.now(timezone.utc).isoformat(),source_sha256=source['source_sha256'],data=dict(path=str(data_path.relative_to(root)),sha256=sha(data_path),gzip_path=str((base/'manifest.json.gz').relative_to(root)),gzip_sha256=sha(base/'manifest.json.gz'),prepared_sha256=data['prepared_sha256'],distinct_requests_per_profile=64,unique_articles=32,unique_images=32),regular=regular,hard_context=hard,raw_artifacts=raw,preserved_reports=source['preserved_reports'],source_snapshots=source['sources']|{str(base.relative_to(root)/'record_report.py'):Path(__file__).read_text(),**{str((base/name).relative_to(root)):(base/name).read_text() for name in ['evaluate_safe4k.py','recheck_hard_context.py','finish_suite.py','validate_results.py']}},limitations=['Runtime budget .85 of GPU total, includes existing device usage; not a hard process memory quota or a cold-start memory guarantee.','Fixed output256/512 for performance; normal-EOS samples are separate, no automatic factual-quality score.','One pass per cell; individual batch waves retained. Sequential variants, unlocked laptop clocks.','Timeout=180s per regular batch,600s per hard-context request; unattempted requests never counted completed.','Closed-loop concurrency tests, not open-loop service load.'])
(out/'capacity_quantization.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
lines=['# 容量受限下的长图文量化对照','',f'完成时间UTC：{result["created_utc"]}。模型Qwen3-VL-2B-Instruct，RTX4060 Laptop8GB。旧的[等KV容量矩阵](mixed_quantization.md)、模型量化报告及算子报告均保留。','', '## 协议','', '- 四方案使用相同85%总显存预算，KV页上限2048、图容量8、chunk128、每步512token、视觉cache关闭、MLP legacy。实际KV页数允许随权重/KV压缩变化；这与此前统一448页的等容量实验不同。普通上下文上限8192，32K验证上限34816。', '- 固定64条请求：32条文档任务、32条真实单图报告任务，按文本/图片交替。来源为既有32篇WikiText测试文章和32张COCO/VQAv2/TextVQA真实图；不新增下载。文章包按顺序轮转截取，包内不重复文章。图像与文章为独立子任务，未伪造语义配对。', '- 准备1K/4K/7K/批内长短混合/32K五种输入；这不是64×5条独立原始样本。请求要求约300–400词的摘要/分析。性能固定输出256或512token并忽略EOS；另保留7K输入的正常EOS样本（上限768），与性能输出分开。', '- 4K/batch8/512输出主测覆盖64条，其他对照使用其固定前缀；7K/batch8/512输出测同一前8条，并用按实际KV容量计算的安全并发重测同8条。1K/batch4/256输出为对照，末尾重测前8条。', '- 每个普通batch最多180秒，超时取消，记录部分输出和完成情况，并停止该单元剩余未尝试请求；32K单请求上限600秒。超时不是物理OOM，未尝试部分不会算成功；只有整单元成功才报告完整吞吐。', '- 统计抢占次数、真实重复计算token数、累计丢弃KV token数、最大活跃KV块及TTFT/TPOT；CPU整数计数，无trace快照和额外GPU同步。时间包含预处理、视觉、prefill、decode及同步完成，初始化单列。','', '## 实际可用容量','', '| 配置 | 实际KV页 | KV token槽位 | 初始化后allocated MiB | 7K安全并发 |','|---|---:|---:|---:|---:|']
for v,r in regular.items():lines.append(f'| {v} | {r["actual_blocks"]} | {r["actual_token_slots"]} | {r["memory_profile"]["allocated_after_init_bytes"]/2**20:.2f} | {r["safe_admission_batch"]} |')
lines+=['','安全并发按`floor(实际页数 / 单请求最坏页需求)`计算，最多8；相同输入/输出长度下先让基线避免无谓抢占，再评估组合方案的意义。85%是运行时分配预算，包含驱动及其他GPU占用；冷启动仍需先加载浮点checkpoint，不能据此承诺同等容量的更小显卡可加载。','', '## 32K输入＋512输出：单请求可运行性','', '| 配置 | 结果 | 实际KV页 | 完成请求 | 生成token | 计时秒 |','|---|---|---:|---:|---:|---:|']
for v,r in hard.items():
 ts=r['trials'];success=sum(t['completed_requests'] for t in ts);tokens=sum(t['tokens'] for t in ts);seconds=sum(t['seconds'] for t in ts)
 lines.append(f'| {v} | {r["outcome"]} | {r["actual_config"]["max_cached_blocks"]} | {success}/2 | {tokens} | {seconds:.2f} |' if ts else f'| {v} | {r["outcome"]} | {r["actual_config"]["max_cached_blocks"]} | 初始化拒绝 | — | — |')
lines+=['', '初始化拒绝表示现有KV容量小于所需完整上下文，运行时主动报告容量不足；不称为CUDA OOM，也不编造其吞吐。32K试验包括一条纯文本和一条真实图片＋文章请求，逐条提交；成功仅证明可运行，不证明长文事实质量等价。','', '## 32K显式预热复测与首次JIT', '', '首次32K两条计时保留在上表：第一条包含首次形状/内核开销，不作为稳态性能。期间新建203份编译元数据，其中200份名为_prefill；源码中block-table宽度按当前上下文变化，而attention把table_width设为tl.constexpr，证据支持长度驱动的重复特化。缓存mtime不是CPU编译耗时测量，不能把两次差值全部等同编译耗时。', '', '显式预热：同一引擎先完整运行32K输入、32输出，丢弃；再分别测纯文本和图文32K输入、512输出：', '', '| 输入 | 秒 | TTFT秒 | TPOT毫秒 | 生成token | 抢占 |', '|---|---:|---:|---:|---:|---:|', *[f"| {t['ids'][0]} | {t['seconds']:.2f} | {t['requests'][0]['metrics']['ttft_total_ms']/1000:.2f} | {t['requests'][0]['metrics']['tpot_ms']:.2f} | {t['tokens']} | {t['counters']['preemptions']} |" for t in warmed['trials']], '', '预热后结果用于稳态讨论，首次475秒与后续约一分钟的差异另列为发现的问题；本轮未将该JIT问题标为已修复。普通矩阵只有统一1K预热，仍可能包含首次形状开销；性能结论同时查看末尾复测和已预热的安全并发对照。', '', '## 全部容量/吞吐单元','', '| 负载 | 配置 | 并发 | 计划/尝试/完成请求 | tok/s | 秒 | 抢占 | 重算token | 活跃KV峰值 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
keys=list(regular['float']['cells'])
for key in keys:
 for v,r in regular.items():
  c=r['cells'][key];s=c['summary'];rate='—（超时）' if s['tokens_per_second'] is None else f'{s["tokens_per_second"]:.2f}'
  lines.append(f'| {key} | {v} | {c["batch"]} | {c["planned_requests"]}/{s["attempted_requests"]}/{s["completed_requests"]} | {rate} | {s["total_seconds"]:.2f} | {s["counters"]["preemptions"]} | {s["counters"]["recomputed_tokens"]} | {s["peak_live_blocks"]} |')
lines+=['', '## 重算与CUDA Graph覆盖', '', '以下统计4K主测已尝试的请求。Graph覆盖是请求decode token步覆盖，不是GPU时间占比或实际graph launch数。', '', '| 配置 | 重复计算token | 实际/唯一位置计算量 | Graph覆盖decode token步 |', '|---|---:|---:|---:|']
for v,r in regular.items():
 c=r['cells']['cliff_4k_b8_o512']['summary']['counters'];g=graph_coverage[v]['cliff_4k_b8_o512'];ratio=g['graph_token_steps']/max(1,g['decode_token_steps'])*100
 lines.append(f'| {v} | {c["recomputed_tokens"]} | {c["scheduled_tokens"]/max(1,c["scheduled_tokens"]-c["recomputed_tokens"]):.2f}× | {g["graph_token_steps"]}/{g["decode_token_steps"]} ({ratio:.2f}%) |')
lines+=['', '容量压力不只增加KV重算：尚未完成的prefill与decode混合时走prefill路径，减少decode Graph覆盖。这里由计数器和源码路径支持，不据此编造各项时间占比。安全并发对照用于分辨量化容量收益与过载调度代价。', '']
lines+=['', '表中计划/尝试/完成明确区分覆盖范围。超时行的部分token吞吐仅在JSON作诊断，不与成功整单元吞吐直接相除；尚未尝试的样本也不计作模型生成失败。','', '## 7K同8条请求：合理并发基线','', '| 配置 | 固定并发8 tok/s | 安全并发 | 安全并发tok/s | 安全并发抢占 |','|---|---:|---:|---:|']
for v,r in regular.items():
 fixed=r['cells']['long_7k_b8_o512']['summary'];safe=r['cells']['long_7k_safe_o512']['summary']
 def fmt(x):return '超时' if x is None else f'{x:.2f}'
 lines.append(f'| {v} | {fmt(fixed["tokens_per_second"])} | {r["safe_admission_batch"]} | {fmt(safe["tokens_per_second"])} | {safe["counters"]["preemptions"]} |')
lines+=['', '安全并发基线与固定8并发使用同样前8条、同样512输出、相同模型和显存预算。需要同时考虑容量、吞吐与尾部完成时间，不能只以过载基线的重算代价宣称量化更快。','', '## 4K强基线：同16条、512输出、安全并发', '', '| 配置 | 实际KV页 | 安全并发 | 完成请求 | 秒 | tok/s | 抢占 | 重算token |', '|---|---:|---:|---:|---:|---:|---:|---:|', *[f"| {v} | {r['actual_config']['max_cached_blocks']} | {r['batch']} | {r['summary']['completed_requests']}/16 | {r['summary']['total_seconds']:.2f} | {r['summary']['tokens_per_second']:.2f} | {r['summary']['counters']['preemptions']} | {r['summary']['counters']['recomputed_tokens']} |" for v,r in safe4k.items()], '', '该补充对照在普通矩阵结果出来前已记录计划，按容量选择并发，允许纯AWQ避免过载。它与完整64条主测的覆盖数不同；吞吐仅在同16条补充对照内部相除，不能把不同样本数的汇总直接当成配对。', '', '## 请求延迟与显存','', '| 配置 / 负载 | TTFT中位ms | TPOT中位ms | 峰值allocated MiB |','|---|---:|---:|---:|']
for v,r in regular.items():
 for key in ['control_1k_b4_o256','cliff_4k_b8_o512','long_7k_b8_o512','long_7k_safe_o512']:
  s=r['cells'][key]['summary'];m=s['fully_completed_batch_metrics']
  lines.append(f'| {v} / {key} | {m["ttft_median_ms"]:.2f} | {m["tpot_median_ms"]:.2f} | {s["peak_allocated_mib"]:.2f} |' if m else f'| {v} / {key} | — | — | {s["peak_allocated_mib"]:.2f} |')
lines+=['', '延迟仅对完全完成的batch汇总；超时单元若有部分完整batch，该数值只描述该成功部分。TPOT包含混合prefill/重算干扰，不是隔离decode内核耗时；每波完成时间及60秒内完成数见JSON。60秒相对各波提交时刻，不表示64条同时到达后60秒内全部完成。allocated是初始化后重置计数的运行峰值，不是总驱动显存或冷启动峰值。','', '## 正常EOS长任务样本','', '| 配置 | 输入token | 实际生成token | 结束原因 |','|---|---:|---:|---|']
for v,r in regular.items():
 for t in r['normal_eos']:
  o=t['requests'][0];lines.append(f'| {v} | {t["prompt_tokens"][0]} | {len(o["token_ids"])} | {o["finish_reason"]} |')
lines+=['', '长文请求明确要求300–400词，正常EOS结果用于检查任务是否自然产生较长回答；没有将强制512token输出当作质量证明。此前408条原始VQA/OCR质量取舍仍见等容量报告；本轮没有重新校准，也没有自动的长文事实评分。','', '## 复现与限制','', '```bash', '.venv/bin/python -m benchmarks.multimodal.prepare_capacity_data', 'PYTHONPATH=. .venv/bin/python artifacts/experiments/capacity-quantization/run_suite.py', 'PYTHONPATH=. .venv/bin/python artifacts/experiments/capacity-quantization/finish_suite.py', 'PYTHONPATH=. .venv/bin/python artifacts/experiments/capacity-quantization/record_report.py', 'PYTHONPATH=. .venv/bin/python artifacts/experiments/capacity-quantization/validate_results.py', '```','', '实际图重放覆盖的decode token步数亦存JSON；它是请求token步覆盖量，不是共享CUDA Graph的实际launch次数。原始输出、计数器、输入/模型/源码身份、硬件遥测、超时未尝试列表及SHA在`artifacts/experiments/capacity-quantization`和同名JSON。正式流程每单元一遍，批次原始数据保留；笔记本不锁频、方案顺序执行，小幅差异不认定稳定提升。这里只测闭环请求，不是开放式服务SLO。']
lead=[
 '## 结论与采用建议','',
 '- 本轮把性能输出从64扩展到256/512 token，主测为64条请求（32纯文本、32真实图文），并补1K/4K/7K/32K及批内异长对照。长输出是性能压力，不能代替长文质量评分。',
 '- 相同85%总显存预算下，FP16/AWQ/KIVI4/组合分别获得10,400/28,352/30,880/65,536个KV token槽位。组合受2048页协议上限约束，仍未耗尽预算；该数不是硬件最大容量。',
 '- 32K输入＋512输出时，其余三种方案连单请求所需KV容量也不足，初始化主动拒绝；组合完成纯文本和真实图文各一条。显式预热后分别59.92/60.24秒，零抢占、零重算。这是组合可运行性最直接的证据。',
 '- 同64条4K输入、batch8、512输出，FP16/AWQ/KIVI4/组合吞吐分别29.02/52.52/45.79/117.61 tok/s；组合相对过载AWQ为2.24倍。AWQ发生1456次抢占、977,152 token重算，组合均为0。这个加速来自容量改善与避免重算，不能当作内核普遍提速。',
 '- 强基线：同16条4K请求，AWQ按容量降至并发6后140.21 tok/s，组合并发8为124.23 tok/s，组合慢11.39%；运行峰值allocated为5360.57对4623.49 MiB。7K同8条请求改用安全并发后，AWQ/组合总时长58.72/59.90秒，也没有组合吞吐优势。',
 '- 因此保留纯AWQ为常规选择，组合用在上下文超出单请求容量或需要更多并发常驻KV时。调低并发可以改善AWQ吞吐，但无法解决单条32K请求放不下的问题。质量取舍沿用此前408例报告，本轮没有重新校准或证明长文质量等价。',
 '- 另发现32K首次调用的长度特化/JIT问题；首次475.51秒单列，未宣称已修复。新增结果独立记录，旧质量、等容量和算子报告不覆盖。',''
]
lines=lines[:4]+lead+lines[4:]
(out/'capacity_quantization.md').write_text('\n'.join(lines)+'\n')
print('RECORDED capacity_quantization.md/json; old reports preserved')
