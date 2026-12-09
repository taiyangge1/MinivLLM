"""Build one operator report; preserve all earlier model reports."""
import ast
import gzip
import hashlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from myvllm.multimodal.config import MultimodalConfig
from myvllm.utils.experiment import source_fingerprint

r=Path.cwd();base=r/'artifacts/experiments/w4-prefill-pipeline';out=r/'benchmarks/operators/results'
def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
before=read(base/'before.json')
old=read(base/'before/benchmarks/operators/results/w4_prefill.json')
confirmation=read(base/'confirmation.json');assert confirmation['complete']
ncudir=r/'artifacts/profiles/w4-prefill-pipeline/ncu'
ncu=read(ncudir/'summary.json');assert ncu['complete'] and len(ncu['cases'])==4
quality={v:read(base/f'quality-{v}.json') for v in ['awq','awq_kivi4']}
performance={v:read(base/f'performance-{v}.json') for v in ['awq','awq_kivi4']}
batch_quality={v:read(base/f'batch-quality-{v}.json') for v in ['awq','awq_kivi4']}
assert all(p['complete'] and len(p['records'])==408 for p in quality.values())
assert all(p['complete'] and len(p['stress'])==8 for p in performance.values())
assert all(p['complete'] and len(p['records'])==408 for p in batch_quality.values())
for path,record in before['files'].items():
 if path.startswith('benchmarks/multimodal/results'):assert sha(r/path)==record['sha256']
for path,digest in old['preserved_reports_sha256'].items():assert sha(r/path)==digest
assert sha(r/old['checkpoint']['path'])==old['checkpoint']['sha256']
def kernel_source(text,name):
 tree=ast.parse(text);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
 return ast.get_source_segment(text,node)
old_runtime=(base/'before/src/myvllm/layers/rtn.py').read_text();new_runtime=(r/'src/myvllm/layers/rtn.py').read_text()
for name in ['_gemm','_gemv','_dequantize_weight']:
 assert kernel_source(old_runtime,name)==kernel_source(new_runtime,name)
def comparison(p):
 a,b=p['results']['performance']['legacy'],p['results']['performance']['pipeline']
 return dict(legacy=a,pipeline=b,throughput_change_percent=(b['tokens_per_second']/a['tokens_per_second']-1)*100,
  ttft_reduction_percent=(1-b['ttft_median_ms']/a['ttft_median_ms'])*100,
  by_task=p['results']['by_task'],stress={k:v['summary'] for k,v in p['stress'].items()})
perf={k:comparison(v) for k,v in performance.items()}
quality_summary={}
for v,p in quality.items():
 quality_summary[v]=dict(cases=len(p['records']),tokens_equal=sum(x['token_ids_equal'] for x in p['records']),
  max_nll_absolute_delta=max(x['nll_absolute_delta'] for x in p['records']),by_task=p['results']['quality'])
batch_summary={v:dict(cases=len(p['records']),tokens_equal=sum(x['token_ids_equal'] for x in p['records']),by_task=p['results']['quality']) for v,p in batch_quality.items()}
default=MultimodalConfig.__dataclass_fields__['awq_prefill_kernel'].default
sources=['src/myvllm/layers/rtn.py','src/myvllm/layers/linear.py','src/myvllm/multimodal/config.py','src/myvllm/multimodal/runner.py','benchmarks/operators/optimize_w4_prefill.py','benchmarks/operators/experimental_w4.py','benchmarks/operators/evaluate_pipeline.py','benchmarks/operators/collect_w4_ncu.py','benchmarks/operators/profile_w4_prefill.py','benchmarks/operators/summarize_w4_ncu.py','tests/test_w4_pipeline_gpu.py']
raw={}
for path in sorted(base.glob('*.json')):
 target=path.with_suffix(path.suffix+'.gz')
 with gzip.GzipFile(str(target),'wb',mtime=0) as f:f.write(path.read_bytes())
 raw[str(path.relative_to(r))]=dict(sha256=sha(path),compressed_path=str(target.relative_to(r)),compressed_sha256=sha(target))
for path in [ncudir/'index.json',ncudir/'summary.json']:
 raw[str(path.relative_to(r))]=dict(sha256=sha(path))
probe=read(base/'difference-probe.json');assert probe['complete']
optimization=dict(complete=True,created_utc=datetime.now(timezone.utc).isoformat(),source_sha256=source_fingerprint(),
 default=default,adoption='Explicit opt-in: full-subset batch4 throughput approximately flat; retain legacy default pending broader validation',difference_probe=probe,strategy=dict(gate_up='row group128, no inline scale; stages2 at 128<=M<512',
 down='BN32/stages2 at 64<=M<129, dense from129 when bounded workspace is available; narrow fused fallback below512',
 unchanged='Decode, non-VL callers, asymmetric/group/blocked/inline-scale guards and M512 dense baseline'),
 sources={f:dict(sha256=sha(r/f),text=(r/f).read_text()) for f in sources},
 record_builder=dict(path=str(Path(__file__).relative_to(r)),sha256=sha(Path(__file__))),numerical_cases=56,confirmation=confirmation,ncu=ncu,quality=quality_summary,batch_quality=batch_summary,
 performance=perf,raw_artifacts=raw,preserved_model_reports={f:s for f,s in before['files'].items() if f.startswith('benchmarks/multimodal/results')},
 rejected_dequantization=dict(status='GateUp screened and rejected; Down search interrupted during slow compilation, not counted as completed',
  reason='Broadcast/FP16 decode variants introduced up to208B local allocation per thread at stages2 and regressed; kept as benchmark-only experiment'),
 validation=dict(lint='ruff check and format --check: 13 files passed',gpu_tests='14 passed,159 subtests',cpu_tests='7 passed,1 skipped,7 subtests',
  note='Final lint, artifacts, current-source identity and unchanged kernels checked separately'))
old['optimization']=optimization;old['latest_experiment']='mlp_pipeline_optimization';old['current_source_sha256']=source_fingerprint()
old['status']='optimization_complete';old['scope']='Separate operator baseline diagnosis and measured implementation; model reports preserved'
(out/'w4_prefill.json').write_text(json.dumps(old,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
diagnosis=(base/'before/benchmarks/operators/results/w4_prefill.md').read_text()
diagnosis=diagnosis.split('\n',1)[1]
intro=['# W4A16 prefill 算子优化','',
f'已完成流水线与tile优化、框架接入及完整固定子集验收。当前`awq_prefill_kernel`默认值为`{default}`；显式设置`awq_prefill_kernel="pipeline"`启用新策略。旧的`awq_prefill_optimized`仍关闭，不开启其attention scale fusion。报告与文本／多模态量化报告分开，后两者未覆盖。','',
'## 本次实现与边界','',
'- GateUp [12288,2048]：M128–511采用原数学内核的双阶段流水线；M<128保留原策略，M512以上继续原bounded dense路径。',
'- Down [2048,6144]：M64–128组合BN32与stages2；M≥129在已有workspace内每次反量化后做FP16 GEMM。scratch不足时使用窄tile融合回退，M512以上保留原回退。',
'- 新策略仅作用于VL模块显式标记、对称group128、row布局、输入scale已在生产者融合的上述MLP形状。没有新增常驻FP16权重，量化权重和校准参数未变；通用文本调用默认关闭该标记。','',
'## 四轮普通计时','',
'真实第13层packed权重；7个M、2个角色、4候选，共56个独立数值检查通过。正反交错4轮，包含每次dense反量化开销，GPU未锁频。仅比较本轮配对数据，不能拿旧报告的绝对延迟跨运行相除。','',
'| 角色 | M | 原融合 ms | 本次选择 ms | 延迟下降 | 选择 |','|---|---:|---:|---:|---:|---|']
for row in confirmation['records']:
 m=row['m'];role=row['role'];times=row['timing']
 if m==512:continue
 selected='stages2' if role=='gate_up' and m>=128 else 'bn32_stages2' if role=='down_proj' and m<=128 else 'dense' if role=='down_proj' else 'baseline'
 a,b=times['baseline']['median_ms'],times[selected]['median_ms']
 intro.append(f'| {role} | {m} | {a:.4f} | {b:.4f} | {(1-b/a)*100:.2f}% | {selected} |')
intro+=['','## 硬件指标验证','',
'| 内核 | 实际占用率 | Tensor活动 | eligible warp/scheduler | local L1 sector流量 | shared bank conflicts |','|---|---:|---:|---:|---:|---:|']
for row in ncu['cases']:
 c=row['kernels'][0]['counters'];intro.append(f"| {row['role']} M{row['m']} {row['variant']} | {c['achieved_occupancy_percent']:.2f}% | {c['tensor_active_elapsed_percent']:.2f}% | {c['eligible_warps_per_scheduler']:.3f} | {c['local_l1_sector_bytes']:.0f} B | {c['shared_bank_conflicts']:.0f} |")
intro+=['',
'NCU为预热后的独立kernel replay，L2命中约99%；Tensor活动占比不等于峰值FLOPS利用率，local sector流量不等于DRAM spill字节，profiler内耗时不作为普通计时结果。', '',
'Down组合把寄存器255→168、理论占用率16.7%→25%，同时消除BN64/stages2候选的8B静态local分配和约6.29MB/调用动态sector流量。shared冲突仍存在，已记录，不能宣称所有访存问题均解决。GateUp仍为255寄存器，收益来自重叠与调度，不能写成“降低寄存器实现加速”。','',
'半精度位操作解包／scale广播未采纳：GateUp stages2组合出现最高208B/线程local分配并变慢；Down部分编译过慢已主动中止，结果标记未完成。相关代码仅保留在benchmark实验文件，不进入生产。','',
'## 完整质量验收','',
'固定子集为VQAv2 200、TextVQA 200、COCO描述4、ARC文本4；不是完整上游数据集。batch1比较参考答案NLL及正常EOS生成，batch4另做正常EOS质量比较以覆盖dense分派。VQA/OCR继续使用既有官方评分器。','',
'| 配置 | batch1 token完全相同 | 最大参考NLL绝对差 | batch4 token完全相同 |','|---|---:|---:|---:|']
for v,q in quality_summary.items():intro.append(f"| {v} | {q['tokens_equal']}/408 | {q['max_nll_absolute_delta']:.8g} | {batch_summary[v]['tokens_equal']}/408 |")
intro+=['', 'batch4 AWQ两条输出变化：`vqa-238302`由2变1、`ocr-1a8746200ed47472`由old town变为空格开头的同词，两条官方分数均保持0；其余输出一致。逐层参考与logits诊断见`difference-probe.json`。两组真实输入的Down相对L2差为0.000322–0.000324，新dense路径与独立FP16参考逐值一致；GateUp两路径逐值一致。VQA首token原top2差0.015625，新路径成为并列；OCR原top2已并列，新路径差0.015625。证据支持融合Triton与FP16 GEMM的归约舍入路径差异，未发现解包/布局错误；这不是全模型逐值正确性的证明。不能宣称batch4逐token无损。', '', '| 配置 / batch | VQAv2 原→新 | TextVQA 原→新 |', '|---|---:|---:|']
for v in quality:
 for label,summary in [('1',quality_summary[v]),('4',batch_summary[v])]:
  cells=[]
  for task in ['vqa','ocr']:
   q=summary['by_task'][task]['scores'];metric=next(iter(q['legacy']));cells.append(f"{q['legacy'][metric]:.4f} → {q['pipeline'][metric]:.4f}")
  intro.append(f'| {v} / {label} | '+ ' | '.join(cells)+' |')
intro+=['','## 端到端性能','',
'同一模型实例切换唯一MLP策略标记；decode图的M≤4不受新分派影响，不需要保留两套图。每套先完整warmup一遍，再按legacy/pipeline/pipeline/legacy测4遍。每遍408请求、batch4、固定16输出token，vision cache关闭；以下每个backend汇总两遍。正常EOS质量评测与固定token性能评测分开。','',
'| 配置 | 原吞吐 tok/s | 新吞吐 tok/s | 吞吐变化 | 原TTFT中位 ms | 新TTFT中位 ms |','|---|---:|---:|---:|---:|---:|']
for v,d in perf.items():
 a,b=d['legacy'],d['pipeline'];intro.append(f"| {v} | {a['tokens_per_second']:.2f} | {b['tokens_per_second']:.2f} | {d['throughput_change_percent']:+.2f}% | {a['ttft_median_ms']:.2f} | {b['ttft_median_ms']:.2f} |")
intro+=['', '| 配置 | 长上下文负载 | 原TTFT ms | 新TTFT ms | TTFT下降 |', '|---|---|---:|---:|---:|']
for v,d in perf.items():
 for name,q in d['stress'].items():
  a,b=q['legacy']['ttft_median_ms'],q['pipeline']['ttft_median_ms']
  intro.append(f'| {v} | {name} | {a:.2f} | {b:.2f} | {(1-b/a)*100:+.2f}% |')
intro+=['',
'AWQ+KIVI4的text1024 batch1单点TTFT下降11.64%，其余batch1约1–4%；样本少且未锁频，不能据此宣称稳定两位数收益。各任务吞吐、TTFT/TPOT、8组1024/1536-token的text/mixed与batch1/4压力负载、peak allocated均在JSON。压力集是合成padding场景，和官方质量分开；每backend仅2次压力测量，不报告p95。笔记本未锁频，只读记录温度、功耗与时钟；小幅端到端差异不能解释成稳定普遍提升。','',
'完整batch4质量运行的首层MLP覆盖99次M512及104次M129–511，未覆盖M64–128，因此Down M128约16%算子收益没有直接作用于本轮batch4负载。峰值allocated显存AWQ前后均3071.80MiB，AWQ+KIVI4前后均2497.84MiB；没有新增常驻FP16副本。', '', '## 测试、复现与简历表述','',
'GPU回归14项及159子项通过，覆盖独立dense参考、边界、stride、bias、scratch不足、动态权重/scale、CUDA Graph、inline scale及非对称回归。CPU配置／指标检查7项通过、1项GPU相关跳过。原`_gemm/_gemv/_dequantize_weight`函数体与优化前逐字相同。','',
'```bash',
'.venv/bin/python -m benchmarks.operators.optimize_w4_prefill --names baseline,stages2,bn32_stages2,dense --rows 64,128,129,192,256,384,512 --rounds 4 --output /tmp/w4-confirm.json',
'.venv/bin/python -m benchmarks.operators.collect_w4_ncu --suite pipeline --replay-mode kernel --output-dir artifacts/profiles/w4-prefill-pipeline/ncu',
'.venv/bin/python -m benchmarks.operators.evaluate_pipeline --mode quality --variant awq --output /tmp/w4-quality.json',
'.venv/bin/python -m benchmarks.operators.evaluate_pipeline --mode batch-quality --variant awq --output /tmp/w4-batch-quality.json',
'.venv/bin/python -m benchmarks.operators.evaluate_pipeline --mode performance --variant awq --output /tmp/w4-performance.json',
'```','',
'可用于简历：以NCU和SASS定位W4A16 GEMM低并发与加载依赖，组合N tile和双阶段流水线，将Down M128寄存器255→168并消除候选spill；真实权重微基准取得约16%延迟下降，并完成408例、两种batch及AWQ/KIVI组合质量与官方评分验收。端到端数字应按上表单列，不把内核收益等同于模型吞吐。','',
'所有原始运行及压缩归档位于`artifacts/experiments/w4-prefill-pipeline`，优化前源码与报告在其`before`目录；NCU报告及PTX/CUBIN/SASS在`artifacts/profiles/w4-prefill-pipeline`。SHA、实际运行源码身份、选用与拒绝方案见当前JSON的`optimization`。','',
'## 采用结论与基线归档','', '保留legacy默认，新策略显式启用。内核收益明确，但完整固定子集batch4吞吐变化约0.3%，尚不足以认定普遍端到端收益；batch1长上下文TTFT改善见JSON。原诊断全文和源码已归档到`artifacts/experiments/w4-prefill-pipeline/before`，当前JSON保留原诊断字段及新optimization字段。', '', '压力测试中AWQ+KIVI4原进程在第三个负载前CPU空转，已停止，具体根因未确认，新实例未复现停滞；完整408例性能pass保留，剩余压力项在新实例续测，详见stress_resume与resume-stress.log。各阶段的实际源码快照分别保存在quality-stage-sources和acceptance-stage-sources；最终仅将默认配置改回legacy，验收始终显式创建legacy并切换模块标记。']
(out/'w4_prefill.md').write_text('\n'.join(intro)+'\n')
print('Recorded optimization, all paired quality/performance results and original baseline diagnosis in one report.')
