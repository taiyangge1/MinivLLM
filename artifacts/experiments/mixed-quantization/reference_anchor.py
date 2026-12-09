"""Repeat five float cells after the quantized runs to expose run-order drift."""
import json
from pathlib import Path
import torch
from benchmarks.multimodal.benchmark_pipeline import hardware
from benchmarks.multimodal.evaluate_prefill import timed,aggregate
from myvllm.multimodal import MultimodalLLM
from myvllm.utils.experiment import ROOT,experiment_report,save_report,source_fingerprint
base=Path('artifacts/experiments/mixed-quantization');reference=json.loads((base/'float.json').read_text());fingerprint=source_fingerprint()
torch.set_num_threads(4)
result=dict(complete=False,cells={},hardware_start=hardware())
opts=reference['engine_config']
with MultimodalLLM(ROOT/'artifacts/models/Qwen3-VL-2B-Instruct',**opts) as engine:
 assert engine.config['max_cached_blocks']==448
 result['actual_kv_blocks']=448
 def reject_preempt(sequence):raise AssertionError('Anchor cache pressure; reject timing')
 engine.scheduler.preempt=reject_preempt
 for key in ['native/b1/out16','native/b8/out16','1536/b1/out16','1536/b8/out16','heterogeneous/b8/out64']:
  original=reference['performance'][key];selected=reference['workload']['performance_inputs'][original['profile']];batch=original['batch'];trials=[]
  for repeat in range(4):
   chunks=[selected[i:i+batch] for i in range(0,len(selected),batch)]
   if repeat%2:chunks.reverse()
   for chunk in chunks:
    t=timed(engine,chunk,original['output_tokens'])
    if repeat:trials.append(dict(round=repeat,**t))
  summary=aggregate(trials);result['cells'][key]=dict(summary=summary,trials=trials,throughput_drift_percent=(summary['tokens_per_second']/original['summary']['tokens_per_second']-1)*100)
  print('ANCHOR',key,result['cells'][key]['throughput_drift_percent'],flush=True)
assert source_fingerprint()==fingerprint
result.update(complete=True,hardware_end=hardware())
save_report(base/'reference-anchor.json',experiment_report(result,model=ROOT/'artifacts/models/Qwen3-VL-2B-Instruct',engine_config=opts,measurement=dict(purpose='Run-order drift check; same protocol as float cells, not averaged into their original timing')))
