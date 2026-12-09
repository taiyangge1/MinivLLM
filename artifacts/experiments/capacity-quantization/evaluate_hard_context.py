"""Single 32K request feasibility under the same85% runtime GPU budget."""
import json,sys,time
from pathlib import Path
import torch
from benchmarks.multimodal.benchmark_pipeline import hardware
from benchmarks.multimodal.evaluate_capacity_quantization import frozen_data,WorkCounters,run_batch
from benchmarks.multimodal.run_quantization import engine_options
from myvllm.multimodal import MultimodalLLM
from myvllm.utils.experiment import ROOT,experiment_report,save_report,source_fingerprint
v=sys.argv[1];base=Path('artifacts/experiments/capacity-quantization');output=base/f'hard-{v}.json'
torch.set_num_threads(4);fingerprint=source_fingerprint();data=frozen_data()
opts=engine_options(v)|dict(max_model_length=34816,max_num_sequences=8,max_cached_blocks=2048,gpu_memory_utilization=.85,max_num_batched_tokens=512,max_prefill_chunk_tokens=128,awq_prefill_optimized=False,awq_prefill_kernel='legacy')
result=dict(complete=False,variant=v,outcome='initializing',trials=[],hardware_start=hardware(),planned_requests=2)
def save():save_report(output,experiment_report(result,model=ROOT/'artifacts/models/Qwen3-VL-2B-Instruct',engine_config=opts,workload=dict(prepared_sha256=data['prepared_sha256'],profile='32768',cases=[(r['id'],r['prompt_tokens']) for r in data['profiles']['32768'][:2]]),measurement=dict(output_tokens=512,deadline_seconds=600,same_total_gpu_memory_budget=True,clocks_locked=False,timing_excludes_initialization=True)))
# Retain the mutated config even when the constructor correctly rejects its KV capacity.
e=MultimodalLLM.__new__(MultimodalLLM)
try:
 start=time.perf_counter()
 try:
  MultimodalLLM.__init__(e,ROOT/'artifacts/models/Qwen3-VL-2B-Instruct',**opts)
 except RuntimeError as exc:
  result.update(initialization_seconds=time.perf_counter()-start,actual_config=dict(getattr(e,'config',{})),error=str(exc))
  if 'Insufficient GPU memory for the configured full request capacity' in str(exc):
   result.update(outcome='insufficient_kv_capacity',runnable=False,complete=True)
   print('HARD_CAPACITY_REJECT',v,result['actual_config'].get('max_cached_blocks'),flush=True)
  else:raise
 else:
  result.update(initialization_seconds=time.perf_counter()-start,actual_config=dict(e.config),memory_profile=e.runner.memory_profile,runnable=True,outcome='running')
  counters=WorkCounters(e.scheduler);save()
  for row in data['profiles']['32768'][:2]:
   print('HARD_BEGIN',v,row['id'],row['prompt_tokens'],flush=True)
   t=run_batch(e,counters,[row],512,600)
   result['trials'].append(t);save()
   print('HARD_RESULT',v,row['id'],t['outcome'],t['seconds'],t['counters'],flush=True)
   if t['outcome']!='completed':break
  result.update(outcome='completed' if len(result['trials'])==2 and all(t['outcome']=='completed' for t in result['trials']) else 'deadline_exceeded',complete=True)
finally:
 if hasattr(e,'closed') and not e.closed:e.close()
assert fingerprint==source_fingerprint()
result['hardware_end']=hardware();save()
