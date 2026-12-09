"""Predeclared strong AWQ baseline: same16 requests, memory-aware admission."""
import json,math,sys
from pathlib import Path
import torch
from benchmarks.multimodal.benchmark_pipeline import hardware
from benchmarks.multimodal.evaluate_capacity_quantization import frozen_data,WorkCounters,run_batch,summarize
from benchmarks.multimodal.run_quantization import engine_options
from myvllm.multimodal import MultimodalLLM
from myvllm.utils.experiment import ROOT,experiment_report,save_report,source_fingerprint
v=sys.argv[1];assert v in ['awq','awq_kivi4'];torch.set_num_threads(4)
b=Path('artifacts/experiments/capacity-quantization');data=frozen_data();fingerprint=source_fingerprint()
opts=engine_options(v)|dict(max_model_length=8192,max_num_sequences=8,max_cached_blocks=2048,gpu_memory_utilization=.85,max_num_batched_tokens=512,max_prefill_chunk_tokens=128,awq_prefill_optimized=False,awq_prefill_kernel='legacy')
r=dict(complete=False,variant=v,trials=[],hardware_start=hardware())
with MultimodalLLM(ROOT/'artifacts/models/Qwen3-VL-2B-Instruct',**opts) as e:
 c=WorkCounters(e.scheduler);r['warmup']=run_batch(e,c,data['profiles']['1024'][:8],32,180)
 selected=data['profiles']['4096'][:16];need=max(math.ceil((x['prompt_tokens']+512)/32) for x in selected);batch=min(8,e.config['max_cached_blocks']//need)
 r.update(actual_config=dict(e.config),batch=batch,required_blocks_per_request=need)
 for i in range(0,len(selected),batch):
  t=run_batch(e,c,selected[i:i+batch],512,180);r['trials'].append(t)
  print('SAFE4K',v,i,t['outcome'],t['seconds'],t['counters'],flush=True)
  assert t['outcome']=='completed' and t['counters']['preemptions']==0
 r['summary']=summarize(r['trials'])
assert fingerprint==source_fingerprint();r.update(complete=True,hardware_end=hardware())
save_report(b/f'safe4k-{v}.json',experiment_report(r,model=ROOT/'artifacts/models/Qwen3-VL-2B-Instruct',engine_config=opts,workload=dict(prepared_sha256=data['prepared_sha256'],case_ids=[x['id'] for x in selected]),measurement=dict(output_tokens=512,admission='memory-aware',planned_before_regular_results=True)))
