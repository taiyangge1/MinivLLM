import json
from pathlib import Path
import torch
from benchmarks.multimodal.evaluate_mixed_quantization import prepare
from benchmarks.multimodal.evaluate_prefill import timed
from benchmarks.multimodal.run_quantization import engine_options,rows
from myvllm.multimodal import MultimodalLLM
from myvllm.utils.experiment import ROOT
opts=engine_options('float')|dict(max_model_length=2048,max_num_sequences=8,max_cached_blocks=448,gpu_memory_utilization=.95,max_num_batched_tokens=512,max_prefill_chunk_tokens=128,awq_prefill_optimized=False,awq_prefill_kernel='legacy')
torch.set_num_threads(4)
with MultimodalLLM(ROOT/'artifacts/models/Qwen3-VL-2B-Instruct',**opts) as e:
 assert e.config['max_cached_blocks']==448,e.config['max_cached_blocks']
 def reject(s):raise AssertionError('Unexpected preemption')
 e.scheduler.preempt=reject
 _,perf=prepare(e.processor,rows())
 for profile in ['native','1536','heterogeneous']:
  t=timed(e,perf[profile],64)
  print('PASS',profile,'actual blocks',e.config['max_cached_blocks'],'peak MiB',t['peak_allocated_bytes']/2**20,flush=True)
 Path('artifacts/experiments/mixed-quantization/preflight.json').write_text(json.dumps(dict(complete=True,actual_blocks=e.config['max_cached_blocks'],memory=e.runner.memory_profile),indent=2)+'\n')
