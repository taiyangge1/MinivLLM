"""Measure attainable KV capacity at a common total GPU budget."""
import json,sys
from pathlib import Path
import torch
from benchmarks.multimodal.run_quantization import engine_options
from myvllm.multimodal import MultimodalLLM
from myvllm.utils.experiment import ROOT,experiment_report,save_report
v=sys.argv[1];torch.set_num_threads(4)
opts=engine_options(v)|dict(max_model_length=8192,max_num_sequences=8,max_cached_blocks=2048,gpu_memory_utilization=.85,max_num_batched_tokens=512,max_prefill_chunk_tokens=128,awq_prefill_optimized=False,awq_prefill_kernel='legacy')
with MultimodalLLM(ROOT/'artifacts/models/Qwen3-VL-2B-Instruct',**opts) as e:
 result=dict(complete=True,variant=v,actual_config=dict(e.config),memory=e.runner.memory_profile)
 save_report(Path('artifacts/experiments/capacity-quantization')/f'probe-{v}.json',experiment_report(result,engine_config=opts))
 print(v,'BLOCKS',e.config['max_cached_blocks'],'TOKENS',e.config['max_cached_blocks']*32,'ALLOC_MIB',torch.cuda.memory_allocated()/2**20,flush=True)
