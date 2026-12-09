"""Resume interrupted stress checks, preserving the original completed full-subset passes."""
import faulthandler
import json
from pathlib import Path
import torch
from benchmarks.multimodal.evaluate_prefill import long_workloads, timed, aggregate
from benchmarks.multimodal.run_quantization import rows
from myvllm.multimodal import MultimodalLLM
from myvllm.utils.experiment import ROOT, source_fingerprint
faulthandler.enable()
faulthandler.dump_traceback_later(45, repeat=True)
torch.set_num_threads(4)
p=Path('artifacts/experiments/w4-prefill-pipeline/performance-awq_kivi4.json')
data=json.loads(p.read_text()); fingerprint=source_fingerprint()
opts=data['engine_config']
print('OPTIONS',opts,flush=True)
with MultimodalLLM(ROOT/'artifacts/models/Qwen3-VL-2B-Instruct',**opts) as engine:
 for workload in long_workloads(engine,rows()):
  if workload['name'] in data['stress']:continue
  trials=[]
  for i,b in enumerate(['legacy','pipeline','legacy','pipeline','pipeline','legacy']):
   print('BEGIN',workload['name'],i,b,flush=True)
   for m in engine.runner.model.modules():
    if hasattr(m,'_awq_prefill_kernel'):m._awq_prefill_kernel=b=='pipeline'
   t=timed(engine,workload['rows'],32)
   if i>=2:trials.append(dict(backend=b,trial=t))
  data['stress'][workload['name']]=dict(prompt_tokens=[r['stress_prompt_tokens'] for r in workload['rows']],trials=trials,summary={b:aggregate([t['trial'] for t in trials if t['backend']==b]) for b in ['legacy','pipeline']})
  p.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
assert fingerprint==source_fingerprint()
data['complete']=True
data['stress_resume']=dict(script=Path(__file__).read_text(),source_sha256=fingerprint,reason='Original process CPU spinning before third stress case; full-subset passes retained, remaining stress measured in fresh engine.')
p.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
faulthandler.cancel_dump_traceback_later()
