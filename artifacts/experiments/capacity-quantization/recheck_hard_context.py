"""Separate first-use compilation from explicitly warmed 32K generation."""
from pathlib import Path
import hashlib,json
import torch
from benchmarks.multimodal.benchmark_pipeline import hardware
from benchmarks.multimodal.evaluate_capacity_quantization import frozen_data,WorkCounters,run_batch,summarize
from myvllm.multimodal import MultimodalLLM
from myvllm.utils.experiment import ROOT,experiment_report,save_report,source_fingerprint
b=Path('artifacts/experiments/capacity-quantization');original=json.loads((b/'hard-awq_kivi4.json').read_text());data=frozen_data();opts=original['engine_config'];fingerprint=source_fingerprint();torch.set_num_threads(4)
r=dict(complete=False,variant='awq_kivi4',trials=[],hardware_start=hardware())
with MultimodalLLM(ROOT/'artifacts/models/Qwen3-VL-2B-Instruct',**opts) as e:
 c=WorkCounters(e.scheduler);r.update(actual_config=dict(e.config),memory_profile=e.runner.memory_profile)
 print('HARD_WARMUP_BEGIN',flush=True)
 r['warmup']=run_batch(e,c,[data['profiles']['32768'][0]],32,600)
 assert r['warmup']['outcome']=='completed'
 print('HARD_WARMUP_DONE',r['warmup']['seconds'],flush=True)
 for row in data['profiles']['32768'][:2]:
  print('HARD_RECHECK_BEGIN',row['id'],flush=True)
  t=run_batch(e,c,[row],512,600);r['trials'].append(t)
  print('HARD_RECHECK',row['id'],t['outcome'],t['seconds'],t['counters'],flush=True)
  assert t['outcome']=='completed' and t['counters']['preemptions']==0
 r['summary']=summarize(r['trials'])
 r['token_ids_equal_to_initial_trials']=[a['requests'][0]['token_ids']==z['requests'][0]['token_ids'] for a,z in zip(original['trials'],r['trials'])]
assert source_fingerprint()==fingerprint;r.update(complete=True,hardware_end=hardware(),script=Path(__file__).read_text())
save_report(b/'hard-warmed-awq_kivi4.json',experiment_report(r,model=ROOT/'artifacts/models/Qwen3-VL-2B-Instruct',engine_config=opts,workload=dict(prepared_sha256=data['prepared_sha256'],case_ids=[x['id'] for x in data['profiles']['32768'][:2]]),measurement=dict(warmup='one32K request,32output tokens; discarded',output_tokens=512,deadline_seconds=600)))
