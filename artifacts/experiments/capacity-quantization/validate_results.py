"""Validate measured coverage, capacity failures, exact work accounting and provenance."""
import gzip,hashlib,json,math
from pathlib import Path
from myvllm.utils.experiment import source_fingerprint
root=Path.cwd();b=root/'artifacts/experiments/capacity-quantization'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
s=read(b/'sources.json');assert source_fingerprint()==s['source_sha256']
for p,h in s['preserved_reports'].items():assert sha(root/p)==h
regular={v:read(b/f'capacity-{v}.json') for v in ['float','awq','kivi4','awq_kivi4']}
hard={v:read(b/f'hard-{v}.json') for v in regular}
hashes=set()
for v,r in regular.items():
 assert r['complete'] and len(r['cells'])==7
 assert r['metadata']['source_sha256']==s['source_sha256']
 hashes.add(r['workload']['prepared_sha256'])
 assert r['engine_config']['gpu_memory_utilization']==.85
 assert r['actual_blocks']==r['actual_engine_config']['max_cached_blocks']
 assert r['safe_admission_batch']==min(8,r['actual_blocks']//241)
 for key,c in r['cells'].items():
  assert c['complete']
  attempted=sum(len(t['ids']) for t in c['trials']);assert attempted+len(c.get('unattempted_ids',[]))==c['planned_requests']
  assert c['summary']['attempted_requests']==attempted
  if c['summary']['deadline_batches']:assert c['summary']['tokens_per_second'] is None
  for t in c['trials']:
   assert t['peak_live_blocks']<=r['actual_blocks']
   if t['outcome']=='completed':
    assert all(len(x['token_ids'])==c['output_tokens'] and x['finish_reason']=='max_tokens' for x in t['requests'])
    expected=sum(t['prompt_tokens'])+len(t['ids'])*(c['output_tokens']-1)
    assert t['counters']['scheduled_tokens']-t['counters']['recomputed_tokens']==expected,(v,key)
 assert r['cells']['cliff_4k_b8_o512']['planned_requests']==64
 assert r['cells']['long_7k_safe_o512']['summary']['counters']['preemptions']==0
 assert len(r['normal_eos'])==2
 for t in r['normal_eos']:
  assert t['outcome']=='completed' and t['requests'][0]['finish_reason'] in ['eos','max_tokens']
 if 'kivi' in v:assert r['compressed_pages']>0
for v,r in hard.items():
 assert r['complete'] and r['metadata']['source_sha256']==s['source_sha256'];hashes.add(r['workload']['prepared_sha256'])
 if r['outcome']=='insufficient_kv_capacity':
  assert not r['runnable'] and not r['trials']
  assert r['actual_config']['max_cached_blocks']*32 < min(n for _,n in r['workload']['cases'])+512
 elif r['outcome']=='completed':
  assert len(r['trials'])==2
  for t in r['trials']:assert t['outcome']=='completed' and t['tokens']==512 and t['counters']['preemptions']==0
 else:assert r['outcome']=='deadline_exceeded'
assert len(hashes)==1
for v in ['awq','awq_kivi4']:
 r=read(b/f'safe4k-{v}.json');assert r['complete'] and r['metadata']['source_sha256']==s['source_sha256']
 assert r['summary']['attempted_requests']==16 and r['summary']['completed_requests']==16
 assert r['summary']['counters']['preemptions']==0
 assert r['batch']==min(8,r['actual_config']['max_cached_blocks']//145)
 for t in r['trials']:assert t['outcome']=='completed' and all(len(o['token_ids'])==512 for o in t['requests'])
w=read(b/'hard-warmed-awq_kivi4.json');assert w['complete'] and w['metadata']['source_sha256']==s['source_sha256']
assert len(w['trials'])==2 and w['warmup']['outcome']=='completed'
for t in w['trials']:assert t['outcome']=='completed' and t['tokens']==512 and t['counters']['preemptions']==0
report=read(root/'benchmarks/multimodal/results/capacity_quantization.json')
assert report['complete'] and report['source_sha256']==s['source_sha256']
for p,c in report['raw_artifacts'].items():
 assert sha(root/p)==c['sha256'] and sha(root/c['gzip'])==c['gzip_sha256']
 assert gzip.decompress((root/c['gzip']).read_bytes())==(root/p).read_bytes()
d=report['data'];assert sha(root/d['path'])==d['sha256']
assert sha(root/d['gzip_path'])==d['gzip_sha256']
assert gzip.decompress((root/d['gzip_path']).read_bytes())==(root/d['path']).read_bytes()
print('PASS: inputs, budget/capacity, output lengths, exact recomputation, censored outcomes, sources, preserved reports and raw checksums')
