"""Validate mixed evaluation coverage and artifact provenance."""
import gzip,hashlib,json
from pathlib import Path
from myvllm.utils.experiment import source_fingerprint
root=Path.cwd();base=root/'artifacts/experiments/mixed-quantization'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
s=read(base/'sources.json');assert source_fingerprint()==s['source_sha256']
for p,h in s['preserved_reports'].items():assert sha(root/p)==h
runs=[read(base/f'{v}.json') for v in ['float','awq','kivi4','awq_kivi4']]
assert len({r['workload']['prepared_sha256'] for r in runs})==1
for r in runs:
 assert r['complete'] and len(r['performance'])==24 and len(r['quality'])==21
 assert r['metadata']['source_sha256']==s['source_sha256']
 assert r['engine_config']['max_num_sequences']==8 and r['engine_config']['max_cached_blocks']==448
 assert r['kv_blocks']==448 and r['actual_engine_config']['max_cached_blocks']==448 and r['preemptions']==0
 for key,c in r['performance'].items():
  assert len(c['prompt_tokens'])==8 and c['image_requests']==6
  assert set(c['task_counts'].values())=={2}
  assert len(c['rounds'])==3 and c['summary']['requests']==24
  assert c['summary']['output_tokens']==24*c['output_tokens']
  assert all(len(o['token_ids'])==c['output_tokens'] for t in c['trials'] for o in t['requests'])
 for key,c in r['quality'].items():
  assert len(c['records'])==(408 if key=='full_native/b8' else 24)
  assert len({x['id'] for x in c['records']})==len(c['records'])
  assert all(x['finish_reason']!='max_model_length' for x in c['records'])
 if 'kivi' in r['variant']:assert r['compressed_pages']>0
anchor=read(base/'reference-anchor.json');assert anchor['complete'] and anchor['actual_kv_blocks']==448 and len(anchor['cells'])==5
assert anchor['metadata']['source_sha256']==s['source_sha256']
report=read(root/'benchmarks/multimodal/results/mixed_quantization.json')
assert report['complete'] and report['source_sha256']==s['source_sha256']
for p,c in report['raw_artifacts'].items():
 assert sha(root/p)==c['sha256'] and sha(root/c['gzip'])==c['gzip_sha256']
 assert gzip.decompress((root/c['gzip']).read_bytes())==(root/p).read_bytes()
print('PASS: 4 variants × 24 performance cells; 4 × 888 quality generations; matching inputs, complete outputs and report checksums')
