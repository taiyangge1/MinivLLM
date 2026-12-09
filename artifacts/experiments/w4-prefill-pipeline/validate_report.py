"""Validate persisted acceptance and artifact identities without GPU execution."""
import gzip,hashlib,json
from pathlib import Path
from myvllm.utils.experiment import source_fingerprint
r=Path.cwd();b=r/'artifacts/experiments/w4-prefill-pipeline'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
d=read(r/'benchmarks/operators/results/w4_prefill.json');o=d['optimization']
assert o['complete'] and o['default']=='legacy'
assert o['source_sha256']==source_fingerprint()==d['current_source_sha256']
for path,c in o['sources'].items():assert sha(r/path)==c['sha256']
for path,c in o['raw_artifacts'].items():
 assert sha(r/path)==c['sha256']
 if 'compressed_path' in c:
  assert sha(r/c['compressed_path'])==c['compressed_sha256']
  assert gzip.decompress((r/c['compressed_path']).read_bytes())==(r/path).read_bytes()
for path,digest in d['preserved_reports_sha256'].items():assert sha(r/path)==digest
assert sha(r/d['checkpoint']['path'])==d['checkpoint']['sha256']
for v in ['awq','awq_kivi4']:
 for mode in ['quality','batch-quality']:
  p=read(b/f'{mode}-{v}.json');assert p['complete'] and len(p['records'])==408
  assert len({x['id'] for x in p['records']})==408
  for q in p['results']['quality'].values():assert q['scores']['legacy']==q['scores']['pipeline']
 p=read(b/f'performance-{v}.json');assert p['complete'] and len(p['stress'])==8
 measured=[x for x in p['records'] if not x['warmup']]
 assert [x['backend'] for x in measured]==['legacy','pipeline','pipeline','legacy']
 for x in measured:assert x['summary']['requests']==408 and x['summary']['output_tokens']==6528
for row in o['confirmation']['records']:
 for c in row['correctness'].values():assert c['relative_l2']<.005
assert len(o['confirmation']['records'])==14
assert len(o['ncu']['cases'])==4 and o['difference_probe']['complete']
assert o['record_builder']['sha256']==sha(r/o['record_builder']['path'])
print('PASS: complete paired results, scores, source, checkpoint, preserved reports and compressed artifacts')
