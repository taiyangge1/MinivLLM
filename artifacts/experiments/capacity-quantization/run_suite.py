"""Sequential GPU evaluation; no model/report mutation and no hidden retries."""
import hashlib,json,subprocess,sys
from pathlib import Path
from myvllm.utils.experiment import source_fingerprint
b=Path('artifacts/experiments/capacity-quantization')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
preserved={str(p):sha(p) for p in Path('benchmarks/multimodal/results').glob('*') if p.is_file()}
preserved.update({str(p):sha(p) for p in Path('benchmarks/operators/results').glob('*') if p.is_file()})
sources=['benchmarks/multimodal/evaluate_capacity_quantization.py','benchmarks/multimodal/prepare_capacity_data.py',str(b/'evaluate_hard_context.py'),str(b/'run_suite.py')]
identity=source_fingerprint();(b/'sources.json').write_text(json.dumps(dict(source_sha256=identity,sources={p:Path(p).read_text() for p in sources},preserved_reports=preserved),ensure_ascii=False,indent=2)+'\n')
records=[]
jobs=[('hard',v) for v in ['float','awq','kivi4','awq_kivi4']]+[('regular',v) for v in ['awq_kivi4','awq','float','kivi4']]
for mode,v in jobs:
 cmd=[sys.executable,'-m','benchmarks.multimodal.evaluate_capacity_quantization','--variant',v,'--output',str(b/f'capacity-{v}.json')] if mode=='regular' else [sys.executable,str(b/'evaluate_hard_context.py'),v]
 print('START',mode,v,flush=True)
 log=b/f'{mode}-{v}.log'
 with log.open('w') as f:
  p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
  for line in p.stdout:f.write(line);f.flush();print(line,end='',flush=True)
  rc=p.wait()
 records.append(dict(mode=mode,variant=v,returncode=rc,command=cmd,log=str(log),log_sha256=sha(log)))
 (b/'jobs.json').write_text(json.dumps(dict(complete=len(records)==len(jobs) and all(r['returncode']==0 for r in records),jobs=records),indent=2)+'\n')
 assert identity==source_fingerprint()
 assert all(sha(Path(p))==s for p,s in preserved.items())
 if rc:raise SystemExit(rc)
