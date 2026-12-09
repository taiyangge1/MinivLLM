"""Run one GPU engine at a time and preserve existing canonical reports."""
import hashlib,json,subprocess,sys
from pathlib import Path
from myvllm.utils.experiment import source_fingerprint
base=Path('artifacts/experiments/mixed-quantization')
paths=[Path('benchmarks/operators/results/w4_prefill.md'),Path('benchmarks/operators/results/w4_prefill.json'),Path('benchmarks/multimodal/results/quantization.md'),Path('benchmarks/multimodal/results/quantization.json')]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
identity=source_fingerprint();preserved={str(p):sha(p) for p in paths}
source=Path('benchmarks/multimodal/evaluate_mixed_quantization.py')
(base/'sources.json').write_text(json.dumps(dict(source_sha256=identity,source=source.read_text(),preserved_reports=preserved),ensure_ascii=False,indent=2)+'\n')
records=[]
for variant in ['float','awq','kivi4','awq_kivi4']:
 cmd=[sys.executable,'-m','benchmarks.multimodal.evaluate_mixed_quantization','--variant',variant,'--output',str(base/(variant+'.json'))]
 print('START',variant,flush=True)
 with (base/(variant+'.log')).open('w') as f:
  p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
  for line in p.stdout:f.write(line);f.flush();print(line,end='',flush=True)
  rc=p.wait()
 records.append(dict(variant=variant,returncode=rc,command=cmd))
 (base/'jobs.json').write_text(json.dumps(dict(complete=len(records)==4 and all(r['returncode']==0 for r in records),records=records),indent=2)+'\n')
 assert identity==source_fingerprint()
 assert all(sha(Path(p))==s for p,s in preserved.items())
 if rc:raise SystemExit(rc)

subprocess.run([sys.executable,str(base/"reference_anchor.py")],check=True)
