"""Run remaining GPU acceptance jobs sequentially; retain logs and provenance."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from myvllm.utils.experiment import source_fingerprint

base=Path('artifacts/experiments/w4-prefill-pipeline');results=[]
jobs=[('performance','awq'),('quality','awq_kivi4'),('batch-quality','awq_kivi4'),('performance','awq_kivi4')]
for mode,variant in jobs:
 label=f'{mode}-{variant}';output=base/(label+'.json');log=base/(label+'.log')
 command=[sys.executable,'-m','benchmarks.operators.evaluate_pipeline','--mode',mode,'--variant',variant,'--output',str(output)]
 print('START',label,flush=True)
 identity=source_fingerprint()
 with log.open('w') as f:
  p=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
  for line in p.stdout:
   f.write(line);f.flush();print(line,end='',flush=True)
  rc=p.wait()
 results.append(dict(mode=mode,variant=variant,command=command,returncode=rc,source_sha256=identity,log=str(log),log_sha256=hashlib.sha256(log.read_bytes()).hexdigest()))
 (base/'acceptance-jobs.json').write_text(json.dumps(dict(complete=len(results)==len(jobs) and all(r['returncode']==0 for r in results),jobs=results),indent=2)+'\n')
 assert identity==source_fingerprint()
 if rc:raise SystemExit(rc)
 print('DONE',label,flush=True)
