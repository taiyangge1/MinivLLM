"""Wait for the GPU suite, then run predeclared strong baselines and warm repeat."""
import json,subprocess,sys,time
from pathlib import Path
b=Path('artifacts/experiments/capacity-quantization')
while True:
 p=b/'jobs.json'
 if p.exists():
  jobs=json.loads(p.read_text())
  if any(j['returncode']!=0 for j in jobs['jobs']):raise SystemExit('Main suite failed; no post-processing')
  if jobs['complete']:break
 time.sleep(5)
records=[]
for name,args in [('safe4k-awq',['evaluate_safe4k.py','awq']),('safe4k-awq_kivi4',['evaluate_safe4k.py','awq_kivi4']),('hard-warmed',['recheck_hard_context.py'])]:
 cmd=[sys.executable,str(b/args[0]),*args[1:]]
 print('POST_START',name,flush=True)
 with (b/(name+'.log')).open('w') as f:
  p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
  for line in p.stdout:f.write(line);f.flush();print(line,end='',flush=True)
  rc=p.wait()
 records.append(dict(name=name,command=cmd,returncode=rc))
 (b/'post-jobs.json').write_text(json.dumps(dict(complete=len(records)==3 and all(x['returncode']==0 for x in records),jobs=records),indent=2)+'\n')
 if rc:raise SystemExit(rc)
