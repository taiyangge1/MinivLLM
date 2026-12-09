"""Diagnose the two changed batch4 outputs; not a timing benchmark."""
import hashlib,json
from pathlib import Path
import torch
from benchmarks.multimodal.run_quantization import engine_options,request,rows
from myvllm import SamplingParams
from myvllm.layers.rtn import linear
from myvllm.layers.rtn_reference import dequantize_weight
from myvllm.multimodal import MultimodalLLM
from myvllm.utils.experiment import ROOT,experiment_report,save_report,source_fingerprint

@torch.inference_mode()
def main():
 torch.set_num_threads(4);fingerprint=source_fingerprint();data=rows();results=[]
 options=engine_options('awq')|dict(max_model_length=2048,max_num_sequences=4,max_cached_blocks=256,
  max_num_batched_tokens=512,max_prefill_chunk_tokens=128,awq_prefill_optimized=False,awq_prefill_kernel='legacy')
 with MultimodalLLM(ROOT/'artifacts/models/Qwen3-VL-2B-Instruct',**options) as engine:
  first=engine.runner.model.model.layers[0].mlp
  for target,task in [('vqa-238302','vqa'),('ocr-1a8746200ed47472','ocr')]:
   selected=[r for r in data if r['task']==task];i=next(i for i,r in enumerate(selected) if r['id']==target);batch=selected[(i//4)*4:(i//4)*4+4]
   captures=[];logs={};outputs={};backend='legacy'
   def hook(role):
    def compare(module,inputs,actual):
     if backend!='legacy' or inputs[0].shape[0]<64:return
     x=inputs[0];k=x.shape[1];inverse=None if getattr(module,'input_scale_fused',False) else getattr(module,'input_scales',None)
     args=dict(input_scales=inverse,workspace=module._awq_workspace)
     old=linear(x,module.qweight,module.weight_scales,128,module.bias,**args,prefill_kernel=False)
     new=linear(x,module.qweight,module.weight_scales,128,module.bias,**args,prefill_kernel=True)
     dense=dequantize_weight(module.qweight,module.weight_scales,k)
     scaled=x if inverse is None else (x.float()*inverse.float()).half()
     ref=torch.nn.functional.linear(scaled,dense,module.bias)
     def error(a,b):return float((a.float()-b.float()).norm()/b.float().norm())
     assert error(new,ref)<.005 and error(old,ref)<.005
     assert torch.equal(actual,old)
     captures.append(dict(role=role,m=x.shape[0],inline_scale=inverse is not None,
       old_new_equal=torch.equal(old,new),max_absolute_delta=float((old-new).abs().max()),
       relative_l2=error(new,old),legacy_reference_relative_l2=error(old,ref),pipeline_reference_relative_l2=error(new,ref),
       pipeline_reference_equal=torch.equal(new,ref)))
    return compare
   handles=[getattr(first,role).register_forward_hook(hook(role)) for role in ['gate_up','down_proj']]
   sampler=engine.runner.sampler
   class Recorder:
    def __call__(self,logits,*a,**kw):
     if len(logs[backend])<4:logs[backend].append(logits.detach().float().cpu())
     return sampler(logits,*a,**kw)
   engine.runner.sampler=Recorder()
   try:
    for backend in ['legacy','pipeline']:
     for module in engine.runner.model.modules():
      if hasattr(module,'_awq_prefill_kernel'):module._awq_prefill_kernel=backend=='pipeline'
     logs[backend]=[]
     generated=engine.generate_batch([request(r) for r in batch],SamplingParams(temperature=0,max_tokens=16))
     outputs[backend]=[dict(id=r['id'],text=g['text'],token_ids=g['token_ids']) for r,g in zip(batch,generated)]
   finally:
    engine.runner.sampler=sampler
    for h in handles:h.remove()
   logit_comparisons=[]
   for step,(a,b) in enumerate(zip(logs['legacy'],logs['pipeline'])):
    if a.shape!=b.shape:continue
    tops=[]
    for j in range(a.shape[0]):
     av,ai=a[j].topk(2);bv,bi=b[j].topk(2)
     tops.append(dict(row=j,old_top_ids=ai.tolist(),new_top_ids=bi.tolist(),old_top_values=av.tolist(),new_top_values=bv.tolist(),old_top_margin=float(av[0]-av[1])))
    logit_comparisons.append(dict(step=step,shape=list(a.shape),max_absolute_delta=float((a-b).abs().max()),relative_l2=float((a-b).norm()/a.norm()),top2=tops))
   results.append(dict(target=target,batch_ids=[r['id'] for r in batch],outputs=outputs,layer0_projection_checks=captures,logits=logit_comparisons))
 assert fingerprint==source_fingerprint()
 path=Path('artifacts/experiments/w4-prefill-pipeline/difference-probe.json')
 save_report(path,experiment_report(dict(complete=True,results=results,script=Path(__file__).read_text()),engine_config=options,measurement=dict(purpose='Numerical diagnosis only; local dense reference, not production weight caching')))
 print('DIFFERENCE_PROBE_COMPLETE',flush=True)

if __name__=='__main__':main()
