"""Diagnose finite-precision drift in algebraic damping-to-radius folding."""
import json
import numpy as np
import torch
from neuro_convert_oscillator import models, root
from neuro_followup import Data

torch.set_num_threads(2)
chosen, brf, osc=models()
q=torch.from_numpy(np.load(root/'results/intervention_v2/profiles.npz')['matched_neuron_q'].reshape(512)).cuda()
d=torch.exp(-.1*q)
state={key:value.clone() for key,value in chosen['model'].items()}
state['trace_processor.radius_logit']=torch.logit(state['trace_processor.radius_logit'].sigmoid()*d)
osc.load_state_dict(state)
def force(module,args):
    drive,h,c=args
    return drive,(h[0],h[1],q.expand_as(h[0])),c
handle=brf.trace_processor.register_forward_pre_hook(force)
x=Data(64).validation[0][:128].cuda()
record={}
with torch.no_grad():
    first, cert, _=brf(x);again, cert_again, _=brf(x);second, cert_second, _=osc(x)
    record['identical_repeat_max_abs']=float((first-again).abs().max())
    record['float32_logits_max_abs_by_tick']=(first-second).abs().amax((0,1)).tolist()
    record['float32_logits_mean_abs']=float((first-second).abs().mean())
    record['float32_argmax_disagreement_fraction']=float((first.reshape(128,64,2,25).argmax(2)!=second.reshape(128,64,2,25).argmax(2)).float().mean())
    c1=brf.trace_processor.coefficients();c2=osc.trace_processor.coefficients()
    record['float32_coefficient_max_abs']=max(float((a*d-b).abs().max()) for a,b in zip(c1,c2))
    h=(torch.randn(128,512,device='cuda'),torch.randn(128,512,device='cuda'),q.expand(128,512))
    drive=torch.randn(128,512,device='cuda')
    a,ha=brf.trace_processor(drive,h,c1);b,hb=osc.trace_processor(drive,(h[0],h[1],None),c2)
    record['float32_single_step_state_max_abs']=max(float((a-b).abs().max()) for a,b in zip(ha[:2],hb[:2]))
handle.remove()
# The upstream positional embedding forces float32, so test algebraic
# equivalence on the recurrent cells in float64 without changing that model.
brf.double();osc.double();qd=q.double();dd=torch.exp(-.1*qd)
with torch.no_grad():
    osc.trace_processor.radius_logit.copy_(torch.logit(brf.trace_processor.radius_logit.sigmoid()*dd))
def force64(module,args):
    drive,h,c=args
    return drive,(h[0],h[1],qd.expand_as(h[0])),c
handle=brf.trace_processor.register_forward_pre_hook(force64)
try:
    with torch.no_grad():
        ca=brf.trace_processor.coefficients();cb=osc.trace_processor.coefficients()
        ha=(torch.zeros(128,512,device='cuda',dtype=torch.float64),)*2+(qd.expand(128,512),)
        hb=(ha[0],ha[1],None)
        differences=[]
        for tick in range(25):
            drive=torch.randn(128,512,device='cuda',dtype=torch.float64)
            a,ha=brf.trace_processor(drive,ha,ca)
            b,hb=osc.trace_processor(drive,hb,cb)
            differences.append(float((a-b).abs().max()))
    record['float64_cell_25tick_max_abs']=max(differences)
    record['device_float64_dtype'] = str(a.dtype)
    record['device_float64_coefficient_max_abs'] = max(float((v*dd-w).abs().max()) for v,w in zip(ca,cb))
finally:handle.remove()
brf.cpu();osc.cpu();qd=qd.cpu();dd=torch.exp(-.1*qd)
with torch.no_grad():
    osc.trace_processor.radius_logit.copy_(torch.logit(brf.trace_processor.radius_logit.sigmoid()*dd))
handle=brf.trace_processor.register_forward_pre_hook(force64)
try:
    with torch.no_grad():
        ca=brf.trace_processor.coefficients();cb=osc.trace_processor.coefficients()
        ha=(torch.zeros(128,512,dtype=torch.float64),)*2+(qd.expand(128,512),)
        hb=(ha[0],ha[1],None);differences=[]
        for tick in range(25):
            drive=torch.randn(128,512,dtype=torch.float64)
            a,ha=brf.trace_processor(drive,ha,ca);b,hb=osc.trace_processor(drive,hb,cb)
            differences.append(float((a-b).abs().max()))
    record['cpu_float64_cell_25tick_max_abs']=max(differences)
    record['cpu_float64_dtype']=str(a.dtype)
finally:handle.remove()
print(json.dumps(record,indent=2),flush=True)
(root/'results/oscillator_conversion/rounding_probe.json').write_text(json.dumps(record,indent=2)+'\n')
