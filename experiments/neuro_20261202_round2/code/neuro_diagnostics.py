"""Read-only validation probes on the selected trained checkpoints."""
import json
import math
from pathlib import Path
import random
import numpy as np
import torch
from models.ctm import ContinuousThoughtMachine
from models.recurrent_neuron import RecurrentNeuron
from neuro_train import parity_batch

root=Path(__file__).resolve().parents[1]
out=root/'results/diagnostics'
out.mkdir(exist_ok=False)
torch.set_num_threads(2)

def describe(values):
    a=np.asarray(values)
    assert np.isfinite(a).all()
    return dict(mean=float(a.mean()),std=float(a.std()),min=float(a.min()),
                median=float(np.median(a)),max=float(a.max()))

results={}
for arm in ('mlp','oscillator','brf','gain'):
    torch.manual_seed(412);torch.cuda.manual_seed_all(412)
    np.random.seed(412);random.seed(412)
    chosen=torch.load(root/f'results/parity_{arm}/best.pt',map_location='cpu',weights_only=False)
    model=ContinuousThoughtMachine(**chosen['config']['model']).cuda().eval()
    with torch.no_grad():model(torch.ones(1,64,device='cuda'))
    if arm!='mlp':
        model.trace_processor=RecurrentNeuron(512,True,gain_alpha=2. if arm=='gain' else 0.,brf=arm=='brf').cuda()
        model.register_parameter('start_trace',None)
    model.load_state_dict(chosen['model'],strict=True)
    activations=[];currents=[];histories=[];events=[]
    def observe(module,args,outputs):
        if arm=='mlp':activation=outputs
        else:
            activation,state=outputs
            currents.append(args[0].detach().cpu().numpy())
            if args[1][2] is not None:
                old=args[1][2].detach().cpu().numpy()
                histories.append(old)
                if arm=='brf':events.append(state[2].detach().cpu().numpy()-.9*old)
        activations.append(activation.detach().cpu().numpy())
    hook=model.trace_processor.register_forward_hook(observe)
    inputs,_=parity_batch(torch.Generator().manual_seed(6052),128)
    with torch.inference_mode():model(inputs.cuda())
    hook.remove()
    assert len(activations)==25
    a=np.stack(activations)
    assert np.isfinite(a).all()
    row=dict(checkpoint_step=chosen['progress'],samples=128,ticks=25,
             activation_rms=float(np.sqrt(np.mean(a*a))),
             activation_saturation_fraction=float(np.mean(np.abs(a)>.95)))
    if arm!='mlp':
        rho=(.99*model.trace_processor.radius_logit.sigmoid()).detach().cpu().numpy()
        theta=(math.pi*model.trace_processor.angle_logit.sigmoid()).detach().cpu().numpy()
        row.update(radius=describe(rho),period_ticks=describe(2*math.pi/theta),
                   drive_rms=float(np.sqrt(np.mean(np.stack(currents)**2))))
        if histories:
            q=np.stack(histories)
            row['feedback_q']=describe(q)
            if arm=='brf':
                z=np.stack(events)
                assert np.max(np.minimum(np.abs(z),np.abs(z-1)))<1e-5
                row['event_fraction']=float(z.mean())
                row['conditional_25tick_extra_retention']=describe(np.exp(-.1*q.sum(0)))
                row['effective_radius']=describe(rho[None,None,:]*np.exp(-.1*q))
            else:row['input_gain']=describe(1/(1+2*q))
    results[arm]=row
    del model,chosen
    torch.cuda.empty_cache()
(out/'parity.json').write_text(json.dumps(results,indent=2)+'\n')

results={}
for arm in ('rf','brf','gain','fixed'):
    chosen=torch.load(root/f'results/shd_{arm}/best.pt',map_location='cpu',weights_only=False)
    state=chosen['model']
    omega=state['hidden.omega'].abs().numpy().astype(np.float64)
    offset=state['hidden.b_offset'].abs().numpy().astype(np.float64)
    dt=.01
    if arm=='brf':
        assert (dt*omega<1).all()
        damping=(-1+np.sqrt(1-(dt*omega)**2))/dt-offset
    else:damping=-offset
    pole=1+dt*(damping+1j*omega)
    phase=np.angle(pole)
    positive=phase>0
    results[arm]=dict(checkpoint_epoch=chosen['epoch'],omega=describe(omega),
                      b_offset=describe(offset),zero_activity_pole_radius=describe(np.abs(pole)),
                      zero_activity_unstable_fraction=float(np.mean(np.abs(pole)>=1)),
                      zero_phase_fraction=float(np.mean(~positive)),
                      period_exceeds_250ticks_fraction=float(np.mean(phase<2*math.pi/250)),
                      period_ticks_positive_phase=describe(2*math.pi/phase[positive]) if positive.any() else None)
(out/'shd.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(dict(status='complete',scope='validation activity; checkpoint parameter diagnostics')),flush=True)
