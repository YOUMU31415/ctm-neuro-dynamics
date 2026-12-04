"""Validation-only interventions on the frozen round1 BRF-inspired CTM."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from neuro_followup import build_model,Data,evaluate

root=Path(__file__).resolve().parents[1]
out=root/'results/intervention_v2'
out.mkdir(exist_ok=False)
torch.set_num_threads(2)
checkpoint=root.parent/'neuro_20261202/results/parity_brf/best.pt'
before=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
chosen=torch.load(checkpoint,map_location='cuda',weights_only=False)
model,_,digest=build_model(64,'brf')
assert digest==chosen['config']['common_initial_sha256']
model.load_state_dict(chosen['model'],strict=True)
data=Data(64)
train_inputs,train_targets=data.random_batch(torch.Generator().manual_seed(412),512)


def measured(inputs,targets,forced=None,record=False,no_reset=False):
    tick=0;offset=0;current=[];records=[]
    def begin(module,args):
        nonlocal tick,current
        tick=0;current=[]
    def cell(module,args):
        nonlocal tick
        drive,state,coefficients=args
        if record:current.append(state[2].detach().cpu())
        if forced is not None:
            q=forced[tick]
            q=q.expand(len(drive),-1) if q.shape[0]==1 else q[offset:offset+len(drive)]
            args=(drive,(state[0],state[1],q),coefficients)
        tick+=1
        return args
    def end(module,args,output):
        nonlocal offset
        assert tick==25
        if record:records.append(torch.stack(current))
        offset+=len(args[0])
    handles=[model.register_forward_pre_hook(begin),model.trace_processor.register_forward_pre_hook(cell),
             model.register_forward_hook(end)]
    previous=model.trace_processor.brf_reset
    if no_reset:model.trace_processor.brf_reset=0.
    try:result=evaluate(model,inputs,targets)
    finally:
        model.trace_processor.brf_reset=previous
        for handle in handles:handle.remove()
    assert offset==len(inputs)
    return result,torch.cat(records,dim=1) if record else None


_,training_q=measured(train_inputs,train_targets,record=True)
mean_profile=training_q.mean(1,keepdim=True).cuda()
results={}
results['original'],validation_q=measured(*data.validation,record=True)
rows=[json.loads(line) for line in (checkpoint.parent/'progress.jsonl').read_text().splitlines()]
reference=next(r for r in rows if r['step']==chosen['progress'])
assert abs(results['original']['accuracy']-reference['accuracy'])<1e-10
assert results['original']['exact']==reference['exact']
results['remove_reset'],_=measured(*data.validation,no_reset=True)
results['training_mean_profile'],_=measured(*data.validation,forced=mean_profile)
training_damping=torch.exp(-.1*training_q)
matched_time_profile=-training_damping.mean(1,keepdim=True).log()/.1
matched_neuron_constant=-training_damping.mean((0,1),keepdim=True).log()/.1
matched_global_constant=-training_damping.mean().log()/.1
results['mean_damping_time_profile'],_=measured(*data.validation,forced=matched_time_profile.cuda())
results['constant_neuron_damping'],_=measured(*data.validation,forced=matched_neuron_constant.expand(25,1,512).cuda())
results['constant_global_damping'],_=measured(*data.validation,forced=matched_global_constant.expand(25,1,512).cuda())
permutation=torch.randperm(len(data.validation[0]),generator=torch.Generator().manual_seed(6057))
shuffled=validation_q[:,permutation].cuda()
results['shuffle_sample_profiles'],_=measured(*data.validation,forced=shuffled)
# Zero q and zero reset must have exactly the same observable predictions.
zero=torch.zeros_like(mean_profile)
small_inputs=data.validation[0][:128];small_targets=data.validation[1][:128]
a,_=measured(small_inputs,small_targets,forced=zero)
b,_=measured(small_inputs,small_targets,no_reset=True)
assert a==b
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==before
np.savez_compressed(out/'profiles.npz',training_mean_q=mean_profile.cpu().numpy(),
                    training_q_mean=training_q.mean((0,2)).numpy(),
                    matched_time_q=matched_time_profile.numpy(),
                    matched_neuron_q=matched_neuron_constant.numpy(),
                    matched_global_q=matched_global_constant.numpy())
metadata=dict(checkpoint_sha256=before,checkpoint_step=chosen['progress'],
              dataset='round1 validation, 2048 examples; no test-set evaluation',
              calibration='first 512 training-stream inputs, generator seed412',
              shuffle_seed=6057,weights_modified=False,
              constant_global_attenuation=float(training_damping.mean()),
              source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              scope='counterfactual sensitivity of this trained model, not a retrained mechanism ablation',
              checks=['selected validation metric reproduced','zero-q and zero-reset observable equivalence','checkpoint hash unchanged'],
              results=results)
(out/'metrics.json').write_text(json.dumps(metadata,indent=2)+'\n')
fig,ax=plt.subplots(figsize=(9,4))
for name,result in results.items():ax.plot(np.arange(1,65),result['position'],label=name.replace('_',' '))
ax.set(xlabel='Prefix length / bits',ylabel='Validation accuracy',title='Frozen BRF-inspired CTM: feedback interventions')
ax.axhline(.5,color='gray',lw=.6);ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(out/'interventions.png',dpi=180);plt.close(fig)
print(json.dumps({name:dict(accuracy=value['accuracy'],exact=value['exact']) for name,value in results.items()}),flush=True)
