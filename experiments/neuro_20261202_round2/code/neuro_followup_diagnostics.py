"""Selected-checkpoint activity and learned adaptation parameters for round2."""
import json
import math
from pathlib import Path
import numpy as np
import torch
from neuro_followup import Data,build_model,evaluate

root=Path(__file__).resolve().parents[1]
destination=root/'results/diagnostics'
destination.mkdir(exist_ok=False)
torch.set_num_threads(2)
arms={64:('brf_detached','brf_adaptive'),16:('mlp','oscillator','brf','brf_detached','brf_adaptive')}


def describe(values):
    values=np.asarray(values,dtype=np.float64)
    assert np.isfinite(values).all()
    return dict(mean=float(values.mean()),std=float(values.std()),min=float(values.min()),
                q25=float(np.quantile(values,.25)),median=float(np.median(values)),
                q75=float(np.quantile(values,.75)),max=float(values.max()))


results={}
arrays={}
for length,names in arms.items():
    for arm in names:
        name=f'parity{length}_{arm}'
        selected=torch.load(root/f'results/{name}/best.pt',map_location='cuda',weights_only=False)
        model,_,digest=build_model(length,arm)
        assert digest==selected['config']['common_initial_sha256']
        model.load_state_dict(selected['model'],strict=True);model.eval()
        activations=[];histories=[]
        def observe(module,args,output):
            if arm=='mlp':activation=output
            else:
                activation,_=output
                if args[1][2] is not None:histories.append(args[1][2].detach().cpu().numpy())
            activations.append(activation.detach().cpu().numpy())
        handle=model.trace_processor.register_forward_hook(observe)
        with torch.no_grad():model(Data(length).validation[0][:128].cuda())
        handle.remove()
        assert len(activations)==25
        values=np.stack(activations)
        row=dict(selected_step=selected['step'],samples=128,
                 activation_rms=float(np.sqrt(np.mean(values**2))),
                 saturation_fraction=float(np.mean(np.abs(values)>.95)))
        assert np.isfinite(values).all()
        if arm!='mlp':
            neuron=model.trace_processor
            radius=(.99*neuron.radius_logit.sigmoid()).detach().cpu().numpy()
            phase=(np.pi*neuron.angle_logit.sigmoid()).detach().cpu().numpy()
            row.update(radius=describe(radius),period_ticks=describe(2*np.pi/phase))
            if histories:
                if arm=='brf_adaptive':
                    beta,alpha=neuron.feedback_coefficients()
                    beta=beta.detach().cpu().numpy();alpha=alpha.detach().cpu().numpy()
                else:beta=np.full(512,.9);alpha=np.full(512,.1)
                q=np.stack(histories)
                row.update(q=describe(q),recovery_beta=describe(beta),reset_alpha=describe(alpha),
                           recovery_tau_ticks=describe(-1/np.log(beta)),
                           conditional_25tick_retention=describe(np.exp(-alpha*q.sum(0))),
                           effective_radius=describe(radius[None,None,:]*np.exp(-alpha[None,None,:]*q)))
                arrays[name+'_beta']=beta;arrays[name+'_alpha']=alpha;arrays[name+'_radius']=radius
                if arm=='brf_adaptive':
                    original_beta=neuron.recovery_logit.detach().clone()
                    original_alpha=neuron.reset_logit.detach().clone()
                    interventions={}
                    try:
                        for label,reset_beta,reset_alpha in (
                            ('learned',False,False),('restore_beta',True,False),
                            ('restore_alpha',False,True),('restore_both',True,True)):
                            with torch.no_grad():
                                neuron.recovery_logit.copy_(original_beta)
                                neuron.reset_logit.copy_(original_alpha)
                                if reset_beta:neuron.recovery_logit.fill_(math.log(.4/.09))
                                if reset_alpha:neuron.reset_logit.fill_(math.log(.1/.2))
                            interventions[label]=evaluate(model,*Data(length).validation)
                    finally:
                        with torch.no_grad():
                            neuron.recovery_logit.copy_(original_beta)
                            neuron.reset_logit.copy_(original_alpha)
                    records=[json.loads(line) for line in (root/f'results/{name}/progress.jsonl').read_text().splitlines()]
                    reference=next(item for item in records if item['step']==selected['step'])
                    assert interventions['learned']['accuracy']==reference['accuracy']
                    assert interventions['learned']['exact']==reference['exact']
                    row['restoration_validation']=interventions
                    row['restoration_scope']='Exploratory selected-checkpoint intervention on validation only; non-feedback weights unchanged, checkpoint restored after evaluation. Does not change training or model selection.'
        results[name]=row
        del model,selected
        torch.cuda.empty_cache()
(destination/'metrics.json').write_text(json.dumps(results,indent=2)+'\n')
np.savez_compressed(destination/'parameters.npz',**arrays)
print(json.dumps(dict(status='complete',checkpoints=list(results))),flush=True)
