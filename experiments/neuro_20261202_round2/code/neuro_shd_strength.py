"""Validation-only input-current amplitude sweep using frozen round1 SHD models."""
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

root=Path(__file__).resolve().parents[1]
first=root.parent/'neuro_20261202'
sys.path.insert(0,str(first/'code'))
sys.path.insert(0,str(first/'deps'))
from neuro_shd import GainRF,SimpleResRNN,SimpleVanillaRFRNN,batches

out=root/'results/shd_strength';out.mkdir(exist_ok=False)
factors=(.5,.75,1.,1.25,1.5,2.)
protocol=dict(scope='validation-only physiological stress probe; no training or model selection',
              factors=factors,manipulation='scale external event amplitude before the input linear map; recurrent spikes retain amplitude one',
              dataset='original 815-example SHD validation split',
              reference='https://www.nature.com/articles/s41467-025-60878-z',
              source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
torch.set_num_threads(2)
x=np.load(first/'data/shd_train_4ms.npy',mmap_mode='r')
y=np.load(first/'data/shd_train_labels.npy')
assert x.shape==(8156,250,700) and len(y)==8156
results={}

for arm in ('rf','brf','gain','fixed'):
    folder=first/f'results/shd_{arm}'
    config=json.loads((folder/'config.json').read_text())
    checkpoint=folder/'best.pt';digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    selected=torch.load(checkpoint,map_location='cuda',weights_only=False)
    model=(SimpleVanillaRFRNN if arm=='rf' else SimpleResRNN)(**config['kwargs'])
    if arm in ('gain','fixed'):
        model.hidden=GainRF(model.hidden,adaptive=arm=='gain',fixed_gain=config['fixed_gain'] if arm=='fixed' else 1.)
    model=torch.jit.script(model.cuda()).eval();model.load_state_dict(selected['model'],strict=True)
    indices=np.array(config['validation_indices'])
    assert len(indices)==815
    metrics={}
    with torch.no_grad():
        for factor in factors:
            correct=spikes=loss_sum=0.
            for inp,target in batches(x,y,indices,128):
                outputs,_,activity=model(inp*factor)
                assert outputs.isfinite().all() and torch.isfinite(activity)
                loss=-outputs.log_softmax(-1).gather(-1,target[None,:,None].expand(len(outputs),-1,1)).mean()
                correct+=int((outputs.mean(0).argmax(-1)==target).sum())
                spikes+=float(activity);loss_sum+=float(loss)*len(target)
            metrics[str(factor)]=dict(accuracy=correct/len(indices),spikes_per_example=spikes/len(indices),loss=loss_sum/len(indices))
    previous=[json.loads(line) for line in (folder/'progress.jsonl').read_text().splitlines()]
    reference=next(row['validation'] for row in previous if row['epoch']==selected['epoch'])
    assert metrics['1.0']['accuracy']==reference['accuracy']
    assert metrics['1.0']['spikes_per_example']==reference['spikes_per_example']
    assert abs(metrics['1.0']['loss']-reference['loss'])<1e-5
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==digest
    results[arm]=dict(checkpoint_epoch=selected['epoch'],checkpoint_sha256=digest,validation=metrics)
    print(json.dumps(dict(arm=arm,validation=metrics)),flush=True)
    del model,selected;torch.cuda.empty_cache()
(out/'metrics.json').write_text(json.dumps(results,indent=2)+'\n')
fig,axes=plt.subplots(1,2,figsize=(11,4))
for arm,color in [('rf','#52525b'),('brf','#dc2626'),('gain','#059669'),('fixed','#9333ea')]:
    for ax,metric in zip(axes,('accuracy','spikes_per_example')):
        ax.plot(factors,[results[arm]['validation'][str(v)][metric] for v in factors],'o-',label=arm,color=color)
axes[0].set(xlabel='External input amplitude multiplier',ylabel='Validation accuracy',title='Frozen SHD checkpoints')
axes[1].set(xlabel='External input amplitude multiplier',ylabel='Hidden spikes / example',title='Same 815 validation examples')
for ax in axes:ax.legend(fontsize=9)
fig.tight_layout();fig.savefig(out/'strength_sweep.png',dpi=180);plt.close(fig)
