"""Recover final SHD evaluation in a fresh no-grad runtime without retraining."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from neuro_shd import SimpleResRNN,prepare_data,evaluate

root=Path(__file__).resolve().parents[1]
out=root/'results/shd_brf'
assert not (out/'metrics.json').exists()
checkpoint=out/'best.pt'
digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
chosen=torch.load(checkpoint,map_location='cpu',weights_only=False)
rows=[json.loads(line) for line in (out/'progress.jsonl').read_text().splitlines()]
assert rows[-1]['epoch']==20
selected=min(rows,key=lambda r:r['validation']['loss'])
assert selected['epoch']==chosen['epoch']
torch.set_num_threads(2);torch.manual_seed(412);torch.cuda.manual_seed_all(412)
(x,y),(xt,yt)=prepare_data()
base=SimpleResRNN(**chosen['config']['kwargs']).cuda()
model=torch.jit.script(base)
model.load_state_dict(chosen['model'],strict=True)
validation=evaluate(model,x,y,np.array(chosen['config']['validation_indices']))
assert validation['accuracy']==selected['validation']['accuracy']
assert abs(validation['loss']-selected['validation']['loss'])<1e-5
started=time.monotonic()
result=dict(best_epoch=chosen['epoch'],elapsed=rows[-1]['elapsed'],
            parameters=sum(p.numel() for p in model.parameters()),
            test={str(p):evaluate(model,xt,yt,np.arange(len(yt)),p) for p in (0.,.2,.5)},
            evaluation_recovery='Fresh TorchScript instance under no_grad; selected weights unchanged')
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==digest
audit=dict(checkpoint_sha256=digest,selected_epoch=chosen['epoch'],
           stored_validation=selected['validation'],reloaded_validation=validation,
           evaluation_seconds=time.monotonic()-started,training_repeated=False)
(out/'evaluation_recovery.json').write_text(json.dumps(audit,indent=2)+'\n')
(out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
