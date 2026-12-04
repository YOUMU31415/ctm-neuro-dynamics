"""Measure a few synthetic SHD steps without saving or changing trained models."""
import json
import sys
import time
from pathlib import Path
import torch

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'brf_official'))
from snn.models.resonaternns import SimpleResRNN,SimpleVanillaRFRNN

torch.set_num_threads(2)
torch.manual_seed(412)
for name,constructor in [('rf',SimpleVanillaRFRNN),('brf',SimpleResRNN)]:
    model=torch.jit.script(constructor(700,128,20,adaptive_b_offset_a=2.,adaptive_b_offset_b=3.).cuda())
    optimizer=torch.optim.Adam(model.parameters(),lr=.075)
    inp=(torch.rand(250,32,700,device='cuda')<.02).float()
    targets=torch.randint(20,(32,),device='cuda')
    durations=[]
    for step in range(4):
        torch.cuda.synchronize();started=time.monotonic()
        outputs,_,_=model(inp)
        loss=-outputs.log_softmax(-1).gather(-1,targets[None,:,None].expand(250,-1,1)).mean(1).sum()
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        torch.cuda.synchronize();durations.append(time.monotonic()-started)
    print(json.dumps(dict(arm=name,seconds=durations)),flush=True)
