"""Regressions for source BRF equations, SHD interfaces, and matched initialization."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from neuro_mechanisms import canonical_brf
from neuro_shd import GainRF

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"brf_official"))
from snn.models.resonaternns import SimpleResRNN, SimpleVanillaRFRNN
from snn.modules.rf import BRFCell, rf_update

torch.set_num_threads(2)
torch.manual_seed(412)
cell=BRFCell(1,1,adaptive_omega=False,omega=10.,adaptive_b_offset=False,b_offset=1.)
with torch.no_grad():cell.linear.weight.fill_(1.)
state=tuple(torch.zeros(1,1) for _ in range(4))
voltage,events,history=[],[],[]
with torch.no_grad():
    for _ in range(1000):
        state=cell(torch.ones(1,1)*20,state)
        events.append(float(state[0]));voltage.append(float(state[1]));history.append(float(state[3]))
v,z,q=canonical_brf(np.ones(1000)*20)
np.testing.assert_array_equal(events,z)
np.testing.assert_allclose(voltage,v,rtol=1e-4,atol=1e-5)
np.testing.assert_allclose(history,q,rtol=1e-4,atol=1e-5)

kwargs=dict(input_size=700,hidden_size=128,output_size=20,
            adaptive_omega_a=5.,adaptive_omega_b=10.,adaptive_b_offset_a=2.,adaptive_b_offset_b=3.)
base=SimpleResRNN(**kwargs)
initial={k:v.detach().clone() for k,v in base.state_dict().items()}
for arm in ("rf","brf","gain","fixed"):
    model=SimpleVanillaRFRNN(**kwargs) if arm=="rf" else SimpleResRNN(**kwargs)
    model.load_state_dict(initial,strict=True)
    if arm in ("gain","fixed"):model.hidden=GainRF(model.hidden,adaptive=arm=="gain")
    assert all(torch.equal(value,initial[key]) for key,value in model.state_dict().items())
    model=torch.jit.script(model.cuda())
    x=(torch.rand(30,2,700,device="cuda")<.1).float()
    # Match the benchmark's validation-before-training order; TorchScript constants
    # created under inference_mode can otherwise poison the later autograd path.
    with torch.no_grad():
        evaluation=model(x)[0]
        assert evaluation.shape==(30,2,20) and evaluation.isfinite().all()
    output,_,spikes=model(x)
    assert output.shape==(30,2,20) and output.isfinite().all() and torch.isfinite(spikes)
    loss=output.log_softmax(-1)[:,:,0].mean()
    loss.backward()
    grads=[p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(g.isfinite().all() for g in grads) and any(g.count_nonzero() for g in grads)
    with torch.inference_mode():
        ref=model(x)[0]
        changed=x.clone();changed[:,1]=1-changed[:,1]
        torch.testing.assert_close(ref[:,0],model(changed)[0][:,0])
        torch.testing.assert_close(ref,model(x)[0],atol=0,rtol=0)
    print("PASS SHD",arm,"scripted forward/backward, reset, sample isolation",flush=True)
hashes=[]
for arm in ("mlp","oscillator","brf","gain"):
    cfg=json.loads((ROOT/"results"/f"parity_{arm}"/"config.json").read_text())
    hashes.append(cfg["common_initial_sha256"])
assert len(set(hashes))==1
print("PASS original BRF equations and identical initial shared CTM weights",flush=True)
