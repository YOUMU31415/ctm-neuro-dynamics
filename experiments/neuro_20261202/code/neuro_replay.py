"""Replay matched observed CTM synapse currents through the candidate cells."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from tasks.mazes.analysis.run import _load_ctm_model
from tasks.mazes.parquet_data import MazeParquet
from neuro_mechanisms import response

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parent


def main():
    torch.set_num_threads(2)
    out=ROOT/"results/replay"
    out.mkdir(exist_ok=False)
    run=PROJECT/"ctm_recurrent/runs/maze39_seed412"
    data=MazeParquet(run/"data/large/test.parquet","test",100,False)
    model=_load_ctm_model(run/"brf50k/oscillator/checkpoint.pt","cpu")
    currents=[]
    def observe(module,args):
        currents.append(args[0].detach().numpy().copy())
    handle=model.trace_processor.register_forward_pre_hook(observe)
    with torch.inference_mode():
        for begin in range(0,32,8):
            model(torch.stack([data[i][0] for i in range(begin,begin+8)]))
    handle.remove()
    current=np.concatenate([np.stack(currents[i:i+75]) for i in range(0,len(currents),75)],axis=1)
    assert current.shape==(75,32,512) and np.isfinite(current).all()
    # Restrict replay to 32 prescribed neuron currents; report the selected indices explicitly.
    channels=np.linspace(0,511,32,dtype=int)
    results={}
    all_outputs={}
    for arm in ("oscillator","brf","gain"):
        outputs=[]
        q_values=[]
        for sample,channel in zip(range(32),channels):
            z,_,q=response(current[:,sample,channel],arm,width=1)
            outputs.append(z[:,0]);q_values.append(q[:,0])
        z=np.stack(outputs,axis=1)
        q=np.stack(q_values,axis=1)
        all_outputs[arm]=z
        results[arm]=dict(output_rms=float(np.sqrt(np.mean(z*z))),
                          output_abs_over_095=float((np.abs(z)>.95).mean()),
                          q_mean=float(q.mean()),q_max=float(q.max()))
    np.savez_compressed(out/"replay.npz",current=current,channels=channels,**all_outputs)
    metadata=dict(source="50k oscillator CTM",samples=32,channels=channels.tolist(),
                  probe_period_ticks=8,period_note="same fixed probe period across cells; not fitted channel frequencies",
                  current_rms=float(np.sqrt(np.mean(current*current))),results=results)
    (out/"metrics.json").write_text(json.dumps(metadata,indent=2)+"\n")
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True)
    axes[0].plot(current[:,0,channels[0]],label="recorded synapse current")
    axes[0].legend();axes[0].set_ylabel("Drive")
    for arm,z in all_outputs.items():axes[1].plot(z[:,0],label=arm)
    axes[1].legend();axes[1].set(xlabel="CTM internal tick",ylabel="Replayed activation")
    fig.tight_layout();fig.savefig(out/"replay.png",dpi=180);plt.close(fig)
    print(json.dumps(metadata),flush=True)


if __name__=="__main__":main()
