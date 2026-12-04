"""Isolate the original BRF refractory-threshold and smooth-reset pathways."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from neuro_mechanisms import canonical_brf

OUT=Path(__file__).resolve().parents[1]/"results/canonical"


def main():
    OUT.mkdir(exist_ok=False)
    settings={"RF stable":(False,False),"threshold only":(True,False),
              "smooth reset only":(False,True),"BRF":(True,True)}
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    time=np.arange(2000)*.01
    frequencies=np.geomspace(.1,10,40)
    amplitudes=[]
    for freq in frequencies:
        v,_,_=canonical_brf(.5*np.sin(2*np.pi*freq*time),False,False)
        amplitudes.append(float(np.std(v[1000:])/np.sqrt(.5)/.5))
    axes[0,0].semilogx(frequencies,amplitudes)
    axes[0,0].set(xlabel="Frequency / Hz (delta=0.01 s)",ylabel="Subthreshold response gain",title="RF subthreshold resonance")
    step=np.zeros(600);step[100:400]=80
    traces={}
    for name,(rp,sr) in settings.items():
        v,z,q=canonical_brf(step,rp,sr)
        traces[name]=dict(spikes=int(z.sum()),first_100ms_spikes=int(z[100:110].sum()),
                          final_100ms_spikes=int(z[390:400].sum()))
        axes[0,1].plot(np.arange(600)*.01,v,label=name)
    axes[0,1].set(xlabel="Time / s",ylabel="Membrane real part",title="Step current and adaptation")
    axes[0,1].legend(fontsize=7)

    intervals=np.arange(1,151)
    paired={}
    for name,(rp,sr) in settings.items():
        response=[]
        for gap in intervals:
            current=np.zeros(400)
            current[10:15]=30
            current[15+gap:20+gap]=30
            _,events,_=canonical_brf(current,rp,sr)
            response.append(int(events[15+gap:25+gap].sum()))
        paired[name]=response
        axes[1,0].plot(intervals*.01,response,label=name)
    axes[1,0].set(xlabel="Gap after first pulse / s",ylabel="Events near second pulse",title="Paired pulse: threshold and resonance")

    levels=np.geomspace(1,300,35)
    gain={}
    for name,(rp,sr) in settings.items():
        rates=[]
        for level in levels:
            _,z,_=canonical_brf(np.ones(2000)*level,rp,sr)
            rates.append(float(z[1000:].sum()/10))
        gain[name]=rates
        axes[1,1].semilogx(levels,rates,label=name)
    axes[1,1].set(xlabel="Constant injected current / model units",ylabel="Steady event rate / s",title="Frequency-current curve")
    fig.tight_layout();fig.savefig(OUT/"canonical_protocols.png",dpi=180);plt.close(fig)
    result=dict(delta_seconds=.01,omega=10.,b_offset=1.,threshold=1.,q_decay=.9,
                resonance_peak_hz=float(frequencies[np.argmax(amplitudes)]),
                levels=levels.tolist(),rates=gain,step_events=traces,paired=paired,
                source="BRF Algorithm 1; RF control uses the same stable boundary")
    (OUT/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"peak_hz":result["resonance_peak_hz"],"step_events":traces}),flush=True)


if __name__=="__main__":main()
