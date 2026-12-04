"""Controlled physiology protocols and memory probes; no benchmark test tuning."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mechanisms_v3"
ARMS = ("leak2", "leak_hetero", "oscillator", "brf", "gain", "fixed_gain")


def response(inputs, arm, width=64):
    """Replay the existing CTM-inspired units with prescribed input, in tick units."""
    x = np.zeros(width)
    y = np.zeros(width)
    q = np.zeros(width)
    angle = 2 * np.pi / np.linspace(8, 24, width)
    c, s = .8 * np.cos(angle), .8 * np.sin(angle)
    states, outputs, histories = [], [], []
    for value in inputs:
        drive = value
        if arm == "brf":
            damp = np.exp(-.1*q)
            x, y = x*damp, y*damp
        if arm == "gain":
            drive = drive/(1+2*q)
        if arm == "fixed_gain":
            drive = .5*drive
        if arm == "leak_hetero":
            x, y = np.linspace(.65,.90,width)*x+.2*drive, np.linspace(.70,.95,width)*y+.2*drive
        elif arm == "leak2":
            # Two distinct real poles keep both states active, unlike the legacy theta=0 control.
            x, y = .7*x + .2*drive, .9*y + .2*drive
        else:
            x, y = c*x-s*y+.2*drive, s*x+c*y
        z = np.tanh(x)
        if arm in ("leak2", "leak_hetero"):
            z = np.tanh((x+y)/2)
        if arm == "brf":
            q = .9*q+(x >= .25+q)
        elif arm == "gain":
            q = .9*q+.1*z*z
        states.append(np.r_[x,y])
        outputs.append(z.copy())
        histories.append(q.copy())
    return np.asarray(outputs), np.asarray(states), np.asarray(histories)


def canonical_brf(inputs, refractory=True, reset=True):
    """BRF Algorithm 1: Euler delta=.01, omega=10, b'=1, threshold=1."""
    delta, omega = .01, 10.
    boundary = (-1+np.sqrt(1-(delta*omega)**2))/delta
    u, q = 0j, 0.
    voltage, events, histories = [], [], []
    for current in inputs:
        b = boundary-1-(q if reset else 0.)
        u += delta*((b+1j*omega)*u+current)
        z = float(u.real >= 1+(q if refractory else 0.))
        q = .9*q+z
        voltage.append(u.real)
        events.append(z)
        histories.append(q)
    return np.asarray(voltage), np.asarray(events), np.asarray(histories)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(412)
    metrics = {"seed":412,"scope":"cell probes, not trained CTM performance",
               "legacy_radius":.8,"leak2_poles":[.7,.9],
               "fixed_gain":.5,"canonical_brf_delta":.01}
    # Zero-input stability and the expected extra one-step damping.
    impulse = np.r_[5., np.zeros(127)]
    for arm in ARMS:
        out, state, q = response(impulse, arm)
        assert np.isfinite(state).all() and (q>=0).all()
        assert np.linalg.norm(state[-1]) < .01 * np.linalg.norm(state[0])
    _, _, events = response(np.ones(20)*5, "brf")
    assert events.max() > 0

    fig, axes = plt.subplots(2,2,figsize=(11,8))
    freqs = np.geomspace(.005,.45,60)
    frequency = {}
    for arm in ARMS:
        gains=[]
        for f in freqs:
            t=np.arange(1000)
            z,_,_=response(np.sin(2*np.pi*f*t),arm,width=1)
            gains.append(float(np.std(z[500:])/np.sqrt(.5)))
        frequency[arm]=gains
        axes[0,0].semilogx(freqs,gains,label=arm)
    axes[0,0].set(xlabel="Input cycles / tick",ylabel="Output RMS gain",title="Frequency response")
    axes[0,0].legend(fontsize=8)

    intervals = np.arange(1,65)
    paired={}
    for arm in ARMS:
        amplitude=[]
        for gap in intervals:
            single=np.zeros(100);single[0]=5
            double=single.copy();double[gap]=5
            z1,_,_=response(single,arm,width=1)
            z2,_,_=response(double,arm,width=1)
            amplitude.append(float(z2[gap,0]-z1[gap,0]))
        paired[arm]=amplitude
        axes[0,1].plot(intervals,amplitude,label=arm)
    axes[0,1].set(xlabel="Pulse interval / ticks",ylabel="Increment due to second pulse",title="Paired pulse response")

    backgrounds=np.r_[0,np.geomspace(.01,20,35)]
    gain={}
    epsilon=.05
    for arm in ARMS:
        sensitivity=[]
        steady=[]
        for b in backgrounds:
            low,_,_=response(np.ones(300)*b,arm,width=1)
            perturb=np.ones(300)*b;perturb[-5:]+=epsilon
            high,_,_=response(perturb,arm,width=1)
            sensitivity.append(float((high[-1,0]-low[-1,0])/epsilon))
            steady.append(float(low[-30:,0].mean()))
        gain[arm]={"sensitivity":sensitivity,"steady":steady}
        axes[1,0].plot(backgrounds,sensitivity,label=arm)
    axes[1,0].set(xscale="symlog",xlabel="Background drive",ylabel="Probe sensitivity",title="Background-dependent gain")

    gaps = np.arange(0,65,2)
    recovery={}
    for arm in ARMS:
        values=[]
        for gap in gaps:
            baseline=np.r_[np.ones(100)*5,np.zeros(gap+30)]
            probe=baseline.copy();probe[100+gap]=1
            a,_,_=response(baseline,arm,width=1)
            b,_,_=response(probe,arm,width=1)
            values.append(float(b[100+gap,0]-a[100+gap,0]))
        recovery[arm]=values
        axes[1,1].plot(gaps,values,label=arm)
    axes[1,1].set(xlabel="Delay after strong background / ticks",ylabel="Weak probe increment",title="Recovery")
    fig.tight_layout();fig.savefig(OUT/"response_protocols.png",dpi=180);plt.close(fig)

    # Train a standardized ridge decoder only; cells are fixed and share random inputs.
    delayed={}
    inputs=rng.normal(size=9000)
    for representation in ("internal", "readout"):
      for arm in ARMS:
        outputs,states,_=response(inputs,arm)
        if representation == "readout":
            states = outputs
        scores=[]
        for delay in (1,2,4,8,16,32):
            indices=np.arange(128,len(inputs))
            features=states[indices]
            target=inputs[indices-delay]
            mean=features[:5500].mean(0)
            std=features[:5500].std(0).clip(1e-8)
            design=np.column_stack(((features-mean)/std,np.ones(len(features))))
            penalties=(.01,.1,1,10)
            best=None
            for penalty in penalties:
                w=np.linalg.solve(design[:5500].T@design[:5500]+penalty*np.eye(design.shape[1]),design[:5500].T@target[:5500])
                error=np.mean((design[5500:7000]@w-target[5500:7000])**2)
                if best is None or error<best[0]:best=(error,w)
            prediction=design[7000:]@best[1]
            r2=1-np.mean((prediction-target[7000:])**2)/np.var(target[7000:])
            scores.append(float(r2))
        delayed[representation+"/"+arm]=scores
    fig,ax=plt.subplots(figsize=(7,4))
    for arm,values in delayed.items():ax.plot([1,2,4,8,16,32],values,"o-",label=arm)
    ax.set(xlabel="Delay / ticks",ylabel="Held-out reconstruction R squared",title="Information retained in fixed cell states")
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/"memory_probe.png",dpi=180);plt.close(fig)

    # Song-inspired finite local samplers: independent Poisson arrivals and absolute dead time.
    # This controlled reduction omits the paper's latency and quantum-bump waveform.
    rates=np.geomspace(.001,2,20)
    sampling={}
    for dead_time in (0,5,20):
        efficiencies=[]
        for rate in rates:
            remaining=np.zeros(512,dtype=int)
            absorbed=accepted=0
            for _ in range(2000):
                photons=rng.poisson(rate,size=512)
                ready=remaining==0
                event=(photons>0)&ready
                absorbed+=int(photons.sum());accepted+=int(event.sum())
                remaining=np.maximum(remaining-1,0)
                remaining[event]=dead_time
            efficiencies.append(accepted/absorbed)
        sampling[str(dead_time)]=efficiencies
    fig,ax=plt.subplots(figsize=(7,4))
    for dead,values in sampling.items():ax.semilogx(rates,values,"o-",label=f"dead time {dead} ticks")
    ax.set(xlabel="Arrival rate / sampler / tick",ylabel="Accepted events / arrivals",title="Local sampling availability and input gain")
    ax.legend();fig.tight_layout();fig.savefig(OUT/"sampling_gain.png",dpi=180);plt.close(fig)

    v,z,q=canonical_brf(np.ones(1000)*20)
    assert np.isfinite(v).all() and z.sum()>0
    metrics.update(frequencies=freqs.tolist(),frequency_gain=frequency,pulse_intervals=intervals.tolist(),
                   paired=paired,backgrounds=backgrounds.tolist(),background_gain=gain,
                   recovery_delays=gaps.tolist(),recovery=recovery,memory_r2=delayed,
                   sampler_rates=rates.tolist(),sampling_efficiency=sampling,
                   canonical_brf_spikes=int(z.sum()))
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps({"status":"complete","memory_r2":delayed,"canonical_brf_spikes":int(z.sum())}),flush=True)


if __name__=="__main__":main()
