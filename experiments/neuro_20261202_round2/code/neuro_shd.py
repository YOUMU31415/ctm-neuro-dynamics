"""Single-seed SHD control using the original authors' RF/BRF networks."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import h5py
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "brf_official"))
from snn.models.resonaternns import SimpleResRNN, SimpleVanillaRFRNN
from snn.modules.rf import rf_update


class GainRF(nn.Module):
    def __init__(self, original, adaptive=True, fixed_gain=.75):
        super().__init__()
        self.linear = original.linear
        self.omega = original.omega
        self.b_offset = original.b_offset
        self.dt = original.dt
        self.adaptive = adaptive
        self.fixed_gain = fixed_gain

    def forward(self, inputs: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]):
        z, u, v, q = state
        gain = 1. / (1. + .1*q) if self.adaptive else torch.ones_like(q)*self.fixed_gain
        current = self.linear(inputs) * gain
        z, u, v = rf_update(current,u,v,-self.b_offset.abs(),self.omega.abs(),self.dt)
        return z,u,v,.9*q+z


def prepare_data():
    metadata={}
    for split,expected in (("train",8156),("test",2264)):
        dest=ROOT/"data"/f"shd_{split}.h5"
        archive=dest.with_suffix(".h5.gz")
        expected_md5={"train":"d47c9825dee33347913e8ce0f2be08b0", "test":"3062a80ec0c5719404d5b02e166543b1"}
        assert hashlib.md5(archive.read_bytes()).hexdigest()==expected_md5[split], "SHD source checksum mismatch"
        if not dest.exists():
            temp=dest.with_suffix(".partial")
            with gzip.open(archive,"rb") as src, temp.open("wb") as out:
                shutil.copyfileobj(src,out)
            temp.replace(dest)
        cache=ROOT/"data"/f"shd_{split}_4ms.npy"
        labels_path=ROOT/"data"/f"shd_{split}_labels.npy"
        with h5py.File(dest,"r") as f:
            labels=np.asarray(f["labels"],dtype=np.int64)
            assert len(labels)==expected and set(labels)==set(range(20))
            if not cache.exists():
                temp=cache.with_suffix(".partial.npy")
                matrix=np.lib.format.open_memmap(temp,mode="w+",dtype=np.uint8,shape=(expected,250,700))
                excluded=late=0
                for i in range(expected):
                    times=np.asarray(f["spikes/times"][i])
                    units=np.asarray(f["spikes/units"][i],dtype=int)
                    assert len(times)==len(units) and np.isfinite(times).all() and (times>=0).all()
                    assert ((units>=0)&(units<700)).all()
                    # Match the source's `times <= i*dt` boundaries, including exact floats.
                    boundaries=(np.arange(250)*.004).astype(times.dtype)
                    bins=np.searchsorted(boundaries,times,side="left")
                    valid=(units>0)&(bins<250)
                    excluded+=int((units==0).sum());late+=int((bins>=250).sum())
                    matrix[i,bins[valid],700-units[valid]]=1
                matrix.flush();del matrix
                temp.replace(cache)
                np.save(labels_path,labels)
                metadata[split]=dict(samples=expected,event_time_dtype=str(times.dtype),excluded_unit0=excluded,late_events=late,
                                     gzip_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
            # Independently verify the vectorized bins against the author's time-boundary rule.
            cached=np.load(cache,mmap_mode="r")
            assert cached.shape==(expected,250,700) and cached.dtype==np.uint8
            for sample in (0,1):
                times=np.asarray(f["spikes/times"][sample])
                units=np.asarray(f["spikes/units"][sample],dtype=int)
                remaining_times=times.copy();remaining_units=units.copy()
                for tick in range(250):
                    selected=np.argwhere(remaining_times<=tick*.004).ravel()
                    ids=remaining_units[selected]
                    ids=ids[ids>0]
                    reference=np.zeros(700,dtype=np.uint8)
                    reference[700-ids]=1
                    np.testing.assert_array_equal(cached[sample,tick],reference)
                    remaining_times=np.delete(remaining_times,selected)
                    remaining_units=np.delete(remaining_units,selected)
    path=ROOT/"data/shd_manifest.json"
    if metadata:
        metadata.update(binning="authors' exact 4ms boundaries cast to event time dtype, left searchsorted, reverse channel order, exclude unit 0",nominal_duration=1.,last_boundary=.996,seed=412)
        path.write_text(json.dumps(metadata,indent=2)+"\n")
    return [(np.load(ROOT/"data"/f"shd_{s}_4ms.npy",mmap_mode="r"),
             np.load(ROOT/"data"/f"shd_{s}_labels.npy")) for s in ("train","test")]


def batches(x,y,indices,size):
    for start in range(0,len(indices),size):
        subset=indices[start:start+size]
        yield torch.from_numpy(np.array(x[subset],dtype=np.float32)).permute(1,0,2).cuda(),torch.from_numpy(y[subset]).cuda()


@torch.no_grad()
def evaluate(model,x,y,indices,deletion=0.):
    model.eval()
    generator=torch.Generator(device="cuda").manual_seed(6054)
    count=spikes=0
    loss_total=0.
    for inp,target in batches(x,y,indices,128):
        if deletion:
            inp=inp*(torch.rand(inp.shape,device="cuda",generator=generator)>=deletion)
        outputs,_,nspikes=model(inp)
        loss=-outputs.log_softmax(-1).gather(-1,target[None,:,None].expand(len(outputs),-1,1)).mean()
        count+=int((outputs.mean(0).argmax(-1)==target).sum())
        spikes+=float(nspikes)
        loss_total+=float(loss)*len(target)
    return dict(accuracy=count/len(indices),loss=loss_total/len(indices),spikes_per_example=spikes/len(indices))


def train(arm,epochs):
    torch.set_num_threads(2)
    torch.manual_seed(412);torch.cuda.manual_seed_all(412)
    np.random.seed(412)
    (x,y),(xt,yt)=prepare_data()
    order=np.random.default_rng(412).permutation(len(y))
    train_idx,val_idx=order[:7341],order[7341:]
    assert len(val_idx)==815 and not np.intersect1d(train_idx,val_idx).size
    out=ROOT/"results"/f"shd_{arm}"
    out.mkdir(exist_ok=False)
    kwargs=dict(input_size=700,hidden_size=128,output_size=20,
                adaptive_omega_a=5.,adaptive_omega_b=10.,adaptive_b_offset_a=2.,adaptive_b_offset_b=3.,
                out_adaptive_tau_mem_mean=20.,out_adaptive_tau_mem_std=5.,dt=.01)
    base=SimpleResRNN(**kwargs)
    initial={k:v.detach().clone() for k,v in base.state_dict().items()}
    if arm=="rf":
        base=SimpleVanillaRFRNN(**kwargs)
        base.load_state_dict(initial,strict=True)
    elif arm in ("gain","fixed"):
        fixed_gain=.75
        if arm=="fixed":
            fixed_gain=json.loads((ROOT/"results/shd_gain/metrics.json").read_text())["training_mean_gain"]
        base.hidden=GainRF(base.hidden,adaptive=arm=="gain",fixed_gain=fixed_gain)
    model=torch.jit.script(base.cuda())
    config=dict(task="SHD",arm=arm,seed=412,epochs=epochs,kwargs=kwargs,
                source="AdaptiveAILab/brf-neurons",batch=32,lr=.075,
                loss="sum over time of mean batch NLL",selection="minimum validation loss",
                train_indices=train_idx.tolist(),validation_indices=val_idx.tolist(),
                fixed_gain=base.hidden.fixed_gain if arm=="fixed" else None,
                input_gain_alpha=.1,canonical_dt=.01,physical_bin_seconds=.004)
    (out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    optimizer=torch.optim.Adam(model.parameters(),lr=.075)
    rng=np.random.default_rng(412)
    started=time.monotonic();best=float("inf")
    for epoch in range(epochs+1):
        validation=evaluate(model,x,y,val_idx)
        row=dict(epoch=epoch,elapsed=time.monotonic()-started,validation=validation)
        with (out/"progress.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
        print(json.dumps(row),flush=True)
        save=dict(model=model.state_dict(),epoch=epoch,config=config,optimizer=optimizer.state_dict())
        torch.save(save,out/"latest.tmp");(out/"latest.tmp").replace(out/"latest.pt")
        if validation["loss"]<best:
            best=validation["loss"]
            torch.save(save,out/"best.tmp");(out/"best.tmp").replace(out/"best.pt")
        if epoch==epochs:break
        model.train()
        optimizer.param_groups[0]["lr"]=.075*(1-epoch/epochs)
        for inp,target in batches(x,y,rng.permutation(train_idx),32):
            optimizer.zero_grad(set_to_none=True)
            outputs,_,_=model(inp)
            loss=-outputs.log_softmax(-1).gather(-1,target[None,:,None].expand(len(outputs),-1,1)).mean(1).sum()
            assert torch.isfinite(loss)
            loss.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step()
    chosen=torch.load(out/"best.pt",map_location="cuda",weights_only=False)
    model.load_state_dict(chosen["model"],strict=True)
    result=dict(best_epoch=chosen["epoch"],elapsed=time.monotonic()-started,
                parameters=sum(p.numel() for p in model.parameters()),
                test={str(p):evaluate(model,xt,yt,np.arange(len(yt)),p) for p in (0.,.2,.5)})
    if arm=="gain":
        base.load_state_dict(chosen["model"],strict=True)
        totals=[]
        def observe(module,args):
            q=args[1][3]
            totals.append((float((1/(1+.1*q)).sum()),q.numel()))
        hook=base.hidden.register_forward_pre_hook(observe)
        with torch.no_grad():
            for inp,_ in batches(x,y,train_idx[:512],128):base(inp)
        hook.remove()
        result["training_mean_gain"]=sum(a for a,b in totals)/sum(b for a,b in totals)
    (out/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--arm",choices=["rf","brf","gain","fixed"])
    parser.add_argument("--epochs",type=int,default=20)
    args=parser.parse_args()
    if args.prepare:prepare_data()
    else:train(args.arm,args.epochs)
