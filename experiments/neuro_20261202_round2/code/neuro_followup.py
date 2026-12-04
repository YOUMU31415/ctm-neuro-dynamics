"""Predeclared CTM follow-up: feedback gradients, learnable adaptation, and parity16."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from models.ctm import ContinuousThoughtMachine
from models.recurrent_neuron import RecurrentNeuron
from utils.losses import parity_loss

ROOT=Path(__file__).resolve().parents[1]
ARMS=('mlp','oscillator','brf','brf_detached','brf_adaptive')


class FeedbackNeuron(RecurrentNeuron):
    def __init__(self,width,adaptive=False,detached=False):
        super().__init__(width,True,brf=True)
        self.adaptive=adaptive
        self.detached=detached
        if adaptive:
            self.recovery_logit=nn.Parameter(torch.full((width,),math.log(.4/.09)))
            self.reset_logit=nn.Parameter(torch.full((width,),math.log(.1/.2)))

    def feedback_coefficients(self):
        if self.adaptive:
            return .5+.49*self.recovery_logit.sigmoid(),.3*self.reset_logit.sigmoid()
        return .9,.1

    def forward(self,drive,state,coefficients):
        x,y,q=state
        beta,alpha=self.feedback_coefficients()
        damp=torch.exp(-alpha*q)
        x,y=x*damp,y*damp
        cosine,sine=coefficients
        next_x=cosine*x-sine*y+.2*drive
        next_y=sine*x+cosine*y
        activation=next_x.tanh()
        margin=next_x-(.25+q)
        event=(margin>=0).to(margin.dtype)
        if torch.is_grad_enabled() and not self.detached:
            offset=margin.detach()
            slope=1.15*torch.exp(-2*offset.square())-.3*torch.exp(-offset.square()/18)
            event=event+(margin-offset)*slope
        q=beta*q+event
        if self.detached:q=q.detach()
        return activation,(next_x,next_y,q)


def seed():
    torch.manual_seed(412);torch.cuda.manual_seed_all(412)
    np.random.seed(412);random.seed(412)


def build_model(length,arm):
    seed()
    cfg=dict(iterations=25,d_model=512,d_input=128,heads=4,n_synch_out=32,
             n_synch_action=32,synapse_depth=1,memory_length=10,deep_nlms=True,
             memory_hidden_dims=4,do_layernorm_nlm=False,backbone_type='parity_backbone',
             positional_embedding_type='custom-rotational-1d',out_dims=2*length,
             prediction_reshaper=[length,2],dropout=0.,neuron_select_type='random')
    model=ContinuousThoughtMachine(**cfg).cuda().eval()
    with torch.no_grad():model(torch.ones(1,length,device='cuda'))
    digest=hashlib.sha256()
    for name,tensor in model.state_dict().items():
        if not name.startswith('trace_processor.') and name!='start_trace':
            digest.update(name.encode());digest.update(tensor.detach().cpu().numpy().tobytes())
    if arm!='mlp':
        if arm in ('brf_detached','brf_adaptive'):
            neuron=FeedbackNeuron(512,adaptive=arm=='brf_adaptive',detached=arm=='brf_detached')
        else:neuron=RecurrentNeuron(512,True,brf=arm=='brf')
        model.trace_processor=neuron.cuda()
        model.register_parameter('start_trace',None)
    return model,cfg,digest.hexdigest()


def from_ids(ids):
    bits=(ids[:,None]>>torch.arange(16))&1
    x=2*bits-1
    return x.float(),((x<0).long().cumsum(1)%2).long()


class Data:
    def __init__(self,length):
        self.length=length
        self.generator=torch.Generator().manual_seed(412)
        if length==16:
            ids=np.random.default_rng(412).permutation(65536)
            self.train_ids=torch.from_numpy(ids[:52428].copy())
            self.validation=from_ids(torch.from_numpy(ids[52428:58982].copy()))
            self.test=from_ids(torch.from_numpy(ids[58982:].copy()))
            assert len(np.unique(ids))==65536
            self.protocol=dict(kind='disjoint exhaustive input IDs',train=52428,validation=6554,test=6554,
                               permutation_seed=412,split_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                               encoding='ID bits from least significant to most significant; x=2*bit-1')
        else:
            assert length==64
            self.validation=self.random_batch(torch.Generator().manual_seed(6052),2048)
            self.test=self.random_batch(torch.Generator().manual_seed(6053),4096)
            self.protocol=dict(kind='same iid parity64 stream as round1',validation=2048,test=4096,
                               validation_seed=6052,test_seed=6053)

    def random_batch(self,generator,batch):
        x=2*torch.randint(2,(batch,self.length),generator=generator)-1
        return x.float(),((x<0).long().cumsum(1)%2).long()

    def next(self):
        if self.length==16:
            indices=torch.randint(len(self.train_ids),(64,),generator=self.generator)
            return from_ids(self.train_ids[indices])
        return self.random_batch(self.generator,64)


@torch.no_grad()
def evaluate(model,inputs,targets):
    model.eval();length=inputs.shape[1]
    counts=torch.zeros(length,device='cuda');exact=0
    for start in range(0,len(inputs),128):
        x,y=inputs[start:start+128].cuda(),targets[start:start+128].cuda()
        pred,certainty,_=model(x)
        labels=pred.reshape(len(x),length,2,25).argmax(2)
        tick=certainty[:,1].argmax(1)
        correct=labels[torch.arange(len(x),device='cuda'),:,tick]==y
        counts+=correct.sum(0);exact+=int(correct.all(1).sum())
    position=(counts/len(inputs)).cpu().tolist()
    return dict(accuracy=sum(position)/length,exact=exact/len(inputs),position=position)


def save_checkpoint(path,model,optimizer,step,config,data,best_score):
    temporary=path.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),step=step,config=config,
                    data_rng=data.generator.get_state(),torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),best_score=best_score),temporary)
    temporary.replace(path)


def train(args):
    out=ROOT/'results'/f'parity{args.length}_{args.arm}'
    out.mkdir(parents=True,exist_ok=args.resume)
    model,model_cfg,initial_hash=build_model(args.length,args.arm)
    data=Data(args.length)
    config=dict(arm=args.arm,length=args.length,steps=args.steps,seed=412,batch=64,model=model_cfg,
                common_initial_sha256=initial_hash,data=data.protocol,lr=1e-4,warmup=500,
                optimizer='AdamW weight_decay=0',lr_schedule='cosine with floor 1e-7',
                selection='validation exact then position' if args.length==16 else 'validation mean position',
                feedback_beta_range=[.5,.99] if args.arm=='brf_adaptive' else None,
                feedback_alpha_range=[0.,.3] if args.arm=='brf_adaptive' else None,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=0.)
    start=1;best_score=(-1.,-1.);prior_elapsed=0.
    if args.resume:
        assert json.loads((out/'config.json').read_text())==config
        saved=torch.load(out/'latest.pt',map_location='cuda',weights_only=False)
        model.load_state_dict(saved['model'],strict=True);optimizer.load_state_dict(saved['optimizer'])
        data.generator.set_state(saved['data_rng'].cpu())
        torch.set_rng_state(saved['torch_rng'].cpu());torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
        start=saved['step']+1;best_score=tuple(saved['best_score'])
        prior_elapsed=json.loads((out/'progress.jsonl').read_text().splitlines()[-1])['elapsed']
        assert not (out/'metrics.json').exists()
    else:(out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    started=time.monotonic()
    with (out/'progress.jsonl').open('a' if args.resume else 'x') as log:
        for step in range(start,args.steps+1):
            model.train()
            scale=step/500 if step<=500 else .5*(1+math.cos(math.pi*(step-500)/(args.steps-500)))
            optimizer.param_groups[0]['lr']=max(1e-7,1e-4*scale)
            x,y=data.next();pred,certainty,_=model(x.cuda())
            loss,_=parity_loss(pred.reshape(64,args.length,2,25),certainty,y.cuda())
            assert torch.isfinite(loss),f'Nonfinite loss at {step}'
            optimizer.zero_grad(set_to_none=True);loss.backward()
            if step<=2 or step%1000==0:
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step()
            if step==1 or step%1000==0 or step==args.steps:
                metrics=evaluate(model,*data.validation)
                score=(metrics['exact'],metrics['accuracy']) if args.length==16 else (metrics['accuracy'],0.)
                improved=score>best_score
                if improved:best_score=score
                row=dict(step=step,loss=float(loss),elapsed=prior_elapsed+time.monotonic()-started,**metrics)
                log.write(json.dumps(row)+'\n');log.flush()
                print(json.dumps({k:v for k,v in row.items() if k!='position'}),flush=True)
                if improved:save_checkpoint(out/'best.pt',model,optimizer,step,config,data,best_score)
                save_checkpoint(out/'latest.pt',model,optimizer,step,config,data,best_score)
    final=evaluate(model,*data.test)
    chosen=torch.load(out/'best.pt',map_location='cuda',weights_only=False)
    model.load_state_dict(chosen['model'],strict=True)
    result=dict(best_step=chosen['step'],best_test=evaluate(model,*data.test),final_test=final,
                parameters=sum(p.numel() for p in model.parameters()),
                neuron_parameters=sum(p.numel() for p in model.trace_processor.parameters()),
                elapsed=prior_elapsed+time.monotonic()-started)
    (out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('best_test','final_test')}),flush=True)


def selfcheck():
    torch.set_num_threads(2);seed()
    neurons=[RecurrentNeuron(8,True,brf=True),FeedbackNeuron(8,detached=True),FeedbackNeuron(8,adaptive=True)]
    traces=[];gradients=[]
    for neuron in neurons:
        state=neuron.initial_state(torch.zeros(3,8));coeff=neuron.coefficients();trace=[]
        for t in range(30):
            activation,state=neuron(torch.full((3,8),3.)+.5*math.sin(t),state,coeff)
            trace.append(activation)
        values=torch.stack(trace);traces.append(values.detach())
        values.square().sum().backward()
        gradients.append(neuron.radius_logit.grad.clone())
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in neuron.parameters())
        if isinstance(neuron,FeedbackNeuron) and neuron.adaptive:
            assert neuron.recovery_logit.grad.abs().sum()>0 and neuron.reset_logit.grad.abs().sum()>0
    torch.testing.assert_close(traces[0],traces[1],rtol=0,atol=0)
    torch.testing.assert_close(traces[0],traces[2],rtol=1e-5,atol=1e-6)
    assert not torch.allclose(gradients[0],gradients[1])
    data=Data(16)
    for identity in (0,1,2,65535):
        x,y=from_ids(torch.tensor([identity]))
        bits=np.array([int(v) for v in f'{identity:016b}'[::-1]])
        np.testing.assert_array_equal(y[0].numpy(),np.cumsum(bits==0)%2)
    hashes=[]
    for arm in ARMS:
        model,_,digest=build_model(16,arm);hashes.append(digest)
        x,y=data.next();pred,cert,_=model(x[:2].cuda())
        loss,_=parity_loss(pred.reshape(2,16,2,25),cert,y[:2].cuda());loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        del model;torch.cuda.empty_cache()
    assert len(set(hashes))==1
    model,_,digest=build_model(64,'brf_adaptive')
    reference=json.loads((ROOT.parent/'neuro_20261202/results/parity_brf/config.json').read_text())
    assert digest==reference['common_initial_sha256']
    print('PASS identical feedback forward values; distinct detached gradients; trainable adaptation gradients; disjoint parity16 split; all CTM backward paths; round1 common initial hash',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--selfcheck',action='store_true')
    parser.add_argument('--arm',choices=ARMS)
    parser.add_argument('--length',type=int,choices=[16,64])
    parser.add_argument('--steps',type=int)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();torch.set_num_threads(2)
    if args.selfcheck:selfcheck()
    else:
        assert args.arm and args.length and args.steps and args.steps>500
        train(args)
