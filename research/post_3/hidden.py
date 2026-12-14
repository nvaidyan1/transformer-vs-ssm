"""CPU training for the hidden reliability experiment. Run as a module."""
from pathlib import Path
import json
import numpy as np
import torch
from src.models.regression import RegMamba, RegGRU
from src.optim import build_param_groups
from src.train_task import get_lr

OUT = Path(__file__).resolve().parents[2]/'results/trust'
PAIRS = dict(original=(.05,5.), intermediate=(.15,1.5), extreme=(.025,10.))
ARCH = ('mamba','mamba_ablated','gru')
N = 3000

def sample(seed, n=16, pair=PAIRS['original'], length=64):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n,1))+rng.normal(0,.1,(n,length)).cumsum(1)
    flips = rng.random(x.shape)<1/32
    flips[:,0] = rng.random(n)<.5
    r = np.asarray(pair)[flips.cumsum(1)%2]
    y = x+rng.normal(size=x.shape)*np.sqrt(r)
    return y,x,r

def build(name):
    if name=='gru':
        return RegGRU(1,16)
    if name not in ARCH:
        raise ValueError(name)
    return RegMamba(1,16,d_state=4,scan='parallel')

def inputs(y):
    return torch.as_tensor(y,dtype=torch.float32).unsqueeze(-1)

def run(net,name,y):
    return net(inputs(y),input_independent=name=='mamba_ablated')

def train(name,seed):
    tag = OUT/'models'/f'{name}_{seed}'
    tag.parent.mkdir(exist_ok=True,parents=True)
    if tag.with_suffix('.pt').exists():
        raise FileExistsError(tag)
    torch.manual_seed(seed)
    net=build(name)
    optimizer=torch.optim.AdamW(build_param_groups(net,.1),lr=.001,betas=(.9,.95))
    val,truth,_=sample(61000000,128)
    history=[]
    for step in range(N):
        y,x,_=sample(50000000+10000*seed+step)
        for g in optimizer.param_groups:
            g['lr']=get_lr(step,100,N,.001)
        optimizer.zero_grad(set_to_none=True)
        loss=(run(net,name,y)-torch.tensor(x,dtype=torch.float32)).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if (step+1)%300==0:
            with torch.no_grad():
                err=np.mean((run(net.eval(),name,val).numpy()-truth)**2)
                history.append([step+1,float(err)])
                net.train()
    record=dict(model=name,seed=seed,updates=N,validation=history,torch=str(torch.__version__),
                active_params=sum(p.numel() for p in net.parameters() if p.grad is not None))
    tag.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
    torch.save(net.state_dict(),tag.with_suffix('.pt'))
    print(name,seed,history[-1],flush=True)

if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    for seed in ([int(sys.argv[1])] if len(sys.argv)>1 else range(3)):
        for name in ARCH:
            train(name,seed)
