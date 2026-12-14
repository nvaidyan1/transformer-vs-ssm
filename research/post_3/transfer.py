"""Matched trajectory evaluation for hidden reliability. No test-set fitting."""
import json
import numpy as np
import torch
from src.tasks.filtering import best_constant_gain, constant_gain, kalman
from .hidden import ARCH, PAIRS, OUT, build, run, sample

def adaptive(y, rate):
    """Estimate R from the previous innovations, clipping to the training range."""
    m,p,r=0.,1.,2.525
    out=np.empty_like(y,dtype=float)
    for i,z in enumerate(y.T):
        prior=p+.01
        delta=z-m
        gain=prior/(prior+r)
        m=m+gain*delta
        p=prior*(1-gain)
        r=np.clip((1-rate)*r+rate*(delta**2-prior),.05,5.)
        out[:,i]=m
    return out

def imm(y,variances=(.05,5.),flip=1/32):
    """Two Gaussian components, mixed by conditional moment matching before each update."""
    trans=np.array([[1-flip,flip],[flip,1-flip]])
    means=np.zeros((len(y),2))
    cov=np.ones_like(means)
    prob=np.full_like(means,.5)
    result=np.empty_like(y,dtype=float)
    for t,z in enumerate(y.T):
        joint=prob[:,:,None]*trans
        prior=joint.sum(1)
        weights=joint/prior[:,None,:]
        mu=(weights*means[:,:,None]).sum(1)
        var=(weights*(cov[:,:,None]+(means[:,:,None]-mu[:,None,:])**2)).sum(1)+.01
        residual=z[:,None]-mu
        total=var+np.array(variances)
        logp=np.log(prior)-.5*(np.log(total)+residual**2/total)
        prob=np.exp(logp-logp.max(1,keepdims=True))
        prob/=prob.sum(1,keepdims=True)
        means=mu+(var/total)*residual
        cov=var*np.array(variances)/total
        result[:,t]=(prob*means).sum(1)
    return result

def predictors():
    y,x,_=sample(60000000,512)
    k=best_constant_gain(y,x)
    rate=min([.02,.05,.10,.2,.35,.5,.75,1.],key=lambda a:np.mean((adaptive(y,a)-x)**2))
    d={'fixed':[lambda z:constant_gain(z,k)], 'adaptive':[lambda z:adaptive(z,rate)],
       'average_R':[lambda z:kalman(z,np.full_like(z,2.525))[0]],'imm':[imm]}
    for name in ARCH:
        d[name]=[]
        for seed in range(3):
            net=build(name)
            net.load_state_dict(torch.load(OUT/'models'/f'{name}_{seed}.pt',map_location='cpu',weights_only=True))
            net.eval()
            def predict(z,net=net,name=name):
                with torch.inference_mode():
                    return np.concatenate([run(net,name,b).numpy() for b in np.array_split(z, max(1,len(z)//32))])
            d[name].append(predict)
    return d,k,rate

def paired(seed,pair,n=512):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(n,1))+rng.normal(0,.1,(n,64)).cumsum(1)
    noise=rng.normal(size=x.shape)
    both=np.concatenate([x+noise*np.sqrt(v) for v in pair])
    both[:,-1]=np.tile(x[:,-1]+.1,2)
    return both

def sensitivity(fn,probe,eps):
    plus,minus=probe.copy(),probe.copy()
    plus[:,-1]+=eps
    minus[:,-1]-=eps
    return ((fn(plus)[:,-1]-fn(minus)[:,-1])/(2*eps)).reshape(2,-1)

def ci(x,idx):
    return [float(x.mean()),*np.percentile(x[idx].mean(1),[2.5,97.5]).tolist()]

def evaluate():
    torch.set_num_threads(1)
    models,k,rate=predictors()
    summary={'constant_gain':k,'rate':rate,'splits':{}}
    arrays={}
    for j,(split,pair) in enumerate(PAIRS.items()):
        y,x,r=sample(70000000+j,512,pair)
        probe=paired(80000000+j,pair)
        age=np.full(r.shape,-1)
        for t in range(1,r.shape[1]):
            age[:,t]=np.where(r[:,t]!=r[:,t-1],0,np.where(age[:,t-1]<0,-1,age[:,t-1]+1))
        errors={}
        report={}
        idx=np.random.default_rng(90000000+j).integers(512,size=(2000,512))
        for key,fns in {**models,'oracle':[lambda z:kalman(z,r)[0]]}.items():
            sq=np.stack([(fn(y)-x)**2 for fn in fns])
            err=sq.mean(2)
            errors[key]=err.mean(0)
            arrays[split+'_'+key+'_errors']=err
            report[key]=dict(seed_mse=err.mean(1).tolist(),mse=ci(errors[key],idx),
                age_mse=[float(sq[:,(age>=a)&(age<=b)].mean()) for a,b in [(0,0),(1,3),(4,7),(8,15),(16,63)]])
            if key=='oracle':
                continue
            g,h=[np.stack([sensitivity(fn,probe,e) for fn in fns]) for e in (.01,.005)]
            arrays[split+'_'+key+'_sensitivity']=g
            delta=g[:,0]-g[:,1]
            report[key].update(gain=g.mean((0,2)).tolist(),seed_gap=delta.mean(1).tolist(),
                gap=ci(delta.mean(0),idx),step_mae=float(abs(g-h).mean()))
        for name in ARCH:
            report[name]['difference']={b:ci(errors[name]-errors[b],idx)
                for b in ['fixed','adaptive','imm','mamba_ablated','gru'] if name!=b}
        print(split,{k:round(v['mse'][0],4) for k,v in report.items()},flush=True)
        summary['splits'][split]=report
    np.savez_compressed(OUT/'trajectories.npz',**arrays)
    (OUT/'transfer.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':
    evaluate()
