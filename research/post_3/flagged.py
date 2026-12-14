"""Recompute full flagged checkpoint traces and split correlations by reliability."""
import json
import numpy as np
import torch
from src.tasks.filtering import generate, kalman
from src.filter_analysis import pearson
from .diagonal import diagonal_gain
from src.models.regression import build_regression
from .hidden import OUT

def main():
    torch.set_num_threads(1)
    old=OUT.parent/'phase5'
    archive=json.loads((old/'gain.json').read_text())
    u,x,r,f=generate('switching',32,256,3000000000)
    y=u[...,0].astype(float)
    estimate,k=kalman(y,r)
    a,_,v,flag=generate('switching',512,256,60000000)
    _,gain=kalman(a[...,0],v)
    lookup=np.array([gain[flag==i].mean() for i in [0,1]])
    simple=lookup[f.astype(int)]
    m=np.zeros(len(x))
    pred=np.zeros_like(y)
    for t in range(y.shape[1]):
        m+=simple[:,t]*(y[:,t]-m)
        pred[:,t]=m
    result=dict(lookup=lookup.tolist(),flag_corr=pearson(simple,k),
                kalman_mse=float(np.mean((estimate-x)**2)),
                lookup_mse=float(np.mean((pred-x)**2)),
                lookup_gain_rmse=float(np.mean((simple-k)**2)**.5),models={})
    for p in sorted((old/'models').glob('switching*.pt')):
        ck=torch.load(p,map_location='cpu',weights_only=True)
        model=build_regression(ck['arch'],ck['in_dim'],ck['d_model'],ck['n_layers'],scan=ck.get('scan','parallel'))
        model.load_state_dict(ck['state_dict'])
        model.eval()
        kwargs={'input_independent': True} if ck['arch']=='mamba_ablated' else {}
        # Limit graph memory. Samples have no batch-dependent operations.
        g=np.concatenate([diagonal_gain(model,torch.from_numpy(b),**kwargs) for b in np.split(u,4)])
        with torch.no_grad():
            z=model(torch.from_numpy(u),**kwargs).numpy()
        rec=dict(mse=float(np.mean((z-x)**2)),corr=pearson(g,k),
                 gain_rmse=float(np.mean((g-k)**2)**.5),
                 within=[pearson(g[f==i],k[f==i]) for i in [0,1]],
                 mean_gain=[float(g[f==i].mean()) for i in [0,1]])
        np.testing.assert_allclose(g[:4],archive["models"][p.stem]["gain_sample"],atol=1e-4)
        assert abs(rec['corr']-archive['models'][p.stem]['pearson_r'])<.001
        result['models'][p.stem]=rec
        print(p.stem,rec,flush=True)
    assert len(result['models'])==18
    (OUT/'flagged.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    main()
