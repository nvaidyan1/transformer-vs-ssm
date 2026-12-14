"""Descriptive shared-suffix follow-up. No training or model selection."""
import json
import numpy as np
import torch
from .hidden import PAIRS, OUT
from .transfer import predictors, paired, sensitivity, ci

def main():
    torch.set_num_threads(1)
    models,_,_=predictors()
    probe=paired(81000000, PAIRS['intermediate'])
    idx=np.random.default_rng(91000000).integers(512,size=(2000,512))
    report={}
    for length in (0,3,7,15):
        z=probe.copy()
        z[512:,-length-1:]=z[:512,-length-1:]
        assert np.array_equal(z[:512,-length-1:],z[512:,-length-1:])
        report[length]={}
        for name,fns in models.items():
            g=np.stack([sensitivity(fn,z,.01) for fn in fns])
            diff=g[:,0]-g[:,1]
            report[length][name]=dict(gap=ci(diff.mean(0),idx),seeds=diff.mean(1).tolist())
        print(length,{k:round(v['gap'][0],5) for k,v in report[length].items()},flush=True)
    (OUT/'suffix.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    main()
