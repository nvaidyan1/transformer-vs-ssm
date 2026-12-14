"""Run from the repo root with python -m research.evaluate."""
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from scripts.figure_models import load, accuracy
from src.models import build_model
from src.models import mamba
from src.tasks import make_batcher

OUT = Path("research")
SAVED = Path("results/figure_models")
scan = mamba.selective_scan

def restore(name):
    ck = load(SAVED / (name+"_s0.pt"))
    cfg = ck["model_cfg"].copy()
    if name == "transformer":
        model = build_model(name, vocab_size=64, **cfg)
        model.load_state_dict(ck["state_dict"])
    else:
        cfg.pop("use_fast_path", None)
        model = build_model("mamba", vocab_size=64, scan="sequential", grad_checkpoint=False, **cfg)
        weights = {k.replace(".mixer.", ".ssm."): v for k,v in ck["state_dict"].items()}
        missing, extra = model.load_state_dict(weights, strict=False)
        assert not extra and all(".fixed_" in k for k in missing)
    assert ck["task_args"] == dict(seq_len=64,n_data=4,vocab_size=64)
    return model.eval()

batch = make_batcher("selective_copy",seq_len=64,n_data=4,vocab_size=64)

def predict(model, tokens):
    return torch.cat([model(t)[:,59:63].argmax(-1) for t in torch.from_numpy(tokens).split(32)]).numpy()

def summary(values):
    x = np.asarray(values,dtype=float)
    return dict(mean=float(x.mean()),se=float(x.std(ddof=1)/np.sqrt(len(x))),n=len(x))

def pairing(model, x, y, metadata):
    changed, moved = x.copy(), x.copy()
    eligible = []
    for i,m in enumerate(metadata):
        j = i%4
        pos = [-1]+m["source_positions"]+[59]
        p = pos[j+1]
        changed[i,p] = changed[i,60+j] = 2+(x[i,p]-1)%62
        options = [k for k in range(pos[j]+1,pos[j+2]) if k != p]
        if options:
            dest = max(options,key=lambda k:abs(k-p))
            moved[i,dest], moved[i,p] = x[i,p], 0
            eligible.append(i)
    rows = np.array(eligible)
    slot = rows%4
    base = predict(model,x)
    out = {"original":summary((base==y).mean(1))}
    for label,tok in [("base",x),("changed",changed),("moved",moved)]:
        pred = base if label=="base" else predict(model,tok)
        correct = pred[rows]==tok[rows,60:]
        out[label] = dict(target=summary(correct[np.arange(len(rows)),slot]),
                          other=summary((correct & (np.arange(4)!=slot[:,None])).sum(1)/3),
                          flip=summary(pred[rows,slot]!=base[rows,slot]))
    return out

def intervention(model,x,y):
    means, trace = [], []
    def calibrate(d,a,b,c,u,**kw):
        means.append([t.mean((0,1),keepdim=True) for t in (d,b,c)])
        result = scan(d,a,b,c,u,**kw)
        if len(means)==1:
            h = torch.zeros_like(a)
            for t in range(d.size(1)):
                dt = d[0,t,:,None]
                nxt = (dt*a).exp()*h+dt*b[0,t]*u[0,t,:,None]
                torch.testing.assert_close((nxt*c[0,t]).sum(-1),result[0,t])
                trace.append(float((nxt-h).norm()))
                h = nxt
        return result
    cal = batch(128,4100000000)[0]
    with patch.object(mamba,"selective_scan",calibrate):
        model(torch.from_numpy(cal))
    assert len(means)==4
    baseline = predict(model,x)
    out = {"state_change":trace,"calibration_tokens":cal[0].tolist()}
    for index,key in enumerate(["delta","B","C","noop"]):
        calls = 0
        def hook(d,a,b,c,u,**kw):
            nonlocal calls
            params = [d,b,c]
            if index<3:
                params[index] = means[calls%4][index].expand_as(params[index])
            calls += 1
            return scan(params[0],a,params[1],params[2],u,**kw)
        with patch.object(mamba,"selective_scan",hook):
            pred = predict(model,x)
        assert calls==64
        if key=="noop":
            assert np.array_equal(pred,baseline)
        out[key] = summary((pred==y).mean(1))
        out[key]["paired_drop"] = summary((baseline==y).mean(1)-(pred==y).mean(1))
    return out

def sidebar():
    gen = make_batcher("mqar",seq_len=16,n_pairs=4,vocab_size=256)
    x,y,mask,_ = gen(10000,4300000000)
    assert np.all(mask.sum(1)==4) and np.array_equal(y[:,8::2],x[:,9::2])
    first = (x[:,1:2]==x[:,9::2]).mean(0)
    hits = []
    for seq in x:
        pool = list(seq[1:8:2])
        row = []
        for answer in seq[9::2]:
            row.append(pool[0]==answer)
            pool.remove(answer)
        hits.append(row)
    out = dict(first=first.tolist(),elimination=np.mean(hits,0).tolist())
    for name in ("transformer_m32","mamba_ssm_d32"):
        records = [json.loads(p.read_text()) for p in sorted((OUT/"diagnostics").glob(name+"*.json"))]
        assert [r["seed"] for r in records]==[0,1,2]
        out[name] = np.mean([r["slot_acc"] for r in records],0).tolist()
    return out

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    x,tgt,mask,meta = batch(512,4200000000)
    y = tgt[mask].reshape(-1,4)
    assert np.array_equal(y,x[:,60:]) and (mask[:,59:63]).all()
    ref = json.loads((SAVED/"figures_summary.json").read_text())
    out = {}
    for name,key in [("transformer","transformer_val_acc"),("mamba_ssm","mamba_copied_val_acc")]:
        model = restore(name)
        out[key] = accuracy(model,batch)
        assert out[key]==ref[key]
        z = torch.from_numpy(x[:16]).clone()
        before = model(z)[:,59]
        z[:,60:] = 0
        torch.testing.assert_close(before,model(z)[:,59])
        if name=="transformer":
            out["access"] = pairing(model,x,y,meta)
        else:
            out["updates"] = intervention(model,x,y)
    out["recall"] = sidebar()
    (OUT/"evaluation.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out["access"],out["recall"])
if __name__=="__main__":
    main()
