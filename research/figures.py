"""Rebuild evidence from archived runs without writing into results or posts."""
import csv, hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scripts import phase2_report, phase3_report, phase1_1d_report

R = Path("results")
P = Path("research")
one, two = P/"post_1", P/"post_2"
ev = json.loads((P/"evaluation.json").read_text())
blue, orange, green, purple = "#18588D","#C14A16","#00756A","#775196"
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titleweight":"bold","font.size":10,"axes.axisbelow":True})

def save(fig,path):
    fig.tight_layout()
    fig.savefig(path,dpi=200,bbox_inches="tight")
    plt.close(fig)

def records():
    sources = ["phase0_3_lr/control/transformer_s*.json","phase3/*_g*_s*.json",
               "phase1_1d/sched20k/*_s*.json","phase1_2/seq256_nd4/mamba_ssm_selective_s*.json",
               "phase1_2/seq256_nd4_sched20k/mamba_ssm_ablated_s*.json",
               "phase1_sched_followups/longbudget/*_s*.json","figure_models/*_s0.json"]
    files = sorted([p for pattern in sources for p in R.glob(pattern)]+list((P/"diagnostics").glob("*.json")))
    data = []
    for p in files:
        d = json.loads(p.read_text())
        assert d["complete"] and d["final_val_acc"]==d["history"][-1]["val_acc"]
        horizon = d.get("schedule_steps",d["max_steps"])
        if "sched20k" in str(p) or "seq256_nd4" in str(p):
            assert horizon==20000
        data.append([str(p),d["arch"],d["seed"],d["steps_run"],horizon,d["final_val_acc"],d["n_params"]])
    with (P/"experiment_registry.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["source","arch","seed","updates","schedule","val_token_accuracy","stored_parameters"])
        w.writerows(data)
    files += list((R/"figure_models").glob("*.pt"))+[R/"phase2"/(k+".json") for k in ["cost_scaling","streaming_state"]]
    files += [P/"PROTOCOL.md",P/"evaluate.py",P/"evaluation.json",P/"figures.py"]
    hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (P/"checkpoint_manifest.json").write_text(json.dumps(hashes,indent=2)+"\n")

def rebuild():
    for folder in (one, two):
        folder.mkdir(parents=True, exist_ok=True)
    records()
    with tempfile.TemporaryDirectory() as temp:
        for path in (R/"figure_models").glob("*.pt"):
            shutil.copy(path,temp)
        subprocess.run([sys.executable,"scripts/figure_models.py",temp], check=True)
        assert json.loads((Path(temp)/"figures_summary.json").read_text())==json.loads((R/"figure_models/figures_summary.json").read_text())
        for path in Path(temp).glob("*.png"):
            shutil.copy(path,one if path.stem=="attention_maps" else two)
    cost = json.loads((R/"phase2/cost_scaling.json").read_text())
    stream = json.loads((R/"phase2/streaming_state.json").read_text())
    assert phase2_report.gate_22(stream)["verdict"]=="PASS"
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    for arm,rec in cost["arms"].items():
        rows = rec["rows"]
        slopes = phase2_report.slopes(rows)
        print(arm,slopes)
        for ax,k,unit in zip(axes,["activation_bytes","time_s"],[2**-20,1000]):
            ax.plot([r["length"] for r in rows],[r[k]*unit for r in rows],"o-",label=phase2_report.LABELS[arm],color=phase2_report.COLORS[arm])
            ax.set(xscale="log",yscale="log",xlabel="Tokens")
            ax.set_xscale("log",base=2)
    axes[0].set_title("Activation memory (MiB)")
    axes[1].set_title("Forward + backward (ms)")
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle("T4 · batch 2 · only naïve attention timing interpreted")
    save(fig,one/"cost_scaling.png")
    phase2_report.plot_22(stream,two/"streaming_state.png")
    phase1_1d_report.plot(phase1_1d_report.collect(R/"phase1_1d/sched20k"),two/"items_carried.png")
    cells = phase3_report.load(R/"phase3")
    assert phase3_report.gate(cells)["verdict"]=="PASS"
    fig,ax = plt.subplots(figsize=(8,4))
    for arm in phase3_report.ARMS:
        gaps = sorted(g for a,g in cells if a==arm)
        stats = [phase3_report.stats(cells[arm,g]) for g in gaps]
        means = np.array([s["mean"] for s in stats])
        ax.errorbar(gaps,means,yerr=[means-[s["min"] for s in stats],[s["max"] for s in stats]-means],
                    fmt="o-" if len(gaps)>2 else "D",capsize=4,color=phase3_report.COLORS[arm],label=phase3_report.LABELS[arm])
    ax.axvline(127,ls="--",color="#666666")
    ax.axhline(1/62,ls=":",color="#666666")
    ax.set_xscale("log",base=2)
    ax.set_xticks([32,64,96,160,256,512],labels=[32,64,96,160,256,512])
    ax.set(xlabel="Minimum gap in tokens",ylabel="Answer accuracy",title="Selective copying · mean and range across 2–3 seeds")
    ax.legend(frameon=False,fontsize=8,loc="center right")
    save(fig,one/"distance.png")
    fig,axes = plt.subplots(1,2,figsize=(10,3.8))
    for key,label,color in zip(["selective","ablated"],["Selective","Joint ablation"],[blue,orange]):
        base = R/"phase1_2"/("seq256_nd4" if key=="selective" else "seq256_nd4_sched20k")
        for i,path in enumerate(sorted(base.glob(f"mamba_ssm_{key}_s*.json"))):
            hist=json.loads(path.read_text())["history"]
            axes[0].plot([r["step"] for r in hist],[r["val_acc"] for r in hist],color=color,alpha=.8,label=label if i==0 else None)
    axes[0].set(xlabel="Training updates",ylabel="Validation token accuracy",title="Length 256 · three seeds per arm")
    axes[0].legend(frameon=False)
    vals=[ev["updates"][k]["mean"] for k in ["noop","delta","B","C"]]
    bars=axes[1].bar(["Control","Mean Δ","Mean B","Mean C"],vals,color=[blue,orange,green,purple])
    axes[1].bar_label(bars,labels=[f"{v:.1%}" for v in vals],padding=3)
    axes[1].set(ylim=(0,1.17),ylabel="Test token accuracy",title="Length 64 · one trained Mamba")
    save(fig,two/"selection.png")
    fig,ax=plt.subplots(figsize=(7,4))
    for (key,values),label,style,color in zip(ev["recall"].items(),["Repeat first value","Eliminate revealed values","Transformer","Mamba"],["--","--","o-","o-"],[purple,green,orange,blue]):
        ax.plot(range(1,5),values,style,label=label,lw=2,color=color)
    ax.set(xticks=[1,2,3,4],xlabel="Query number",ylabel="Accuracy",title="Four associations · how much can a key-blind rule explain?")
    ax.legend(frameon=False)
    save(fig,two/"recall.png")

if __name__=="__main__":
    rebuild()
