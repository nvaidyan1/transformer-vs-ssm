"""Rebuild the two new posts' illustrations from saved evidence."""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research import evaluate as ev
from scripts.phase3_report import load, stats

DATA = ROOT / 'expn_frozen'
if not (DATA / 'SHA256.json').exists():
    DATA = ROOT
R = DATA / 'results'
OUT = ROOT / 'posts/figures/ssm_new'
blue, red, green, ink, grey = '#175b96','#b94620','#087361','#1d3144','#627682'
plt.rcParams.update({'font.size':11,'axes.titleweight':'bold','axes.titlepad':12,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9aabb3',
    'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
    'axes.axisbelow':True, 'grid.color':'#dae3e6','grid.linewidth':.7})

def read(path):
    return json.loads(path.read_text())

def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=190,bbox_inches='tight',pad_inches=.18)
    plt.close(fig)

def pct(ax):
    ax.set_ylim(-.035,1.055)
    ax.set_yticks(np.arange(0,1.01,.25))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis='y')

@torch.inference_mode()
def example():
    x=torch.zeros(3,64,dtype=torch.long)
    x[:,[4,18,34,51]]=torch.tensor([7,3,9,5])
    x[:,59:]=torch.tensor([1,7,3,9,5])
    x[1,18]=0
    x[1,28]=3
    x[2,18]=x[2,61]=8
    ev.SAVED=R/'figure_models'
    logits,att=ev.restore('transformer')(x,return_attention=True)
    assert torch.equal(logits[:,59:63].argmax(-1),x[:,60:])
    assert torch.equal(ev.restore('mamba_ssm')(x)[:,59:63].argmax(-1),x[:,60:])
    fig,ax=plt.subplots(figsize=(9,3.6),layout='constrained')
    for i,label in enumerate(['Original','Move the 3','Replace the 3']):
        y=2-i
        ax.scatter(np.arange(59),[y]*59,s=7,c='#b8c8ce')
        ax.text(-2,y,label,ha='right',va='center')
        for p in x[i,:59].nonzero().ravel().tolist():
            ax.text(p,y,str(int(x[i,p])),color='white',weight='bold',ha='center',va='center',
                    bbox=dict(boxstyle='round,pad=.28',fc=red if p in [18,28] else blue,ec='none'))
        ax.plot([59,59],[y-.23,y+.23],color=ink,lw=2)
        for j,v in enumerate(x[i,60:].tolist()):
            ax.text(64+3*j,y,str(v),color=red if j==1 else ink,weight='bold',ha='center',va='center',size=14)
    ax.text(0,2.64,'Input   /   59 positions',weight='bold')
    ax.text(68.5,2.64,'Predictions',weight='bold',ha='center')
    ax.text(59,-.55,'Marker',ha='center')
    ax.set(xlim=(-18,77),ylim=(-.75,2.95))
    ax.axis('off')
    save(fig,'three_inputs')
    fig,axes=plt.subplots(3,1,figsize=(9,5.2),sharex=True,layout='constrained')
    for i,(ax,w) in enumerate(zip(axes,att)):
        a=w[0,:,60,:61].numpy()
        assert not (a.argmax(1)==18).any()
        ax.imshow(a,aspect='auto',cmap='Blues',vmin=0,vmax=1,interpolation='nearest')
        for j,p in enumerate(a.argmax(1)):
            ax.scatter(p,j,marker='o',s=36,facecolors='none',edgecolors=red,lw=1.4)
        ax.axvline(18,color=red,lw=1.4,ls='--')
        ax.set_yticks(range(4),['H1','H2','H3','H4'])
        ax.set_ylabel(f'Layer {i+1}',labelpad=10)
    axes[0].set_title('Predicting the second symbol     /     circles mark each head’s largest weight',loc='left')
    axes[-1].set_xticks([4,18,34,51,59],['7 at 4','3 at 18','9 at 34','5 at 51','Marker'])
    axes[-1].get_xticklabels()[1].set_color(red)
    axes[-1].set_xlabel('Position being read   ·   darker blue means more weight')
    save(fig,'second_symbol')

def distance():
    cells=load(R/'phase3')
    fig,ax=plt.subplots(figsize=(9,4.3),layout='constrained')
    for arm,c,label,fmt in [('tcn_short',red,'TCN · 127','o-'),('tcn_small',green,'TCN · 769','s-'),('transformer',blue,'Transformer','D')]:
        gaps=sorted(g for a,g in cells if a==arm)
        d=[stats(cells[arm,g]) for g in gaps]
        means=np.array([s['mean'] for s in d])
        ax.errorbar(gaps,means,yerr=[means-[s['min'] for s in d],[s['max'] for s in d]-means],
                    fmt=fmt,label=label,capsize=4,color=c,lw=2)
    ax.set_xscale('log',base=2)
    ax.set_xticks([32,64,96,160,256,512],labels=[32,64,96,160,256,512])
    ax.axvspan(123,550,color=grey,alpha=.09)
    ax.text(137,.64,'Every source outside\nthe short TCN’s reach',color=grey)
    ax.axhline(1/62,ls=':',color=ink)
    ax.set(xlabel='Gap setting G (tokens)',ylabel='Answer accuracy',xlim=(29,550))
    pct(ax)
    ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,1.19),ncol=3)
    save(fig,'distance')

def cost():
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    d=read(R/'phase2/cost_scaling.json')
    s=read(R/'phase2/streaming_state.json')
    for name,c,label in [('transformer_naive',red,'Naïve attention'),('transformer_sdpa',blue,'SDPA'),('tcn',grey,'TCN'),('mamba_ssm',green,'Mamba')]:
        rows=d['arms'][name]['rows']
        axes[0].plot(d['lengths'],[r['activation_bytes']/2**20 for r in rows],'o-',color=c,label=label)
    for name,c,label in [('transformer',blue,'KV cache'),('tcn',grey,'TCN'),('mamba',green,'Mamba')]:
        axes[1].plot(s['contexts'],np.array(s['archs'][name]['measured_bytes'])/1024,'o-',color=c,label=label)
    for ax,title,unit in zip(axes,['Training activations','Carried into the next step'],['MiB · batch 2','KiB · batch 1']):
        ax.set_xscale('log',base=2)
        ax.set_yscale('log')
        ax.set_xticks(d['lengths'],labels=d['lengths'],rotation=30)
        ax.set(xlabel='Tokens',ylabel=unit)
        ax.grid(axis='y')
        ax.set_title(title,loc='left')
        ax.legend(frameon=False,fontsize=9,loc='upper left')
    save(fig,'memory')

def learning():
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
    for key,c,label in [('selective',blue,'Input-dependent'),('ablated',red,'Learned constants')]:
        base=R/'phase1_2'/('seq256_nd4' if key=='selective' else 'seq256_nd4_sched20k')
        for j,p in enumerate(sorted(base.glob(f'mamba_ssm_{key}_s*.json'))):
            h=read(p)['history']
            axes[0].plot([r['step'] for r in h],[r['val_acc'] for r in h],color=c,label=label if j==0 else None,alpha=.85)
    for n,c in [(64,blue),(256,red)]:
        h=read(R/f'phase1_sched_followups/longbudget/ablated_nd4_seq{n}_s0.json')['history']
        axes[1].plot([r['step'] for r in h],[r['val_acc'] for r in h],color=c,label=f'{n} tokens',lw=2)
    axes[1].axvline(4000,color=grey,ls=':')
    axes[0].set_xticks([0,1000,2000,3000,4000])
    axes[1].set_xticks([0,4000,10000,15000,20000])
    for ax,title in zip(axes,['256 tokens · three seeds','Learned constants · one seed']):
        pct(ax)
        ax.set_title(title,loc='left')
        ax.set_xlabel('Training updates')
        ax.legend(frameon=False,loc='center right',fontsize=9)
    axes[0].set_ylabel('Answer accuracy')
    save(fig,'learning')
    e=read(DATA/'research/evaluation.json')
    fig,ax=plt.subplots(figsize=(8,3),layout='constrained')
    vals=[e['updates'][k]['mean'] for k in ['noop','delta','B','C']]
    bars=ax.barh(range(4),vals,color=[ink,red,green,blue],height=.58)
    ax.set_yticks(range(4),['Unchanged','Hold Δ fixed','Hold B fixed','Hold C fixed'])
    ax.invert_yaxis()
    ax.set_xlim(0,1.15)
    ax.set_xticks([0,.25,.5,.75,1])
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.bar_label(bars,labels=[f'{v:.2%}' for v in vals],padding=5)
    ax.set_xlabel('Answer accuracy on the same 512 sequences')
    ax.grid(axis='x')
    save(fig,'interventions')
    fig,ax=plt.subplots(figsize=(8,3.6),layout='constrained')
    for key,c,marker,label in [('elimination',grey,'s--','Elimination without keys'),('mamba_ssm_d32',green,'o-','Mamba'),('transformer_m32',blue,'D-','Transformer')]:
        ax.plot(range(1,5),e['recall'][key],marker,color=c,label=label,ms=8,lw=2,mfc='white' if key=='elimination' else c)
    pct(ax)
    ax.set(xticks=range(1,5),xlabel='Query number',ylabel='Answer accuracy')
    ax.legend(loc='upper left',frameon=False)
    save(fig,'elimination')

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    example()
    distance()
    cost()
    learning()
