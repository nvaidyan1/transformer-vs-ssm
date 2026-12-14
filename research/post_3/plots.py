"""Render the article's plots from the saved metrics."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .hidden import OUT, ARCH

DIR=OUT.parents[1]/'posts/figures/ssm_new'
colors=['#155d91','#b44318','#067361']
names=['Mamba','Mamba · fixed Δ, B, C','GRU']
ink='#1d3144'
def save(fig,name):
    fig.savefig(DIR/f'{name}.png',bbox_inches='tight',pad_inches=.2,dpi=180)
    plt.close(fig)

def main():
    DIR.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':11,'axes.titleweight':'bold','axes.titlepad':12,
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9aabb3',
        'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
        'axes.axisbelow':True,'grid.color':'#dae3e6'})
    flagged=json.loads((OUT/'flagged.json').read_text())
    prior=json.loads((OUT.parent/'phase5/gain.json').read_text())
    ex=prior['example']
    ts=np.arange(120)
    fig,ax=plt.subplots(figsize=(9,3.6),layout='constrained')
    ax.plot(ts,ex['kalman_gain'][:120],color=ink,lw=2.2,label='Kalman gain')
    ax.plot(ts,np.array(flagged['lookup'])[np.array(ex['flag'][:120],int)],color=colors[1],ls='--',lw=2,label='Two numbers and a flag')
    ax.plot(ts,prior['models']['switching_gru_L1_s0']['gain_sample'][0][:120],color=colors[2],lw=1.6,label='GRU sensitivity')
    ax.set(xlabel='Time step',ylabel='Response to the current reading',xlim=(0,119))
    ax.legend(frameon=False,ncol=3,loc='upper right',fontsize=10)
    save(fig,'flagged')
    results=json.loads((OUT/'transfer.json').read_text())['splits']
    fig,axes=plt.subplots(1,3,figsize=(10,4.3),layout='constrained',sharey=True)
    for ax,d,title in zip(axes,results.values(),['Familiar','Intermediate','More extreme']):
        for i,key in enumerate(['fixed','adaptive','imm',*ARCH,'oracle']):
            c=colors[i-3] if 3<=i<=5 else ink
            v=np.array(d[key]['seed_mse'])
            ax.scatter(v,[i]*len(v),c=c,s=26,alpha=.75)
            ax.text(v.mean(),i-.26,f'{v.mean():.3f}',ha='center',color=c,fontsize=9)
        ax.set(xlim=(.055,.365),ylim=(6.5,-.75),xlabel='Mean squared error')
        ax.set_yticks(range(7),['Fixed gain','Adaptive variance','Two-mode filter',*names,'Kalman + true regime'])
        ax.set_title(title)
        ax.axhline(5.5,ls=':',color='#8798a0')
        ax.grid(axis='x')
    save(fig,'transfer')
    suffix=json.loads((OUT/'suffix.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained',gridspec_kw={'width_ratios':[1,1.25]})
    for i,(key,c,name) in enumerate(zip(ARCH,colors,names)):
        gain=results['intermediate'][key]['gain']
        axes[0].plot(gain,[i,i],lw=2,color=c)
        for j,(v,fc) in enumerate(zip(gain,[c,'white'])):
            axes[0].scatter(v,i,s=65,edgecolor=c,facecolor=fc,zorder=3)
            axes[0].text(v,i+(.22 if j else -.22),f'{v:.3f}',ha='center',color=c,fontsize=9)
        t=[int(k) for k in suffix]
        gap=[d[key]['gap'][0] for d in suffix.values()]
        axes[1].plot(t,gap,'o-',color=c,lw=2)
        for j in range(3):
            axes[1].plot(t,[d[key]['seeds'][j] for d in suffix.values()],color=c,alpha=.25,lw=1)
    axes[0].set(yticks=range(3),yticklabels=names,xlabel='Local sensitivity',xlim=(.114,.193),ylim=(2.55,-.55))
    for tick,c in zip(axes[0].get_yticklabels(),colors):
        tick.set_color(c)
    axes[0].set_title('○ Noisy past    ● Quiet past',fontsize=11)
    axes[1].set_title('How long does the difference last?',fontsize=11)
    axes[1].set(xlabel='Identical readings before the probe',xticks=t,ylabel='Quiet minus noisy sensitivity')
    axes[1].axhline(0,ls=':',color=ink)
    axes[1].grid(axis='y')
    save(fig,'paired_history')

if __name__=='__main__':
    main()
