import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out=Path(__file__).parent/'analysis_output'
v=json.loads((out/'tuning.json').read_text(encoding='utf-8'))
t=json.loads((out/'test_results.json').read_text(encoding='utf-8'))
names=['M1','M4','RF','kNN']; labels=['M1 binned','M4','Random forest','kNN']
fig,axs=plt.subplots(1,2,figsize=(8,3.25),sharey=True)
for ax,period,aps,ci,prev in [
    (axs[0],'Sep–Oct validation',v['val_ap'],v['val_bootstrap']['ci'],v['val_prevalence']),
    (axs[1],'Nov–Dec test',t['ap'],t['bootstrap']['ci'],t['test_prevalence'])]:
    for i,name in enumerate(names):
        c='#127c82' if name=='M4' else ('#2f4257' if name=='RF' else '#697584')
        x=aps[name];lo,hi=ci[name]
        ax.errorbar(x,i,xerr=[[x-lo],[hi-x]],fmt='o',color=c,capsize=3,markersize=5,lw=1.4)
    ax.axvline(prev,color='#9b6d37',ls='--',lw=1.2)
    ax.set_title(f'{period} (rate {prev:.3f})',fontsize=10)
    ax.set_xlabel('Average precision',fontsize=9)
    ax.set_xlim(.17,.41)
    ax.set_yticks(range(len(names)),labels)
    ax.grid(axis='x',alpha=.18)
axs[0].invert_yaxis()
fig.tight_layout(w_pad=2.3)
fig.savefig(out/'ap_comparison.png',dpi=260,bbox_inches='tight')
