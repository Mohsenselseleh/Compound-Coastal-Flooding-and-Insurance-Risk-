"""Supplementary paired estimates for the rewritten manuscript.
Reuses the block-resampling scheme of inference.py (seed 91, 4,999 draws, 30-day circular blocks,
shared calendar slots across sites). Run from the GulfRun folder (needs output/, CoastalDaily.csv, extra.csv)."""
import numpy as np, pandas as pd
from pathlib import Path
sites=['Dauphin Island','Galveston','Key West','Pensacola','Port Isabel','St Petersburg']
raw=pd.concat([pd.read_csv(f,parse_dates=['date']) for f in ['CoastalDaily.csv','extra.csv']]).set_index(['site','date']).sort_index()
def loss(y,q):
    e=y-q;return np.maximum(.99*e,-.01*e)
def draws(x,idx,L):
    n=len(x)
    def total(v):
        s=np.vstack([np.zeros(v.shape[1]),np.vstack([v,v[:L]]).cumsum(0)])
        return (s[L:]-s[:-L])[idx[:,:-1]].sum(1)+s[idx[:,-1]+(n%L or L)]-s[idx[:,-1]]
    return total(np.nan_to_num(x))/total(np.isfinite(x[:,:1]))
def metrics(g,site):
    s=raw.loc[site].reindex(pd.date_range('2000-01-01','2025-12-31'))
    pers=1000*(s.peak_m-s.peak_m.shift()).abs().reindex(g.index)
    o=pd.DataFrame(index=g.index)
    o['persistence_mm']=pers
    o['plain_minus_persistence_mm']=g.plain-pers
    o['tide_minus_persistence_mm']=g.tide-pers
    o['AR_minus_persistence_mm']=g.AR-pers
    y=g.base_actual
    o['breach_pp_frozen']=100.*(y>g.M000);o['breach_pp_updated']=100.*(y>g.M111)
    # Shapley split of the frozen->updated change, as in summarize.py
    from itertools import permutations
    for metric,fun in [('breach_pp',lambda q:100.*(y>q)),('loss_USD',lambda q:loss(y,q))]:
        v=[fun(g['M'+format(j,'03b')]) for j in range(8)]
        phi=np.zeros((3,len(g)))
        for order in permutations(range(3)):
            j=0
            for k in order:
                nxt=j+2**(2-k);phi[k]+=(v[nxt]-v[j])/6;j=nxt
        for k,n in enumerate(['rainfall','water_level','dependence']):o[f'{metric}_{n}']=phi[k]
    for c in ['base','wet75','high75','scale15','cap2','cap5']:
        y=g[c+'_actual'];f=g[c+'_forest'];cn=g[c+'_conditional'];m=g[c+'_monthly']
        o[f'{c}_forest_breach_pct']=100.*(y>f);o[f'{c}_conditional_breach_pct']=100.*(y>cn);o[f'{c}_monthly_breach_pct']=100.*(y>m)
        o[f'{c}_forest_minus_conditional_USD']=loss(y,f)-loss(y,cn)
        o[f'{c}_forest_minus_monthly_USD']=loss(y,f)-loss(y,m)
        o[f'{c}_forest_loss_USD']=loss(y,f);o[f'{c}_conditional_loss_USD']=loss(y,cn);o[f'{c}_monthly_loss_USD']=loss(y,m)
    return o
rows=[];B=4999;L=30
for design in ['rolling','fixed']:
    cal=pd.date_range('2010-01-01' if design=='rolling' else '2020-01-01','2025-12-31')
    idx=np.random.default_rng(91).integers(len(cal),size=(B,(len(cal)+L-1)//L))
    est=[];rep=[]
    for s in sites:
        g=pd.concat([pd.read_csv(p,parse_dates=['date']) for p in Path('output').glob(f'{design}_{s}_*.csv')]).set_index('date').sort_index()
        o=metrics(g,s);r=draws(o.reindex(cal).values,idx,L);est.append(o.mean().values);rep.append(r)
        for k,v,(lo,hi) in zip(o.columns,est[-1],np.quantile(r,[.025,.975],axis=0).T):rows.append([design,s,k,v,lo,hi])
    for k,v,(lo,hi) in zip(o.columns,np.mean(est,0),np.quantile(np.mean(rep,0),[.025,.975],axis=0).T):rows.append([design,'Equal-gauge mean',k,v,lo,hi])
pd.DataFrame(rows,columns='design site metric estimate lower upper'.split()).to_csv('supplementary_intervals.csv',index=False)
