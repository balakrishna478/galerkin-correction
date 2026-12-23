import json,numpy as np
from scipy.stats import spearmanr
Z=json.load(open('results/predict.json'))
for o in Z: o['ref']=min(o['ref'],min(o['armijo']),min(o['best']))
def one(o): return o['best'][1] if len(o['best'])>1 else o['J0']
def rep(nm,O):
    J0=np.array([o['J0'] for o in O]);t=np.array([o['tau0'] for o in O]);rho=np.array([o['rho'] for o in O]);r=np.array([o['ref'] for o in O]);w=np.array([one(o) for o in O])
    p=np.minimum(t,rho)/J0;g=1-w/J0;gs=1-r/J0
    a,b=p>=.1,g>=.1
    print(f"{nm}: n {len(O)} useful {b.sum()} | predicted&useful {(a&b).sum()} false alarm {(a&~b).sum()} missed {(~a&b).sum()} right-no {(~a&~b).sum()} | tau only: tp {((t/J0>=.1)&b).sum()} fa {((t/J0>=.1)&~b).sum()} | rho only fa {((rho/J0>=.1)&~b).sum()} miss {((rho/J0<.1)&b).sum()} | rank corr p-gain {spearmanr(p,g)[0]:.3f}  p-possible {spearmanr(p,gs)[0]:.3f} rho-gain {spearmanr(rho/J0,g)[0]:.3f}")
    ok=(J0/r-1>1e-6); q=t[ok]/(J0-r)[ok]; print('   tau0/true excess quantiles 0,10,50,90,100:',np.round(np.quantile(q,[0,.1,.5,.9,1]),3),'within factor 2:',np.mean((q>.5)&(q<2)).round(3), 'gain>rho violations',(J0-r>rho*(1+1e-9)+1e-12).sum())
S=lambda st,f:[o for o in Z if o['set']==st and f(o)]
rep('cd all',S('cd',lambda o:1));rep('cd s>=10',S('cd',lambda o:o['s']>=10));rep('cd s>=100',S('cd',lambda o:o['s']>=100));rep('cd s<10',S('cd',lambda o:o['s']<10))
for s in(0,10,100,1000): rep(f'mk {s}',S('mk',lambda o:o['id'][4]==s))
for d in(.4,.2,.1,.05,.025): rep(f'jit {d}',S('jit',lambda o:o['id'][0]==d))
print('--- line search')
at=lambda h,j:h[min(j,len(h)-1)]
for nm,O in [('cd s>=10 & exc>=10%',S('cd',lambda o:o['s']>=10 and o['J0']/o['ref']>1.1)),('cd all',S('cd',lambda o:1)),('mk orig',S('mk',lambda o:o['id'][4]==0)),('mk10',S('mk',lambda o:o['id'][4]==10)),('mk100',S('mk',lambda o:o['id'][4]==100))]+[(f'jit {d}',S('jit',lambda o:o['id'][0]==d)) for d in(.4,.2,.1,.05,.025)]:
    for m in('armijo','best'):
        E=np.array([[100*(at(o[m],j)/o['ref']-1) for j in(0,1,2,3,5,10,20,30)] for o in O]); print(nm,m,len(O),'median',np.array2string(np.median(E,0),precision=4,suppress_small=False),'max',np.array2string(E.max(0),precision=3),'full first step',sum(o[m+'_t'][:1]==[1.0] for o in O),'mono',all(np.all(np.diff(o[m])<=0) for o in O))
