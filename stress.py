"""Stress test of the renewal example on fresh task draws (seeds 1000+), RBF features unless stated.
Rivals get a 400-point line search on [0,2]; adds PCA at k-1 and k+1, two GN steps, and parameter variations."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import sys
import numpy as np, pickle, core, problems as pb
from multiprocessing import Pool
BASE=dict(n=200,adv=.95,reset=.005,g=.99,k=4,width=.12,task='bumps',feat='rbf')
VAR=[{}]+[dict(k=k) for k in(2,3,5,6,7,8)]+[dict(adv=a) for a in(.6,.8,1.)]+[dict(reset=r) for r in(.001,.002,.01,.02,.05)]+[dict(g=g) for g in(.9,.95,.98,.995)]+[dict(width=w) for w in(.03,.06,.2)]+[dict(task=t) for t in('goals','id','signed')]+[dict(feat=f) for f in('fourier',None)]
def one(a):
    vi,seed=a; c={**BASE,**VAR[vi]}; k=c['k']; x=(np.arange(c['n'])/c['n'])[:,None]
    P,_=pb.cycle(c['n'],c['adv'],c['reset']); r=np.random.default_rng(seed)
    if c['task'] in('bumps','signed'):
        cen=x[r.choice(c['n'],30)]; R=np.exp(-((x-cen.T)**2)/(2*c['width']**2))
        if c['task']=='signed': R=R@r.normal(size=(30,30))
        old=pb.tasks; pb.tasks=lambda *z:R
        try: A,V,li=pb.build(P,x,c['g'],'x',c['feat'],seed)
        finally: pb.tasks=old
    else: A,V,li=pb.build(P,x,c['g'],c['task'],None if c['task'] in('goals','id') else c['feat'],seed)
    st=core.pca(V,k); d=core.directions(A,st,k); Vc=st['Vc']; J0=core.J(st['U'],A,Vc); o=dict(s=d['Lam'][-1]/d['Sig'][0],PCA=J0)
    Xg,_=core.gn(A,st,d,k)
    D={'Grad':-d['M']*np.linalg.norm(d['X0'])/np.linalg.norm(d['M']),'Right':-d['M']/d['Lam'],'GN':Xg,'Both':d['X0']}
    for m,X in D.items():
        o[m]=core.search(X,A,st,Vc,J0)[0]; o[m+'f'],t=core.search(X,A,st,Vc,J0,True)
        if li is not None:
            Q,Vt=li; W=st['U']+st['N']@(t*X); o['true_'+m]=np.sum((Q@W@np.linalg.solve(W.T@A@W,W.T@(A@V))-Vt)**2)
    if li is not None: W=st['U']; o['true_PCA']=np.sum((Q@W@np.linalg.solve(W.T@A@W,W.T@(A@V))-Vt)**2)
    o['PCAm']=core.J(core.pca(V,k-1)['U'],A,V); o['PCAp']=core.J(core.pca(V,k+1)['U'],A,V)
    sc=np.sqrt(d['Lam']/d['Lam'][-1]); f1,h1=core.lbfgs(st['U'],A,Vc); f2,h2=core.lbfgs(st['U'],A,Vc,sc)
    ref=min(f1,f2)
    if vi in(0,2,5) : 
        for _ in range(4): ref=min(ref,core.lbfgs(np.linalg.qr(r.standard_normal(st['U'].shape))[0],A,Vc)[0])
    o['Jref']=ref; o['ref_from_pca']=min(f1,f2)
    for nm,h in(('LB',h1),('LBs',h2)):
        w=h<=o['Bothf']; o['n_'+nm]=int(np.argmax(w)) if w.any() else 999
        o[nm+'14']=h[min(14,len(h)-1)]
    return vi,seed,o
if __name__=='__main__':
    jobs=[(v,1000+s) for v in range(len(VAR)) for s in range(50 if v==0 else 20)]
    with Pool(4) as p: res=p.map(one,jobs,chunksize=2)
    pickle.dump(res,open('results/stress.pkl','wb'))
    print('variation | s | median % above Jref: PCA Grad Right GN Both (fine search) | PCA(k-1) PCA(k+1) as % above Jref(k) | beats both rivals, clear | evals to match: LBFGS, scaled | true-error cut vs PCA, vs best rival %')
    for vi,v in enumerate(VAR):
        O=[o for a,_,o in res if a==vi]; md=lambda f:np.median([f(o) for o in O]); ex=lambda m:md(lambda o:100*(o[m]/o['Jref']-1))
        riv=lambda o:min(o['Rightf'],o['GNf']); win=sum(o['Bothf']<riv(o) for o in O); cl=sum(o['Bothf']<=min(.95*o['PCA'],.98*riv(o)) and o['Bothf']<o['LB14'] for o in O)
        l=f"{str(v):18s}| {md(lambda o:o['s']):5.2f} | "+' '.join(f'{ex(m):7.1f}' for m in('PCA','Gradf','Rightf','GNf','Bothf'))+f" | {ex('PCAm'):7.0f} {ex('PCAp'):6.0f} | {win}/{len(O)} {cl}/{len(O)} | {md(lambda o:o['n_LB']):.0f} {md(lambda o:o['n_LBs']):.0f}"
        if 'true_PCA' in O[0]: l+=f" | {md(lambda o:100*(1-o['true_Both']/o['true_PCA'])):.1f} {md(lambda o:100*(1-o['true_Both']/min(o['true_Right'],o['true_GN']))):.1f}"
        print(l)
