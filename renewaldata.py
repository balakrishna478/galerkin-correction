"""Renewal chain from one trajectory: loss of the estimated features with exact readout, and error of the fitted readout.
Same 50 task draws as ranks.py (seeds 1000-1049), one fresh trajectory each, nested lengths. The learner sees states and rewards and forms TD moments of
the 26 features from the trajectory: no known weights, no transition model. All errors are relative to the best k-feature loss found with exact data."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import json
import numpy as np, core, problems as pb
from multiprocessing import Pool
n=200; x=np.arange(n)/n; g=.99; TT=[10**4,31623,10**5,316228,10**6,3162278,10**7]; KS=(4,5)
def path(rng,T):
    """States of the chain: replaced with probability .005, else one step older with probability .95, else unchanged; age 0 follows age 199."""
    u=rng.random(T); r=u<.005; a=np.cumsum((u>=.005)&(u<.005+.995*.95)); a=np.r_[0,a]; last=np.maximum.accumulate(np.where(np.r_[False,r],np.arange(T+1),0))
    start=rng.integers(n); return ((a-a[last]+np.where(last==0,start,0))%n).astype(np.int64)
def fit(A,V,k):
    st=core.pca(V,k); d=core.directions(A,st,k); J0=core.J(st['U'],A,st['Vc']); v,t=core.search(d['X0'],A,st,st['Vc'],J0,True)
    return st['U'],st['U']+st['N']@(t*d['X0'])
def one(sd):
    P,_=pb.cycle(n,.95,.005); r=np.random.default_rng(1000+sd); c=x[r.choice(n,30)]; R=np.exp(-((x[:,None]-c)**2)/(2*.12**2)); pb.tasks=lambda *z:R
    A,V,(Q,Vt)=pb.build(P,x[:,None],g,'x','rbf'); w,v=np.linalg.eig(P.T); pi=np.abs(np.real(v[:,np.argmax(w.real)])); pi/=pi.sum(); F=Q/np.sqrt(pi)[:,None]     # features, whitened under the true weights
    z=path(np.random.default_rng(5000+sd),TT[-1]); out=[]; ref={}
    for k in KS:
        st=core.pca(V,k); sc=np.sqrt(st['lam'][:k]/st['lam'][k-1]); f=[core.lbfgs(st['U'],A,V)[0],core.lbfgs(st['U'],A,V,sc)[0]]+[core.lbfgs(np.linalg.qr(r.standard_normal(st['U'].shape))[0],A,V)[0] for _ in range(4)]
        U,W=fit(A,V,k); ref[k]=min(f); out.append(dict(sd=sd,k=k,T=0,s=st['lam'][k-1]/st['lam'][k],pca=core.J(U,A,V)/ref[k],corr=core.J(W,A,V)/ref[k]))
    for T in TT:
        N=np.bincount(z[:T]*n+z[1:T+1],minlength=n*n).reshape(n,n)/T; m=N.sum(1); C=F.T@(m[:,None]*F); e,Y=np.linalg.eigh(C); B=Y/np.sqrt(e)   # whiten under the sampled weights
        Ah=np.eye(len(e))-g*B.T@(F.T@N@F)@B; Vh=np.linalg.solve(Ah,B.T@(F.T@(m[:,None]*R)))
        for k in KS:
            o=dict(sd=sd,k=k,T=T)
            for nm,W in zip(('pca','corr'),fit(Ah,Vh,k)):
                o[nm]=core.J(B@W,A,V)/ref[k]; o[nm+'_fit']=np.sum((B@W@np.linalg.solve(W.T@Ah@W,W.T@Ah@Vh)-V)**2)/ref[k]
            out.append(o)
    return out
if __name__=='__main__':
    with Pool(4) as p: res=sum(p.map(one,range(50),chunksize=1),[])
    json.dump(res,open('results/renewaldata.json','w')); md=np.median
    for k in KS:
        ex={o['sd']:o for o in res if o['k']==k and o['T']==0}; print('k',k,'median s %.2f'%md([o['s'] for o in ex.values()]),'exact data, excess %%: PCA %.1f correction %.2f'%tuple(100*(md([o[m] for o in ex.values()])-1) for m in('pca','corr')))
        print('T | median excess % exact readout: PCA, correction | fitted readout: PCA, correction | median |change| from exact data, % of best loss: features, fitted | sets where the correction beats PCA, fitted')
        for T in TT:
            O=[o for o in res if o['k']==k and o['T']==T]; f=lambda m:100*(md([o[m] for o in O])-1); d=lambda m:100*md([abs(o[m]-ex[o['sd']]['corr']) for o in O])
            print(T,'| %.1f %.2f | %.1f %.2f | %.3g %.3g | %d'%(f('pca'),f('corr'),f('pca_fit'),f('corr_fit'),d('corr'),d('corr_fit'),sum(o['corr_fit']<o['pca_fit'] for o in O)))
