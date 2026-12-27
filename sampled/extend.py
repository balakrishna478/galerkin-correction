
"""Same paths, seeds and estimates as the archived runs, with baselines they leave out:
right scaling, one more PCA feature, the full estimated model, and the best rank-k space for the estimated model."""
import os
for v in('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,pandas as pd,time
from multiprocessing import Pool
import benchmark as b, pendulum as pd_
def dirs(A,V,U,lam):
    p=b.Problem(A,V,U,lam); c=p.correction(); g1=p.gn(1)[0]
    cos=np.sum(c*g1)/np.linalg.norm(c)/np.linalg.norm(g1)
    return p,dict(right=-p.M/lam,corr=c,gn1=g1,gn=p.gn()[0]),cos
def grid(a):
    side,fam,sd=a; rows=[]
    nb,q=b.grid(side,fam,np.random.default_rng(4800+side)); P=b.matrix(nb,q); d=b.stationary(P)
    path=b.trajectory(nb,q,400000+side*1000+sd,max(b.BUDGETS))
    for rw in b.REWARDS:
        R=b.make_rewards(side,rw,np.random.default_rng(900000+side*1000+sd)); tr={g:b.setup(P,g,R,d) for g in b.GAMMAS}
        for T in b.BUDGETS:
            Ph=b.estimate(nb,path[:T+1]); dh=b.stationary(Ph)
            for g in b.GAMMAS:
                dt,At,Vt=tr[g]; dh_,A,V=b.setup(Ph,g,R,dh); up,ss,_=np.linalg.svd(V,full_matrices=False)
                act=lambda Z:np.sum(((dt/dh)[:,None]*Z-Vt)**2)
                for k in b.RANKS:
                    U=up[:,:k]; lam=ss[:k]**2; p,D,cos=dirs(A,V,U,lam)
                    r=dict(n=side**2,env=fam,task=rw,seed=sd,budget=T,gamma=g,rank=k,s=lam[-1]/ss[k]**2,cos=cos,pca=act(p.predict(U)),full=act(V),plus=act(p.predict(up[:,:k+1])),pca_est=p.loss(U))
                    for m,X in D.items(): W,t,l=p.search(X); r[m]=act(p.predict(W)); r[m+'_est']=l
                    rows.append(r)
    return rows
def pend(sd):
    q=pd_; rows=[]; par=q.tasks(630000+sd); xs=q.train(180000+sd); st=q.start(np.random.default_rng(270000+sd),q.STARTS)
    y1=q.mc(st,par,360000+sd); y2=q.mc(st,par,450000+sd)
    for T in q.BUDGETS:
        x=xs[:T//q.BLOCK]; flat=x.reshape(-1,2); f=q.phi(flat); fn=np.roll(f.reshape(-1,q.BLOCK,f.shape[1]),-1,axis=1).reshape(f.shape)
        l,Q=q.eigh(f.T@f/T); keep=l>1e-8*l[-1]; B=Q[:,keep]/np.sqrt(l[keep]); fw=f@B; A=np.eye(B.shape[1])-q.GAMMA*(fw.T@(fn@B)/T)
        V=np.linalg.solve(A,fw.T@q.reward(flat,par)/T); fv=q.phi(st)@B; act=lambda Z:q.heldout(fv@Z,y1,y2); up,ss,_=np.linalg.svd(V,full_matrices=False)
        for k in q.RANKS:
            U=up[:,:k]; lam=ss[:k]**2; p,D,cos=dirs(A,V,U,lam)
            r=dict(seed=sd,budget=T,rank=k,s=lam[-1]/ss[k]**2,cos=cos,pca=act(p.predict(U)),full=act(V),plus=act(p.predict(up[:,:k+1])),pca_est=p.loss(U),norm=np.mean(y1*y2))
            for m,X in D.items(): W,t,L=p.search(X); r[m]=act(p.predict(W)); r[m+'_est']=L
            rows.append(r)
    return rows
if __name__=='__main__':
    t0=time.time()
    with Pool(4) as pool:
        r=pool.map(pend,range(12),chunksize=1); pd.DataFrame(sum(r,[])).to_csv('results/pendulum_ext.csv',index=False); print('pendulum',time.time()-t0,flush=True)
        J=[(s,f,sd) for s in(32,16,8) for f in b.FAMILIES for sd in range(12)]
        r=pool.map(grid,J,chunksize=1); pd.DataFrame(sum(r,[])).to_csv('results/grid_ext.csv',index=False); print('grid',time.time()-t0,flush=True)
