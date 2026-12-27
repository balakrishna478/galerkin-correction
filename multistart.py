"""Are the reference losses global minima? (1) Many more L-BFGS starts on the 180 Markov problems (all four gap settings), the 54 convection-diffusion problems
with s>=10 and PCA excess >=10%, and the renewal chain of Table 1. (2) Three-state chains with k=1, where a fine grid over all directions finds the global minimum."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import json, sys, numpy as np, core, problems as pb
from multiprocessing import Pool
TASKS=pb.tasks
def many(A,V,k,rng,nr,npert):
    st=core.pca(V,k); U,Vc=st['U'],st['Vc']; m=min(len(A),Vc.shape[1]); sc=np.sqrt(np.maximum(st['lam'][:k]/st['lam'][k-1],1)); f=[]
    for i in range(nr): f.append(core.lbfgs(np.linalg.qr(rng.standard_normal(U.shape) if i%2 else Vc@rng.standard_normal((Vc.shape[1],k)))[0],A,Vc,maxiter=1500)[0])     # any direction, or a random mix of the values
    for i in range(npert): f.append(core.lbfgs(np.linalg.qr(U+rng.standard_normal(U.shape)*rng.choice([.1,.3,1,3])/np.sqrt(len(A)))[0],A,Vc,sc,maxiter=1500)[0])
    return f,core.J(U,A,Vc),float(st['lam'][k:].sum())
def job(t):
    kind,a,old,i=t; rng=np.random.default_rng([77,i])
    if kind=='mk':
        from envs2 import E
        pb.tasks=TASKS; e,g,k,task,S=a; P,x=E[e](); A,V,_=pb.build(P,x,g,task,None,0); st=core.pca(V,k); nr=20 if not S else 6
        if S: l=st['lam'].copy(); l[:k]*=S*l[k]/l[k-1]; Q=np.linalg.svd(V,full_matrices=False); V=Q[0]*np.sqrt(l[:len(Q[1])])
    elif kind=='cd':
        from cd import op1,rhs
        d,eps,c,w,r,k=a; A,x=op1(100,eps,c,w); V=np.linalg.solve(A,rhs(x,r,0)); nr=20
    else:
        k,sd=a; n=200; x=np.arange(n)/n; P,_=pb.cycle(n,.95,.005); r=np.random.default_rng(sd); c=x[r.choice(n,30)]; R=np.exp(-((x[:,None]-c)**2)/(2*.12**2)); pb.tasks=lambda *z:R
        A,V,_=pb.build(P,x[:,None],.99,'x','rbf'); nr=20
    f,J0,fl=many(A,V,k,rng,nr,nr//2); u=1 if kind=='ren' else fl
    return dict(kind=kind,id=list(a),old=old,new=min(f)/u,J0=J0/u,hit=float(np.mean(np.array(f)/u<=min(min(f)/u,old)*1.001)))
def small(i):
    """Global minimum over all one-dimensional spaces of a three-state chain. Gaussian values, which some reward gives, keep the gap small."""
    rng=np.random.default_rng([99,i]); g=(.9,.99)[i%2]; P=rng.dirichlet(np.full(3,(.1,1)[i//2%2]),3)+1e-6; P/=P.sum(1,keepdims=True); d=np.sqrt(pb.stationary(P))
    A=np.eye(3)-g*d[:,None]*P/d; V=d[:,None]*rng.standard_normal((3,3)); th,ph=np.meshgrid(np.linspace(0,np.pi/2,181),np.linspace(0,2*np.pi,720,endpoint=False),indexing='ij')
    W=np.stack([np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)],-1).reshape(-1,3); a=np.einsum('ij,jk,ik->i',W,A,W); L=(W@(A@V))/a[:,None]; f=np.sum((W[:,:,None]*L[:,None,:]-V)**2,(1,2)); glob=min(core.lbfgs(W[j][:,None],A,V)[0] for j in np.argsort(f)[:5])
    st=core.pca(V,1); pc=core.lbfgs(st['U'],A,V)[0]; ms=min([pc]+[core.lbfgs(np.linalg.qr(rng.standard_normal((3,1)))[0],A,V)[0] for _ in range(4)]); dd=core.directions(A,st,1); fl=dd['Sig'].sum()
    tau=np.sum(dd['M']*np.linalg.solve(dd['G'],dd['M'])/dd['Lam']); J0=core.J(st['U'],A,V)
    return dict(s=st['lam'][0]/st['lam'][1],glob=glob/fl,grid=float(f.min()/fl),pca_start=pc/fl,multi=ms/fl,J0=J0/fl,tau=tau/fl)
def tasks():
    Z=json.load(open('results/predict.json')); T=[]
    for o in Z:
        old=min(o['ref'],min(o['armijo']),min(o['best']))
        if o['set']=='mk' or (o['set']=='cd' and o['s']>=10 and o['J0']/o['ref']>=1.1): T.append((o['set'],o['id'],old))
    T+=[('ren',(o['k'],o['seed']),o['Jref']) for o in json.load(open('results/ranks.json'))]
    return [(*t,i) for i,t in enumerate(T)]
if __name__=='__main__':
    T=tasks()
    with Pool(4) as p: R=p.map(job,T,chunksize=2); G=p.map(small,range(400),chunksize=10)
    json.dump(dict(many=R,small=G),open('results/multistart.json','w'),default=float)
