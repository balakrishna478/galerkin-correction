"""Matched correction/GN benchmark; no external data. BLAS threads: one."""
import argparse, time, json, platform, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import solve, svd, qr, lstsq, lu_factor, lu_solve
from scipy.sparse import csr_matrix, eye, diags
from scipy.sparse.linalg import spsolve, cg, LinearOperator
from threadpoolctl import threadpool_limits, threadpool_info

TRIALS=(0.,)+tuple(2.**-j for j in range(13))
SEEDS=range(12)
BUDGETS=(16384,65536,262144)
RANKS=(4,8,16)
GAMMAS=(.90,.99)
SIZES=(8,16,32)
FAMILIES=('wind','heterogeneous')
REWARDS=('goals','smooth')

def grid(side, family, rng):
    n=side**2
    idx=np.arange(n)
    x,y=np.divmod(idx,side)
    nb=np.stack([idx, x*side+(y+1)%side, x*side+(y-1)%side,
                 ((x+1)%side)*side+y,((x-1)%side)*side+y],axis=1)
    if family=='wind':
        p=np.tile([.12,.48,.07,.26,.07],(n,1))
    else:
        # heterogeneous, directed, nonuniform stationary distribution
        p=rng.dirichlet([2,6,1.5,4,1.5],size=n)
        p=.75*p+.25*np.array([.2,.2,.2,.2,.2])
    return nb,p

def make_rewards(side, family, rng,m=48):
    x,y=np.divmod(np.arange(side**2),side)
    x=x/side;y=y/side
    centers=rng.random((m,2))
    dx=np.minimum(abs(x[:,None]-centers[:,0]),1-abs(x[:,None]-centers[:,0]))
    dy=np.minimum(abs(y[:,None]-centers[:,1]),1-abs(y[:,None]-centers[:,1]))
    if family=='goals':
        R=np.exp(-(dx**2+dy**2)/(2*.10**2))
        # spatially extended rewards, not state indicators
    else:
        base=np.column_stack([f(2*np.pi*(i*x+j*y))
            for i in range(-3,4) for j in range(0,4) if i or j
            for f in (np.sin,np.cos)])
        R=base@rng.normal(size=(base.shape[1],m))
        R=R/np.sqrt(np.mean(R**2,axis=0))
    return R

def matrix(nb,p):
    n=len(nb);return csr_matrix((p.ravel(),(np.repeat(np.arange(n),nb.shape[1]),nb.ravel())),shape=(n,n))

def stationary(P):
    n=P.shape[0];A=(eye(n,format='csr')-P.T).tolil()
    A[-1,:]=np.ones(n);b=np.zeros(n);b[-1]=1
    d=spsolve(A.tocsc(),b)
    assert d.min()>0 and np.max(abs(P.T@d-d))<1e-10
    return np.sqrt(d)

def setup(P,gamma,R,d=None):
    if d is None:d=stationary(P)
    A=eye(len(d),format='csr')-gamma*(diags(d)@P@diags(1/d))
    V=spsolve(A.tocsc(),d[:,None]*R)
    return d,A,V

def trajectory(nb,p,seed,T):
    rng=np.random.default_rng(seed)
    x=np.empty(T+1,dtype=np.int64);x[0]=rng.integers(len(nb))
    c=np.cumsum(p,axis=1);c[:,-1]=1
    u=rng.random(T)
    for t in range(T):x[t+1]=nb[x[t],np.sum(c[x[t]]<=u[t])]
    return x

def estimate(nb,path):
    # Known five-neighbor geometry, no access to probabilities.
    match=nb[path[:-1]]==path[1:,None]
    assert np.all(match.sum(1)==1)
    a=match.argmax(1)
    count=np.bincount(path[:-1]*5+a,minlength=len(nb)*5).reshape(-1,5)
    return matrix(nb,(count+.1)/(count.sum(1,keepdims=True)+.5))

class Problem:
    def __init__(self,A,V,U,lam):
        self.A=A;self.V=V;self.U=U;self.lam=lam
        self.AV=A@V;self.n,self.k=U.shape
        self.AU=A@U;self.AtU=A.T@U;self.K=U.T@self.AU
        self.lu=lu_factor(self.K)
        self.L=lu_solve(self.lu,U.T@self.AV)
        self.F=U@self.L-V;self.AF=A@self.F
        self.T=self.proj(lu_solve(self.lu,self.AtU.T).T).T
        self.Gsmall=np.eye(self.k)+self.T@self.T.T
        self.M=self.adj(self.F)
    def proj(self,X):return X-self.U@(self.U.T@X)
    def jac(self,X):
        X=self.proj(X);XL=X@self.L
        return XL-self.U@lu_solve(self.lu,X.T@self.AF+self.AtU.T@XL)
    def adj(self,Z):
        S=lu_solve(self.lu,self.U.T@Z,trans=1)
        return self.proj(Z@self.L.T-self.AF@S.T-self.AtU@(S@self.L.T))
    def pre(self,Y):
        Y=self.proj(Y)
        return (Y-self.T.T@solve(self.Gsmall,self.T@Y,assume_a='pos'))/self.lam[None,:]
    def correction(self):return -self.pre(self.M)
    def gn(self, itmax=200):
        def mat(x):
            X=x.reshape(self.n,self.k)
            # identity on normal complement keeps full-space operator SPD
            return (self.adj(self.jac(X))+(X-self.proj(X))).ravel()
        def pre(x):
            X=x.reshape(self.n,self.k)
            return (self.pre(X)+(X-self.proj(X))).ravel()
        p=self.n*self.k
        op=LinearOperator((p,p),matvec=mat,dtype=float)
        pc=LinearOperator((p,p),matvec=pre,dtype=float)
        count=[0]
        def cb(x):count[0]+=1
        x,info=cg(op,-self.M.ravel(),M=pc,maxiter=itmax,rtol=1e-10,atol=0,callback=cb)
        rel=np.linalg.norm(mat(x)+self.M.ravel())/max(np.linalg.norm(self.M),1e-300)
        if itmax==200:assert info==0 and rel<2e-9,(info,rel)
        return self.proj(x.reshape(self.n,self.k)),count[0],rel
    def gn_dense(self):
        n,k=self.n,self.k
        Q,_=qr(self.U,mode='full');N=Q[:,k:]
        AFn=N.T@self.AF; Tn=lu_solve(self.lu,self.AtU.T@N)
        j=np.empty((n*self.V.shape[1],(n-k)*k))
        # derivative in orthogonal coordinates (top k; complement n-k)
        for i in range(n-k):
            for h in range(k):
                X=np.zeros((n-k,k));X[i,h]=1
                top=-lu_solve(self.lu,X.T@AFn)-Tn@X@self.L
                j[:,i*k+h]=np.vstack((top,X@self.L)).ravel()
        F=np.vstack((self.U.T@self.F,N.T@self.F))
        x=lstsq(j,-F.ravel(),lapack_driver='gelsy')[0].reshape(n-k,k)
        return N@x
    def predict(self,W):
        return W@solve(W.T@(self.A@W),W.T@self.AV)
    def loss(self,W):
        F=self.predict(W)-self.V
        return np.sum(F*F)
    def search(self,X):
        ls=[self.loss(self.U+t*X) for t in TRIALS]
        i=int(np.argmin(ls))
        return self.U+TRIALS[i]*X,TRIALS[i],ls[i]

def pca(V,k):
    U,ss,_=svd(V,full_matrices=False,lapack_driver='gesdd')
    return U[:,:k],ss[:k]**2,ss[k]**2

def fit_methods(A,V,U,lam,d=None,dt=None,Vt=None, *, timed=False,dense=False):
    methods=['correction','gn1','gn']
    if dense:methods+=['dense']
    order=methods if not timed else methods[::-1]
    rows=[]
    # pca is common, distinct cost
    base=Problem(A,V,U,lam)
    W=U; pred=base.predict(W); l0=base.loss(U)
    def actual(p):return np.sum(((dt/d)[:,None]*p-Vt)**2) if d is not None else np.sum((p-V)**2)
    f0=actual(pred)
    for name in order:
        start=time.perf_counter()
        p=Problem(A,V,U,lam)
        if name=='correction': X=p.correction();iters=0;rel=None
        elif name=='gn1':X,iters,rel=p.gn(1)
        elif name=='gn':X,iters,rel=p.gn()
        else:X=p.gn_dense();iters=0;rel=None
        direct=time.perf_counter()-start
        W,t,l=p.search(X)
        end=time.perf_counter()-start
        # same trial search, no use of evaluation loss in selection
        f=actual(p.predict(W))
        if rel is None:rel=np.linalg.norm(p.adj(p.jac(X))+p.M)/max(np.linalg.norm(p.M),1e-300)
        rows.append(dict(method=name,fit_loss=f,estimated_loss=l,pca_loss=f0,pca_estimated=l0,
                         gain=100*(f0-f)/f0,estimated_gain=100*(l0-l)/l0,step=t,
                         direction_ms=1000*direct,total_ms=1000*end,iterations=iters,relative_residual=rel))
        assert l<=l0+1e-9*max(l0,1)
    return rows

def test():
    rng=np.random.default_rng(981)
    import importlib.util
    spec=importlib.util.spec_from_file_location('old_benchmark',Path(__file__).resolve().parents[1]/'value_pca_finite'/'benchmark.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    correction_parts,gn_direction,eigenspaces=old.correction_parts,old.gn_direction,old.eigenspaces
    maxerr={}
    for n in [8,17,30]:
        for k in [2,4]:
            for i in range(4):
                P=rng.dirichlet(np.ones(n),size=n)
                d,A,V=setup(csr_matrix(P),.93,rng.normal(size=(n,n+3)))
                U,N,lam,tail=eigenspaces(V,k)
                p=Problem(A,V,U,lam)
                X,M,G=correction_parts(A.toarray(),U,N,lam,tail)
                a=p.correction();b=N@X
                g,_,_=p.gn();gd=N@gn_direction(A.toarray(),V,U,N);g2=p.gn_dense()
                Z=rng.normal(size=V.shape);Y=p.proj(rng.normal(size=U.shape))
                for label,num,den in [
                    ('correction',np.linalg.norm(a-b),np.linalg.norm(b)),
                    ('gn',np.linalg.norm(g-gd),np.linalg.norm(gd)),
                    ('dense',np.linalg.norm(g2-gd),np.linalg.norm(gd)),
                    ('adjoint',abs(np.sum(p.jac(Y)*Z)-np.sum(Y*p.adj(Z))),abs(np.sum(p.jac(Y)*Z))+1)]:
                    err=num/max(den,1e-14);maxerr[label]=max(maxerr.get(label,0),err);assert err<1e-6,(label,err)
    print('24 independent-reference cases',maxerr,flush=True)

def empirical(out,seeds,sizes,budgets):
    rows=[]
    for side in sizes:
        for fam in FAMILIES:
            nb,p=grid(side,fam,np.random.default_rng(4800+side))
            P=matrix(nb,p);d=stationary(P)
            for sd in range(seeds):
                path=trajectory(nb,p,400000+side*1000+sd,max(budgets))
                for rw in REWARDS:
                    R=make_rewards(side,rw,np.random.default_rng(900000+side*1000+sd))
                    truths={g:setup(P,g,R,d) for g in GAMMAS}
                    for budget in budgets:
                        Ph=estimate(nb,path[:budget+1]);dh=stationary(Ph)
                        for gamma in GAMMAS:
                            dt,At,Vt=truths[gamma];dhat,A,V=setup(Ph,gamma,R,dh)
                            up,ss,_=svd(V,full_matrices=False,lapack_driver='gesdd')
                            for k in RANKS:
                                U,lam,tail=up[:,:k],ss[:k]**2,ss[k]**2
                                r=fit_methods(A,V,U,lam,dh,dt,Vt)
                                for z in r:
                                    rows.append(dict(side=side,n=side**2,environment=fam,task=rw,seed=sd,budget=budget,gamma=gamma,rank=k,
                                                     gap=lam[-1]/tail,**z))
                print('empirical',side,fam,sd,len(rows),flush=True)
                pd.DataFrame(rows).to_csv(out/'empirical.csv',index=False)

def scaling(out,reps):
    rows=[]
    # One fixed population instance per size and rank and five repeats.
    for side in (8,16,32,64):
        nb,p=grid(side,'heterogeneous',np.random.default_rng(773+side))
        P=matrix(nb,p);R=make_rewards(side,'smooth',np.random.default_rng(1773+side))
        t=time.perf_counter()
        d,A,V=setup(P,.99,R)
        setup_ms=1000*(time.perf_counter()-t)
        for k in (4,8,16):
            t=time.perf_counter();U,lam,tail=pca(V,k);pca_ms=1000*(time.perf_counter()-t)
            jac_bytes=8*(side**2)*R.shape[1]*(side**2-k)*k
            dense=side==8 and k in (4,8) # 5.9/11 MB; dense QR expensive
            fit_methods(A,V,U,lam,dense=False) # warm up
            for rep in range(reps):
                # Repeat and record shared upstream work in each timing trial.
                t=time.perf_counter();d,A,V=setup(P,.99,R);setup_ms=1000*(time.perf_counter()-t)
                t=time.perf_counter();U,lam,tail=pca(V,k);pca_ms=1000*(time.perf_counter()-t)
                for r in fit_methods(A,V,U,lam,timed=bool(rep%2),dense=dense):
                    rows.append(dict(n=side**2,rank=k,rep=rep,gap=lam[-1]/tail,setup_ms=setup_ms,pca_ms=pca_ms,
                                     dense_jacobian_bytes=jac_bytes,**r))
                print('scaling',side,k,rep,flush=True)
                pd.DataFrame(rows).to_csv(out/'scaling.csv',index=False)
    (out/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),platform=platform.platform(),numpy=np.__version__,cpu=next((x.split(':',1)[-1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'unknown') if Path('/proc/cpuinfo').exists() else platform.processor(),threads=threadpool_info()),indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['test','empirical','scaling','all'],default='all');ap.add_argument('--seeds',type=int,default=12)
    ap.add_argument('--sizes',type=int,nargs='+',default=SIZES);ap.add_argument('--budgets',type=int,nargs='+',default=BUDGETS)
    ap.add_argument('--reps',type=int,default=5);ap.add_argument('--out',type=Path,default=Path('results'));args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        if args.mode in ('test','all'):test()
        if args.mode in ('empirical','all'):empirical(args.out,args.seeds,args.sizes,args.budgets)
        if args.mode in ('scaling','all'):scaling(args.out,args.reps)
