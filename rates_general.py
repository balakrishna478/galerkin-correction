"""High-precision check of (i) the fixed-preconditioner iteration rate s^-(2j+1), (ii) the noisy-input bounds."""
import sys, numpy as np, mpmath as mp
from multiprocessing import Pool
mp.mp.dps=60
def sol(a,b): return mp.inverse(a)*b
def M_(a): return mp.matrix(a.tolist())
def fro2(X): return sum(abs(x)**2 for x in X)
def orth(W):  # Gram-Schmidt twice
    Q=W.copy()
    for _ in range(2):
        for j in range(Q.cols):
            v=Q[:,j]
            for i in range(j): v=v-Q[:,i]*(Q[:,i].T*v)[0]
            Q[:,j]=v/mp.sqrt(fro2(v))
    return Q
def E(W,A): return mp.eye(A.rows)-W*sol(W.T*A*W,W.T*A)
def loss(W,A,V): return fro2(E(W,A)*V)
def frozen(W,A,V,Ah,Vh): return fro2(W*sol(W.T*Ah*W,W.T*Ah*Vh)-V)
def hgrad(W,A,V):
    Q=W.T*A*W; L=sol(Q,W.T*A*V); F=W*L-V; S=sol(Q.T,W.T*F)
    return F*L.T-A*F*S.T-A.T*W*S*L.T
def pcaframe(V,k):
    w,Q=mp.eigsy(V*V.T); n=V.rows; o=sorted(range(n),key=lambda i:-w[i]); R=mp.matrix(n,n)
    for a,i in enumerate(o): R[:,a]=Q[:,i]
    return R[:,:k],R[:,k:]
def model(A,V,U,N):
    T=sol(U.T*A*U,U.T*A*N); G=mp.eye(N.cols)+T.T*T; Lam=U.T*V*V.T*U
    return G,Lam
def step(X,A,V,U,N,G,Lam):
    g=N.T*hgrad(U+N*X,A,V); return X-sol(Lam.T,sol(G,g).T).T
def instance(seed,n=6):
    r=np.random.default_rng(seed); B=r.standard_normal((n,n)); K=r.standard_normal((n,n)); return M_(.3*np.eye(n)+B@B.T/n+(K-K.T)),r
def _unused(seed,n=6):
    r=np.random.default_rng(seed); P=r.dirichlet(np.full(n,.3),size=n)+1e-3; P/=P.sum(1,keepdims=True)
    M=P.T-np.eye(n); M[-1]=1; b=np.zeros(n); b[-1]=1; d=np.sqrt(np.linalg.solve(M,b)); return M_(np.eye(n)-.8*(d[:,None]*P/d)),r
def job(a):
    kind,seed,s,ratio=a; n,k=6,2; A,r=instance(seed); O=orth(M_(r.standard_normal((n,n)))); q=n+2; Rr=orth(M_(r.standard_normal((q,n))))
    tail=[1,mp.mpf('.6'),mp.mpf('.3'),mp.mpf('.1')]; lam=[mp.mpf(s)*mp.mpf(ratio),mp.mpf(s)]+tail
    V=O*mp.diag([mp.sqrt(x) for x in lam])*Rr.T; U,N=O[:,:k],O[:,k:]; G,Lam=model(A,V,U,N)
    X=mp.matrix(n-k,k); its=[loss(U,A,V)]; X1=None
    for j in range(40):
        X=step(X,A,V,U,N,G,Lam); its.append(loss(U+N*X,A,V))
        if j==0: X1=X.copy()
    Js=its[-1]; o=dict(kind=kind,seed=seed,s=s,ratio=ratio,ex=[float((i-Js)/Js) for i in its[:5]],conv=float(abs(its[-1]-its[-2])))
    if kind=='noise':
        o['noise']=[]
        DA=M_(r.standard_normal((n,n))); DA=DA/mp.sqrt(max(mp.eigsy(DA.T*DA)[0])); DV=M_(r.standard_normal((n,q))); DV=DV/mp.sqrt(fro2(DV))
        for da,dv in [(1e-1,0),(1e-2,0),(1e-3,0),(1e-4,0),(0,1e-1),(0,1e-2),(0,1e-3),(0,1e-4),(1e-2,1e-2),(1e-3,1e-3)]:
            if da>.1: continue
            Ah=A+DA*mp.mpf(da)*mp.mpf('.5'); da*=.5; Vh=V+DV*mp.mpf(dv); Uh,Nh=pcaframe(Vh,k); Gh,Lh=model(Ah,Vh,Uh,Nh)
            Xh=step(mp.matrix(n-k,k),Ah,Vh,Uh,Nh,Gh,Lh); W=Uh+Nh*Xh
            H=U.T*W; Xg=(N.T*W)*mp.inverse(H); e=mp.sqrt(fro2((Xg-X1)*mp.diag([mp.sqrt(l) for l in lam[:k]])))
            o['noise'].append((da,dv,float(loss(W,A,V)-Js),float(frozen(W,A,V,Ah,Vh)-Js),float(e)))
    return o
if __name__=='__main__':
    import json
    J=[('noise',sd,10.**p,10.**q) for sd in range(6) for p in (2,3,4,6) for q in (0,3,6)]
    with Pool(4) as p: R=p.map(job,J,chunksize=1)
    json.dump(R,open('results/rates_general.json','w'))
    print('max unconverged',max(o['conv'] for o in R))
    print('iteration: max over seeds of s^(2j+1)*relative excess, j=0..3')
    for s in (1e2,1e3,1e4,1e6):
        for q in (1.,1e3,1e6): print(f"{s:.0e} l1/s={q:.0e}",[f"{max(o['ex'][j]*s**(2*j+1) for o in R if o['s']==s and o['ratio']==q):.3g}" for j in range(4)])
    print('noise: max over seeds and noise of  excess/(s^-3+dv^2+da^2/s),  e/(dv+da/sqrt s),  frozen/(s^-3+dv+da)')
    for s in (1e2,1e3,1e4,1e6):
        for q in (1.,1e3,1e6):
            Z=[(o['s'],)+tuple(z) for o in R if o['s']==s and o['ratio']==q for z in o['noise']]
            print(f"{s:.0e} {q:.0e}",*(f"{max(f(*z) for z in Z):.3g}" for f in (lambda s,a,v,x,fz,e:x/(s**-3+v*v+a*a/s),lambda s,a,v,x,fz,e:e/(v+a/s**.5),lambda s,a,v,x,fz,e:fz/(s**-3+v+a))),
              '| min refit excess %.1e'%min(z[3] for z in Z))
    print('noise orders: seed 0, s=1e6, ratio 1e3'); 
    for z in [o for o in R if o['seed']==0 and o['s']==1e6 and o['ratio']==1e3][0]['noise']: print('  dA %.0e dV %.0e refit %.3e frozen %.3e e %.2e'%z)
