"""Structured (matrix-free) versions of the methods, usable for n up to ~1000.
Everything takes whitened (A, V); V is compressed to n x rank first."""
import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import cg, LinearOperator
TRIALS=[2.0**-j for j in range(13)]

def loss_grad(W,A,V,grad=True):
    AW=A@W; Q=W.T@AW; L=np.linalg.solve(Q,W.T@(A@V)); F=W@L-V
    f=np.sum(F*F)
    if not grad: return f
    S=np.linalg.solve(Q.T,W.T@F)
    return f, 2*(F@L.T-A@(F@S.T)-A.T@(W@(S@L.T)))
def J(W,A,V): return loss_grad(W,A,V,False)

def pca(V,k):
    Q,sv,_=np.linalg.svd(V,full_matrices=True); lam=np.zeros(V.shape[0]); lam[:len(sv)]=sv**2
    return dict(U=Q[:,:k],N=Q[:,k:],lam=lam,Vc=Q[:,:len(sv)]*sv)

def directions(A,st,k):
    U,N,lam=st['U'],st['N'],st['lam']; Lam=lam[:k]; Sig=lam[k:]
    K=U.T@A@U; T=np.linalg.solve(K,U.T@A@N); G=np.eye(N.shape[1])+T.T@T
    H=N.T@A@N-(N.T@A@U)@T
    M=np.linalg.solve(K.T,(H*Sig@T.T).T).T-G@(Sig[:,None]*T.T)      # H Sigma T' K^-1 - G Sigma T'
    X0=-np.linalg.solve(G,M)/Lam
    return dict(K=K,T=T,G=G,H=H,M=M,X0=X0,Lam=Lam,Sig=Sig)

def gn(A,st,d,k,tol=1e-10):
    """Full Gauss-Newton: G X Lam + Jac*Jac X = -M, by preconditioned CG."""
    T,H,K,G,M,Lam,Sig=[d[x] for x in ('T','H','K','G','M','Lam','Sig')]
    Gi=np.linalg.inv(G); Ki=np.linalg.inv(K); m=len(Sig); sg=np.sqrt(Sig)
    # tail residual (-p, z-Xp): dp = Ki Y' H z - T Y T z ; d(z-Xp) = -Y T z  
    HS=H*sg; TS=T*sg
    def mv(y):
        Y=y.reshape(m,k); YT=Y@TS
        dp=Ki@(Y.T@HS)-T@YT
        out=G@Y*Lam + HS@dp.T@Ki + (YT-T.T@dp)@TS.T
        return out.ravel()
    pre=lambda y:(Gi@y.reshape(m,k)/Lam).ravel()
    x,info=cg(LinearOperator((m*k,m*k),matvec=mv),-M.ravel(),rtol=tol,maxiter=3000,M=LinearOperator((m*k,m*k),matvec=pre))
    return x.reshape(m,k),info

def search(X,A,st,Vc,J0,fine=False):
    U,NX=st['U'],st['N']@X; b=(J0,0.)
    for t in (np.linspace(0,2,401)[1:] if fine else TRIALS):
        v=J(U+t*NX,A,Vc)
        if v<b[0]: b=(v,float(t))
    return b

def lbfgs(W0,A,V,scale=None,maxiter=3000,trace=None):
    n,k=W0.shape; sc=np.ones(k) if scale is None else scale; h=[]
    def f(w):
        v,g=loss_grad(w.reshape(n,k)/sc,A,V); h.append(v); return v,(g/sc).ravel()
    r=minimize(f,(W0*sc).ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=maxiter,maxfun=10**5,ftol=1e-14,gtol=1e-9))
    return r.fun,np.minimum.accumulate(h)

def evaluate(A,V,k,starts=3,seed=0,full=True):
    st=pca(V,k); Vc=st['Vc']; d=directions(A,st,k); U=st['U']
    J0=J(U,A,Vc); o=dict(s=d['Lam'][-1]/d['Sig'][0],PCA=J0,floor=d['Sig'].sum())
    nM=np.linalg.norm(d['M']); nX=np.linalg.norm(d['X0'])
    o['relM']=nM/d['Sig'].sum()
    X={'Grad':-d['M']*nX/max(nM,1e-300),'Right':-d['M']/d['Lam'],'Both':d['X0']}
    X['GN'],o['gninfo']=gn(A,st,d,k)
    for m,D in X.items(): o[m],o['t_'+m]=search(D,A,st,Vc,J0)
    for nm,sc in (('LB',None),('LBs',np.sqrt(d['Lam']/d['Lam'][-1]))):
        f,h=lbfgs(U,A,Vc,sc)
        o[nm]=f
        for b in (5,14,30): o[f'{nm}{b}']=h[min(b,len(h)-1)]   # b evaluations beyond PCA
        o[nm+'_n2both']=int(np.argmax(h<=o['Both'])) if (h<=o['Both']).any() else -1
    ref=min(o['LB'],o['LBs'],J0)
    rng=np.random.default_rng(seed)
    if full:
        for _ in range(starts):
            ref=min(ref,lbfgs(np.linalg.qr(rng.standard_normal(U.shape))[0],A,Vc)[0])
    o['Jref']=ref
    return o
