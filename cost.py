"""Sparse, matrix-free cost on renewal chains: one correction vs column-scaled L-BFGS to the same loss.
Counts applications of A or A' to an n x k block; value computation (needed by every method) timed separately."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, time, sys
from scipy.optimize import minimize
def problem(n,g=.99,adv=.95,horizon=1.,seed=1000):
    reset=horizon/n; i=np.arange(n)
    P=sp.csr_matrix((np.r_[np.full(n,adv),np.full(n,1-adv)]*(1-reset),(np.r_[i,i],np.r_[(i+1)%n,i])),shape=(n,n))+sp.csr_matrix((np.full(n,reset),(i,0*i)),shape=(n,n))
    M=(P.T-sp.eye(n)).tolil(); M[-1]=1; pi=sla.spsolve(M.tocsc(),np.eye(1,n,n-1).ravel()); d=np.sqrt(pi)
    r=np.random.default_rng(seed); x=i/n; R=np.exp(-(x[:,None]-x[r.choice(n,30)][None])**2/(2*.12**2))
    A=sp.eye(n)-g*sp.diags(d)@P@sp.diags(1/d); t=time.perf_counter(); V=d[:,None]*sla.splu((sp.eye(n)-g*P).tocsc()).solve(R); tv=time.perf_counter()-t
    return A.tocsr(),A.T.tocsr(),V,tv
def run(n,k,g):
    A,At,V,tv=problem(n,g); t=time.perf_counter(); Q,sv,_=np.linalg.svd(V,full_matrices=False); tp=time.perf_counter()-t
    U=Q[:,:k]; lam=sv**2; Lam=lam[:k]; Nt=Q[:,k:]; St=lam[k:]; Vc=Q*sv; vv=lam.sum()
    AV=A@Vc                                     # = whitened rewards, known input
    def corr():
        AU=A@U; K=U.T@AU; AtU=At@U; pr=lambda Z:Z-U@(U.T@Z)
        TT=pr(np.linalg.solve(K,AtU.T).T)       # N T'   (n x k)
        TS=Nt@(St[:,None]*(Nt.T@TT))            # N Sigma T'
        HS=A@TS; HS=pr(HS)-pr(AU)@(TT.T@TS)     # N H Sigma T'
        M=np.linalg.solve(K.T,HS.T).T-TS-TT@(TT.T@TS)
        X=-(M-TT@np.linalg.solve(np.eye(k)+TT.T@TT,TT.T@M))/Lam; AX=A@X
        K1=X.T@AU+U.T@AX; K2=X.T@AX; b0,b1=U.T@AV,X.T@AV; XX=X.T@X; c0,c1=U.T@Vc,X.T@Vc; best=vv*9e9
        for s in [0.]+[2.**-j for j in range(13)]:
            L=np.linalg.solve(K+s*K1+s*s*K2,b0+s*b1); f=np.sum(L*(L+s*s*(XX@L)))-2*np.sum(L*(c0+s*c1))+vv
            if f<best: best=f
        return best
    ts=[]; 
    for _ in range(7): t=time.perf_counter(); f=corr(); ts.append(time.perf_counter()-t)
    sc=np.sqrt(Lam/Lam[-1])
    class Done(Exception): pass
    def lb(stop):
        h=[]
        def fg(w):
            W=w.reshape(U.shape)/sc; AW=A@W; K=W.T@AW; L=np.linalg.solve(K,W.T@AV); F=W@L-Vc; v=np.sum(F*F); h.append(v)
            if v<=stop: raise Done
            S=np.linalg.solve(K.T,W.T@F); return v,(2*(F@L.T-A@(F@S.T)-At@(W@(S@L.T)))/sc).ravel()
        try: minimize(fg,(U*sc).ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=500,ftol=1e-14,gtol=1e-10))
        except Done: pass
        return h
    full=min(lb(-1)); tl=[]
    for _ in range(7): t=time.perf_counter(); h=lb(f); tl.append(time.perf_counter()-t)
    hh=lb(-1); J0=hh[0]; at=lambda m:min(hh[:m])  # after m evaluations = 3m applications
    print(f"n={n} k={k} g={g} | PCA {J0:.4g} corr {f:.4g} converged {full:.4g} | correction: 4 applications {1e3*np.median(ts):.2f} ms | scaled L-BFGS to same loss: {len(h)} evals = {3*len(h)-2} applications {1e3*np.median(tl):.2f} ms | L-BFGS after 2 evals (4 appl.): {at(2):.4g} | values {1e3*tv:.1f} ms, SVD {1e3*tp:.1f} ms")
if __name__=='__main__':
    for n in(200,2000,20000):
        for k in(4,6): run(n,k,.99 if n==200 else 1-2./n)
