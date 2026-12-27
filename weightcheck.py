"""50-digit checks on random six-state chains, k=2: (1) Proposition B.1 of the supplement, one correction computed under wrong stationary weights;
(2) part (b) of the lower bound for fitted readouts (Proposition 6), a perturbed model with exact values."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from mpmath import mp
mp.dps=50
def m_(x): return mp.matrix(np.asarray(x).tolist())
def dg(l): return mp.diag(list(l))
def chain(rng,n,g):
    P=rng.dirichlet(np.ones(n)*.4,n)+1e-3; P/=P.sum(1,keepdims=True); w,v=np.linalg.eig(P.T); pi=np.abs(np.real(v[:,np.argmax(w.real)])); pi/=pi.sum()
    return np.eye(n)-g*np.sqrt(pi)[:,None]*P/np.sqrt(pi)
def step(A,V,k):
    U,S,_=mp.svd_r(V,full_matrices=False); n=A.rows; Uk=U[:,:k]; N=U[:,k:]; lam=[S[i]**2 for i in range(k)]; Sg=dg(S[i]**2 for i in range(k,n))
    Ki=(Uk.T*A*Uk)**-1; SS=Ki*(Uk.T*A*N); H=N.T*A*N-(N.T*A*Uk)*SS; G=mp.eye(n-k)+SS.T*SS; M=H*Sg*SS.T*Ki-G*Sg*SS.T
    return Uk,N,-(G**-1)*M*dg(1/l for l in lam),G,lam,SS,Ki,Sg
def sq(Z): return sum(z*z for z in Z)
def J(W,A,V): return sq(V-W*((W.T*A*W)**-1)*(W.T*A*V))
def best(A,V,k,its=14):
    """Limit of the corrections; converges fast at the gaps used here."""
    U,N,X,G,lam,*_=step(A,V,k); X=X*0; Gi=G**-1; Li=dg(1/l for l in lam)
    for _ in range(its):
        W=U+N*X; K=W.T*A*W; Th=(K**-1)*(W.T*A*V); R=W*Th-V; Xi=(K.T**-1)*(W.T*R); X=X-Gi*(N.T*(R*Th.T-A*R*Xi.T-A.T*W*Xi*Th.T))*Li
    return J(U+N*X,A,V)
def problem(rng): return chain(rng,6,.8),np.linalg.qr(rng.normal(size=(6,6)))[0],np.linalg.qr(rng.normal(size=(8,6)))[0]
val=lambda O,Q,r,s:m_(O)*dg(mp.sqrt(x) for x in(s*r,s,1,.6,.3,.1))*m_(Q.T)
if __name__=='__main__':
    rng=np.random.default_rng(5); print('weights: seed, r=sigma1^2/sigma2^2, s, relative error d | excess/(d^2/s+s^-3) | (fitted-J*)/d'); top=0
    for sd in range(3):
        A0,O,Q=problem(rng); u=rng.uniform(-1,1,6); u/=abs(u).max(); A=m_(A0)
        for r in(1,1e3,1e6):
            for s in(1e3,1e5):
                V=val(O,Q,r,s); Js=best(A,V,2)
                for d in(1e-1,1e-2,1e-3):
                    T=dg(mp.sqrt(1+d*x) for x in u); U,N,X,*_=step(T*A*T**-1,T*V,2); W=T**-1*(U+N*X); q=float((J(W,A,V)-Js)/(mp.mpf(d)**2/s+mp.mpf(s)**-3)); top=max(top,q)
                    Th=((W.T*T*T*A*W)**-1)*(W.T*T*T*A*V); print(sd,'%.0e %.0e %.0e | %.3g | %.3g'%(r,s,d,q,float((sq(W*Th-V)-Js)/d)))
    print('largest ratio %.3f'%top); rng=np.random.default_rng(8); print('perturbed model: seed, s, d | (fitted-J*)/(2 d |K^-T S Sigma|_2)')
    for sd in range(4):
        A0,O,Q=problem(rng); A=m_(A0)
        for s in(1e4,1e6):
            V=val(O,Q,1e3,s); Js=best(A,V,2); U,N,X,G,lam,SS,Ki,Sg=step(A,V,2); a,sv,bt=np.linalg.svd(np.array((Ki.T*SS*Sg).tolist(),float))
            for d in(1e-2,1e-4):
                Ah=A+d*U*m_(a[:,:1])*m_(bt[:1])*N.T; U1,N1,X1,*_=step(Ah,V,2); W=U1+N1*X1; Th=((W.T*Ah*W)**-1)*(W.T*Ah*V); print(sd,'%.0e %.0e | %.5f'%(s,d,float((sq(W*Th-V)-Js)/(2*d*sv[0]))))
