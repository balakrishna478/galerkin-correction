"""400 random eight-state chains (seed 904706), k=2, one reward per state: the correction against Gauss-Newton.
Rows are Dirichlet(a) with a in {.1, 1}, discount in {.9, .99}, 100 chains per pair. Steps are searched over 0 and 2^-i, 0<=i<=12."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

def problem(rng,a,g,n=8):
    P=rng.dirichlet(a*np.ones(n),size=n); w,v=np.linalg.eig(P.T); pi=np.real(v[:,np.argmin(abs(w-1))]); pi/=pi.sum(); d=np.sqrt(pi)
    return np.eye(n)-g*d[:,None]*P/d[None,:], d[:,None]*np.linalg.inv(np.eye(n)-g*P)
def residual(W,A,V): return V-W@np.linalg.solve(W.T@A@W,W.T@A@V)
def losses(A,V,k=2):
    lam,Q=np.linalg.eigh(V@V.T); lam,Q=lam[::-1],Q[:,::-1]; U,N=Q[:,:k],Q[:,k:]; n=len(A)
    K,B,C,D=U.T@A@U,U.T@A@N,N.T@A@U,N.T@A@N; S=np.linalg.solve(K,B); G=np.eye(n-k)+S.T@S; Sig=np.diag(lam[k:])
    M=(D-C@S)@Sig@S.T@np.linalg.inv(K)-G@Sig@S.T; X1=-np.linalg.solve(G,M)/lam[:k]
    r0=residual(U,A,V).ravel(); Jac=np.empty((r0.size,(n-k)*k))   # Jacobian by complex steps
    for j in range(Jac.shape[1]):
        Y=np.zeros((n-k)*k,complex); Y[j]=1e-20j; Jac[:,j]=residual(U+N@Y.reshape(n-k,k),A,V).ravel().imag/1e-20
    GN=np.linalg.lstsq(Jac,-r0,rcond=None)[0].reshape(n-k,k)
    J=lambda X:np.sum(residual(U+N@X,A,V)**2)
    return [min([J(0*Y)]+[J(2.**-i*Y) for i in range(13)]) for Y in (X1,GN)]
if __name__=='__main__':
    rng=np.random.default_rng(904706); total=0
    for a in (.1,1):
        for g in (.9,.99):
            L=[losses(*problem(rng,a,g)) for _ in range(100)]; w=sum(x<y for x,y in L); total+=w; print(f'alpha {a} gamma {g}: correction beats GN in {w} of 100')
    print('total',total,'of 400')
