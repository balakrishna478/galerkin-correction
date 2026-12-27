"""Numerical check of GN operator bound; not a proof."""
import numpy as np
from scipy.linalg import eigh, qr
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
from benchmark import Problem,setup
def run():
    rng=np.random.default_rng(76013);max_violation=-np.inf;max_error=-np.inf;count=0
    ratios=[]
    for n,k in [(9,2),(18,4)]:
        for i in range(5):
            P=rng.dirichlet(np.ones(n),size=n);d,A,_=setup(csr_matrix(P),.93,np.eye(n))
            Q,_=qr(rng.normal(size=(n,n)));U=Q[:,:k];N=Q[:,k:]
            for s in [1.01,10.,100.,1000.]:
                lam=s*np.geomspace(1e2,1,k);tail=np.linspace(1,.2,n-k)
                V=Q*np.sqrt(np.r_[lam,tail])[None,:];p=Problem(A,V,U,lam)
                G=np.eye(n-k)+(p.T@N).T@(p.T@N)
                pre=np.kron(G,np.diag(lam))
                jt=np.column_stack([p.jac(N@np.eye((n-k)*k)[:,j].reshape(n-k,k)).ravel() for j in range((n-k)*k)])
                H=jt.T@jt;w=eigh(H,pre,eigvals_only=True)
                # Actual t/h bound tighter than discount-only upper bound
                T=p.T@N;K=p.K;Htail=N.T@(A@N)-N.T@(A@U)@T
                t=np.linalg.norm(T,2);h=np.linalg.norm(Htail,2)
                delta=(np.linalg.norm(np.linalg.inv(K),2)*h+t*np.sqrt(1+t*t))**2/s
                max_violation=max(max_violation,w[-1]-(1+delta),1-w[0])
                x=N.T@p.correction();g=np.linalg.solve(H,-(N.T@p.M).ravel()).reshape(n-k,k)
                norm=lambda y:np.sqrt(y.ravel()@pre@y.ravel())
                err=norm(x-g)/norm(x)
                max_error=max(max_error,err-delta/(1+delta))
                assert w[0]>1-1e-9 and w[-1]<1+delta+1e-9 and err<=delta/(1+delta)+1e-8
                ratios.append((s,w[-1],err));count+=1
    print('cases',count,'max spectral-bound violation',max_violation,'max direction-bound violation',max_error)
    for s in sorted(set(x[0] for x in ratios)):
        g=[x for x in ratios if x[0]==s];print('s',s,'largest generalized eigenvalue',max(x[1] for x in g),'largest direction relative error',max(x[2] for x in g))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
