"""Convection-diffusion-reaction screen for problems with a large cutoff ratio AND a material excess of the singular subspace.
Rule fixed before running: s>=10, excess at X=0 >=10%, and one full correction (no line search) removes >=80% of the excess."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, json, sys, core
from scipy.optimize import minimize
from multiprocessing import Pool
def op1(n,eps,c,wind='const'):
    h=1/(n+1); x=np.arange(1,n+1)*h; e=np.ones(n)
    L=(2*np.eye(n)-np.eye(n,k=1)-np.eye(n,k=-1))/h**2; w=e if wind=='const' else np.sin(2*np.pi*x)
    B=np.zeros((n,n))                       # skew-symmetric form of w u' + w'u/2
    for i in range(n-1): m=(w[i]+w[i+1])/2; B[i,i+1]=m/(2*h); B[i+1,i]=-m/(2*h)
    return eps*L+B+c*np.eye(n),x[:,None]
def op2(m,eps,c,wind):
    h=1/(m+1); t=np.arange(1,m+1)*h; X,Y=[a.ravel() for a in np.meshgrid(t,t,indexing='ij')]; n=m*m
    a,b=(lambda x,y:np.ones_like(x),lambda x,y:.5*np.ones_like(x)) if wind=='const' else (lambda x,y:np.sin(np.pi*x)*np.cos(np.pi*y)*1.,lambda x,y:-np.cos(np.pi*x)*np.sin(np.pi*y)*1.)
    A=np.zeros((n,n)); idx=lambda i,j:i*m+j
    for i in range(m):
        for j in range(m):
            p=idx(i,j); A[p,p]+=4*eps/h**2+c
            for di,dj,f in((1,0,a),(0,1,b)):
                for s in(1,-1):
                    u,v=i+s*di,j+s*dj
                    if 0<=u<m and 0<=v<m: A[p,idx(u,v)]+=-eps/h**2+s*f((t[i]+t[u])/2,(t[j]+t[v])/2)/(2*h)
    return A,np.c_[X,Y]
def rhs(x,kind,seed):
    r=np.random.default_rng(seed); d=x.shape[1]; q=40
    if kind=='bumps': c=r.random((q,d)); w=.1
    if kind=='local': c=.3+.1*r.random((q,d)); w=.1
    if kind=='wide': c=r.random((q,d)); w=.25
    if kind=='sines': 
        F=np.zeros((len(x),q))
        for i in range(1,9): F+=np.prod(np.sin(np.pi*i*x),1)[:,None]*r.standard_normal(q)/i**2
        return F
    return np.exp(-((x[:,None]-c[None])**2).sum(-1)/(2*w*w))
def solve(A,V,k,seed=0,starts=4):
    st=core.pca(V,k); keep=st['lam']>1e-13*st['lam'][0]; d=core.directions(A,st,k); U,N,Vc=st['U'],st['N'],st['Vc']; Lam=d['Lam']; n=len(A)
    J0=core.J(U,A,Vc); X=d['X0']; fl=d['Sig'].sum(); o=dict(s=Lam[-1]/d['Sig'][0],J0=J0/fl,one=core.J(U+N@X,A,Vc)/fl,spread=Lam[0]/Lam[-1],S2=float(np.linalg.norm(d['T'],2)),alpha=float(np.linalg.eigvalsh((A+A.T)/2)[0]))
    o['ones'],o['t']=core.search(X,A,st,Vc,J0); o['ones']/=fl
    o['right']=core.search(-d['M']/Lam,A,st,Vc,J0)[0]/fl; Y,_=core.gn(A,st,d,k); o['GN']=core.search(Y,A,st,Vc,J0)[0]/fl; o['GNfull']=core.J(U+N@Y,A,Vc)/fl
    X2=X-np.linalg.solve(d['G'],N.T@core.loss_grad(U+N@X,A,Vc)[1])/2/Lam; o['two']=core.J(U+N@X2,A,Vc)/fl
    w,Q=np.linalg.eigh(d['G']); Gh=N@(Q*w**-.5)@Q.T@N.T+U@U.T; sc=np.sqrt(2*Lam/J0)
    def lb(W0):
        f=lambda z:(lambda r:(r[0]/J0,(Gh@r[1]/sc/J0).ravel()))(core.loss_grad(W0+Gh@z.reshape(n,k)/sc,A,Vc))
        r=minimize(f,np.zeros(n*k),jac=True,method='L-BFGS-B',options=dict(maxiter=1500,maxfun=2000,ftol=1e-14,gtol=1e-9)); return r.fun*J0/fl
    b=[lb(U)]; rng=np.random.default_rng(seed)
    for _ in range(starts):
        b.append(lb(np.linalg.qr(U+rng.standard_normal(U.shape)*(.5/np.sqrt(n)*rng.integers(1,8)))[0]))
    o['loc']=b[0]; o['ref']=min(b+[o['ones'],o['two']]); o['pcap']=core.J(core.pca(V,k+1)['U'],A,V)/fl
    return {a:float(v) for a,v in o.items()}
def job(a):
    dim,eps,c,wind,kind,k=a
    A,x=op1(100,eps,c,wind) if dim==1 else op2(12,eps,c,wind)
    return dict(zip(('dim','eps','c','wind','rhs','k'),a),**solve(A,np.linalg.solve(A,rhs(x,kind,0)),k))
if __name__=='__main__':
    J=[(d,e,c,w,r,k) for d in(1,2) for e in((.1,.03,.01) if d==1 else (.1,.05)) for c in(0.,1.) for w in('const','var') for r in('bumps','local','wide','sines') for k in(1,2,3,4,6)]
    with Pool(4) as p: R=p.map(job,J,chunksize=1)
    json.dump(R,open('results/cd.json','w'))
    ex=lambda o,m:100*(o[m]/o['ref']-1)
    big=[o for o in R if o['s']>=10]; mat=[o for o in big if ex(o,'J0')>=10]; ok=[o for o in mat if ex(o,'one')<=.2*ex(o,'J0')]
    print(len(R),'cases; s>=10:',len(big),'; and excess>=10%:',len(mat),'; and one full step removes 80%:',len(ok))
    for o in sorted(mat,key=lambda o:ex(o,'one')/ex(o,'J0'))[:25]:
        print(o['dim'],o['eps'],o['c'],o['wind'],o['rhs'],'k',o['k'],'s %.1f spread %.0f S %.1f J0/floor %.2f |'%(o['s'],o['spread'],o['S2'],o['J0']),*(f"{m} {ex(o,m):.2f}" for m in('J0','one','two','ones','right','GN','GNfull','loc','pcap')))
