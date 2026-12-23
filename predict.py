"""Cheap prediction of the gain, and the correction with a line search, on the screened problems.
tau(X) = 1/4 tr(G^-1 g Lambda^-1 g'), g = grad J(X) in X: at X=0 it is |G^-1/2 M Lambda^-1/2|^2, half the Armijo slope along X1.
rho = tr(S Sigma S') = J(0)-tr(Sigma) bounds the possible gain for every s.
Rule fixed before running: predict a useful correction if min(tau,rho)/J(0) >= 10%; it is useful if X1 with a line search lowers J by >= 10%."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, json, sys, core
from multiprocessing import Pool

from cd import op1,op2,rhs
STEPS=30
def analyse(A,V,k,st=None):
    st=st or core.pca(V,k); d=core.directions(A,st,k); U,N,Vc=st['U'],st['N'],st['Vc']; Lam=d['Lam']; fl=d['Sig'].sum(); J0=core.J(U,A,Vc)
    g=lambda X:(lambda r:(r[0],N.T@r[1]))(core.loss_grad(U+N@X,A,Vc))
    pre=lambda R:-np.linalg.solve(d['G'],R)/2/Lam
    J_=lambda X:core.J(U+N@X,A,Vc)
    X=np.zeros_like(d['X0']); o=dict(s=Lam[-1]/d['Sig'][0],J0=J0/fl,rho=float((d['T']**2*d['Sig']).sum())/fl)
    v,R=g(X); D=pre(R); o['tau0']=-np.sum(R*D)/2/fl
    for mode in('armijo','best'):
        X=np.zeros_like(D); h=[J0/fl]; ts=[]; taus=[]
        for j in range(STEPS):
            v,R=g(X); D=pre(R); sl=np.sum(R*D); taus.append(-sl/2/fl)
            if -sl<=1e-13*v: break
            if mode=='armijo':
                t=1.
                while J_(X+t*D)>v+.25*t*sl and t>1e-9: t/=2
            else:
                L=[(J_(X+t*D),t) for t in core.TRIALS]; b=min(L); t=b[1] if b[0]<v else 0
            if t<=1e-9: break
            Xn=X+t*D; w=J_(Xn)
            if w>=v: break
            X=Xn; h.append(w/fl); ts.append(t)
        o[mode]=[float(a) for a in h]; o[mode+'_t']=ts; o[mode+'_tau']=[float(a) for a in taus]
    return o
def jobcd(a):
    dim,eps,c,wind,kind,k,ref=a; A,x=op1(100,eps,c,wind) if dim==1 else op2(12,eps,c,wind)
    return dict(set='cd',id=list(a[:6]),ref=ref,**analyse(A,np.linalg.solve(A,rhs(x,kind,0)),k))
def jobmk(a):
    import problems as pb; from envs2 import E
    e,gm,k,task,S,gap=a; P,x=E[e](); A,V,_=pb.build(P,x,gm,task,None,0); st=core.pca(V,k)
    if S:
        l=st['lam'].copy(); l[:k]*=S*l[k]/l[k-1]; Q=np.linalg.svd(V,full_matrices=False); V=Q[0]*np.sqrt(l[:len(Q[1])])
    o=analyse(A,V,k); return dict(set='mk',id=list(a[:5]),ref=o['J0']/(1+gap),**o)
def jobj(a):
    dl,sd,ref=a; A,x=op1(100,.01,0.,'const'); r=np.random.default_rng(1000+sd); c=.3+dl*r.random(40)
    return dict(set='jit',id=[dl,sd],ref=ref,**analyse(A,np.linalg.solve(A,np.exp(-(x-c)**2/(2*.1**2))),1))
def run(t): return dict(cd=jobcd,mk=jobmk,jit=jobj)[t[0]](t[1])
if __name__=='__main__':
    C=json.load(open('results/cd.json')); M=json.load(open('results/envs2.json')); R=json.load(open('results/jitter_main.json'))
    T=[('cd',(o['dim'],o['eps'],o['c'],o['wind'],o['rhs'],o['k'],o['ref'])) for o in C]+[('mk',(o['env'],o['g'],o['k'],o['task'],o['S'],o['gap'])) for o in M]+[('jit',(o['delta'],o['seed'],o['ref'])) for o in R if o['wind']=='const' and o['k']==1]
    with Pool(4) as p: Z=p.map(run,T,chunksize=4)
    json.dump(Z,open('results/predict.json','w'),default=float)
