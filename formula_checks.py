"""Gradient formula at X != 0 (finite differences), the step without N, rank of G_X', and how often l >= s-1."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, json, core, sys
from cd import op1,op2,rhs

rng=np.random.default_rng(0); n,k=30,3
A=np.eye(n)+rng.standard_normal((n,n))*.1; B0=rng.standard_normal((n,n)); A=A+(B0-B0.T)*.3; assert np.linalg.eigvalsh((A+A.T)/2)[0]>0
V=rng.standard_normal((n,12))*np.r_[9,8,7,np.ones(9)]; st=core.pca(V,k); d=core.directions(A,st,k); U,N=st['U'],st['N']; X=rng.standard_normal((n-k,k))*.2
def gradW(W):
    Q=W.T@A@W; T=np.linalg.solve(Q,W.T@A@V); R=W@T-V; Z=np.linalg.solve(Q.T,W.T@R); return 2*(R@T.T-A@R@Z.T-A.T@W@Z@T.T)
E=rng.standard_normal(X.shape); h=1e-5; J=lambda X:core.J(U+N@X,A,V)
print('gradient, relative FD error',abs((J(X+h*E)-J(X-h*E))/(2*h)-np.sum(N.T@gradW(U+N@X)*E))/abs(np.sum(N.T@gradW(U+N@X)*E)))
# step without N: P=I-UU', T0=P A'U K^-T = N S'
W=U+N@X; P=lambda Y:Y-U@(U.T@Y); K=U.T@A@U; T0=P(np.linalg.solve(K,(A.T@U).T).T); R=P(gradW(W)); D=-.5*(R-T0@np.linalg.solve(np.eye(k)+T0.T@T0,T0.T@R))/d['Lam']
print('step without N, relative error',np.linalg.norm(D-N@(-.5*np.linalg.solve(d['G'],N.T@gradW(W))/d['Lam']))/np.linalg.norm(D))
BX=lambda X:(lambda W:N-W@np.linalg.solve(W.T@A@W,W.T@A@N))(U+N@X); GX=lambda X:BX(X).T@BX(X)
h=1e-3; print('rank of G_X, first/second derivative (k=3, size 27):',np.linalg.matrix_rank((GX(X+h*E)-GX(X-h*E))/(2*h),tol=1e-4),np.linalg.matrix_rank((GX(X+h*E)-2*GX(X)+GX(X-h*E))/h**2,tol=1e-2))
def frac(A,V,k,st=None):
    st=st or core.pca(V,k); d=core.directions(A,st,k); sg=d['Sig'][0]; return (d['T']**2*d['Sig']).sum()/sg, d['Lam'][-1]/sg
C=json.load(open('results/cd.json')); r=[]
for o in C:
    A,x=op1(100,o['eps'],o['c'],o['wind']) if o['dim']==1 else op2(12,o['eps'],o['c'],o['wind']); r.append(frac(A,np.linalg.solve(A,rhs(x,o['rhs'],0)),o['k']))
r=np.array(r); b=r[:,0]>=r[:,1]-1; print('cd: l>=s-1 in',b.sum(),'of',len(r),'; with s>=10:',(b&(r[:,1]>=10)).sum(),'of',(r[:,1]>=10).sum())
import problems as pb; from envs2 import E as EN
M=json.load(open('results/envs2.json')); q={0:[],100:[]}
for o in M:
    if o['S'] not in q: continue
    P_,x=EN[o['env']](); A,V,_=pb.build(P_,x,o['g'],o['task'],None,0); st=core.pca(V,o['k'])
    if o['S']:
        l=st['lam'].copy(); k=o['k']; l[:k]*=o['S']*l[k]/l[k-1]; Q=np.linalg.svd(V,full_matrices=False); V=Q[0]*np.sqrt(l[:len(Q[1])])
    q[o['S']].append(frac(A,V,o['k']))
for S,v in q.items(): v=np.array(v); print('markov',S,'l>=s-1 in',(v[:,0]>=v[:,1]-1).sum(),'of',len(v))
