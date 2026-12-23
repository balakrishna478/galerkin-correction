"""Median excess over 20 random error directions, refitted and fitted coefficients, against the size of the input error."""
import json,mpmath as mp,numpy as np,rates as r
from multiprocessing import Pool
n,k=6,2
A,g=r.instance(0);O=r.orth(r.M_(g.standard_normal((n,n))));q=8;R=r.orth(r.M_(g.standard_normal((q,n))));s=mp.mpf(10)**4
lam=[s*1000,s,1,mp.mpf('.6'),mp.mpf('.3'),mp.mpf('.1')];V=O*mp.diag([mp.sqrt(x) for x in lam])*R.T;U,N=O[:,:k],O[:,k:];G,L=r.model(A,V,U,N);X=mp.matrix(4,2)
for _ in range(20):X=r.step(X,A,V,U,N,G,L)
J=r.loss(U+N*X,A,V)
D=[(r.M_(g.standard_normal((n,n))),r.M_(g.standard_normal((n,q)))) for _ in range(20)]
D=[(a/mp.sqrt(max(mp.eigsy(a.T*a)[0])),v/mp.sqrt(r.fro2(v))) for a,v in D]
def one(p):
    e=mp.mpf(10)**p;z=[]
    for a,v in D:
        Ah,Vh=A+e*a,V+e*v;Uh,Nh=r.pcaframe(Vh,k);Gh,Lh=r.model(Ah,Vh,Uh,Nh);W=Uh+Nh*r.step(mp.matrix(4,2),Ah,Vh,Uh,Nh,Gh,Lh)
        z.append((float(r.loss(W,A,V)-J),abs(float(r.frozen(W,A,V,Ah,Vh)-J))))
    return (float(e),)+tuple(float(x) for x in np.median(z,0))
if __name__=='__main__':
    with Pool(4) as p: res=p.map(one,[float(x) for x in np.arange(-7,-.9,.5)])
    for x in res: print(x)
    json.dump(res,open('results/fignoise.json','w'))
