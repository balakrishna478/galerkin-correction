"""Mechanism at each rank over the fifty renewal task sets: how much PCA loss is the TD misprediction of the first discarded direction."""
import numpy as np, core
from pair import prob
from multiprocessing import Pool
def one(a):
    k,sd=a;A,V,_=prob(sd);st=core.pca(V,k);d=core.directions(A,st,k);J0=core.J(st['U'],A,st['Vc']);X=d['X0'];Y=0*X;Y[:,-1]=X[:,-1]
    b,t=core.search(X,A,st,st['Vc'],J0,True);c,_=core.search(Y,A,st,st['Vc'],J0,True)
    return k,(d['T'][:,0]**2).sum()*d['Sig'][0]/J0,abs(d['T'][-1,0]),d['Sig'].sum()/J0,t,(J0-c)/(J0-b),d['T'][-1,0]**2*d['Sig'][0]/J0
if __name__=='__main__':
    with Pool(4) as p:R=np.array(p.map(one,[(k,1000+s) for k in range(2,9) for s in range(50)]))
    print('k  first-discarded share of PCA loss | |T_k1| | floor share | chosen t | gain share of last column | share via last retained')
    for k in range(2,9):
        Z=R[R[:,0]==k][:,1:];print(k,np.round(np.median(Z,0),3),'min',np.round(Z.min(0),3),'max',np.round(Z.max(0),3))
