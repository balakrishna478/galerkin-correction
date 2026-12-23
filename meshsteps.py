"""Repeated corrections under mesh refinement: delta = .1, k = 1, four source sets, power-of-two line search (lowest loss).
Columns: grid points | |A|_2/alpha | excess % after 0, 1, 3, 10 steps | tau(0)/excess | tau(X1)/remaining excess (medians)."""
import os; os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np, core, json
from cd import op1
ref={(o['n'],o['seed']):o['ref'] for f in('results/jitter_main.json','results/jitter_refine.json') for o in json.load(open(f)) if (o['wind'],o['k'],o['delta'])==('const',1,.1)}
if __name__=='__main__':
    for n in (100,200,400,800):
        out=[]; A,x=op1(n,.01,0.,'const'); x=x[:,0]; ratio=np.linalg.norm(A,2)/np.linalg.eigvalsh((A+A.T)/2)[0]
        for sd in range(4):
            c=.3+.1*np.random.default_rng(1000+sd).random(40); V=np.linalg.solve(A,np.exp(-(x[:,None]-c)**2/(2*.1**2)))
            st=core.pca(V,1); d=core.directions(A,st,1); U,N,Vc=st['U'],st['N'],st['Vc']; fl=d['Sig'].sum(); X=np.zeros((n-1,1)); J=[core.J(U,A,Vc)/fl]; tau=[]
            for _ in range(30):
                g=N.T@core.loss_grad(U+N@X,A,Vc)[1]; D=-np.linalg.solve(d['G'],g)/2/d['Lam']; tau.append(-np.sum(g*D)/2/fl)
                L=[(core.J(U+N@(X+t*D),A,Vc)/fl,t) for t in core.TRIALS]; b=min(L)
                if b[0]<J[-1]: X=X+b[1]*D
                J.append(min(b[0],J[-1]))
            r=min(J[-1],ref.get((n,sd),np.inf)); ex=[100*(j/r-1) for j in J]
            out.append([ex[0],ex[1],ex[3],ex[10],tau[0]/(J[0]-r),tau[1]/(J[1]-r)])
        print(n,'%.3g |'%ratio,*('%.3g'%v for v in np.median(out,0)))
