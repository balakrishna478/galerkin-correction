"""Power-of-two versus finely resolved line search (100 steps in (0,2]) for X1 and Gauss-Newton, 20 source sets, n=100, k=1."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, core, json
from cd import op1
A,x=op1(100,.01,0.,'const'); a=np.linspace(.02,2,100); R={(o['delta'],o['seed']):o for o in json.load(open('results/jitter_main.json')) if (o['wind'],o['k'])==('const',1)}
for dl in(.4,.2,.1,.05,.025):
    out=[]
    for sd in range(20):
        r=np.random.default_rng(1000+sd); c=.3+dl*r.random(40); V=np.linalg.solve(A,np.exp(-(x-c)**2/(2*.1**2))); st=core.pca(V,1); d=core.directions(A,st,1); fl=d['Sig'].sum(); o=R[dl,sd]; Y,_=core.gn(A,st,d,1)
        m=lambda X:min(core.J(st['U']+t*st['N']@X,A,st['Vc']) for t in a)/fl
        out.append([100*(v/o['ref']-1) for v in(o['ones'],m(d['X0']),o['GN'],m(Y))])
    O=np.array(out); print(dl,'medians X1 pow2, X1 fine, GN pow2, GN fine',['%.3g'%v for v in np.median(O,0)],'X1 fine beats GN fine',(O[:,1]<O[:,3]).sum())
