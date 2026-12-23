"""Does the iteration without a line search converge on the convection-diffusion example? 30 steps, 20 source sets."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, json, core
from cd import op1
A,x=op1(100,.01,0.,'const'); R=json.load(open('results/jitter_main.json'))
for dl in(.1,.05,.025):
    out=[]; ts=[]
    for sd in range(20):
        r=np.random.default_rng(1000+sd); c=.3+dl*r.random(40); V=np.linalg.solve(A,np.exp(-(x-c)**2/(2*.1**2)))
        st=core.pca(V,1); d=core.directions(A,st,1); U,N,Vc=st['U'],st['N'],st['Vc']; fl=d['Sig'].sum()
        o=next(o for o in R if(o['wind'],o['k'],o['delta'],o['seed'])==('const',1,dl,sd)); ts.append(o['t'])
        X=np.zeros_like(d['X0']); h=[]
        for j in range(31):
            h.append(100*(core.J(U+N@X,A,Vc)/fl/o['ref']-1)); X=X-np.linalg.solve(d['G'],N.T@core.loss_grad(U+N@X,A,Vc)[1])/2/d['Lam']
        out.append(h)
    H=np.array(out); print(dl,'median at steps 0,1,2,3,5,10,30',['%.3g'%v for v in np.median(H[:,[0,1,2,3,5,10,30]],0)],'final range %.3g %.3g'%(H[:,30].min(),H[:,30].max()),'final <1e-6%:',(H[:,30]<1e-6).sum(),'final above start:',(H[:,30]>H[:,0]).sum(),'steps t:',sorted(set(ts)))
