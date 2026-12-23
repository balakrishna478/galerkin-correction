"""Why does Gauss-Newton look worse on finer grids at delta=.1? CG solution vs a dense solve, step lengths, and shape of the steps (k=1)."""
import os; os.environ['OPENBLAS_NUM_THREADS']='2'
# columns: excess% X=0 | cg info | GN full | GN fine search | its t | rel. diff dense vs CG | dense GN full | X1 full | X1 fine search | its t | |S|_2 | |Y| | |X1|
import numpy as np, core, json
from cd import op1
ref={(o['n'],o['seed']):o['ref'] for f in('results/jitter_main.json','results/jitter_refine.json') for o in json.load(open(f)) if (o['wind'],o['k'],o['delta'])==('const',1,.1)}
for n in(50,100,200,400,800):
    out=[]
    for sd in range(4):
        A,x=op1(n,.01,0.,'const'); r=np.random.default_rng(1000+sd); c=.3+.1*r.random(40); V=np.linalg.solve(A,np.exp(-(x-c)**2/(2*.1**2)))
        st=core.pca(V,1); d=core.directions(A,st,1); U,N,Vc=st['U'],st['N'],st['Vc']; fl=d['Sig'].sum(); J0=core.J(U,A,Vc)
        Y,info=core.gn(A,st,d,1)
        # dense GN matrix: residual derivative of (-p, z-Xp) at 0 for k=1 -> normal equations
        T,H,K,G,Lam,Sig=(d[q] for q in('T','H','K','G','Lam','Sig')); m=len(Sig); t=T[0]; q=Sig>1e-15*Sig[0]; I=np.eye(m)
        # Y in R^m: dp_z=(Y'H z - (T Y)(T z))/K ; dres=( -dp, -Y (Tz) ), weighted by sqrt Sig over z ; plus G Lam
        R=G*Lam[0]
        P=(H[:,q]/K[0,0]-np.outer(t,t[q]))  # dp = K^-1 Y'Hz - T Y T z
        w=Sig[q]; R=R+(P*w)@P.T+np.outer((P*w)@t[q],np.zeros(m))+I*(w@t[q]**2)
        D=-np.linalg.solve(R,d['M'][:,0])[:,None]
        # exact objective along steps, fine search
        f=lambda X,a:core.J(U+N@(a*X),A,Vc)
        a=np.linspace(.02,2,100); rf=ref.get((n,sd))
        if rf is None: rf=core.lbfgs(U,A,Vc)[0]/fl
        e=lambda v:100*(v/fl/rf-1)
        fgn=[f(Y,b) for b in a]; f1=[f(d['X0'],b) for b in a]
        out.append((e(J0),info,e(f(Y,1.)),e(min(fgn)),a[np.argmin(fgn)],np.linalg.norm(D-Y)/np.linalg.norm(Y),e(f(D,1.)),e(f(d['X0'],1.)),e(min(f1)),a[np.argmin(f1)],np.linalg.norm(T,2),np.linalg.norm(Y),np.linalg.norm(d['X0'])))
    print(n,np.round(np.median(out,0),4))
