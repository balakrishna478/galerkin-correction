"""Does the (G,Lambda) preconditioner help L-BFGS outside renewal chains? Counts loss/gradient evaluations from PCA."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, json, core, problems as pb
from scipy.optimize import minimize
from multiprocessing import Pool
E={'cycle':lambda:pb.cycle(100),'cycle_reset':lambda:pb.cycle(100,.95,.01),
'grid_wind':lambda:pb.grid(10,(.6,.1,.15,.1,.05),.1),'grid_bias':lambda:pb.grid(10,(.35,.15,.3,.1,.1)),'grid_drift':lambda:pb.grid(10,(.7,.05,.15,.05,.05),.02),
'torus':lambda:pb.torus(10,(.5,.1,.2,.1,.1)),'rooms.1':lambda:pb.fourrooms(11,.1),'rooms.5':lambda:pb.fourrooms(11,.5),
'mcar.1':lambda:pb.mountaincar(12,.1,reset=.01),'mcar.5':lambda:pb.mountaincar(12,.5,reset=.01),'pend':lambda:pb.pendulum(12),'pend_hi':lambda:pb.pendulum(12,1.5),
'river':lambda:pb.riverswim(100),'queue':lambda:pb.queue(10),'web':lambda:pb.webgraph(100,3)}
def run(a):
    e,g,k,task,S=a; P,x=E[e](); A,V,_=pb.build(P,x,g,task,None,0); st=core.pca(V,k)
    if S:
        l=st['lam'].copy(); l[:k]*=S*l[k]/l[k-1]; Q_=np.linalg.svd(V,full_matrices=False); V=(Q_[0]*np.sqrt(l[:len(Q_[1])])); st=core.pca(V,k)
    d=core.directions(A,st,k)
    U,N,Vc=st['U'],st['N'],st['Vc']; Lam=d['Lam']; J0=core.J(U,A,Vc); n=len(A)
    w,Q=np.linalg.eigh(d['G']); Gh=N@(Q*w**-.5)@Q.T@N.T+U@U.T
    unit=np.sqrt(2*Lam/J0)
    def lb(sc,pre,cap=3000):
        h=[]
        def f(z):
            W=U+pre(z.reshape(n,k))/sc; v,gr=core.loss_grad(W,A,Vc); h.append(v); return v/J0,(pre(gr)/sc/J0).ravel()
        minimize(f,np.zeros(n*k),jac=True,method='L-BFGS-B',options=dict(maxiter=cap,maxfun=cap,ftol=1e-15,gtol=1e-10)); return np.minimum.accumulate(h)
    I=lambda Y:Y
    H=dict(raw=lb(np.ones(k),I),ratio=lb(np.sqrt(Lam/Lam[-1]),I),unit=lb(unit,I),half=lb(unit/2,I),G=lb(unit,lambda Y:Gh@Y))
    ref=min(h[-1] for h in H.values()); X0=d['X0']; one=core.search(X0,A,st,Vc,J0)[0]
    first=lambda h,t:int(np.argmax(h<=t))+1 if h[-1]<=t else None
    o=dict(S=S,condG=float(np.linalg.cond(d['G'])),env=e,g=g,k=k,task=task,s=Lam[-1]/d['Sig'][0],gap=J0/ref-1,T2=float(np.linalg.norm(d['T'],2)))
    for nm,t in(('one',one*(1+1e-9)),('1%',ref+.01*(J0-ref)),('1e-4',ref+1e-4*(J0-ref))): o[nm]={m:first(h,t) for m,h in H.items()}
    o['final']={m:float(h[-1]/ref-1) for m,h in H.items()}; return o
if __name__=='__main__':
    J=[(e,g,k,t,S) for e in E for g in(.9,.99) for k in(2,4,8) for t in('id','bumps') for S in(0,10,100,1000)]
    with Pool(4) as p: R=p.map(run,J,chunksize=2)
    json.dump(R,open('results/envs2.json','w'),default=float)
    for S in(0,10,100,1000):
        O=[o for o in R if o['S']==S and o['gap']>1e-6]
        for nm in('one','1%','1e-4'):
            md=lambda m,O=O:np.median([o[nm][m] or 9999 for o in O]); b=[min((o[nm][m] or 9999) for m in('raw','ratio','unit','half')) for o in O]; c=[o[nm]['G'] or 9999 for o in O]
            print(S,nm,len(O),'medians raw/ratio/unit/half/G',*(md(m) for m in('raw','ratio','unit','half','G')),'| best std',np.median(b),'| G fewer',sum(x>y for x,y in zip(b,c)),'more',sum(x<y for x,y in zip(b,c)),'| G vs unit fewer',sum((o[nm]['unit']or 9999)>(o[nm]['G']or 9999) for o in O),'more',sum((o[nm]['unit']or 9999)<(o[nm]['G']or 9999) for o in O))
    O=[o for o in R if o['S']==0 and o['gap']>1e-6]; print('cond G quartiles',np.percentile([o['condG'] for o in O],[0,25,50,75,100]),'s',np.percentile([o['s'] for o in O],[0,25,50,75,100]))
