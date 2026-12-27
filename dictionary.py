"""Which target do the experiments with a feature dictionary use, and how far is it from the state-space values.
The code fits V_F=(F'AF)^-1 F'AV, the TD solution with all dictionary features F (whitened, orthonormal). PCA, the corrections, the line searches, the
reference solver and the reported losses all use V_F. The state-space error of a k-feature predictor W is |F W Theta - V|^2 with the same Theta."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import json, numpy as np, core, problems as pb
from scipy.optimize import minimize
from multiprocessing import Pool
n=200; x=np.arange(n)/n; TASKS=pb.tasks; M=('Right','GN','Both')
def tloss(W,A,b,T,grad=False):
    """|W Theta - T|^2 with Theta=(W'AW)^-1 W'b, and its gradient; T=F'V gives the state-space error up to a constant."""
    K=W.T@A@W; L=np.linalg.solve(K,W.T@b); F=W@L-T; f=np.sum(F*F)
    if not grad: return f
    S=np.linalg.solve(K.T,W.T@F); return f,2*(F@L.T+(b-A@(W@L))@S.T-A.T@(W@(S@L.T)))
def compare(A,V,Q,Vt,k,fine,ref=False,rng=None):
    T=Q.T@Vt; out=np.sum(Vt**2)-np.sum(T**2); b=A@V; st=core.pca(V,k); d=core.directions(A,st,k); Vc=st['Vc']; J0=core.J(st['U'],A,Vc)
    X=dict(Right=-d['M']/d['Lam'],GN=core.gn(A,st,d,k)[0],Both=d['X0']); W=dict(PCA=st['U'])
    for m,Y in X.items(): W[m]=st['U']+st['N']@(core.search(Y,A,st,Vc,J0,fine)[1]*Y)
    o=dict(outside=out,shift=np.sum((V-T)**2),s=d['Lam'][-1]/d['Sig'][0],**{'F_'+m:core.J(w,A,V) for m,w in W.items()},**{'S_'+m:tloss(w,A,b,T)+out for m,w in W.items()})
    if ref:
        for nm,f in(('F',lambda w:core.loss_grad(w,A,V)),('S',lambda w:tloss(w,A,b,T,True))):
            best=[]
            for w0 in(W['PCA'],W['Both'],W['GN'],*(np.linalg.qr(rng.standard_normal(st['U'].shape))[0] for _ in range(4))):
                r=minimize(lambda z:(lambda a:(a[0],a[1].ravel()))(f(z.reshape(w0.shape))),w0.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=3000,maxfun=10**5,ftol=1e-14,gtol=1e-9)); best.append(r.fun)
            o[nm+'_ref']=min(best)+(out if nm=='S' else 0)
    return {a:float(v) for a,v in o.items()}
def renewal(a):
    k,sd=a; P,_=pb.cycle(n,.95,.005); r=np.random.default_rng(sd); c=x[r.choice(n,30)]; R=np.exp(-((x[:,None]-c)**2)/(2*.12**2)); pb.tasks=lambda *z:R
    A,V,(Q,Vt)=pb.build(P,x[:,None],.99,'x','rbf'); return dict(set='renewal',k=k,seed=sd,**compare(A,V,Q,Vt,k,True,True,r))
def scr(a):
    from screen import ENV
    pb.tasks=TASKS; e,g,k,t,f=a; P,y=ENV[e](); A,V,(Q,Vt)=pb.build(P,y,g,t,f); return dict(set='screen',env=e,g=g,k=k,task=t,feat=f,**compare(A,V,Q,Vt,k,False))
def go(t): return dict(r=renewal,s=scr)[t[0]](t[1])
if __name__=='__main__':
    from screen import ENV
    jobs=[('r',(k,1000+s)) for k in range(2,9) for s in range(50)]+[('s',(e,g,k,t,f)) for e in ENV for g in(.9,.97,.99) for k in(2,4,8) for t in('bumps','wbumps') for f in('rbf','fourier')]
    with Pool(4) as p: R=p.map(go,jobs,chunksize=2)
    json.dump(R,open('results/dictionary.json','w')); md=np.median
    print('renewal chain, medians over 50 task sets. Excess % over the best k-feature loss: dictionary target | state-space error; share of the state-space error of PCA that no choice of k features can change')
    for k in range(2,9):
        O=[o for o in R if o['set']=='renewal' and o['k']==k]; f=lambda c,m:100*(md([o[c+'_'+m]/o[c+'_ref'] for o in O])-1)
        print(k,*('%s %.2f |'%(m,f('F',m)) for m in('PCA',)+M),'STATE',*('%s %.2f |'%(m,f('S',m)) for m in('PCA',)+M),'distance |V_F-F\'V|^2 and |V-FF\'V|^2 as %% of best loss %.3g %.3g'%tuple(100*md([o[q]/o['F_ref'] for o in O]) for q in('shift','outside')),
          '| state error higher than PCA in',sum(o['S_Both']>o['S_PCA'] for o in O),'| correction beats GN',sum(o['F_Both']<o['F_GN'] for o in O),'state',sum(o['S_Both']<o['S_GN'] for o in O),'| cut of error vs PCA %.1f'%(100*md([1-o['S_Both']/o['S_PCA'] for o in O])))
    O=[o for o in R if o['set']=='screen']; ok=lambda o,c:o[c+'_Both']<=.95*o[c+'_PCA'] and o[c+'_Both']<=.98*min(o[c+'_Right'],o[c+'_GN'])
    print('screen with features',len(O),'| 5%% below PCA: %d, state %d'%tuple(sum(o[c+'_Both']<=.95*o[c+'_PCA'] for o in O) for c in 'FS'),'| also 2%% below right and GN: %d, state %d'%tuple(sum(ok(o,c) for o in O) for c in 'FS'),'| state error above PCA by >0.1%%: %d, by >1%%: %d, >5%%: %d, max %.1f%%'%(*(sum(o['S_Both']>(1+q)*o['S_PCA'] for o in O) for q in(.001,.01,.05)),100*max(o['S_Both']/o['S_PCA']-1 for o in O)))
