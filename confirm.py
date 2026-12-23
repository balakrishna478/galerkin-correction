"""Confirmation on new, larger instances (no instance here was in screen.py). Same success rule.
 renewal: n ages, advance w.p. adv, replaced (age 0) w.p. reset.  patrol: 2-D grid, noisy clockwise patrol loop.
Every rank 2..8, 5 task draws. Also: feature-space runs scored on TRUE error, and operator-application counts."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import sys
import numpy as np, pickle, core, problems as pb
from multiprocessing import Pool
from scipy.optimize import minimize
def patrol(m,slip,reset):
    """policy circulates clockwise around the grid centre and is pulled to a ring at 0.7 of the half-width"""
    n=m*m; r,c=np.divmod(np.arange(n),m); x,y=(r-(m-1)/2)/(m/2),(c-(m-1)/2)/(m/2); rad=np.hypot(x,y)+1e-9
    dx=-y/rad+2*(.7-rad)*x/rad; dy=x/rad+2*(.7-rad)*y/rad; s=np.abs(dx)+np.abs(dy); P=np.zeros((n,n)); i=np.arange(n)
    def add(a,b,w): np.add.at(P,(i,np.clip(r+a,0,m-1)*m+np.clip(c+b,0,m-1)),w)
    add(np.sign(dx).astype(int),0,(1-slip)*np.abs(dx)/s); add(0,np.sign(dy).astype(int),(1-slip)*np.abs(dy)/s)
    for a,b in((0,1),(0,-1),(1,0),(-1,0)): add(a,b,slip/4)
    P=P*(1-reset); P[:,m//2]+=reset
    return P,np.stack([r,c],1)/(m-1)
ENV={'renewal200':lambda:pb.cycle(200,.95,.005),'renewal200b':lambda:pb.cycle(200,.7,.01),'renewal500':lambda:pb.cycle(500,.9,.003),
     'patrol20':lambda:patrol(20,.1,.0),'patrol20r':lambda:patrol(20,.2,.01),'patrol26':lambda:patrol(26,.1,.005)}
def pre_lbfgs(A,st,d,k,X0=None,useG=True):
    """L-BFGS in graph coordinates scaled by the metric (G, Lambda); optional start at the correction"""
    w,Q=np.linalg.eigh(d['G']); Gm=(Q*(w**-.5 if useG else np.ones_like(w)))@Q.T; Gp=(Q*(w**.5 if useG else np.ones_like(w)))@Q.T
    ls=np.sqrt(d['Lam']); U,N=st['U'],st['N']; sh=(N.shape[1],k); h=[]; z0=np.zeros(sh) if X0 is None else Gp@X0*ls
    B=N@Gm
    def f(z):
        v,g=core.loss_grad(U+B@(z.reshape(sh)/ls),A,st['Vc']); h.append(v); return v,(B.T@g/ls).ravel()
    minimize(f,z0.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=300,ftol=1e-13,gtol=1e-9)); return np.minimum.accumulate(h)
def one(a):
    e,g,k,t,f,seed=a
    P,x=ENV[e](); A,V,li=pb.build(P,x,g,t,f,seed); o=core.evaluate(A,V,k,starts=2,full=len(A)<=250)
    st=core.pca(V,k); d=core.directions(A,st,k)
    o['PCAnext']=core.J(core.pca(V,k+1)['U'],A,V)
    if len(A)<=450:
        for nm,h in(('sc',pre_lbfgs(A,st,d,k,None,False)),('G',pre_lbfgs(A,st,d,k)),('warm',pre_lbfgs(A,st,d,k,o['t_Both']*d['X0'],False)),('warmG',pre_lbfgs(A,st,d,k,o['t_Both']*d['X0']))):
            for tol in (.05,.01):
                w=h<=(1+tol)*o['Jref']; o[f'ev_{nm}_{tol}']=int(np.argmax(w)) if w.any() else 999
    if li is not None:
        Q,Vt=li
        X={'PCA':0*d['X0'],'Right':o['t_Right']*-d['M']/d['Lam'],'Both':o['t_Both']*d['X0'],'GN':o['t_GN']*core.gn(A,st,d,k)[0]}
        for m,D in X.items():
            W=st['U']+st['N']@D; o['true_'+m]=np.sum((Q@W@np.linalg.solve(W.T@A@W,W.T@(A@V))-Vt)**2)
        o['true_full']=np.sum((Q@V-Vt)**2)
    o['n']=len(A); return a,o
def safe(a):
    try: return one(a)
    except Exception as ex: return a,repr(ex)
if __name__=='__main__':
    small=lambda e:e in('renewal200','renewal200b','patrol20','patrol20r')
    jobs=[(e,g,k,'bumps',f,s) for e in ENV for g in(.97,.99) for k in range(2,9) for f in(None,'rbf') for s in range(100,105 if small(e) else 102)]
    jobs.sort(key=lambda a:-(a[0] in('renewal500','patrol26')and a[4] is None))
    with Pool(4) as p: res=list(p.imap_unordered(safe,jobs,chunksize=1))
    pickle.dump(res,open('results/confirm.pkl','wb')); print(len(jobs))
