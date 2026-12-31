"""New reward tasks, repeated trajectories, and a separate trajectory for the readout.
(A) Renewal chain, exact model: features from the 30 training tasks of ranks.py, scored on all 200 possible bump centres and on those that no training task uses (centres are drawn with replacement).
(B) The 21 tabular screened problems with s>=10: features from the 20-30 training tasks, scored on the bumps or goals at all states.
(C) Renewal chain, sampled: 10 task sets x 20 independent trajectories; the readout uses the trajectory of the features or an independent one.
The readout is the batch solution of the empirical TD equations (LSTD)."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import json,pickle,numpy as np, core, problems as pb
from multiprocessing import Pool
from renewaldata import path
from screen import ENV
TASKS=pb.tasks; n=200; x=np.arange(n)/n; g=.99
bump=lambda x,c:np.exp(-((x[:,None]-c[None])**2).sum(-1)/(2*.12**2))
def steps(A,V,k,fine):
    st=core.pca(V,k); d=core.directions(A,st,k); U,Vc=st['U'],st['Vc']; J0=core.J(U,A,Vc); o=dict(pca=U)
    for m,X in(('corr',d['X0']),('right',-d['M']/d['Lam']),('gn',core.gn(A,st,d,k)[0])): o[m]=U+core.search(X,A,st,Vc,J0,fine)[1]*st['N']@X
    return st,d,o
def score(W,A,B,T,F=None):
    """TD solution for right sides B=A*V with features F W, squared error against the true values T"""
    Y=W@np.linalg.solve(W.T@A@W,W.T@B); return float(np.sum(((F@Y if F is not None else Y)-T)**2))
def renewal(a):
    k,sd=a; P,_=pb.cycle(n,.95,.005); r=np.random.default_rng(sd); c=r.choice(n,30); R=bump(x[:,None],x[c][:,None]); pb.tasks=lambda *z:R
    A,V,(Q,Vt)=pb.build(P,x[:,None],g,'x','rbf'); pi=pb.stationary(P); d=np.sqrt(pi); Rn=bump(x[:,None],x[:,None]); Tn=d[:,None]*np.linalg.solve(np.eye(n)-g*P,Rn); B=Q.T@(d[:,None]*Rn); pb.tasks=TASKS
    u=~np.isin(np.arange(n),c); _,_,W=steps(A,V,k,True); return dict(k=k,sd=sd,**{m+'_train':score(w,A,A@V,Vt,Q) for m,w in W.items()},**{m+'_new':score(w,A,B,Tn,Q)*30/n for m,w in W.items()},unseen=int(u.sum()),**{m+'_unseen':score(w,A,B[:,u],Tn[:,u],Q) for m,w in W.items()})
def natural(a):
    e,gm,k,t,_=a; pb.tasks=TASKS; P,X=ENV[e](); A,V,_=pb.build(P,X,gm,t,None); pi=pb.stationary(P); ok=pi>1e-10*pi.max()
    if not ok.all(): P=pb._norm(P[np.ix_(ok,ok)]); X=X[ok]; pi=pb.stationary(P)
    N=len(P); d=np.sqrt(pi); Rn=np.eye(N)*np.sqrt(N) if t in('goals','id') else bump(X,X); B=d[:,None]*Rn; T=np.linalg.solve(A,B); _,_,W=steps(A,V,k,False)
    return dict(a=a,**{m+'_train':core.J(w,A,V) for m,w in W.items()},**{m+'_new':score(w,A,B,T)*V.shape[1]/N for m,w in W.items()})
def sampled(sd):
    P,_=pb.cycle(n,.95,.005); r=np.random.default_rng(1000+sd); R=bump(x[:,None],x[r.choice(n,30)][:,None]); pb.tasks=lambda *z:R; A,V,(Q,Vt)=pb.build(P,x[:,None],g,'x','rbf'); pb.tasks=TASKS
    pi=pb.stationary(P); F=Q/np.sqrt(pi)[:,None]; out=[]; Z=[path(np.random.default_rng(10**6*(sd+1)+j),10**6) for j in range(20)]
    Rn=bump(x[:,None],x[:,None]); VN=np.linalg.solve(A,Q.T@(np.sqrt(pi)[:,None]*Rn)); ref={}
    for k in(4,5): st=core.pca(V,k); ref[k]=min([core.lbfgs(st['U'],A,st['Vc'],np.sqrt(st['lam'][:k]/st['lam'][k-1]))[0]]+[core.lbfgs(np.linalg.qr(r.standard_normal((len(A),k)))[0],A,st['Vc'])[0] for _ in range(4)])
    for T in(10**5,10**6):
        S=[]
        for z in Z:
            N=np.bincount(z[:T]*n+z[1:T+1],minlength=n*n).reshape(n,n)/T; m=N.sum(1); C=F.T@(m[:,None]*F); H=C-g*F.T@N@F; e,Y=np.linalg.eigh(C); S.append((H,F.T@(m[:,None]*R),Y/np.sqrt(e),F.T@(m[:,None]*Rn)))
        for k in(4,5):
            for j,(H,b,Bw,bn) in enumerate(S):
                Ah=Bw.T@H@Bw; Vh=np.linalg.solve(Ah,Bw.T@b); _,_,W=steps(Ah,Vh,k,True); H2,b2,_,bn2=S[(j+1)%20]; o=dict(sd=sd,T=T,k=k,j=j)
                for m in('pca','corr'):
                    w=Bw@W[m]; fit=lambda H,b,V:float(np.sum((w@np.linalg.solve(w.T@H@w,w.T@b)-V)**2)); o[m]=core.J(w,A,V)/ref[k]; o[m+'_same']=fit(H,b,V)/ref[k]; o[m+'_other']=fit(H2,b2,V)/ref[k]; o[m+'_new']=fit(H,bn,VN)*30/n/ref[k]
                out.append(o)
    return out
if __name__=='__main__':
    S=[a for a,o in pickle.load(open('results/screen.pkl','rb')) if not isinstance(o,str) and o['s']>=10 and a[4] is None]
    with Pool(4) as p: A=p.map(renewal,[(k,1000+s) for k in range(2,9) for s in range(50)],chunksize=4); B=p.map(natural,S,chunksize=1); C=sum(p.map(sampled,range(10),chunksize=1),[])
    json.dump(dict(A=A,B=B,C=C),open('results/transfer.json','w'),default=float); md=np.median
    print('(A) true squared error, median change in % against PCA: training tasks | all tasks; then sets in which the correction is worse than PCA on all tasks')
    for k in range(2,9): O=[o for o in A if o['k']==k]; f=lambda m,s:100*md([o[m+s]/o['pca'+s]-1 for o in O]); print(k,*('%s %.1f | %.1f'%(m,f(m,'_train'),f(m,'_new')) for m in('corr','right','gn')),'worse',sum(o['corr_new']>o['pca_new'] for o in O))
    c=lambda m,s:np.array([100*(o[m+s]/o['pca'+s]-1) for o in B])
    print('(B) 21 problems: median change % and quartiles, training',*('%s %.1f [%.1f,%.1f]'%(m,md(c(m,'_train')),*np.quantile(c(m,'_train'),[.25,.75])) for m in('corr','right','gn')),'| all tasks',*('%s %.1f [%.1f,%.1f]'%(m,md(c(m,'_new')),*np.quantile(c(m,'_new'),[.25,.75])) for m in('corr','right','gn')),'| worse than PCA on all tasks',(c('corr','_new')>0).sum(),'max %.2f'%c('corr','_new').max())
    print('(C) excess % over best loss, medians over 200 runs; loss changes in % of the best loss')
    for k in(4,5):
        for T in(10**5,10**6):
            O=[o for o in C if o['k']==k and o['T']==T]; v=lambda m:np.array([o[m] for o in O]); e=lambda m:100*(md(v(m))-1); d=100*(v('corr_same')-v('corr')); d2=100*(v('corr_other')-v('corr'))
            print(k,T,'features %.2f; fitted same trajectory %.2f, other %.2f | same minus exact readout: mean %.3f sd %.3f; other: mean %.3f sd %.3f'%(e('corr'),e('corr_same'),e('corr_other'),d.mean(),d.std(),d2.mean(),d2.std()),'| beats PCA: training %d, all tasks %d of 200; median change on all tasks %.1f%%'%((v('corr_same')<v('pca_same')).sum(),(v('corr_new')<v('pca_new')).sum(),100*md(v('corr_new')/v('pca_new')-1)))
