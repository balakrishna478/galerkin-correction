"""The screened Markov problems (screen.py) whose gap is at least 10 at their original spectrum. References: stored L-BFGS and step losses,
scaled L-BFGS from PCA, 4 starts near PCA and 12 random starts. All steps use the halvings 0, 1, 1/2, ..., 2^-12."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import json,pickle,numpy as np, core, problems as pb
from screen import ENV
from multiprocessing import Pool
def one(q):
    a,o=q; e,g,k,t,f=a; P,x=ENV[e](); A,V,L=pb.build(P,x,g,t,f); st=core.pca(V,k); d=core.directions(A,st,k); U,Vc=st['U'],st['Vc']; J0=core.J(U,A,Vc)
    tail=st['lam'][k:].sum(); ell=J0-tail; tau=float(np.sum(d['M']*np.linalg.solve(d['G'],d['M'])/d['Lam'])); one,_=core.search(d['X0'],A,st,Vc,J0)
    r=np.random.default_rng(11); c=[o['Jref'],o['Both'],o['GN'],o['Right'],core.lbfgs(U,A,Vc,np.sqrt(d['Lam']/d['Lam'][-1]))[0]]
    st0=[U+.5*r.standard_normal(U.shape)/np.sqrt(len(U)) for _ in range(4)]+[r.standard_normal(U.shape) for _ in range(12)]
    c+=[core.lbfgs(np.linalg.qr(W)[0],A,Vc,maxiter=1000)[0] for W in st0]; ref=min(c)
    z=st['N'][:,0]; Sz=np.linalg.solve(U.T@A@U,U.T@A@z); leak=st['lam'][k]*(Sz@Sz)/J0
    ex=lambda v:100*(v/ref-1); sm=dict(a=a,s=o['s'],J0=J0,ref=ref,pca=ex(J0),corr=ex(one),right=ex(o['Right']),gn=ex(o['GN']),tau=tau/J0,ell=ell/J0,ratio=tau/(J0-ref),leak=leak,top=float((Sz**2).max()/(Sz@Sz)),stored=100*(o['Jref']/ref-1),repro=abs(J0/o['PCA']-1)+abs(one/o['Both']-1),useful=bool(one<=.9*J0),sel=bool(min(tau,ell)>=.1*J0))
    if L is not None:                                        # squared error against the true values, for dictionary features
        Q,Vt=L; T=lambda W:np.sum((Q@W@np.linalg.solve(W.T@A@W,W.T@A@V)-Vt)**2); v,t_=core.search(d['X0'],A,st,Vc,J0); sm['true_drop']=100*(1-T(U+t_*st['N']@d['X0'])/T(U))
    return sm
if __name__=='__main__':
    R=[r for r in pickle.load(open('results/screen.pkl','rb')) if not isinstance(r[1],str)]; s=np.array([o['s'] for _,o in R]); print(len(R),'problems; s quantiles 10,50,90%:',np.round(np.quantile(s,[.1,.5,.9]),2),'max %.1f'%s.max(),'; s>=10:',(s>=10).sum(),', tabular only:',sum(o['s']>=10 and a[4] is None for a,o in R),'of',sum(a[4] is None for a,o in R))
    with Pool(4) as p: S=p.map(one,[q for q in R if q[1]['s']>=10],chunksize=1)
    json.dump(S,open('results/naturalgaps.json','w'),default=float); g=lambda T,k:np.array([z[k] for z in T],float)
    print('max reproduction error',g(S,'repro').max(),'; references lowered by >.1% against the stored screen:',(g(S,'stored')>.1).sum(),'; bound violated:',(g(S,'J0')-g(S,'ref')>g(S,'ell')*g(S,'J0')*(1+1e-9)).sum())
    def rep(n,T):
        u,q=g(T,'useful')>0,g(T,'sel')>0; r=g(T,'ratio'); print(f"{n}: {len(T)} | s {g(T,'s').min():.1f}-{g(T,'s').max():.1f} | median excess: PCA",*('%.2f'%np.median(g(T,m)) for m in('pca','corr','right','gn')),"(PCA, correction, right, GN) | PCA >=5%",(g(T,'pca')>=5).sum(),'>=10%',(g(T,'pca')>=10).sum(),'max %.1f'%g(T,'pca').max(),'| useful',u.sum(),'found',(u&q).sum(),'false',(~u&q).sum(),'| tau/excess median %.2f range %.2f-%.2f'%(np.median(r),r.min(),r.max()),'within 2x',((r>.5)&(r<2)).sum(),'| ell<.1J0',(g(T,'ell')<.1).sum())
    rep('all',S); rep('tabular',[z for z in S if z['a'][4] is None]); rep('dictionary',[z for z in S if z['a'][4]]); rep('not cyclic',[z for z in S if not z['a'][0].startswith('cycle')])
    for e in dict.fromkeys(z['a'][0] for z in S): rep('  '+e,[z for z in S if z['a'][0]==e])
    print('distinct chain/gamma/k/task:',len({z['a'][:4] for z in S})); d=g([z for z in S if 'true_drop' in z],'true_drop'); print('dictionary: true error lowered by median %.1f%%, min %.1f%%'%(np.median(d),d.min()))
    print('correction 2% below right',sum(z['corr']+100<=.98*(z['right']+100) for z in S),'below GN',sum(z['corr']<z['gn'] for z in S))
    for z in sorted(S,key=lambda z:-z['pca'])[:18]: print(z['a'],*('%s %.3g'%(m,z[m]) for m in('s','pca','corr','right','gn','ratio','leak','top')))
