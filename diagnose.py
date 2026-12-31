"""Diagnostics by gap and conditioning, the computable bracket J(0)-J(X1) <= possible gain <= l, dispersion and paired comparisons on the 21 distinct
problems with a natural gap of at least 10, and global checks of small problems in which PCA is stationary."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import json,numpy as np, core, problems as pb
from multiprocessing import Pool
from envs2 import E as ENV2
from screen import ENV
q=np.quantile
def kappa(a):
    src,e,g=a; P,x=(ENV2 if src else ENV)[e](); A,_,_=pb.build(P,x,g,'id',None); return np.linalg.norm(A,2)/np.linalg.eigvalsh((A+A.T)/2)[0]
def small(a):
    n,k,adv,g,S=a; P=np.zeros((n,n)); i=np.arange(n); P[i,(i+1)%n]+=adv; P[i,i]+=1-adv; A=np.eye(n)-g*P; V=np.linalg.inv(A); st=core.pca(V,k); l=st['lam'].copy()
    if l[k-1]/l[k]>1+1e-6: return None
    l[:k]*=S*l[k]/l[k-1]; Q=np.c_[st['U'],st['N']]; V=Q*np.sqrt(l); st=core.pca(V,k); d=core.directions(A,st,k); J0=core.J(Q[:,:k],A,V); r=np.random.default_rng(1)
    multi=min([core.lbfgs(Q[:,:k],A,V)[0]]+[core.lbfgs(np.linalg.qr(r.standard_normal((n,k)))[0],A,V)[0] for _ in range(4)])
    W=np.linalg.qr(r.standard_normal((60000,n,k)))[0]; K=np.swapaxes(W,1,2)@A@W; Th=np.linalg.solve(K,np.swapaxes(W,1,2)@(A@V)); f=((W@Th-V)**2).sum((1,2)); top=np.argsort(f)[:40]
    glob=min(core.lbfgs(W[i],A,V)[0] for i in top); M=N=None
    U,Nn=Q[:,:k],Q[:,k:]; gr=Nn.T@core.loss_grad(U,A,V)[1]; tau=.25*np.sum(gr*np.linalg.solve(np.eye(n-k)+(lambda T:T.T@T)(np.linalg.solve(U.T@A@U,U.T@A@Nn)),gr)/l[:k])
    return dict(a=a,J0=J0,multi=multi,glob=min(glob,multi),sample=glob,tau=tau/J0,ell=1-l[k:].sum()/J0)
if __name__=='__main__':
    Z=json.load(open('results/naturalgaps.json')); D={tuple(o['id']):min(o['old'],o['new']) for o in json.load(open('results/multistart.json'))['many'] if o['kind']=='mk'}; B=[o for o in json.load(open('results/predict.json')) if o['set']=='mk']
    with Pool(4) as p:
        ks=sorted({(1,o['id'][0],o['id'][1]) for o in B}|{(0,z['a'][0],z['a'][1]) for z in Z}); kp=dict(zip(ks,p.map(kappa,ks))); S=[o for o in p.map(small,[(n,k,adv,g,s) for n in(4,5,6) for k in range(1,n) for adv in(.6,.9,1.) for g in(.9,.99) for s in(1.0001,10,100)],chunksize=1) if o]
    one=lambda o:o['best'][1] if len(o['best'])>1 else o['J0']
    rows=[dict(set='rescaled' if o['id'][4] else 'original',s=o['s'],kap=kp[(1,o['id'][0],o['id'][1])],J0=o['J0'],ref=D[tuple(o['id'])],tau=o['tau0'],ell=o['rho'],one=one(o)) for o in B]+[dict(set='natural',s=z['s'],kap=kp[(0,z['a'][0],z['a'][1])],J0=z['J0'],ref=z['ref'],tau=z['tau']*z['J0'],ell=z['ell']*z['J0'],one=z['ref']*(1+z['corr']/100)) for z in Z if z['a'][4] is None]
    rows=[dict(r,ref=min(r['ref'],r['one'])) for r in rows]
    print('kappa range',min(kp.values()),max(kp.values()))
    def rep(n,O):
        g=lambda k:np.array([o[k] for o in O],float); gain=g('J0')-g('ref'); m=gain>1e-6*g('J0'); t=(g('tau')/np.maximum(gain,1e-300))[m]; u=gain>=.1*g('J0'); s=np.minimum(g('tau'),g('ell'))>=.1*g('J0'); lo=g('J0')-g('one')
        print('%-34s n %3d | tau/gain median %.2f 10-90%% %.2f-%.2f within 2x %d/%d | possible gain>=10%%: %d, selected %d, false %d | bracket: gain/l median %.2f, one step/gain median %.2f | l<.1J0 %d, one step>=10%% %d, undecided %d'%(n,len(O),np.median(t),*q(t,[.1,.9]),((t>.5)&(t<2)).sum(),len(t),u.sum(),(u&s).sum(),(~u&s).sum(),np.median((gain/g('ell'))[m]),np.median((lo/np.maximum(gain,1e-300))[m]),(g('ell')<.1*g('J0')).sum(),(lo>=.1*g('J0')).sum(),((g('ell')>=.1*g('J0'))&(lo<.1*g('J0'))).sum()))
    for nm,f in(('original',lambda r:r['set']=='original'),('rescaled s=10',lambda r:r['set']=='rescaled' and r['s']<50),('rescaled s=100',lambda r:r['set']=='rescaled' and 50<r['s']<500),('rescaled s=1000',lambda r:r['set']=='rescaled' and r['s']>500),('natural s>=10',lambda r:r['set']=='natural')):
        T=[r for r in rows if f(r)]; rep(nm,T)
        for lo,hi in((0,50),(50,1e9)): L=[r for r in T if lo<=r['kap']<hi]; L and rep('   kappa '+('<50' if lo==0 else '>=50'),L)
    Y=[z for z in Z if z['a'][4] is None]; f=lambda m:np.array([z[m] for z in Y]); print('21 distinct: quartiles of excess %',{m:np.round(q(f(m),[.25,.5,.75]),2).tolist() for m in('pca','corr','right','gn')},'| correction better than PCA %d, right %d, GN %d'%((f('corr')<f('pca')).sum(),(f('corr')<f('right')).sum(),(f('corr')<f('gn')).sum()),'| loss itself lowered by median %.1f%%, quartiles'%np.median(100*(1-(100+f('corr'))/(100+f('pca')))),np.round(q(100*(1-(100+f('corr'))/(100+f('pca'))),[.25,.75]),1),'| median paired difference to right %.2f, GN %.2f points'%(np.median(f('right')-f('corr')),np.median(f('gn')-f('corr'))))
    print('small uniform cycles whose cut splits a pair:',len(S),'| tau/J0 max %.1e'%max(o['tau'] for o in S),'| l/J0 min %.2f'%min(o['ell'] for o in S),'| PCA excess median %.3g%% max %.3g%%, above .1%% in %d'%(100*np.median([o['J0']/o['glob']-1 for o in S]),100*max(o['J0']/o['glob']-1 for o in S),sum(o['J0']>1.001*o['glob'] for o in S)),'| five starts above the global search by >0.1%%: %d; global search above five starts: %d'%(sum(o['multi']>1.001*o['glob'] for o in S),sum(o['sample']>1.001*o['multi'] for o in S)))
