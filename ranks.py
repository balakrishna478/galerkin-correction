"""Renewal chain, ranks 2..8, the same 50 task draws (seeds 1000-1049) at every rank.
Reference: best of L-BFGS from PCA (two scalings) and four random starts. Also saves diagnostics for the parity effect."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import sys
import numpy as np, json, core, problems as pb
from multiprocessing import Pool
n=200; x=np.arange(n)/n
def one(a):
    k,seed=a; P,_=pb.cycle(n,.95,.005); r=np.random.default_rng(seed); c=x[r.choice(n,30)]
    R=np.exp(-((x[:,None]-c)**2)/(2*.12**2)); pb.tasks=lambda *z:R
    A,V,(Q,Vt)=pb.build(P,x[:,None],.99,'x','rbf'); st=core.pca(V,k); d=core.directions(A,st,k); Vc=st['Vc']; J0=core.J(st['U'],A,Vc)
    true=lambda W:np.sum((Q@W@np.linalg.solve(W.T@A@W,W.T@(A@V))-Vt)**2)
    X={'Grad':-d['M']*np.linalg.norm(d['X0'])/np.linalg.norm(d['M']),'Right':-d['M']/d['Lam'],'GN':core.gn(A,st,d,k)[0],'Both':d['X0']}
    o=dict(k=k,seed=seed,s=d['Lam'][-1]/d['Sig'][0],PCA=J0,true_PCA=true(st['U']))
    for m,Y in X.items():
        o[m],t=core.search(Y,A,st,Vc,J0,True); o['true_'+m]=true(st['U']+st['N']@(t*Y)); o[m+'14']=core.search(Y,A,st,Vc,J0)[0]
    sc=np.sqrt(d['Lam']/d['Lam'][-1]); f=[core.lbfgs(st['U'],A,Vc)[0],core.lbfgs(st['U'],A,Vc,sc)[0]]
    f+=[core.lbfgs(np.linalg.qr(r.standard_normal(st['U'].shape))[0],A,Vc)[0] for _ in range(4)]
    o['Jref']=min(f); o['PCAp']=core.J(core.pca(V,k+1)['U'],A,V); o['PCAm']=core.J(core.pca(V,k-1)['U'],A,V)
    o['smin']=np.linalg.svd(d['K'],compute_uv=False)[-1]; o['T2']=np.linalg.norm(d['T'],2); o['floor']=d['Sig'].sum()
    # share of the energy of the retained/discarded boundary directions in each whitened-coordinate Fourier frequency of age
    B=Q@np.c_[st['U'][:,-1],st['N'][:,0]]; F=np.abs(np.fft.rfft(B,axis=0))**2; o['freq']=[int(i) for i in F.argmax(0)]; o['share']=[float(v) for v in F.max(0)/F.sum(0)]
    o['couple']=float(abs(st['N'][:,0]@A@st['U'][:,-1])); o['coup2']=float(abs(st['U'][:,-1]@A@st['N'][:,0]))
    return {a:(float(b) if isinstance(b,np.floating) else b) for a,b in o.items()}
if __name__=='__main__':
    with Pool(4) as p: res=p.map(one,[(k,1000+s) for k in range(2,9) for s in range(50)],chunksize=2)
    json.dump(res,open('results/ranks.json','w'))
    for k in range(2,9):
        O=[o for o in res if o['k']==k]; md=lambda f:np.median([f(o) for o in O]); ex=lambda m:md(lambda o:100*(o[m]/o['Jref']-1))
        print(k,f"s {md(lambda o:o['s']):.2f} |",*(f"{m} {ex(m):.2f}" for m in('PCA','Grad','Right','GN','Both','PCAm','PCAp')),'| wins R',sum(o['Both']<o['Right'] for o in O),'GN',sum(o['Both']<o['GN'] for o in O),
          '| true cut PCA %.1f R %.1f GN %.1f'%tuple(md(lambda o:100*(1-o['true_Both']/o['true_'+m])) for m in('PCA','Right','GN')),'| 14pt:',*(f"{m} {ex(m+'14'):.1f}" for m in('Right','GN','Both')),
          '| smin %.4f T2 %.1f PCA/floor %.2f couple %.3f %.3f'%tuple(md(lambda o:v(o)) for v in(lambda o:o['smin'],lambda o:o['T2'],lambda o:o['PCA']/o['floor'],lambda o:o['couple'],lambda o:o['coup2'])),'freq',O[0]['freq'],np.round(O[0]['share'],2))
