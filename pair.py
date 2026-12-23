import numpy as np, core, problems as pb
n=200;x=np.arange(n)/n;P,_=pb.cycle(n,.95,.005)
def prob(seed):
    r=np.random.default_rng(seed);c=x[r.choice(n,30)];R=np.exp(-((x[:,None]-c)**2)/(2*.12**2));pb.tasks=lambda *z:R
    return pb.build(P,x[:,None],.99,'x','rbf')
if __name__=='__main__':
    np.set_printoptions(precision=2,suppress=True,linewidth=170)
    for k in (4,3):
      for sd in (1000,1001,1002):
        A,V,(Q,Vt)=prob(sd);st=core.pca(V,k);d=core.directions(A,st,k);lam=st['lam'];Vc=st['Vc'];J0=core.J(st['U'],A,Vc)
        ref=min([core.lbfgs(st['U'],A,Vc,np.sqrt(d['Lam']/d['Lam'][-1]))[0]]+[core.lbfgs(np.linalg.qr(np.random.default_rng(i).standard_normal(st['U'].shape))[0],A,Vc)[0] for i in range(3)])
        print('k',k,'lam/lam_k+1',(lam[:9]/lam[k]))
        print(' T[:, :5]\n',d['T'][:,:5]);print(' J0/floor',J0/d['Sig'].sum(),'ref/floor',ref/d['Sig'].sum(),'J0',J0)
        cont=((d['T']**2).sum(0)*d['Sig']);print(' oblique cost by discarded dir (frac of J0)',(cont/J0)[:5],'floor frac',d['Sig'].sum()/J0)
        X=d['X0'];print(' X0[:5]\n',X[:5]);b,t=core.search(X,A,st,Vc,J0,True);print(' t',t,'J/J0',b/J0)
        for i in range(k): 
            Y=np.zeros_like(X);Y[:,i]=X[:,i];print('  col',i,core.search(Y,A,st,Vc,J0,True)[0]/J0,end='')
        for i in range(4):
            Y=np.zeros_like(X);Y[i]=X[i];print('  row',i,core.search(Y,A,st,Vc,J0,True)[0]/J0,end='')
        print()
