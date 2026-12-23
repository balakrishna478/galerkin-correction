"""60-digit check of J(X)-J* = (1+O(1/s)) tau(X) on the sublevel set, acceptance of full steps, and a random check of the bound
|(I-Pi)V|^2 >= tr Sigma + (s-1)|(I-Pi)U|^2 (hence J* >= J(0)-|S Sigma^{1/2}|^2) in double precision."""
import sys; import rates as r, mpmath as mp, numpy as np
for sd in range(4):
  for big in(1,1e4):
    row=[]
    for s in(1e2,1e3,1e4,1e6):
      n,k=6,2;A,g=r.instance(sd);O=r.orth(r.M_(g.standard_normal((n,n))));Q=r.orth(r.M_(g.standard_normal((8,n))))
      V=O*mp.diag([mp.sqrt(x) for x in(s*big*1.5,s,1,.6,.3,.1)])*Q.T;U,N=O[:,:k],O[:,k:];G,L=r.model(A,V,U,N);Z=mp.matrix(4,2);Xs=[Z]
      for _ in range(18): Xs.append(r.step(Xs[-1],A,V,U,N,G,L))
      Js=r.loss(U+N*Xs[-1],A,V); f=lambda X:r.loss(U+N*X,A,V)
      def tau(X):
          D=r.step(X,A,V,U,N,G,L)-X            # D=-1/2 G^-1 grad Lam^-1, tau=|G^1/2 D Lam^1/2|^2
          T=D.T*G*D*L; return sum(T[i,i] for i in range(k))
      w=[]
      for X in(Xs[0],Xs[1],Xs[2],Xs[-1]+(Xs[0]-Xs[-1])*mp.mpf('.7'),-Xs[-1]*0+Xs[-1]*mp.mpf('1.5')):
          assert f(X)<=f(Z); w.append(abs((f(X)-Js)/tau(X)-1)*s)
      acc=all(f(Xs[j+1])<=f(Xs[j])-tau(Xs[j])/2 for j in range(3))
      row.append((float(max(w)),acc))
    print(sd,big,'max |ratio-1|*s for s=1e2,1e3,1e4,1e6:',row)
rng=np.random.default_rng(0);m=9e9
for _ in range(20000):
    n=rng.integers(3,9);k=rng.integers(1,n);lam=np.sort(rng.exponential(size=n)**3)[::-1];lam=lam/lam[k];s=lam[k-1]
    W=np.linalg.qr(np.vstack([np.eye(k),rng.standard_normal((n-k,k))*10**rng.uniform(-2,2)]))[0];P=np.eye(n)-W@W.T
    m=min(m,(np.trace(P*lam)-(lam[k:].sum()+(s-1)*np.trace(P[:k,:k])))/lam.sum())
print('smallest slack / |V|^2 over 20000 random cases:',m)
