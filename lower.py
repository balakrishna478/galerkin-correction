"""Check the lower bound: with dA=0 and R=dV*U S L/|S L|, fitted loss - J* = 2 dV |S Sigma^{1/2}| (1+o(1))."""
import sys; import rates as r, mpmath as mp
for sd in range(3):
  for s in (1e4,1e6):
    n,k=6,2;A,g=r.instance(sd);O=r.orth(r.M_(g.standard_normal((n,n))));Q=r.orth(r.M_(g.standard_normal((8,n))))
    V=O*mp.diag([mp.sqrt(x) for x in(s*100,s,1,.6,.3,.1)])*Q.T;U,N=O[:,:k],O[:,k:];G,L=r.model(A,V,U,N);X=mp.matrix(4,2)
    for _ in range(15):X=r.step(X,A,V,U,N,G,L)
    J=r.loss(U+N*X,A,V);S=mp.inverse(U.T*A*U)*(U.T*A*N);R=U*S*(N.T*V);nr=mp.sqrt(r.fro2(R))
    for d in(1e-2,1e-4):
        Vh=V+R*(mp.mpf(d)/nr);Uh,Nh=r.pcaframe(Vh,k);Gh,Lh=r.model(A,Vh,Uh,Nh);W=Uh+Nh*r.step(mp.matrix(4,2),A,Vh,Uh,Nh,Gh,Lh)
        print(sd,s,d,float((r.frozen(W,A,V,A,Vh)-J)/(2*d*nr)),'refit',float(r.loss(W,A,V)-J))
