"""Matched wall-clock comparison on sparse renewal chains (cost2.py): right scaling, the correction, and Gauss-Newton stopped after q conjugate gradient
steps in the metric of G and Lambda. All share one 14-step line search. Products of A with n x k blocks are counted as well."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import time,json,numpy as np
from cost2 import problem
TR=[0.]+[2.**-j for j in range(13)]; QS=(1,2,3,5,10,400)
def run(a):
    n,k,seed=a; A,At,V,tv=problem(n,1-2./n,seed=seed); Q,sv,_=np.linalg.svd(V,full_matrices=False); U=Q[:,:k]; lam=sv**2; Lam=lam[:k]; Nt=Q[:,k:]; St=lam[k:]; Vc=Q*sv; vv=lam.sum(); AV=A@Vc; pr=lambda Z:Z-U@(U.T@Z)
    direct=lambda W:np.sum((W@np.linalg.solve(W.T@(A@W),W.T@AV)-Vc)**2)
    def line(X,AU):
        AX=A@X; K=U.T@AU; K1=X.T@AU+U.T@AX; K2=X.T@AX; b0,b1=U.T@AV,X.T@AV; XX=X.T@X; c0,c1=U.T@Vc,X.T@Vc; b=(np.inf,0)
        for s in TR:
            L=np.linalg.solve(K+s*K1+s*s*K2,b0+s*b1); f=np.sum(L*(L+s*s*(XX@L)))-2*np.sum(L*(c0+s*c1))+vv
            if f<b[0]: b=(f,s)
        return b[1]*X
    def base(): AU=A@U; K=U.T@AU; return AU,K,pr(np.linalg.solve(K,(At@U).T).T)
    def Ms(AU,K,TT): TS=Nt@(St[:,None]*(Nt.T@TT)); HS=pr(A@TS)-pr(AU)@(TT.T@TS); return np.linalg.solve(K.T,HS.T).T-TS-TT@(TT.T@TS)
    Gi=lambda TT,M:M-TT@np.linalg.solve(np.eye(k)+TT.T@TT,TT.T@M)
    def right(): AU,K,TT=base(); return U+line(-Ms(AU,K,TT)/Lam,AU)
    def corr(): AU,K,TT=base(); return U+line(-Gi(TT,Ms(AU,K,TT))/Lam,AU)
    def gn(q):
        AU,K,TT=base(); M=Ms(AU,K,TT); sg=np.sqrt(St); Tt=TT.T@Nt; HS=(pr(A@Nt)-pr(AU)@Tt)*sg; TS=Tt*sg; Ki=np.linalg.inv(K)
        def mv(Y): YT=Y@TS; dp=Ki@(Y.T@HS)-TT.T@YT; return (Y+TT@(TT.T@Y))*Lam+(HS@dp.T)@Ki+(YT-TT@dp)@TS.T
        X=0*M; r=-M; z=Gi(TT,r)/Lam; p=z; rz=np.sum(r*z); r0=rz; it=0
        for it in range(1,q+1):
            y=mv(p); al=rz/np.sum(p*y); X=X+al*p; r=r-al*y; z=Gi(TT,r)/Lam; new=np.sum(r*z)
            if new<1e-12*r0: break
            p=z+new/rz*p; rz=new
        its.append(it); return U+line(X,AU)
    its=[]
    def tm(f,m=9):
        ts=[]
        for _ in range(m): t=time.perf_counter(); W=f(); ts.append(time.perf_counter()-t)
        return direct(W),1e3*np.median(ts)
    import core; ref=json.load(open('results/cost2.json')); ref=[o for o in ref if o['n']==n and o['k']==k]; o=dict(n=n,k=k,seed=seed,PCA=direct(U)); o['right']=tm(right); o['corr']=tm(corr)
    for q in QS: o['gn%d'%q]=tm(lambda:gn(q))
    o['its']=its[-1]; o['ref']=[r['ref'] for r in ref if abs(r['PCA']/o['PCA']-1)<1e-6][0]; return o
if __name__=='__main__':
    R=[run((n,k,1000+s)) for n in(1000,5000) for k in(4,6) for s in range(5)]; json.dump(R,open('results/stopgn.json','w'),default=float)
    for n in(1000,5000):
        for k in(4,6):
            O=[o for o in R if o['n']==n and o['k']==k]; md=lambda f:np.median([f(o) for o in O]); print('n',n,'k',k,'full GN iterations',md(lambda o:o['its']),'|',*('%s %.2f ms %.1f%%;'%(m,md(lambda o:o[m][1]),md(lambda o:100*(o[m][0]/o['ref']-1))) for m in('right','corr',*('gn%d'%q for q in QS))))
