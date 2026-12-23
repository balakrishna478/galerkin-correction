"""Fair cost comparison on renewal chains (sparse, matrix-free). L-BFGS gets five scalings; best is reported.
Stop rule: first evaluation at or below the correction's loss. Losses re-evaluated directly from the frame."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import sys
import numpy as np, time
from cost import problem
from multiprocessing import Pool
from scipy.optimize import minimize
TR=[0.]+[2.**-j for j in range(13)]
def run(a):
    n,k,seed=a; g=1-2./n; A,At,V,tv=problem(n,g,seed=seed); t=time.perf_counter(); Q,sv,_=np.linalg.svd(V,full_matrices=False); tp=time.perf_counter()-t
    U=Q[:,:k]; lam=sv**2; Lam=lam[:k]; Nt=Q[:,k:]; St=lam[k:]; Vc=Q*sv; vv=lam.sum(); AV=A@Vc
    pr=lambda Z:Z-U@(U.T@Z)
    def direct(W): 
        L=np.linalg.solve(W.T@(A@W),W.T@AV); return np.sum((W@L-Vc)**2)
    def line(X,AU):
        AX=A@X; K=U.T@AU; K1=X.T@AU+U.T@AX; K2=X.T@AX; b0,b1=U.T@AV,X.T@AV; XX=X.T@X; c0,c1=U.T@Vc,X.T@Vc; b=(np.inf,0)
        for s in TR:
            L=np.linalg.solve(K+s*K1+s*s*K2,b0+s*b1); f=np.sum(L*(L+s*s*(XX@L)))-2*np.sum(L*(c0+s*c1))+vv
            if f<b[0]: b=(f,s)
        return b[1]*X
    def base():
        AU=A@U; K=U.T@AU; TT=pr(np.linalg.solve(K,(At@U).T).T); return AU,K,TT
    def Ms(AU,K,TT):
        TS=Nt@(St[:,None]*(Nt.T@TT)); HS=pr(A@TS)-pr(AU)@(TT.T@TS)
        return np.linalg.solve(K.T,HS.T).T-TS-TT@(TT.T@TS)
    Gi=lambda TT,M:M-TT@np.linalg.solve(np.eye(k)+TT.T@TT,TT.T@M)
    def corr(): AU,K,TT=base(); return U+line(-Gi(TT,Ms(AU,K,TT))/Lam,AU)
    def right(): AU,K,TT=base(); return U+line(-Ms(AU,K,TT)/Lam,AU)
    def gn():
        AU,K,TT=base(); M=Ms(AU,K,TT); sg=np.sqrt(St); Tt=TT.T@Nt                      # T restricted to tail
        HS=(pr(A@Nt)-pr(AU)@Tt)*sg; TS=Tt*sg; Ki=np.linalg.inv(K)
        def mv(Y):
            YT=Y@TS; dp=Ki@(Y.T@HS)-TT.T@YT; return (Y+TT@(TT.T@Y))*Lam+(HS@dp.T)@Ki+(YT-TT@dp)@TS.T
        X=0*M; r=-M; z=Gi(TT,r)/Lam; p=z; rz=np.sum(r*z); r0=rz
        for it in range(400):
            q=mv(p); al=rz/np.sum(p*q); X=X+al*p; r=r-al*q; z=Gi(TT,r)/Lam; new=np.sum(r*z)
            if new<1e-12*r0: break
            p=z+new/rz*p; rz=new
        return U+line(X,AU)
    def tm(f,m=5):
        ts=[]
        for _ in range(m): t=time.perf_counter(); W=f(); ts.append(time.perf_counter()-t)
        return direct(W),1e3*np.median(ts)
    fc,tc=tm(corr); fr,tr=tm(right); fg,tg=tm(gn); J0=direct(U)
    class Done(Exception): pass
    def lb(kind,stop,cap=1500):
        h=[]; AU,K,TT=base()
        unit=np.sqrt(2*Lam/J0); sc={'raw':np.ones(k),'ratio':np.sqrt(Lam/Lam[-1]),'unit':unit,'half':unit/2,'G':unit}[kind]
        w,E=np.linalg.eigh(TT.T@TT); F0=TT@E/np.sqrt(np.maximum(w,1e-300)); co=(1+w)**-.5-1
        pre=(lambda Y:Y+F0@(co[:,None]*(F0.T@Y))) if kind=='G' else (lambda Y:Y)     # G^{-1/2}
        def fg(x):
            W=U+pre(x.reshape(U.shape)/sc); AW=A@W; K=W.T@AW; L=np.linalg.solve(K,W.T@AV); F=W@L-Vc; v=np.sum(F*F); h.append(v)
            if v<=stop*(1+1e-9): raise Done
            S=np.linalg.solve(K.T,W.T@F); return v/J0,(pre(2*(F@L.T-A@(F@S.T)-At@(W@(S@L.T))))/sc/J0).ravel()
        t=time.perf_counter(); hit=False
        try: minimize(fg,np.zeros(n*k),jac=True,method='L-BFGS-B',options=dict(maxiter=cap,maxfun=cap,ftol=1e-13,gtol=1e-9))
        except Done: hit=True
        return hit,len(h),1e3*(time.perf_counter()-t),min(h)
    B={m:lb(m,fc) for m in('raw','ratio','unit','half','G')}; ref=min(lb('G',-1)[3],lb('unit',-1)[3],fc)
    return dict(n=n,k=k,PCA=J0,right=fr,gn=fg,corr=fc,ref=ref,tc=tc,tr=tr,tg=tg,tv=1e3*tv,tp=1e3*tp,LB=B)
if __name__=='__main__':
    jobs=[(n,k,1000+s) for n in(200,1000,5000) for k in(4,6) for s in range(5)]
    with Pool(3) as p: res=p.map(run,jobs,chunksize=1)
    import json; json.dump(res,open('results/cost2.json','w'),default=float)
    for n in(200,1000,5000):
        for k in(4,6):
            O=[o for o in res if o['n']==n and o['k']==k]; md=lambda f:np.median([f(o) for o in O]); ex=lambda m:md(lambda o:100*(o[m]/o['ref']-1))
            print(f"n={n} k={k} g={1-2/n} | % above best: PCA {ex('PCA'):.0f} right {ex('right'):.1f} GN {ex('gn'):.1f} corr {ex('corr'):.1f} | ms: corr {md(lambda o:o['tc']):.2f} GN {md(lambda o:o['tg']):.2f} values+SVD {md(lambda o:o['tv']+o['tp']):.2f}")
            for m in('raw','ratio','unit','half','G'): print(f"     L-BFGS {m:6s} reaches corr loss {sum(o['LB'][m][0] for o in O)}/5, evals {md(lambda o:o['LB'][m][1]):.0f}, ms {md(lambda o:o['LB'][m][2]):.1f}")
