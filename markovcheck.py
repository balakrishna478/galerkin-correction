"""Supplement, Proposition C.1: errors that come from a valid transition matrix still cost the fitted readout to first order,
also when the values are recomputed from the perturbed matrix. Then Theorem 5 with a line search on the perturbed loss."""
import numpy as np, core
def lift(W,A,V): return W@np.linalg.solve(W.T@A@W,W.T@A@V)
def corrected(A,V,k,search):
    st=core.pca(V,k); d=core.directions(A,st,k); X=d['X0']; t=1.
    if search:
        ts=np.r_[0,np.linspace(0,2,401)[1:],1]; t=ts[np.argmin([core.J(st['U']+st['N']@(u*X),A,V) for u in ts])]
    return st['U']+st['N']@(t*X)
def problem(seed,s,r,n=8,k=2,g=.9):
    rng=np.random.default_rng(seed); P=rng.dirichlet(np.full(n,.3),n)+.01; P/=P.sum(1,keepdims=True)
    w,v=np.linalg.eig(P.T); pi=np.abs(np.real(v[:,np.argmax(w.real)])); pi/=pi.sum(); D=np.sqrt(pi); A=np.eye(n)-g*D[:,None]*P/D
    lam=np.r_[s*r,s,1,.6,.4,.3,.2,.1]; O=np.linalg.qr(rng.standard_normal((n,n)))[0]; Q=np.linalg.qr(rng.standard_normal((n,n)))[0]
    return rng,P,pi,D,A,O*np.sqrt(lam)@Q
def best(A,V,k):
    W=corrected(A,V,k,False); return core.lbfgs(W,A,V)[0]
def markov():
    print('seed s part | slope predicted | (fitted loss - J(What))/delta and (fitted loss - J*)/delta for delta=1e-3,1e-4,1e-5 | min entry of Phat')
    for seed in range(5):
        for s in(30,1000,100000):
            _,P,pi,D,A,V=problem(seed,s,3); n=len(A); k=2; g=.9; W=corrected(A,V,k,False); PV=lift(W,A,V); EV=V-PV; Pi=W@np.linalg.solve(W.T@A@W,W.T); Js=best(A,V,k)
            for part in 'ab':
                Z=(-EV if part=='a' else PV)@EV.T@Pi; H=-g*(Z/D[:,None])*D           # d(loss)/d(delta) = 2 tr(H Delta)
                Dl=(np.eye(n)-np.outer(pi,pi)/(pi@pi))@H.T@(np.eye(n)-1/n); Dl/=np.linalg.norm(Dl); pred=2*np.trace(H@Dl); out=[]; mn=1
                for de in(1e-3,1e-4,1e-5):
                    Ph=P+de*Dl; mn=min(mn,Ph.min()); assert abs(Ph.sum(1)-1).max()<1e-12 and abs(pi@Ph-pi).max()<1e-12
                    Ah=np.eye(n)-g*D[:,None]*Ph/D; Vh=V if part=='a' else np.linalg.solve(Ah,A@V); Wh=corrected(Ah,Vh,k,False)
                    f=np.sum((lift(Wh,Ah,Vh)-V)**2); out+=[(f-core.J(Wh,A,V))/de,(f-Js)/de]
                print(seed,s,part,'| %.4f |'%pred,*('%.4f'%o for o in out),'| %.4f'%mn)
def thm5():
    print('Theorem 5 with full step / fine line search on the perturbed loss: largest ratio of left side to right side without c')
    for s in(1e2,1e3,1e4):
        for r in(1,1e3):
            q=np.zeros((2,2))
            for seed in range(4):
                rng,P,pi,D,A,V=problem(seed,s,r); Js=best(A,V,2)
                for dA,dV in((0,1e-2),(1e-2,0),(1e-2,1e-2),(1e-3,1e-3),(3e-2,3e-3)):
                    for _ in range(4):
                        a,b=rng.standard_normal((2,8,8)); Ah=A+dA*a/np.linalg.norm(a,2); Vh=V+dV*b/np.linalg.norm(b)
                        for i in(0,1):
                            W=corrected(Ah,Vh,2,i); q[i]=np.maximum(q[i],[(core.J(W,A,V)-Js)/(s**-3+dV**2+dA**2/s),(np.sum((lift(W,Ah,Vh)-V)**2)-Js)/(s**-3+dV+dA)])
            print('s=%g sigma1^2/sigma2^2=%g'%(s,r),'features: full %.3g search %.3g'%tuple(q[:,0]),'| fitted: full %.3g search %.3g'%tuple(q[:,1]))
if __name__=='__main__': markov(); thm5()
