"""Continuous-state, direct empirical TD moment experiment. Modified continuing
pendulum simulator: standard physical dynamics, added noisy fixed policy and
regenerative resets; not the Gymnasium episodic control score."""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh, solve
from numpy.polynomial.legendre import legvander
from threadpoolctl import threadpool_limits
from benchmark import Problem,pca,TRIALS

GAMMA=.95
H=180
TASKS=32
STARTS=128
REPS=32 # per independent MC half
BLOCK=1024
BUDGETS=(16384,65536)
RANKS=(4,8,16)

def reset(rng,n):
    return np.column_stack((rng.uniform(-np.pi,np.pi,n),rng.uniform(-1,1,n)))
def step(x,rng):
    th,w=x.T
    u=np.clip(-.75*w-1.0*np.sin(th)+rng.normal(0,1.2,len(x)),-2,2)
    v=np.clip(w+(.05)*(15*np.sin(th)+3*u),-8,8)
    z=np.column_stack(((th+.05*v+np.pi)%(2*np.pi)-np.pi,v))
    restart=rng.random(len(x))<.02
    z[restart]=reset(rng,restart.sum())
    return z
def start(rng,n):
    x=reset(rng,n)
    for i in range(500):x=step(x,rng)
    return x
def phi(x):
    th,w=x.T
    fourier=np.column_stack([np.ones(len(x))]+[v for i in range(1,6) for v in (np.cos(i*th),np.sin(i*th))])
    poly=legvander(w/8,5)
    return (fourier[:,:,None]*poly[:,None,:]).reshape(len(x),-1)
def tasks(seed):
    rng=np.random.default_rng(seed)
    return (rng.uniform(-np.pi,np.pi,TASKS),rng.uniform(-6,6,TASKS),rng.uniform(.5,1.4,TASKS),rng.uniform(1.25,3,TASKS))
def reward(x,params):
    c,v,a,b=params
    th,w=x.T
    return np.exp(a*(np.cos(th[:,None]-c)-1)-.5*((w[:,None]-v)/b)**2)
def train(seed):
    rng=np.random.default_rng(seed);paths=max(BUDGETS)//BLOCK
    x=start(rng,paths);xs=np.empty((paths,BLOCK,2))
    for t in range(BLOCK):
        xs[:,t]=x
        x=step(x,rng)
    return xs
def mc(x,params,seed):
    rng=np.random.default_rng(seed)
    y=np.repeat(x,REPS,axis=0);g=np.zeros((len(y),TASKS));weight=1
    for t in range(H):
        g+=weight*reward(y,params);weight*=GAMMA
        y=step(y,rng)
    return g.reshape(len(x),REPS,TASKS).mean(1)
def heldout(pred,y1,y2):
    # Two independent conditional MC means, cross product estimates truncated
    # true-value loss without the additive MC variance term.
    return np.mean((pred-y1)*(pred-y2))

def run(seeds,out):
    rows=[]
    for sd in range(seeds):
        params=tasks(630000+sd)
        xs=train(180000+sd)
        starts=start(np.random.default_rng(270000+sd),STARTS)
        y1=mc(starts,params,360000+sd);y2=mc(starts,params,450000+sd)
        for T in BUDGETS:
            x=xs[:T//BLOCK]
            # use only starting states, cyclic final pair in each block makes
            # current and next empirical second moments identical
            flat=x.reshape(-1,2)
            f=phi(flat);fnext=np.roll(f.reshape(-1,BLOCK,f.shape[1]),-1,axis=1).reshape(f.shape)
            cov=f.T@f/T
            lam,Q=eigh(cov)
            keep=lam>1e-8*lam[-1]
            B=Q[:,keep]/np.sqrt(lam[keep][None,:])
            assert B.shape[1]>max(RANKS) and np.max(abs(B.T@cov@B-np.eye(B.shape[1])))<1e-7
            fw=f@B;fn=fnext@B
            A=np.eye(B.shape[1])-GAMMA*(fw.T@fn/T)
            assert np.linalg.eigvalsh((A+A.T)/2).min()>1-GAMMA-1e-9
            V=solve(A,fw.T@reward(flat,params)/T)
            fv=phi(starts)@B
            for k in RANKS:
                U,lam,tail=pca(V,k)
                p=Problem(A,V,U,lam)
                loss0=heldout(fv@p.predict(U),y1,y2)
                noisy0=np.mean((fv@p.predict(U)-(y1+y2)/2)**2)
                assert loss0>0
                for method in ('pca','correction','gn1','gn'):
                    if method=='pca':W=U;t=0;l=p.loss(U);iters=0
                    else:
                        if method=='correction':direction=p.correction();iters=0
                        elif method=='gn1':direction,iters,_=p.gn(1)
                        else:direction,iters,_=p.gn()
                        W,t,l=p.search(direction)
                    pred=fv@p.predict(W)
                    loss=heldout(pred,y1,y2)
                    noisy=np.mean((pred-(y1+y2)/2)**2)
                    rows.append(dict(seed=sd,budget=T,rank=k,method=method,feature_dim=B.shape[1],gap=lam[-1]/tail,
                        mc_loss=loss,pca_loss=loss0,gain=100*(loss0-loss)/loss0,raw_mc_loss=noisy,
                        raw_pca_loss=noisy0,proxy_loss=l,proxy_pca_loss=p.loss(U),step=t,iters=iters))
        print('pendulum',sd,len(rows),flush=True);pd.DataFrame(rows).to_csv(out/'pendulum.csv',index=False)
    print('maximum bound on truncation in each task',GAMMA**H/(1-GAMMA))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',type=int,default=12);ap.add_argument('--out',type=Path,default=Path('results'));a=ap.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(limits=1):run(a.seeds,a.out)
