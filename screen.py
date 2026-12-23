"""Screen. Success rule, fixed before running ("clear gain"):
 correction loss <= .95 PCA, <= .98 min(right scaling, GN), and < L-BFGS from PCA after 14 evaluations.
Reported separately against column-scaled L-BFGS."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import sys
import numpy as np, itertools, pickle, core, problems as pb
from multiprocessing import Pool
ENV={ 'gridwind':lambda:pb.grid(16,(.6,.1,.15,.1,.05),.02),'gridbias':lambda:pb.grid(16,(.35,.15,.3,.1,.1)),
 'gridstrong':lambda:pb.grid(16,(.45,.02,.45,.02,.06),.05),'torus':lambda:pb.torus(16,(.4,.4,.1,.05,.05),.01),
 'rooms.1':lambda:pb.fourrooms(17,.1),'rooms.5':lambda:pb.fourrooms(17,.5),'mcar':lambda:pb.mountaincar(18,.1),'mcar.5':lambda:pb.mountaincar(18,.5),
 'pend':lambda:pb.pendulum(18),'pendfast':lambda:pb.pendulum(18,2.,.6),'cycle':lambda:pb.cycle(64),'cyclereset':lambda:pb.cycle(64,.9,.02),
 'river':lambda:pb.riverswim(64),'queue':lambda:pb.queue(16),'web':lambda:pb.webgraph(256,0)}
def one(a):
    e,g,k,t,f=a
    try:
        P,x=ENV[e](); A,V,_=pb.build(P,x,g,t,f); o=core.evaluate(A,V,k,full=False); o['n']=len(A); return a,o
    except Exception as ex: return a,repr(ex)
if __name__=='__main__':
    jobs=[(e,g,k,t,f) for e in ENV for g in (.9,.97,.99) for k in (2,4,8) for t in ('id','goals','bumps','wbumps') for f in (None,'rbf','fourier') if not(f and t in('id','goals'))]
    with Pool(4) as p: res=[]; [res.append(r) for r in p.imap_unordered(one,jobs,chunksize=1)]
    pickle.dump(res,open('results/screen.pkl','wb')); print(len(jobs),sum(isinstance(o,str) for _,o in res))
