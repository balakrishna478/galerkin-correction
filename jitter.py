"""Confirmation of the convection-diffusion example on fresh draws. -eps u'' + w u' + w'u/2 = f on (0,1), u=0 at both ends.
40 Gaussian sources (width .1), centres uniform on [.3,.3+delta]. Smaller delta gives a larger cutoff ratio with A fixed."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, json, sys
from cd import op1,solve
from multiprocessing import Pool
def job(a):
    n,eps,wind,k,dl,seed=a; A,x=op1(n,eps,0.,wind); r=np.random.default_rng(1000+seed); c=.3+dl*r.random(40)
    return dict(zip(('n','eps','wind','k','delta','seed'),a),**solve(A,np.linalg.solve(A,np.exp(-(x-c)**2/(2*.1**2))),k,seed,starts=2))
def show(R,keys):
    ex=lambda o,m:100*(o[m]/o['ref']-1)
    for key in sorted({tuple(o[q] for q in keys) for o in R},key=str):
        O=[o for o in R if tuple(o[q] for q in keys)==key]; md=lambda f:np.median([f(o) for o in O])
        print(*key,'| s %.0f [%.0f,%.0f] S %.1f J0/fl %.2f |'%(md(lambda o:o['s']),min(o['s'] for o in O),max(o['s'] for o in O),md(lambda o:o['S2']),md(lambda o:o['J0'])),*(f"{m} {md(lambda o:ex(o,m)):.3g}" for m in('J0','one','two','ones','right','GN','GNfull','pcap')),'| worst one %.3g ones %.3g min J0 %.3g'%(max(ex(o,'one') for o in O),max(ex(o,'ones') for o in O),min(ex(o,'J0') for o in O)),'wins GN',sum(o['ones']<o['GN'] for o in O),'right',sum(o['ones']<o['right'] for o in O),'/',len(O))
if __name__=='__main__':
    m=sys.argv[1]
    J=[(100,.01,w,k,d,s) for w in('const','var') for k in(1,2) for d in(.4,.2,.1,.05,.025) for s in range(20)] if m=='main' else [(n,.01,w,1,.1,s) for w in('const','var') for n in(200,400) for s in range(4)]
    with Pool(2) as p: R=p.map(job,J,chunksize=2)
    json.dump(R,open(f'results/jitter_{m}.json','w')); show(R,('n','wind','k','delta'))
