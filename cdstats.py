"""Convection-diffusion problems of cd.py whose gap s is at least 10 without rescaling: excess of PCA and of one line-search step in each direction."""
import json, numpy as np
R=json.load(open('results/cd.json')); ex=lambda o,m:100*(o[m]/o['ref']-1); name=dict(J0='PCA',right='Right',GN='GN',ones='correction')
big=[o for o in R if o['s']>=10]; bad=[o for o in big if ex(o,'J0')>=10]
print(len(R),'problems, s >= 10 in',len(big),'; PCA at least 10% above the best loss found in',len(bad),'of these')
for t,S in(('all s >= 10',big),('PCA excess >= 10%',bad)): print(t,'| median excess %:',*('%s %.1f'%(v,np.median([ex(o,m) for o in S])) for m,v in name.items()))
print('among the',len(bad),': dimension 1 in',sum(o['dim']==1 for o in bad),'; full step without line search raises the loss in',sum(o['one']>o['J0'] for o in bad),'; PCA with k+1 features below the best k-feature loss found in',sum(o['pcap']<o['ref'] for o in bad))
from cd import op1
for n in (100,200,400,800):    # the refined problems of gngrid.py and meshsteps.py, k = 1
    A,x=op1(n,.01,0.,'const'); w=[np.linalg.svd(np.linalg.solve(A,np.exp(-(x-(.3+.1*np.random.default_rng(1000+q).random(40)))**2/(2*.1**2))),compute_uv=0) for q in range(4)]
    print('grid',n,'gap s of the four problems:',*('%.1f'%((v[0]/v[1])**2) for v in w))
