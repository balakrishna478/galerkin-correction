"""Statistics from stored results: spread behind Table 4, single fixed scalings behind Table 2, and the screen by cost class."""
import json,pickle,numpy as np
R=json.load(open('results/renewaldata.json')); q=np.quantile
for k in(4,5):
    for T in sorted({o['T'] for o in R if o['T']}):
        O=[o for o in R if o['k']==k and o['T']==T]; f=100*np.array([o['corr_fit']-1 for o in O]); c=100*np.array([o['corr']-1 for o in O]); d=f-c
        print(f"k={k} T={T} fitted excess quartiles {q(f,.25):.3g} {q(f,.5):.3g} {q(f,.75):.3g} p90 {q(f,.9):.3g} | features p90 {q(c,.9):.3g} | fitted-features: median {np.median(d):.3g}, median abs {np.median(abs(d)):.3g}, negative {(d<0).sum()}/50, below best {(f<0).sum()}")
R=json.load(open('results/envs2.json')); M=('raw','ratio','unit','half')
for S in(0,10,100,1000):
    O=[o for o in R if o['S']==S and o['gap']>1e-6]; g=[o['1e-4']['G'] or 9999 for o in O]
    for m in M: b=[o['1e-4'][m] or 9999 for o in O]; print(S,m,'median',np.median(b),'metric fewer',sum(x>y for x,y in zip(b,g)),'more',sum(x<y for x,y in zip(b,g)))
R=[r for r in pickle.load(open('results/screen.pkl','rb')) if not isinstance(r[1],str)]; a=lambda n:np.array([o[n] for _,o in R]); B=a('Both')
c=(B<=.95*a('PCA')); cr=c&(B<=.98*a('Right')); crl=cr&(B<a('LB14')); full=crl&(B<=.98*a('GN')); env=np.array([r[0][0] for r in R])
print('5% below PCA',c.sum(),'; also 2% below right',cr.sum(),'; also below L-BFGS',crl.sum(),'; also 2% below GN',full.sum())
print({e:int((crl&(env==e)).sum()) for e in dict.fromkeys(env)}); r=(B/a('GN'))[crl]; print('those',crl.sum(),'cases, loss relative to GN: median %.4f, min %.4f max %.4f; below GN %d'%(np.median(r),r.min(),r.max(),(r<1).sum()))
