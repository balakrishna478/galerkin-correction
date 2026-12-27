"""Numbers that change when the reference losses come from many starts (multistart.json)."""
import json, numpy as np
D=json.load(open('results/multistart.json')); Z=json.load(open('results/predict.json')); E=json.load(open('results/envs2.json')); gap={(o['env'],o['g'],o['k'],o['task'],o['S']):o['gap'] for o in E}
tau={tuple(o['id']):(o['tau0'],o['s'],o['rho'],o['J0']) for o in Z if o['set']=='mk'}; q=np.quantile
for S in(0,10,100,1000):
    O=[o for o in D['many'] if o['kind']=='mk' and o['id'][4]==S]; b=lambda o:min(o['old'],o['new'])
    kept=[o for o in O if gap[tuple(o['id'])]>1e-6]; f=lambda L,r:100*np.median([o['J0']/r(o)-1 for o in L]); old=lambda o:o['J0']/(1+gap[tuple(o['id'])])
    ex=[(o['J0']-b(o),tau[tuple(o['id'])][0]) for o in O if o['J0']/b(o)-1>1e-6]; r=np.array([t/e for e,t in ex])
    bad=[o for o in O if o['old']>b(o)*1.001]
    print('s',S or 'original','| problems whose reference drops by >0.1%:',len(bad),[(*o['id'][:4],'PCA excess %.3g%% -> %.3g%%'%(100*(o['J0']/o['old']-1),100*(o['J0']/b(o)-1))) for o in bad])
    print('   median PCA excess %%: five runs, Table 2 problems %.4g; many starts, same problems %.4g; many starts, all 180 %.4g'%(f(kept,old),f(kept,b),f(O,b)),'| PCA excess >10%:',sum(o['J0']/b(o)>1.1 for o in O),'(was',sum(o['J0']/o['old']>1.1 for o in O),') envs',sorted({(o['id'][0],o['id'][1]) for o in O if o['J0']/b(o)>1.1}) if S==100 else '')
    print('   tau(0)/excess, excess>1e-6: n %d median %.3f, 10-90%% %.3g-%.3g, range %.3g-%.3g'%(len(r),np.median(r),*q(r,[.1,.9,0,1])))
R=[o for o in D['many'] if o['kind']=='ren']; print('renewal: largest drop of the reference %.2g; share of the starts that reach it within .1%%, median by k:'%max(o['old']/min(o['old'],o['new'])-1 for o in R),{k:round(float(np.median([o['hit'] for o in R if o['id'][0]==k])),2) for k in range(2,9)})
G=D['small']; g=lambda k:np.array([o[k] for o in G])
for lo,hi in((1,3),(3,10),(10,100),(100,1e9)):
    m=(g('s')>=lo)&(g('s')<hi); print('three states, s in [%g,%g): %d chains, missed the global minimum by >0.1%%: start at PCA %d, five starts %d; median tau/excess %.3f'%(lo,hi,m.sum(),((g('pca_start')/g('glob')-1)[m]>1e-3).sum(),((g('multi')/g('glob')-1)[m]>1e-3).sum(),np.median((g('tau')/(g('J0')-g('glob')))[m&(g('J0')/g('glob')-1>1e-6)])))
