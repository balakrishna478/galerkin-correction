"""Statistics from results/transfer.json: tasks that were not used to choose the features, spread between trajectories."""
import json,numpy as np
D=json.load(open('results/transfer.json')); md=np.median
print('(A) renewal chain, the unseen bumps: number of them, median change in % against PCA, sets of 50 in which the correction is worse, largest rise')
for k in range(2,9):
    O=[o for o in D['A'] if o['k']==k]; c=lambda m:np.array([100*(o[m+'_unseen']/o['pca_unseen']-1) for o in O]); print(k,'unseen %d-%d'%(min(o['unseen'] for o in O),max(o['unseen'] for o in O)),*('%s %.1f'%(m,md(c(m))) for m in('corr','right','gn')),'worse',(c('corr')>0).sum(),'max %.2f'%c('corr').max())
print('(B) problems by task type'); 
for o in D['B']: print(o['a'],'train %.2f all %.2f'%tuple(100*(o['corr'+s]/o['pca'+s]-1) for s in('_train','_new')))
R=[o for o in D['B'] if abs(o['pca_new']/o['pca_train']-1)>1e-9]; c=lambda m,s:np.array([100*(o[m+s]/o['pca'+s]-1) for o in R])
print('with training tasks a proper sample:',len(R),*('%s train %.1f all %.1f'%(m,md(c(m,'_train')),md(c(m,'_new'))) for m in('corr','right','gn')),'worse',(c('corr','_new')>0).sum())
print('(C) 10 task sets x 20 trajectories: median excess, then median over sets of the SD between trajectories, SD between sets of the set means (points)')
for k in(4,5):
    for T in(10**5,10**6):
        Z=np.array([[100*(o[m]-1) for o in D['C'] if o['k']==k and o['T']==T and o['sd']==s] for m in('corr','corr_same','corr_other') for s in range(10)]).reshape(3,10,20)
        print(k,T,*('%s median %.2f within %.2f between %.2f;'%(m,md(z),md(z.std(1,ddof=1)),z.mean(1).std(ddof=1)) for m,z in zip(('features','same','other'),Z)))
Z=json.load(open('results/naturalgaps.json')); g=np.array([1-z['ref']/z['J0'] for z in Z])>=.1; sel=np.array([min(z['tau'],z['ell'])>=.1 for z in Z]); t=np.array([z['a'][4] is None for z in Z])
print('50 natural gaps, best loss at least 10%% below PCA: %d, selected %d, false %d; 21 distinct: %d, %d, %d'%(g.sum(),(g&sel).sum(),(~g&sel).sum(),(g&t).sum(),(g&t&sel).sum(),(~g&t&sel).sum()))
