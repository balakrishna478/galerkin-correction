"""Print Table A.2 of the supplement and the counts quoted in the letter from the stored results."""
import pandas as pd
from scipy import stats
for name in('grid','pendulum'):
    d=pd.read_csv(f'results/{name}_ext.csv')
    for T,x in d.groupby('budget'):
        gain=[100*(1-x[m]/x.pca).mean() for m in('right','gn','corr','plus')]
        q=(100*(1-x['corr']/x.right)).groupby(x.seed).mean(); h=stats.t.ppf(.975,len(q)-1)*q.std()/len(q)**.5
        print(name,T,'cases',len(x),'median s %.2f'%x.s.median(),'right %.2f gn %.2f correction %.2f pca+1 %.2f'%tuple(gain),
              'over right %.2f [%.2f, %.2f]'%(q.mean(),q.mean()-h,q.mean()+h),'below PCA',int((x['corr']<x.pca).sum()))
    rule=(d['corr']<=.95*d.pca)&(d['corr']<=.98*d.right)&(d['corr']<=.98*d.gn)
    print(name,'success rule met in',int(rule.sum()),'of',len(d))
