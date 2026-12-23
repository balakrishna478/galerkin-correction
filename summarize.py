import pickle,sys,numpy as np,itertools
R=[r for r in pickle.load(open(sys.argv[1],'rb')) if not isinstance(r[1],str)]
key=lambda a:(a[0],a[1],a[2]); m=lambda rows,f:np.median([f(o) for o in rows])
for feat in (None,'rbf'):
    print('FEATURES',feat,'\nenv g k | s PCAexc% Right GN Both (excess over Jref) | PCAnext/PCA Both/PCA | clear | evals of scaled LBFGS to match | gradient evals to 1%: scaled,G,warm,warmG | true: PCA Right GN Both full')
    for K in sorted({key(a) for a,_ in R}):
        rows=[o for a,o in R if key(a)==K and a[4]==feat]
        cl=sum(o['Both']<=min(.95*o['PCA'],.98*o['Right'],.98*o['GN']) and o['Both']<o['LB14'] for o in rows)
        ex=[m(rows,lambda o:100*(o[x]/o['Jref']-1)) for x in('PCA','Right','GN','Both')]
        l=f"{K[0]:11s}{K[1]:.2f} {K[2]} | {m(rows,lambda o:o['s']):5.2f} "+' '.join(f'{e:7.1f}' for e in ex)+f" | {m(rows,lambda o:o['PCAnext']/o['PCA']):.3f} {m(rows,lambda o:o['Both']/o['PCA']):.3f} | {cl}/{len(rows)} | {m(rows,lambda o:o['LBs_n2both']):.0f} |"
        if 'ev_sc_0.01' in rows[0]: l+=' '.join(f"{m(rows,lambda o:o[f'ev_{x}_0.01']):.0f}" for x in('sc','G','warm','warmG'))
        if feat: l+=' | '+' '.join(f"{m(rows,lambda o:o['true_'+x]):.4g}" for x in('PCA','Right','GN','Both','full'))
        print(l)
