import pickle,sys,numpy as np
R=pickle.load(open(sys.argv[1],'rb')); bad=[r for r in R if isinstance(r[1],str)]; print('failed',len(bad),bad[:3]); R=[r for r in R if not isinstance(r[1],str)]
g=lambda n:np.array([o[n] for _,o in R]); B,P=g('Both'),g('PCA'); riv=np.minimum(g('Right'),g('GN'))
print('n',len(R),'GN cg fail',(g('gninfo')!=0).sum())
print('PCA<=1.0001 Jref',(P<=1.0001*g('Jref')).sum(),' M~0',(g('relM')<1e-8).sum())
print('Both<=.95PCA',(B<=.95*P).sum(),' <=.98 Right',(B<=.98*g('Right')).sum(),' <=.98 GN',(B<=.98*g('GN')).sum(),' <=.98 both rivals',(B<=.98*riv).sum())
for b in (5,14,30): print('Both<LB%d'%b,(B<g('LB%d'%b)).sum(),' Both<LBs%d'%b,(B<g('LBs%d'%b)).sum())
clear=(B<=.95*P)&(B<=.98*riv)&(B<g('LB14')); print('CLEAR',clear.sum(),' and beats scaled LB14',(clear&(B<g('LBs14'))).sum(),'scaled LB5',(clear&(B<g('LBs5'))).sum())
c=B<=.95*P; print('of the',c.sum(),'cases at least 5% below PCA: also 2% below Right',(c&(B<=.98*g('Right'))).sum(),' GN',(c&(B<=.98*g('GN'))).sum(),' both',(c&(B<=.98*riv)).sum(),' below LB14',(c&(B<g('LB14'))).sum())
q=g('LBs_n2both'); print('scaled LBFGS evals to match correction: median',np.median(q[q>0]),'p90',np.quantile(q[q>0],.9),'never',(q<0).sum())
o=np.argsort((B/riv)); cols=['s','PCA','Grad','Right','GN','Both','LB14','LBs5','LBs14','Jref','LBs_n2both']
print('best vs rivals'); [print(R[i][0],*(f"{R[i][1][c]:.4g}" for c in cols)) for i in o[:25]]
print('best vs PCA'); [print(R[i][0],*(f"{R[i][1][c]:.4g}" for c in cols)) for i in np.argsort(B/P)[:15]]
print('worst vs rivals'); [print(R[i][0],*(f"{R[i][1][c]:.4g}" for c in cols)) for i in o[-6:]]
