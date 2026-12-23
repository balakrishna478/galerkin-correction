import sys, numpy as np, mpmath as mp, matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt, json, core, rates as r, problems as pb
from pair import prob
mpl.rcParams.update({'font.size':8,'font.family':'STIXGeneral','mathtext.fontset':'stix','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'pdf.fonttype':42,'xtick.major.width':.6,'ytick.major.width':.6,'lines.linewidth':1.4})
C=['#257de0','#f47230','#008a17','#6a4ce2']; ink='#222222'
A=mp.eye(3)-mp.matrix([[0,1,0],[0,0,1],[1,0,0]])/2; U=mp.matrix([1,0,0]);N=mp.matrix([[0,0],[1,0],[0,1]])
S=[2.**j for j in range(2,21,2)]; cur={k:[] for k in('0','g','1','2')}
for s in S:
    V=mp.diag([mp.sqrt(s),1,1]);G,L=r.model(A,V,U,N);X=mp.matrix(2,1);its=[r.loss(U,A,V)];M=N.T*r.hgrad(U,A,V)
    f=lambda t:r.loss(U-N*M*(t/mp.mpf(s)),A,V); a,b=mp.mpf(0),mp.mpf(3); ph=(mp.sqrt(5)-1)/2
    for _ in range(50):
        c,d=b-ph*(b-a),a+ph*(b-a)
        if f(c)<f(d): b=d
        else: a=c
    for j in range(60): X=r.step(X,A,V,U,N,G,L);its.append(r.loss(U+N*X,A,V))
    J=its[-1]
    for k,v in(('0',its[0]),('g',f(a)),('1',its[1]),('2',its[2])): cur[k].append(float(v-J))
print('cycle limits: PCA*s',cur['0'][-1]*S[-1],9/320,'grad*s',cur['g'][-1]*S[-1],1/2880,'one*s^3',cur['1'][-1]*S[-1]**3,1633321/51200000,'two*s^5',cur['2'][-1]*S[-1]**5)
def fig1(w,h,name):
    fig,ax=plt.subplots(1,2,figsize=(w,h),constrained_layout=True)
    for k,c,l,m in(('0',C[0],'uncorrected','o'),('g',C[1],'best gradient step','s'),('1',C[2],'one correction','^'),('2',C[3],'two corrections','D')): ax[0].loglog(S,cur[k],color=c,marker=m,ms=3,label=l)
    ax[0].set_ylim(1e-46 if w>4 else 1e-56,10);ax[0].set_yticks([1,1e-10,1e-20,1e-30]);ax[0].set_xlabel(r'cutoff ratio $s$');ax[0].set_ylabel('excess loss');ax[0].legend(frameon=False,fontsize=7,loc='lower left',handlelength=1.8,borderaxespad=0,labelspacing=.25);ax[0].set_title('(a) three-state cycle',fontsize=8)
    Z=json.load(open('results/fignoise.json'));dv=[z[0] for z in Z]
    ax[1].loglog(dv,[z[2] for z in Z],color=C[1],marker='s',ms=3,label='perturbed coefficients');ax[1].loglog(dv,[z[1] for z in Z],color=C[0],marker='o',ms=3,label='exact coefficients')
    ax[1].set_xlabel(r'input error $\delta_A=\delta_V$');ax[1].legend(frameon=False,fontsize=7,loc='upper left',handlelength=1.8,borderaxespad=0,labelspacing=.25);ax[1].set_title(r'(b) perturbed inputs, $s=10^4$',fontsize=8);ax[1].set_ylim(1e-14,1e3)
    fig.savefig(name+'.pdf');fig.savefig(name+'.png',dpi=130);plt.close(fig)
fig1(5.0,1.55,'Figure_1');fig1(3.45,2.15,'Figure_1_narrow')
A,V,(Q,Vt)=prob(1000);st=core.pca(V,4);d=core.directions(A,st,4);n=200
pi=pb.stationary(pb.cycle(n,.95,.005)[0]); u=Q@st['U'][:,3]/np.sqrt(pi);w=Q@st['N'][:,0]/np.sqrt(pi); tau=d['T'][3,0]
if tau<0: w=-w;tau=-tau
print('tau',tau)
fig,ax=plt.subplots(1,2,figsize=(3.45,1.75),constrained_layout=True,gridspec_kw=dict(width_ratios=[1,1.25]))
ax[0].plot(u,color=C[0],label='kept (4th)');ax[0].plot(w,color=C[1],ls='--',label='dropped (5th)');ax[0].axhline(0,color='#bbbbbb',lw=.5,zorder=0);ax[0].set_xlabel('age');ax[0].set_ylabel('feature value')
lo,hi=min(u.min(),w.min()),max(u.max(),w.max());ax[0].set_ylim(lo-.2,hi+1.5);ax[0].legend(frameon=False,fontsize=6.5,loc='upper left',borderaxespad=0,labelspacing=.2,handlelength=1.6);ax[0].set_title('(a) a split pair',fontsize=8)
a=ax[1];a.set_aspect('equal');ar=lambda p,q,c:a.annotate('',q,p,arrowprops=dict(arrowstyle='-|>',color=c,lw=1.5,shrinkA=0,shrinkB=0,mutation_scale=8))
a.plot([-.3,tau+.35],[0,0],color='#bbbbbb',lw=.7,zorder=0);ar((0,0),(0,1),C[1]);ar((0,0),(tau,0),C[0]);a.plot([tau,0],[0,1],color=ink,lw=1,ls=':')
a.text(-.08,.6,'dropped\nsignal: 1',ha='right',va='center',fontsize=6.5);a.text(tau/2,-.1,f'TD predicts {tau:.2f}\nalong kept feature',ha='center',va='top',fontsize=6.5);a.text(tau*.52,.57,f'error {np.hypot(1,tau):.2f}',fontsize=6.5)
a.set_xlim(-1.0,tau+.4);a.set_ylim(-.75,1.25);a.axis('off');a.set_title('(b) leakage',fontsize=8)
fig.savefig('Figure_2.pdf');fig.savefig('Figure_2.png',dpi=200)
