"""Exact fixed-policy problems. Each returns (P dense, coords in [0,1]^dim)."""
import numpy as np
def _norm(P): return P/P.sum(1,keepdims=True)
def grid(m,probs,reset=0.,walls=None,start=0):
    """probs right,left,down,up,stay"""
    n=m*m; P=np.zeros((n,n)); mv=[(0,1),(0,-1),(1,0),(-1,0),(0,0)]
    W=np.zeros((m,m),bool) if walls is None else walls
    for r in range(m):
        for c in range(m):
            for p,(a,b) in zip(probs,mv):
                x,y=r+a,c+b
                if not(0<=x<m and 0<=y<m) or W[x,y]: x,y=r,c
                P[r*m+c,x*m+y]+=p
    keep=np.flatnonzero(~W.ravel()); P=P[np.ix_(keep,keep)]
    P*=1-reset; P[:,start]+=reset
    xy=np.stack(np.divmod(keep,m),1)/(m-1)
    return P,xy
def torus(m,probs,reset=0.):
    n=m*m; P=np.zeros((n,n)); mv=[(0,1),(0,-1),(1,0),(-1,0),(0,0)]
    # position-dependent drift: breaks translation symmetry
    for r in range(m):
        for c in range(m):
            w=.5+.5*np.sin(2*np.pi*r/m); q=np.array(probs,float); q[0]*=.2+1.6*w; q[1]*=1.8-1.6*w; q/=q.sum()
            for p,(a,b) in zip(q,mv): P[r*m+c,((r+a)%m)*m+(c+b)%m]+=p
    P=P*(1-reset)+reset/n
    return P,np.stack(np.divmod(np.arange(n),m),1)/m
def fourrooms(m,eps,reset=.02):
    """goal-directed eps-greedy policy (BFS shortest path) to bottom-right, then restart uniformly"""
    W=np.zeros((m,m),bool); h=m//2; W[h,:]=W[:,h]=True
    for a,b in ((h,m//4),(h,3*m//4+1),(m//4,h),(3*m//4,h)): W[a,b]=False
    idx=-np.ones((m,m),int); keep=np.argwhere(~W); idx[tuple(keep.T)]=np.arange(len(keep)); n=len(keep)
    mv=[(0,1),(0,-1),(1,0),(-1,0)]
    nb=np.array([[idx[r+a,c+b] if 0<=r+a<m and 0<=c+b<m and idx[r+a,c+b]>=0 else idx[r,c] for a,b in mv] for r,c in keep])
    dist=np.full(n,10**6); g=n-1; dist[g]=0
    for _ in range(n): dist=np.minimum(dist,dist[nb].min(1)+1)
    P=np.zeros((n,n))
    for i in range(n):
        for j in nb[i]: P[i,j]+=eps/4
        P[i,nb[i][np.argmin(dist[nb[i]])]]+=1-eps
    P[g]=1/n; P=P*(1-reset)+reset/n
    return P,keep/(m-1)
def _interp(n1,n2,x,y):
    """bilinear weights of points onto n1 x n2 grid in [0,1]^2"""
    x=np.clip(x,0,1)*(n1-1); y=np.clip(y,0,1)*(n2-1); i=np.minimum(x.astype(int),n1-2); j=np.minimum(y.astype(int),n2-2)
    a,b=x-i,y-j
    return [(i*n2+j,(1-a)*(1-b)),((i+1)*n2+j,a*(1-b)),(i*n2+j+1,(1-a)*b),((i+1)*n2+j+1,a*b)]
def mountaincar(m,eps=.1,substeps=4,reset=0.):
    """energy-pumping policy with prob 1-eps, random action otherwise; goal restarts in the valley"""
    n=m*m; g=np.stack(np.divmod(np.arange(n),m),1)/(m-1); P=np.zeros((n,n))
    p0=g[:,0]*1.8-1.2; v0=g[:,1]*.14-.07; pol=np.where(v0>=0,1,-1)
    for a in (-1,0,1):
        w=eps/3+(1-eps)*(pol==a); p,v=p0.copy(),v0.copy()
        for _ in range(substeps):
            v=np.clip(v+.001*a-.0025*np.cos(3*p),-.07,.07); p=np.clip(p+v,-1.2,.6); v=np.where((p<=-1.2)&(v<0),0,v)
        done=p>=.5
        p=np.where(done,-.5,p); v=np.where(done,0,v)
        for j,q in _interp(m,m,(p+1.2)/1.8,(v+.07)/.14): np.add.at(P,(np.arange(n),j),w*q)
    P=_norm(P); P=P*(1-reset)+reset/n
    return P,g
def pendulum(m,torque=.6,noise=.3,damp=.1,dt=.15):
    """damped driven pendulum, Gaussian torque noise by quadrature; angle periodic"""
    n=m*m; i,j=np.divmod(np.arange(n),m); th=2*np.pi*i/m; om=-6+12*j/(m-1); P=np.zeros((n,n))
    z,wz=np.polynomial.hermite_e.hermegauss(7); wz=wz/wz.sum()
    for zz,q in zip(z,wz):
        o=np.clip(om+dt*(-9.8*.5*np.sin(th)-damp*om+torque)+noise*zz,-6,6); t=(th+dt*o)%(2*np.pi)
        x=t/(2*np.pi)*m; a0=x.astype(int); fa=x-a0; y=(o+6)/12*(m-1); b0=np.minimum(y.astype(int),m-2); fb=y-b0
        for da,wa in((0,1-fa),(1,fa)):
            for db,wb in((0,1-fb),(1,fb)): np.add.at(P,(np.arange(n),((a0+da)%m)*m+b0+db),q*wa*wb)
    return _norm(P),np.stack([i/m,j/(m-1)],1)
def cycle(n,adv=.9,reset=0.):
    P=np.zeros((n,n)); i=np.arange(n); P[i,(i+1)%n]+=adv; P[i,i]+=1-adv
    P=P*(1-reset); P[:,0]+=reset
    return P,(i/n)[:,None]
def riverswim(n,right=.35):
    P=np.zeros((n,n))
    for i in range(n): P[i,min(i+1,n-1)]+=right; P[i,max(i-1,0)]+=.05; P[i,i]+=1-right-.05
    P=.97*P; P[:,0]+=.03
    return P,(np.arange(n)/(n-1))[:,None]
def queue(m,lam=.3,mu=(.32,.36)):
    """tandem queue, capacities m-1"""
    n=m*m; P=np.zeros((n,n))
    for a in range(m):
        for b in range(m):
            i=a*m+b; s=0
            for p,t in((lam,(min(a+1,m-1),b)),(mu[0],(a-1,b+1) if a>0 and b<m-1 else (a,b)),(mu[1],(a,max(b-1,0)))): P[i,t[0]*m+t[1]]+=p; s+=p
            P[i,i]+=1-s
    return P,np.stack(np.divmod(np.arange(n),m),1)/(m-1)
def webgraph(n,seed,deg=5):
    r=np.random.default_rng(seed); P=np.zeros((n,n)); ind=np.ones(n)
    for i in range(n):
        t=r.choice(n,deg,replace=False,p=ind/ind.sum()); P[i,t]=1/deg; ind[t]+=1
    return .85*P+.15/n,r.random((n,1))

def stationary(P):
    n=len(P); M=P.T-np.eye(n); M[-1]=1; b=np.zeros(n); b[-1]=1
    p=np.linalg.solve(M,b); assert p.min()>-1e-12; return np.maximum(p,0)
def tasks(kind,x,pi,seed):
    n=len(x); r=np.random.default_rng(seed)
    if kind=='id': return np.eye(n)
    if kind=='goals': R=np.zeros((n,20)); R[r.choice(n,20,replace=False),np.arange(20)]=1; return R*np.sqrt(n)
    if kind=='bumps':
        c=x[r.choice(n,30)]; return np.exp(-((x[:,None]-c[None])**2).sum(-1)/(2*.12**2))
    if kind=='wbumps': return tasks('bumps',x,pi,seed)*np.exp(r.normal(size=30))
def features(kind,x):
    if kind is None: return None
    if kind=='rbf':
        g=np.linspace(0,1,7) if x.shape[1]==2 else np.linspace(0,1,25)
        c=np.stack(np.meshgrid(*[g]*x.shape[1],indexing='ij'),-1).reshape(-1,x.shape[1]); w=1.0*(g[1]-g[0])
        return np.c_[np.ones(len(x)),np.exp(-((x[:,None]-c[None])**2).sum(-1)/(2*w*w))]
    if kind=='fourier':
        q=np.arange(6) if x.shape[1]==2 else np.arange(20)
        c=np.stack(np.meshgrid(*[q]*x.shape[1],indexing='ij'),-1).reshape(-1,x.shape[1]); return np.cos(np.pi*x@c.T)
def build(P,x,g,task,feat,seed=0):
    """Exact population (A,V). Tabular: whitened. Features: compressed LSTD operator in the whitened feature basis.
    Also returns lift info so true (not only fitted) error can be scored."""
    pi=stationary(P); ok=pi>1e-10*pi.max()
    if not ok.all(): P=_norm(P[np.ix_(ok,ok)]); x=x[ok]; pi=stationary(P)
    n=len(P); d=np.sqrt(pi); R=tasks(task,x,pi,seed); Vt=d[:,None]*np.linalg.solve(np.eye(n)-g*P,R)
    A=np.eye(n)-g*(d[:,None]*P/d)
    if feat is None: return A,Vt,None
    Q,sv,_=np.linalg.svd(d[:,None]*features(feat,x),full_matrices=False); Q=Q[:,sv>1e-6*sv[0]]
    Af=Q.T@A@Q; Vf=np.linalg.solve(Af,Q.T@(d[:,None]*R))
    return Af,Vf,(Q,Vt)
