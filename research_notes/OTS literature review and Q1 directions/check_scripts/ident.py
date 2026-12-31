import numpy as np
from math import comb
class binom:
    @staticmethod
    def pmf(k,n,p):
        return np.array([comb(n,int(x))*p**int(x)*(1-p)**(n-int(x)) if 0<=x<=n else 0.0 for x in np.atleast_1d(k)])
def countdist(pd,pf,M):
    k=np.arange(M+1)
    return pd*np.r_[0,binom.pmf(k[:-1],M-1,pf)] + (1-pd)*binom.pmf(k,M-1,pf)
def roots(pd,pf,M):
    m=pd+(M-1)*pf; v=pd*(1-pd)+(M-1)*pf*(1-pf)
    # pd = m-(M-1)q ; (m-(M-1)q)(1-m+(M-1)q) + (M-1)q(1-q) = v
    n=M-1
    a=-(n*n)-n ; b= n*(2*m-1)+n ; c= m*(1-m)-v
    # expand: (m-nq)(1-m+nq) = m(1-m) + m n q - n q (1-m) - n^2 q^2 = m(1-m) + n q(2m-1) - n^2 q^2
    a=-(n*n)-n; b=n*(2*m-1)+n; c=m*(1-m)-v
    r=np.roots([a,b,c]); return [(m-n*q,q) for q in r if np.isreal(q)]
for M in (2,3,8,16):
    pd,pf=0.8,0.05
    sols=roots(pd,pf,M)
    print(M,[(round(float(np.real(a)),4),round(float(np.real(b)),4)) for a,b in sols])
    for a,b in sols:
        a=float(np.real(a)); b=float(np.real(b))
        if 0<=a<=1 and 0<=b<=1:
            print('   TV distance of count dists:', round(0.5*np.abs(countdist(pd,pf,M)-countdist(a,b,M)).sum(),5))
# Fisher info / CRLB for pd,pf from counts only, M=8, n=1000 slots
def fisher(pd,pf,M,eps=1e-5):
    p=countdist(pd,pf,M)
    dpd=(countdist(pd+eps,pf,M)-countdist(pd-eps,pf,M))/(2*eps)
    dpf=(countdist(pd,pf+eps,M)-countdist(pd,pf-eps,M))/(2*eps)
    J=np.array([[np.sum(dpd*dpd/p),np.sum(dpd*dpf/p)],[np.sum(dpf*dpd/p),np.sum(dpf*dpf/p)]])
    return J
for M in (3,8,32):
    J=fisher(0.8,0.05,M); C=np.linalg.inv(J)/1000
    # known-channel (generator identified): pd from 1000 Bernoulli, pf from 1000*(M-1)
    print(M,'counts-only SE pd,pf:',np.round(np.sqrt(np.diag(C)),4),' known-channel SE:',round(np.sqrt(0.8*0.2/1000),4),round(np.sqrt(0.05*0.95/(1000*(M-1))),5))
