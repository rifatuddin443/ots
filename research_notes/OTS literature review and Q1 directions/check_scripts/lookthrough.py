import numpy as np
rng=np.random.default_rng(0)
def sim(M=64,S=3,pd=0.9,pf=0.05,n=400000):
    m=M-S
    # e=0: true hop inside jammed set -> unjammed channels only false alarms
    k0=rng.binomial(m,pf,n)
    # e=1: true hop on an unjammed channel
    k1=rng.binomial(1,pd,n)+rng.binomial(m-1,pf,n)
    est=lambda k:(k-m*pf)/(pd-pf)
    e0,e1=est(k0),est(k1)
    V0=m*pf*(1-pf)/(pd-pf)**2
    chi2=(pd-pf)**2/(pf*(1-pf))/m
    # 'any detection outside S' estimator for comparison
    a=1-(1-pf)**m; b=1-(1-pd)*(1-pf)**(m-1)
    z0=((k0>0)-a)/(b-a); z1=((k1>0)-a)/(b-a)
    print(f"M={M} |S|={S} pd={pd} pf={pf}: linear mean e0={e0.mean():.3f} e1={e1.mean():.3f} var0={e0.var():.2f} HCR=1/chi2={1/chi2:.2f} formula={V0:.2f} | any-detection est var0={z0.var():.1f} mean1={z1.mean():.3f}")
for args in [(64,3,0.9,0.05),(16,3,0.9,0.05),(64,3,0.5,0.1),(16,2,0.7,0.01)]:
    sim(*args)
