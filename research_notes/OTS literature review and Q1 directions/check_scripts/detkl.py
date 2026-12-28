import math
from math import comb, log
def kl_point_vs_uniform(M, pd, pf):
    # KL(W_c || uW): ratio log r(D_c) - log((k r_d + (M-k) r_u)/M), k=|D|
    rd, ru = (pd/pf if pf>0 else float('inf')), (1-pd)/(1-pf)
    tot=0.0
    for dc,pdc in ((1,pd),(0,1-pd)):
        if pdc==0: continue
        for j in range(M):  # j = number of other detections
            pj = comb(M-1,j)*pf**j*(1-pf)**(M-1-j)
            if pj==0: continue
            k = dc + j
            if pf==0:
                # erasure: uW(D)/W0 ill-defined; compute directly
                # D empty: W_c = 1-pd, uW = 1-pd -> ratio 1; D={c}: W_c=pd, uW=pd/M
                val = 0.0 if dc==0 else log(M)
            else:
                num = rd if dc==1 else ru
                den = (k*rd + (M-k)*ru)/M
                val = log(num/den)
            tot += pdc*pj*val
    return tot
def klb(a,b):
    f=lambda x,y: 0 if x==0 else x*log(x/y)
    return f(a,b)+f(1-a,1-b)
print("M pd pf | KL(W_c||uW) | (pd-pf)logM | kl(pd||pf) | ratio_vs_Dobrushin")
for M in (16,64,256):
    for pd in (0.5,0.9):
        for pf in (0.0,0.01,0.05,0.1):
            k = kl_point_vs_uniform(M,pd,pf)
            dob=(pd-pf)*log(M)
            print(M,pd,pf,"|",round(k,3),"|",round(dob,3),"|",(round(klb(pd,pf),3) if pf>0 else 'inf'),"|",round(dob/k,2))
