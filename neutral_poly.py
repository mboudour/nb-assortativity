"""Exact multi-step assortativity of the neutral (uncorrelated) model:
sigma^2 * r_t as a polynomial in m = E_q D, M2 = E_q D^2, mu_i = E_q D^{-i}."""
from fractions import Fraction
from collections import defaultdict
import numpy as np
from degmix import _enumerate_shapes, shape_expansion, newman_tree_kernel, centered_degree, corr_from_operator

NV = 12  # variables: 0=m, 1=M2, 2..=mu1..mu10
def var(i):
    e=[0]*NV; e[i]=1; return {tuple(e):Fraction(1)}
ONE = {tuple([0]*NV):Fraction(1)}
def add(a,b):
    r=defaultdict(Fraction); 
    for k,v in a.items(): r[k]+=v
    for k,v in b.items(): r[k]+=v
    return {k:v for k,v in r.items() if v!=0}
def mul(a,b):
    r=defaultdict(Fraction)
    for k1,v1 in a.items():
        for k2,v2 in b.items():
            r[tuple(x+y for x,y in zip(k1,k2))]+=v1*v2
    return {k:v for k,v in r.items() if v!=0}
def scal(c,a): return {k:c*v for k,v in a.items()}
# univariate polys in u as list of Fractions
def upoly_mul(p,q):
    r=[Fraction(0)]*(len(p)+len(q)-1)
    for i,a in enumerate(p):
        for j,b in enumerate(q): r[i+j]+=a*b
    return r
def Eq(p, power_d):
    tot={}
    for i,c in enumerate(p):
        if c==0: continue
        e=i-power_d
        if e>0: term=var(1+e)
        elif e==0: term=ONE
        elif e==-1: term=var(0)
        elif e==-2: term=var(1)
        tot=add(tot, scal(c,term))
    return tot
m=var(0)
def neutral_sigma2_rt(t):
    total={}
    for parent,factors,end in _enumerate_shapes(t):
        om=[]
        for v in range(len(parent)):
            p=[Fraction(1)]
            for fac in factors[v]:
                p=upoly_mul(p,[Fraction(0),Fraction(1)] if fac=='b' else [Fraction(1),Fraction(-fac[1])])
            om.append(p)
        prod=ONE
        for v in range(len(parent)):
            if v!=0 and v!=end: prod=mul(prod,Eq(om[v],0))
        if end==0:
            root=add(add(Eq(om[0],2), scal(-2,mul(m,Eq(om[0],1)))), mul(mul(m,m),Eq(om[0],0)))
            total=add(total,mul(root,prod))
        else:
            r1=add(Eq(om[0],1), scal(-1,mul(m,Eq(om[0],0))))
            r2=add(Eq(om[end],1), scal(-1,mul(m,Eq(om[end],0))))
            total=add(total,mul(mul(r1,r2),prod))
    return total
names=['m','M2']+['mu%d'%i for i in range(1,NV-1)]
def show(p):
    terms=[]
    for k,v in sorted(p.items(), key=lambda kv:(-sum(kv[0]),kv[0])):
        mon='*'.join(f"{names[i]}^{e}" if e>1 else names[i] for i,e in enumerate(k) if e)
        terms.append(f"{v}*{mon}" if mon else f"{v}")
    return ' + '.join(terms)
def evalp(p,vals):
    return float(sum(float(c)*np.prod([vals[i]**e for i,e in enumerate(k)]) for k,c in p.items()))
if __name__=="__main__":
    degrees=[1,2,3,4,6]; p=np.array([.2,.3,.2,.2,.1]); d=np.array(degrees,float)
    q=d*p/(d*p).sum(); q,K=newman_tree_kernel(degrees,np.outer(q,q)); mm,g,ss=centered_degree(d,q)
    vals=[mm, ss+mm**2]+[float(np.sum(q*d**(-i))) for i in range(1,NV-1)]
    for t in range(1,7):
        P=neutral_sigma2_rt(t)
        print(f"t={t}: sigma^2 r_t =", show(P))
        print("   check:", evalp(P,vals)/ss, corr_from_operator(shape_expansion(degrees,q,K,t),g,q,ss))
