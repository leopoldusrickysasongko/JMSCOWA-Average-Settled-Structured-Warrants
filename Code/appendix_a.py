"""Appendix A reproduction: Ju-style cumulant Taylor reconstruction & Curran.

Ju: uses exactly A.2.1--A.2.8 as *implemented in the appendix*, which may not
be algebraically identical to every formulation used by the original Ju paper.
Multiprecision for the baseline; Curran integrates over conditional lognormal Y.
"""
from itertools import product
from pathlib import Path
import mpmath as mp
from common import Parameters


def ju_sixth_order(p=Parameters(),dps=60):
    mp.mp.dps=dps
    t=[mp.mpf(str(float(x))) for x in p.times]
    S0,K,r,q,sig,T,cr=[mp.mpf(str(x)) for x in [p.S0,p.K,p.r,p.q,p.sigma,p.To,p.cr]]
    v=sig**2; m=p.m
    a=[S0*mp.exp((r-q)*ti)/m for ti in t]
    M1=sum(a)
    # For n=0,...,4, compute [v^k] log M_n(v) via Taylor of finite exponential mixtures.
    rows=[]
    prob=[ai/M1 for ai in a]
    for n in range(5):
        E=[mp.mpf(0)]*4
        for ids in product(range(m),repeat=n):
            weight=mp.fprod(prob[i] for i in ids)
            exponent=sum((min(t[ids[i]],t[ids[j]]) for i in range(n)
                          for j in range(i+1,n)),mp.mpf(0))
            for k in range(4): E[k]+=weight*exponent**k/mp.factorial(k)
        a1,a2,a3=E[1:]
        rows.append([n*mp.log(M1),a1,a2-a1*a1/2,a3-a1*a2+a1**3/3])
    # H_k(u) polynomial degree <= k+1, with H0(u)=u log M1.
    coeffs=[]
    for k in range(4):
        deg=1 if k==0 else k+1
        mat=mp.matrix([[mp.mpf(n)**j for j in range(deg+1)] for n in range(deg+1)])
        coeffs.append(list(mp.lu_solve(mat,mp.matrix([rows[n][k] for n in range(deg+1)]))))
    cumulants=[sum((mp.factorial(j)*coeffs[k][j]*v**k for k in range(4) if len(coeffs[k])>j),mp.mpf(0)) for j in range(1,5)]
    M2=sum((a[i]*a[j]*mp.exp(v*min(t[i],t[j])) for i in range(m) for j in range(m)),mp.mpf(0))
    vA=mp.log(M2/M1**2)
    muA=mp.log(M1)-vA/2
    # expansion of cumulants of the moment-matched normal through v^3
    vA6=sum((rows[2][k]-2*rows[1][k])*v**k for k in range(1,4))
    muA6=mp.log(M1)-vA6/2
    delta=[cumulants[0]-muA6,cumulants[1]-vA6,cumulants[2],cumulants[3]]
    y=mp.log(K);sd=mp.sqrt(vA)
    phi=lambda z:mp.erfc(-z/mp.sqrt(2))/2
    d1=(muA+vA-y)/sd;d2=(muA-y)/sd
    def pdens(j):
        z=(y-muA)/sd
        H=[mp.mpf(1),z,z*z-1,z**3-3*z][j]
        return (-1)**j*H*mp.exp(-z*z/2)/(mp.sqrt(2*mp.pi)*sd**(j+1))
    J=[M1*phi(d1)]
    for ell in range(1,4):J.append(-K*pdens(ell-1)-J[-1])
    correction=sum(((-1)**j*delta[j-1]*(-J[j-1])/mp.factorial(j) for j in range(1,5)),mp.mpf(0))
    call=mp.exp(-r*T)/cr*(M1*phi(d1)-K*phi(d2)+correction)
    parity=mp.exp(-r*T)/cr*(M1-K)
    return {'call':call,'put':call-parity,'parity':parity,'moment1':M1,'delta':delta,'vA':vA,'muA':muA}


def curran(p=Parameters(),dps=43):
    mp.mp.dps=dps
    m=p.m
    t=[mp.mpf(str(float(x))) for x in p.times]
    S,K,r,q,sig,T,cr=[mp.mpf(str(x)) for x in [p.S0,p.K,p.r,p.q,p.sigma,p.To,p.cr]]
    v=sig**2
    mu=[mp.log(S)+(r-q-v/2)*x for x in t]
    C=[[v*min(a,b) for b in t] for a in t]
    c=[sum(C[i][j] for j in range(m))/m for i in range(m)]
    g=[[C[i][j]-c[i]*c[j]/(sum(c)/m) for j in range(m)] for i in range(m)]
    my=sum(mu)/m;vy=sum(c)/m;sd=mp.sqrt(vy)
    F=[S*mp.exp((r-q)*x) for x in t]
    M1=sum(F)/m
    parity=mp.exp(-r*T)/cr*(M1-K)
    phi=lambda z:mp.erfc(-z/mp.sqrt(2))/2
    yk=mp.log(K); zk=(yk-my)/sd
    mi=[mp.exp(mu[i]+c[i]*(yk-my)/vy+g[i][i]/2) for i in range(m)]
    eps=sum(mi)/m-K
    veps=sum((mi[i]*mi[j]*mp.expm1(g[i][j]) for i in range(m) for j in range(m)),mp.mpf(0))/m**2
    if eps<=0:raise ArithmeticError('Curran residual mean must be positive.')
    omega2=mp.log1p(veps/eps**2);omega=mp.sqrt(omega2)
    beta=mp.log(eps)-omega2/2
    H=mp.exp(-r*T)/cr*(sum(F[i]*phi((my+c[i]-yk)/sd) for i in range(m))/m - K*phi((my-yk)/sd))
    def integrand(z):
        yz=my+sd*z; G=mp.exp(yz); strike=K-G
        if strike<=0:return mp.mpf(0)
        d2=(beta-mp.log(strike))/omega
        L=eps*phi(d2+omega)-strike*phi(d2)
        return L*mp.exp(-z*z/2)/mp.sqrt(2*mp.pi)
    # Conditional residual integral: split domain near Y=ln K for stable quadrature.
    zsplits=[mp.mpf(-12),zk-mp.mpf(1),zk-mp.mpf('.1'),zk]
    integral=mp.quad(integrand,zsplits,error=False)
    call=H+mp.exp(-r*T)/cr*integral
    return {'call':call,'put':call-parity,'parity':parity,'H':H,'residual':integral}

if __name__=='__main__':
    p=Parameters()
    a=ju_sixth_order(p);b=curran(p)
    for name,ob in [('Ju',a),('Curran',b)]:
        print(name,'Call',mp.nstr(ob['call'],26),'Put',mp.nstr(ob['put'],26))
