"""High-precision 12-decimal check for Appendix B bounds.
The stochastic one-parameter bound still uses SciPy scalar optimization;
all other bounds use mpmath arbitrary precision, including quadrature.
Run separately when the 12th decimal place matters.
"""
import mpmath as mp
from common import Parameters
from appendix_b import all_bounds


def precise(p=Parameters(),dps=35):
    mp.mp.dps=dps
    t=[mp.mpf(str(float(x))) for x in p.times];m=len(t)
    S,K,r,q,sigma,T,cr=[mp.mpf(str(x)) for x in [p.S0,p.K,p.r,p.q,p.sigma,p.To,p.cr]]
    v=sigma**2
    mu=[mp.log(S)+(r-q-v/2)*x for x in t]
    C=[[v*min(a,b) for b in t] for a in t]
    c=[sum(C[i])/m for i in range(m)]
    vy=sum(c)/m;my=sum(mu)/m;std=mp.sqrt(vy)
    gamma=[[C[i][j]-c[i]*c[j]/vy for j in range(m)] for i in range(m)]
    F=[S*mp.exp((r-q)*x) for x in t];M1=sum(F)/m
    D=mp.exp(-r*T)/cr
    parity=D*(M1-K)
    Phi=lambda z:mp.erfc(-z/mp.sqrt(2))/2
    def moments_at_z(z):
        mm=[mp.exp(mu[i]+c[i]*std*z/vy+gamma[i][i]/2) for i in range(m)]
        a=sum(mm)/m
        w=sum(mm[i]*mm[j]*mp.expm1(gamma[i][j]) for i in range(m) for j in range(m))/m**2
        return a,w
    zr=mp.findroot(lambda z:moments_at_z(z)[0]-K,(mp.mpf('0'),mp.mpf('2')))
    yr=my+std*zr
    trunc=lambda y:D*(sum(F[i]*Phi((my+c[i]-y)/std) for i in range(m))/m-K*Phi((my-y)/std))
    GC=trunc(yr)
    b=sum(F[i]*c[i] for i in range(m))/(m*vy)
    yfa=my+(K-M1)/b
    FA=trunc(yfa)
    Vorst=D*(mp.exp(my+vy/2)*Phi((my+vy-mp.log(K))/std)-K*Phi((my-mp.log(K))/std))
    normpdf=lambda z:mp.exp(-z*z/2)/mp.sqrt(2*mp.pi)
    def integrand(z):
        a,w=moments_at_z(z);x=a-K
        return (x+mp.sqrt(x*x+w))*normpdf(z)/2
    CS=D*mp.quad(integrand,[-12,zr,12],error=False)
    # Deterministic NS: common BS d2 from derivative/KKT.
    def alloc(z):return [S*mp.exp((r-q-v/2)*ti-sigma*mp.sqrt(ti)*z) for ti in t]
    zopt=mp.findroot(lambda z:sum(alloc(z))-m*K,(mp.mpf('0'),mp.mpf('1')))
    kk=alloc(zopt)
    NS=D*sum((F[i]*Phi(zopt+sigma*mp.sqrt(t[i]))-kk[i]*Phi(zopt)) for i in range(m))/m
    result={'First-order Gaussian-conditioning lower':FA,
            'Vorst geometric-payoff lower':Vorst,
            'Geometric-conditioning Jensen lower':GC,
            'Conditional Cauchy-Schwarz upper':CS,
            'Nielsen-Sandmann deterministic-strike upper':NS}
    approx=all_bounds(p)['bounds']
    result['Stochastic-strike feasible upper']=mp.mpf(str(approx['Stochastic-strike feasible upper']['call']))
    return {'call_put':{name:{'call':mp.nstr(value,35),'put':mp.nstr(value-parity,35)} for name,value in result.items()},
            'parity':mp.nstr(parity,35),'GC_threshold':mp.nstr(yr,20),
            'NS_allocation':[mp.nstr(x,25) for x in kk]}

if __name__=='__main__':
    ans=precise()
    for k,val in ans['call_put'].items():
        print(k,val['call'],';',val['put'])
