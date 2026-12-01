"""Six baseline analytic lower/upper bounds from Appendix B.

All computations condition on Y=log geometric average under risk-neutral GBM.
Stochastic-strike row is a FEASIBLE 1D optimized upper bound; it is not the
unrestricted infimum over admissible affine strike coefficients.
"""
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.stats import norm
from scipy.optimize import brentq, minimize_scalar
from scipy.integrate import quad
from common import Parameters


def all_bounds(p=Parameters(), atol=1e-9):
    t=p.times;m=p.m
    mu=np.log(p.S0)+(p.g-p.sigma**2/2)*t
    C=p.sigma**2*np.minimum.outer(t,t)
    covY=C.mean(axis=1)
    vy=C.mean();my=mu.mean();std=np.sqrt(vy)
    gamma=C-np.outer(covY,covY)/vy
    gammaii=np.diag(gamma)
    F=p.S0*np.exp(p.g*t);M1=F.mean()
    K=p.K;D=p.disc
    def cm(y):
        return np.exp(mu+covY*(y-my)/vy+gammaii/2)
    def av(y):return np.mean(cm(y))
    def condvar(y):
        MM=cm(y)
        return np.dot(MM,np.expm1(gamma)@MM)/m**2
    def analytic_truncated(threshold):
        return D*(np.mean(F*ndtr((my+covY-threshold)/std))-K*ndtr((my-threshold)/std))
    yj=brentq(lambda y:av(y)-K,my-5*std,my+8*std,xtol=1e-14)
    jensen=analytic_truncated(yj)
    b=np.mean(F*covY)/vy
    yfa=my+(K-M1)/b
    first_order=analytic_truncated(yfa)
    vorst=D*(np.exp(my+vy/2)*ndtr((my+vy-np.log(K))/std)-K*ndtr((my-np.log(K))/std))
    def gaussian_phi(z):return np.exp(-z*z/2)/np.sqrt(2*np.pi)
    def cs_integrand(z):
        y=my+std*z
        x=av(y)-K
        var=condvar(y)
        return .5*(x+np.hypot(x,np.sqrt(max(0,var))))*gaussian_phi(z)
    cs=D*quad(cs_integrand,-12,12,points=[(yj-my)/std],epsabs=atol,epsrel=3e-12,limit=1000)[0]
    # Deterministic strike allocation: strict convexity / equal BS digital delta implies all d2_i=z.
    def Kdet(z):return p.S0*np.exp((p.g-p.sigma**2/2)*t-p.sigma*np.sqrt(t)*z)
    zopt=brentq(lambda z:np.sum(Kdet(z))-m*K,-10,10,xtol=1e-14)
    ks=Kdet(zopt)
    def BS_call_fixing(i,ki):
        sd=p.sigma*np.sqrt(t[i]); d2=(np.log(p.S0/ki)+(p.g-p.sigma**2/2)*t[i])/sd
        return F[i]*ndtr(d2+sd)-ki*ndtr(d2)
    ns=D*np.mean([BS_call_fixing(i,ks[i]) for i in range(m)])
    # Feasible stochastic strike k_i(Y; lambda)=k_iNS + lambda * direction_i * (Y-muY)/sqrt(vY).
    # Each vector sums to 5K; negative strikes are allowed and treated by exact expectation.
    direction=(covY-covY.mean())/covY.std()
    sqrtgamma=np.sqrt(np.maximum(gammaii,0))
    def strike_call_expectations(yy,kk):
        mm=cm(yy)
        vals=[]
        for i in range(m):
            if kk[i]<=0:vals.append(mm[i]-kk[i]);continue
            if sqrtgamma[i] <=1e-15:vals.append(max(mm[i]-kk[i],0));continue
            d2=(np.log(mm[i]/kk[i])-gammaii[i]/2)/sqrtgamma[i]
            vals.append(mm[i]*ndtr(d2+sqrtgamma[i])-kk[i]*ndtr(d2))
        return np.mean(vals)
    def stochastic(lam):
        def fn(z):
            yy=my+std*z;kk=ks+lam*direction*z
            return strike_call_expectations(yy,kk)*gaussian_phi(z)
        return D*quad(fn,-10,10,epsabs=atol,epsrel=2e-11,limit=800,points=[(yj-my)/std])[0]
    sol=minimize_scalar(stochastic,bounds=(-20,20),method='bounded',options={'xatol':1e-7})
    vals={'First-order Gaussian-conditioning lower':first_order,
          'Vorst geometric-payoff lower':vorst,
          'Geometric-conditioning Jensen lower':jensen,
          'Conditional Cauchy-Schwarz upper':cs,
          'Stochastic-strike feasible upper':sol.fun,
          'Nielsen-Sandmann deterministic-strike upper':ns}
    # Values ordered as they appear in Table B.1
    result={key:{'call':float(value),'put':float(value-p.parity)} for key,value in vals.items()}
    return {'bounds':result,'parameters':{'Y_threshold_Jensen':float(yj),'Y_threshold_FA':float(yfa),
                                        'Nielsen_Sandmann_strikes':ks.tolist(),
                                        'stochastic_lambda':float(sol.x),
                                        'stochastic_bounds':[-20,20]}}

if __name__ == '__main__':
    ans=all_bounds()
    for k,v in ans['bounds'].items():print(k, f"{v['call']:.12f}",f"{v['put']:.12f}")
    print(ans['parameters'])
