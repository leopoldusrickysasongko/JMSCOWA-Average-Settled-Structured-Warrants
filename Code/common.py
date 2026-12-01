"""Common, reproducible GBM average-settlement calculations for JMSCOWA revision.
All times measured in 250-trading-day model years. The baseline pricing convention
is payment at T_o, NOT actual contractual payment T_p=T_o+4/250.
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.special import ndtr, logsumexp

@dataclass(frozen=True)
class Parameters:
    S0: float = 10000.0
    K: float = 10628.325
    r: float = .025
    q: float = 0.0
    sigma: float = .24982
    To: float = .5
    dt: float = 1/250
    m: int = 5
    cr: float = 5.0
    @property
    def times(self):
        return self.To - np.arange(self.m-1, -1, -1) * self.dt
    @property
    def g(self):
        return self.r-self.q
    @property
    def disc(self):
        return np.exp(-self.r*self.To)/self.cr
    @property
    def parity(self):
        return self.disc * (self.moments()[0]-self.K)
    def moments(self):
        t = self.times
        forward = self.S0 * np.exp(self.g*t)
        m1=forward.mean()
        C=self.sigma**2 * np.minimum.outer(t,t)
        m2=np.einsum('i,ij,j->',forward,np.exp(C),forward) / self.m**2
        return float(m1),float(m2)
    def lognormal_fit(self):
        m1,m2=self.moments()
        v=np.log1p((m2-m1*m1)/(m1*m1))
        mu=np.log(m1)-v/2
        return mu,v

def lognormal_warrant_price(mu,v,K,discount):
    if v < 1e-14:
        f=np.exp(mu)
        return np.array([discount*max(f-K,0.),discount*max(K-f,0.)])
    sd=np.sqrt(v)
    d2=(mu-np.log(K))/sd
    d1=d2+sd
    F=np.exp(mu+v/2)
    return discount*np.array([F*ndtr(d1)-K*ndtr(d2), K*ndtr(-d2)-F*ndtr(-d1)])

def momentmatched(p):
    return lognormal_warrant_price(*p.lognormal_fit(),p.K,p.disc)

def geometric_exact(p):
    t=p.times
    mu=np.log(p.S0)+(p.g-p.sigma**2/2)*t.mean()
    v=p.sigma**2*np.minimum.outer(t,t).mean()
    return lognormal_warrant_price(mu,v,p.K,p.disc)

def terminal_bs(p):
    mu=np.log(p.S0)+(p.g-p.sigma**2/2)*p.To
    v=p.sigma**2*p.To
    return lognormal_warrant_price(mu,v,p.K,p.disc)

def effective_time(p):
    """Stable log-sum-exp, with cancellation-safe small-v formula."""
    t=p.times
    a=np.exp(p.g*(t-t.max()))
    weights=a/a.sum()
    pair=np.outer(weights,weights)
    mins=np.minimum.outer(t,t)
    v=p.sigma**2
    if v < 1e-3:
        return np.log1p(np.sum(pair * np.expm1(v*mins)))/v
    return logsumexp(np.log(pair)+v*mins)/v

def weighted_min_time(p):
    t=p.times
    a=np.exp(p.g*(t-t.max())); weights=a/a.sum()
    return float(np.sum(np.outer(weights,weights)*np.minimum.outer(t,t)))

def kappa_scale(p):
    """kappa such that kappa*S(tau_eff) moment-matches mean of A."""
    m1=p.moments()[0];tau=effective_time(p)
    return m1/(p.S0*np.exp(p.g*tau))

def check(p=Parameters()):
    assert np.min(p.times)>0
    z=momentmatched(p)
    assert np.isclose(z[0]-z[1],p.parity,atol=1e-9)
    return True

if __name__ == '__main__':
    p=Parameters()
    print('times',p.times,'M1 M2',p.moments(), 'fit',p.lognormal_fit(),
          'effective time',effective_time(p),'kappa',kappa_scale(p),
          'matched',momentmatched(p),'geometric',geometric_exact(p),
          'terminal BS',terminal_bs(p),'parity',p.parity,
          'lag factor',np.exp(-p.r*4*p.dt))
    check()
