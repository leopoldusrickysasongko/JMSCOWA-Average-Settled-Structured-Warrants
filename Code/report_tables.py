"""Generate analytical Tables 1--3, 5--6, Appendix A.1/B.1 from formulas.
Run Monte Carlo first (monte_carlo.py). This program uses its baseline_mc.json.
Run with: python report_tables.py --out outputs
"""
import argparse,json,csv
from pathlib import Path
from dataclasses import replace
import mpmath as mp
import numpy as np
from common import (Parameters,momentmatched,geometric_exact,terminal_bs,
                    effective_time, weighted_min_time, kappa_scale)
from appendix_a import ju_sixth_order,curran
from appendix_b_precise import precise


def write_csv(file,header,rows):
    with open(file,'w',newline='') as f:
        wr=csv.writer(f);wr.writerow(header);wr.writerows(rows)


def report(out):
    out.mkdir(parents=True,exist_ok=True)
    p=Parameters();t=p.times;D=p.disc
    mm=momentmatched(p);geo=geometric_exact(p);BS=terminal_bs(p)
    m1,m2=p.moments();var=m2-m1**2;mu,v=p.lognormal_fit()
    sigma_S=np.sqrt(p.S0**2*np.exp(2*p.g*p.To)*np.expm1(p.sigma**2*p.To))
    varS=sigma_S**2
    table1=[('Underlying price S0',p.S0),('Strike K',p.K),('r',p.r),('q',p.q),('sigma',p.sigma),
            ('m',p.m),('delta t',p.dt),('conversion ratio',p.cr),('To',p.To),
            ('Te',p.To+p.dt),('Tp',p.To+4*p.dt)]
    write_csv(out/'Table_1_parameters.csv',['Parameter','Value'],table1)
    table2=[('M1,5',m1),('M2,5',m2),('Var(A5)',var),('Meanlog',mu),('Varlog',v),
            ('SDlog',np.sqrt(v)),('tau_eff (years)',effective_time(p)),('kappa',kappa_scale(p))]
    write_csv(out/'Table_2_moments.csv',['Quantity','Value'],table2)
    baseline_fn=out/'baseline_mc.json'
    MC=json.loads(baseline_fn.read_text()) if baseline_fn.exists() else None
    print('Computing Ju (multiprecision)...',flush=True)
    ju=ju_sixth_order(p)
    print('Computing Curran (multiprecision quadrature)...',flush=True)
    cur=curran(p,dps=24)
    print('Computing Appendix B bounds (multiprecision quadrature)...',flush=True)
    bounds=precise(p,dps=35)['call_put']
    appendix_A=[('Ju sixth-order expansion',str(ju['call']),str(ju['put'])),
                ('Curran sophisticated approximation',str(cur['call']),str(cur['put']))]
    write_csv(out/'Table_A1_benchmarks_precise.csv',['Method','Call','Put'],appendix_A)
    order=['First-order Gaussian-conditioning lower','Vorst geometric-payoff lower',
           'Geometric-conditioning Jensen lower','Conditional Cauchy-Schwarz upper',
           'Stochastic-strike feasible upper','Nielsen-Sandmann deterministic-strike upper']
    appendix_B=[(name,bounds[name]['call'],bounds[name]['put']) for name in order]
    write_csv(out/'Table_B1_bounds_precise.csv',['Bound','Call','Put'],appendix_B)
    p_old_call=98.2946
    table3=[('Sasongko et al. [10] MC (Put is parity-inferred, not independent)',p_old_call,''),
            ('Moment-matched lognormal',mm[0],mm[1]),
            ('Ju sixth-order expansion',float(ju['call']),float(ju['put'])),
            ('Curran sophisticated approximation',float(cur['call']),float(cur['put']))]
    if MC:table3.append(('Control-variate MC',MC['mc_call'],MC['mc_put']))
    table3.append(('Terminal-price BS (different payoff)', BS[0], BS[1]))
    for name in order:
        table3.append((name,float(bounds[name]['call']),float(bounds[name]['put'])))
    write_csv(out/'Table_3_baseline.csv',['Method','Call','Put'],table3)
    pzero=replace(p,q=p.r)
    small=[.5,.1,.05,.01,.005,.001]
    large=[5,10,25,50,100,250]
    # Independent high-precision, exact finite m=5 formula, avoids sigma^2 ->0 cancellation.
    mp.mp.dps=55
    mt=[mp.mpf(str(float(x))) for x in pzero.times]
    matrix=[min(a,b) for a in mt for b in mt]
    def effective_mp(sigma):
        vv=mp.mpf(str(sigma))**2
        return mp.log(sum((mp.exp(vv*x) for x in matrix),mp.mpf(0))/25)/vv
    table5=[];table6=[]
    for s in small:
        tau=effective_mp(s)
        table5.append((s,mp.nstr(tau,32),mp.nstr(tau-mp.mpf('.4888'),24)))
    for s in large:
        tau=effective_mp(s)
        table6.append((s,mp.nstr(tau,32),mp.nstr(mp.mpf('.5')-tau,24)))
    write_csv(out/'Table_5_small_volatility.csv',['sigma','tau_eff','tau_eff - 0.4888'],table5)
    write_csv(out/'Table_6_large_volatility.csv',['sigma','tau_eff','0.5 - tau_eff'],table6)
    L=float(bounds['Geometric-conditioning Jensen lower']['call'])
    U=float(bounds['Conditional Cauchy-Schwarz upper']['call'])
    summary={'model_parameters':dict(S0=p.S0,K=p.K,r=p.r,q=p.q,sigma=p.sigma,To=p.To,dt=p.dt,m=p.m,cr=p.cr),
             'moments':dict(M1=m1,M2=m2,var_A=var,sd_A=np.sqrt(var),mu=mu,v=v,sdlog=np.sqrt(v),
                            tau_eff=effective_time(p),lower_effective_time=weighted_min_time(p),kappa=kappa_scale(p),
                            terminal_var=varS,terminal_sd=sigma_S),
             'baseline':dict(matched_call=float(mm[0]),matched_put=float(mm[1]),
                             Ju_call=str(ju['call']),Ju_put=str(ju['put']),
                             Curran_call=str(cur['call']),Curran_put=str(cur['put']),
                             geometric_call=float(geo[0]),geometric_put=float(geo[1]),
                             Black_Scholes_call=float(BS[0]),Black_Scholes_put=float(BS[1]),
                             call_gap_BS=float(BS[0]-mm[0]),call_gap_pct=100*float((BS[0]-mm[0])/BS[0]),
                             parity=p.parity,lower_best=L,upper_best=U,
                             interval_width=U-L,
                             certified_max_abs_error=max(mm[0]-L,U-mm[0]),
                             lag_factor=float(np.exp(-p.r*4*p.dt))),
             'monte_carlo':MC}
    (out/'summary_all.json').write_text(json.dumps(summary,indent=2))
    print('Summary:',json.dumps(summary,indent=2),flush=True)
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=Path(__file__).parent/'outputs')
    args=parser.parse_args();report(args.out)
