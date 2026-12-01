"""Reproducible control-variate Monte Carlo, baseline and two sensitivity grids.
Baseline: seed 20261017, 10,000 independent pilot + 1,000,000 main paths.
Sensitivity grids: seed 20261018 and COMMON normal variates across scenarios.
Parameter changes preserve 5 fixings at T_o-(4,3,2,1,0)/250.

Requires numpy, scipy, matplotlib. Run with --main 1000000 (default), or --main 50000
for a quick diagnostic. Quick-test results must not be reported as manuscript values.
"""
import argparse, csv, json
from pathlib import Path
from dataclasses import replace
import numpy as np
from common import Parameters, momentmatched, geometric_exact

PILOT_DEFAULT=10_000
MAIN_DEFAULT=1_000_000
VOLATILITIES=[.01,.05,.10,.25,.50]
STRIKE_MULT=[.50,.75,1.00,1.25,1.50]
HORIZONS=[.25,.50,1.00,1.50,2.00]


def arithmetic_geometric_paths(p,Z):
    t=p.times
    # Exact GBM transitions; Brownian times t0=0, t1,...tm.
    dt=np.diff(np.r_[0.,t])
    assert np.min(dt)>0
    W=np.cumsum(Z*np.sqrt(dt),axis=1)
    logS=np.log(p.S0)+(p.g-p.sigma**2/2)*t+p.sigma*W
    return np.exp(logS).mean(axis=1),np.exp(logS.mean(axis=1))


def control_variate_given_payoffs(p,A,G,pilot_n=10_000):
    """E[control] known exactly and pilot-sample b independent of main sample."""
    assert len(A)>pilot_n and len(G)==len(A)
    D=p.disc;K=p.K
    arith = D * np.column_stack((np.maximum(A-K,0),np.maximum(K-A,0)))
    geometric = D * np.column_stack((np.maximum(G-K,0),np.maximum(K-G,0)))
    control_exact=geometric_exact(p)
    bs=[]
    for i in range(2):
        y=arith[:pilot_n,i];x=geometric[:pilot_n,i]
        vx=np.var(x,ddof=1)
        bs.append(float(np.cov(y,x)[0,1]/vx) if vx>0 else 0.)
    bs=np.array(bs)
    main_y=arith[pilot_n:];main_x=geometric[pilot_n:]
    adj=main_y-bs*(main_x-control_exact)
    estimates=adj.mean(axis=0)
    ses=adj.std(axis=0,ddof=1)/np.sqrt(len(adj))
    se_unadjusted=main_y.std(axis=0,ddof=1)/np.sqrt(len(adj))
    # Difference-of-estimators SE uses covariance on matched pathwise observations.
    diff=adj[:,0]-adj[:,1]
    parity_se=diff.std(ddof=1)/np.sqrt(len(diff))
    mm=momentmatched(p)
    return {'matched_call':float(mm[0]),'matched_put':float(mm[1]),
            'mc_call':float(estimates[0]),'mc_put':float(estimates[1]),
            'se_call':float(ses[0]),'se_put':float(ses[1]),
            'raw_se_call':float(se_unadjusted[0]),'raw_se_put':float(se_unadjusted[1]),
            'error_call':float(mm[0]-estimates[0]),'error_put':float(mm[1]-estimates[1]),
            'b_call':float(bs[0]),'b_put':float(bs[1]),
            'mc_parity_difference':float(estimates[0]-estimates[1]),
            'mc_parity_residual':float(estimates[0]-estimates[1]-p.parity),
            'mc_parity_residual_se':float(parity_se),
            'parity':p.parity,'N_main':int(len(adj)),'N_pilot':int(pilot_n)}


def run_single(p,Z,pilot_n=10_000):
    A,G=arithmetic_geometric_paths(p,Z)
    return control_variate_given_payoffs(p,A,G,pilot_n)


def rows_as_csv(table,fields,path):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(table)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--main',type=int,default=MAIN_DEFAULT)
    parser.add_argument('--pilot',type=int,default=PILOT_DEFAULT)
    parser.add_argument('--out',type=Path,default=Path(__file__).parent/'outputs')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    n=args.main+args.pilot
    p=Parameters()
    rng=np.random.default_rng(20261017)
    Zbase=rng.standard_normal((n,p.m))
    print('Running baseline MC:',n,'paths, seed 20261017',flush=True)
    A,G=arithmetic_geometric_paths(p,Zbase)
    baseline=control_variate_given_payoffs(p,A,G,args.pilot)
    (args.out/'baseline_mc.json').write_text(json.dumps(baseline,indent=2))
    del Zbase,A,G
    print('Baseline MC:',baseline,flush=True)
    # Second seed shared across both grids. This matches historical script semantics.
    rng=np.random.default_rng(20261018)
    Z=rng.standard_normal((n,p.m))
    print('Running moneyness-volatility grid:',flush=True)
    records=[]
    for sigma in VOLATILITIES:
        ps=replace(p,sigma=sigma)
        A,G=arithmetic_geometric_paths(ps,Z)  # Reused across K rows.
        for multiple in STRIKE_MULT:
            par=replace(ps,K=p.K*multiple)
            result=control_variate_given_payoffs(par,A,G,args.pilot)
            data={'sigma':sigma,'K_multiplier':multiple,'K_over_S0':par.K/par.S0,**result}
            records.append(data)
        print('sigma',sigma,'finished',flush=True)
    rows_as_csv(records,list(records[0]),args.out/'grid_moneyness_volatility.csv')
    print('Running time-volatility grid:',flush=True)
    records=[]
    for sigma in VOLATILITIES:
        for To in HORIZONS:
            par=replace(p,sigma=sigma,To=To)
            res=run_single(par,Z,args.pilot)
            data={'sigma':sigma,'To':To,**res}
            records.append(data)
        print('sigma',sigma,'finished',flush=True)
    rows_as_csv(records,list(records[0]),args.out/'grid_time_volatility.csv')
    summary={}
    for name,rec in [('moneyness-volatility',list(csv.DictReader(open(args.out/'grid_moneyness_volatility.csv')))),
                     ('time-volatility',list(csv.DictReader(open(args.out/'grid_time_volatility.csv'))))]:
        summary[name]={}
        for payoff in ['call','put']:
            selected=max(rec,key=lambda x:abs(float(x[f'error_{payoff}'])))
            summary[name][payoff]={k:float(v) for k,v in selected.items() if k in
                ['sigma','K_multiplier','K_over_S0','To',f'matched_{payoff}',f'mc_{payoff}',f'se_{payoff}',f'error_{payoff}']}
    (args.out/'grid_maxima.json').write_text(json.dumps(summary,indent=2))
    print('GRID MAXIMA:',json.dumps(summary,indent=2),flush=True)

if __name__ == '__main__':main()
