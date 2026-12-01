"""Finish/re-run the second (Figure 3) 25-point grid without repeating the baseline + Figure 2.
Compatible with monte_carlo.py outputs and historical seed 20261018.
Uses algebraically identical Brownian increments, cached for each To.
"""
import argparse,csv,json
from pathlib import Path
from dataclasses import replace
import numpy as np
from monte_carlo import (Parameters, VOLATILITIES, HORIZONS,
                         control_variate_given_payoffs,rows_as_csv)


def run(main=1_000_000,pilot=10_000,out=Path('outputs')):
    out.mkdir(exist_ok=True,parents=True)
    p=Parameters();rng=np.random.default_rng(20261018)
    Z=rng.standard_normal((main+pilot,p.m))
    # W(t_i) = Z0*sqrt(t1)+sum_{j=2..i}Zj*sqrt(delta).
    residual=np.column_stack([np.zeros(len(Z)),np.cumsum(Z[:,1:]*np.sqrt(p.dt),axis=1)])
    records=[];cache=out/'_timegrid_partial.csv'
    # Preserve rows on interruption; to resume, deterministic Z is re-generated.
    if cache.exists():
        records=[dict(row) for row in csv.DictReader(open(cache))]
        records=[{key:(float(val) if key not in ('N_main','N_pilot') else int(float(val))) for key,val in r.items()} for r in records]
    completed={(r['sigma'],r['To']) for r in records}
    for To in HORIZONS:
        pars=replace(p,To=To)
        W=Z[:,[0]]*np.sqrt(pars.times[0])+residual
        for sigma in VOLATILITIES:
            if (sigma,To) in completed:continue
            par=replace(pars,sigma=sigma)
            logS=np.log(par.S0)+(par.g-sigma**2/2)*par.times+sigma*W
            A=np.exp(logS).mean(axis=1)
            G=np.exp(logS.mean(axis=1))
            data={'sigma':sigma,'To':To,**control_variate_given_payoffs(par,A,G,pilot)}
            records.append(data)
            rows_as_csv(records,list(records[0]),cache)
            print('completed',sigma,To,'mc call',data['mc_call'],'error',data['error_call'],flush=True)
    records.sort(key=lambda r:(r['sigma'],r['To']))
    rows_as_csv(records,list(records[0]),out/'grid_time_volatility.csv')
    for kind in ('call','put'):
        best=max(records,key=lambda r:abs(r['error_'+kind]))
        print('MAX',kind,{k:best[k] for k in ['sigma','To','matched_'+kind,'mc_'+kind,'se_'+kind,'error_'+kind]})
    return records

if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('--main',type=int,default=1_000_000)
    pa.add_argument('--pilot',type=int,default=10_000)
    pa.add_argument('--out',type=Path,default=Path(__file__).parent/'outputs')
    a=pa.parse_args();run(a.main,a.pilot,a.out)
