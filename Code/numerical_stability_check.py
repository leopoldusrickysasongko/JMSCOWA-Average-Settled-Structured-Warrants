"""Independent numerical-stability regression for effective GBM time (Eq. 24).

Runs the production implementation in common.py (expm1/log1p and logsumexp)
against the Table 5-6 CSVs and an arbitrary-precision (90 decimal digits) oracle.

Execute from repository root:
    python Code/numerical_stability_check.py
"""
from dataclasses import replace
from pathlib import Path
import csv
import mpmath as mp
from common import Parameters, effective_time

ROOT = Path(__file__).resolve().parent.parent

def high_precision_effective_time(times, sigma, drift=0.0, dps=90):
    with mp.workdps(dps):
        ts = [mp.mpf(str(float(x))) for x in times]
        s = mp.mpf(str(sigma))
        g = mp.mpf(str(drift))
        w = [mp.exp(g * t) for t in ts]
        total = mp.fsum(w)
        w = [x / total for x in w]
        # Shift by max fixing to avoid huge exponentials even in the reference.
        To = ts[-1]
        total_scaled = mp.fsum(w[i] * w[j] * mp.exp(s*s*(min(ti, tj)-To))
                               for i, ti in enumerate(ts) for j, tj in enumerate(ts))
        return To + mp.log(total_scaled)/(s*s)

def audit_one(filename):
    p = Parameters(q=Parameters().r)
    rows = list(csv.DictReader((ROOT/'Data'/filename).open(newline='')))
    for row in rows:
        sigma = float(row['sigma'])
        with mp.workdps(90):
            reported = mp.mpf(row['tau_eff'])
        production = effective_time(replace(p, sigma=sigma))
        oracle = high_precision_effective_time(p.times, sigma, drift=0)
        # All entries in Tables 5 and 6 are rounded to 12 places in the PDF.
        if abs(production - float(oracle)) >= 5e-13:
            raise AssertionError(f'Production mismatch for sigma={sigma}: {production} vs {oracle}')
        if abs(reported - oracle) >= mp.mpf('5e-26'):
            raise AssertionError(f'CSV mismatch for sigma={sigma}: {reported} vs {oracle}')
        print(f'{filename:30s} sigma={sigma:7g} tau={production:.12f} PASS')
    return len(rows)

if __name__ == '__main__':
    count = audit_one('Table_5_small_volatility.csv') + audit_one('Table_6_large_volatility.csv')
    base = Parameters()
    v = effective_time(base)
    oracle = high_precision_effective_time(base.times, base.sigma, drift=base.g)
    assert abs(v - float(oracle)) < 5e-13
    print(f'Baseline tau_eff={v:.12f}; {count} tabulated settings checked; ALL PASS')
