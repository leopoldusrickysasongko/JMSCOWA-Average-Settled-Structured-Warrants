"""Numerical regression tests for the article's reproducibility package."""
from pathlib import Path
import argparse,json,csv
import numpy as np
import mpmath as mp
from common import Parameters,momentmatched,effective_time


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path(__file__).parent/'outputs');a=ap.parse_args()
    p=Parameters(); out=a.out
    assert abs(float(momentmatched(p)[0])-98.270743085034)<2e-11
    assert abs(effective_time(p)-.488801479171)<2e-12
    assert abs(p.parity-(-99.6595052934925425))<2e-12
    files=['Table_1_parameters.csv','Table_2_moments.csv','Table_3_baseline.csv',
           'Table_4_pricing_accuracy.csv','Table_5_small_volatility.csv',
           'Table_6_large_volatility.csv','Table_A1_benchmarks_precise.csv',
           'Table_B1_bounds_precise.csv','baseline_mc.json','grid_moneyness_volatility.csv',
           'grid_time_volatility.csv',]
    missing=[name for name in files if not (out/name).exists()]
    if missing: raise FileNotFoundError('Run monte_carlo.py, timegrid_only.py (if needed), report_tables.py first: '+str(missing))
    def read(name):return list(csv.DictReader(open(out/name)))
    a1=read('Table_A1_benchmarks_precise.csv')
    b1=read('Table_B1_bounds_precise.csv')
    assert abs(float(a1[0]['Call'])-98.27074982769438)<2e-11
    assert abs(float(a1[1]['Call'])-98.27074984625008)<2e-11
    ref=[97.822064251765857,98.185851685177887,98.270728857647835,
         98.270912730040561,98.715531764569,98.715592682342003]
    assert all(abs(float(row['Call'])-price)<8e-10 for row,price in zip(b1,ref))
    M=json.loads((out/'baseline_mc.json').read_text())
    # Only enforce exact MC seeded regression on full 1e6 main / 10k pilot.
    if M['N_main']==1_000_000 and M['N_pilot']==10_000:
        assert abs(M['mc_call']-98.27090338885024)<1e-8
        assert abs(M['mc_put']-197.9303529797758)<1e-8
    e2=read('grid_moneyness_volatility.csv');e3=read('grid_time_volatility.csv')
    assert len(e2)==len(e3)==25
    if M['N_main']==1_000_000:
        for table,kind,refmax in [(e2,'call',.001682544095),(e2,'put',.001358487114),
                                  (e3,'call',.001188470555),(e3,'put',.000739542128)]:
            assert abs(max(abs(float(row['error_'+kind])) for row in table)-refmax)<1e-8
    sigma05=next(row for row in read('Table_5_small_volatility.csv') if float(row['sigma'])==.05)
    assert abs(float(sigma05['tau_eff'])-.4888000272000704)<1e-13
    print('PASS: all analytical, Appendix A/B, MC-grid, and effective-time numerical regression checks.')

if __name__=='__main__':main()
