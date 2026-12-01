"""Final manuscript Table 4 and audited cell-level statistics (SE=0 -> undefined z)."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

EPS = 0.01 # Relative-error reporting floor in IDR, not a tick-size assumption.

def calc(data_dir):
    base = pd.read_json(data_dir/'baseline_mc.json',typ='series')
    records=[]
    records.append(dict(Scenario='Baseline', Warrant='Call',
        Max_absolute_difference_IDR=abs(base['error_call']),
        Max_relative_error_pct=100*abs(base['error_call'])/abs(base['mc_call']),
        Max_abs_z=abs(base['error_call'])/base['se_call'],
        Cells_abs_z_gt_2=0))
    records.append(dict(Scenario='Baseline', Warrant='Put',
        Max_absolute_difference_IDR=abs(base['error_put']),
        Max_relative_error_pct=100*abs(base['error_put'])/abs(base['mc_put']),
        Max_abs_z=abs(base['error_put'])/base['se_put'],
        Cells_abs_z_gt_2=0))
    for scenario, src in [('Moneyness–Volatility','grid_moneyness_volatility.csv'),
                           ('Observation Time–Volatility','grid_time_volatility.csv')]:
        df=pd.read_csv(data_dir/src)
        for side in ('call','put'):
            err=df[f'error_{side}'].abs()
            ref=df[f'mc_{side}'].abs()
            se=df[f'se_{side}']
            z=(err/se.where(se>0)).replace([np.inf,-np.inf],np.nan)
            rel=(100*err/ref.where(ref>EPS)).replace([np.inf,-np.inf],np.nan)
            assert int(z.notna().sum())>0
            records.append(dict(Scenario=scenario,Warrant=side.title(),
                 Max_absolute_difference_IDR=float(err.max()),
                 Max_relative_error_pct=float(rel.max()),
                 Max_abs_z=float(z.max()),Cells_abs_z_gt_2=int((z>2).sum())))
            df[f'abs_diff_{side}']=err
            df[f'abs_z_{side}']=z
            df[f'cell_integer_{side}']=[str(int(np.floor(x))) if np.isfinite(x) else '' for x in z]
            df[f'rel_error_pct_{side}_if_mc_gt_0_01']=rel
        df.to_csv(data_dir/src.replace('.csv','_with_accuracy_details.csv'),index=False)
    ans=pd.DataFrame(records)
    ans.to_csv(data_dir/'Table_4_pricing_accuracy.csv',index=False,float_format='%.12g')
    print(ans.to_string(index=False))
    assert np.isclose(ans.iloc[2]['Max_absolute_difference_IDR'],.001682544095,atol=1e-10)
    assert np.isclose(ans.iloc[4]['Max_abs_z'],7.62029741,atol=1e-6)
    return ans

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path(__file__).resolve().parent.parent/'Data')
    args=parser.parse_args()
    calc(args.data)
