"""Reproduce formulas, Section 3 tables, and final Figures 1--3.
  python Code/run_all.py --reuse-data   # quick: already audited simulation data
  python Code/run_all.py              # full: 10,000 pilot + 1,000,000 main
"""
import argparse, subprocess, sys
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--reuse-data',action='store_true')
p.add_argument('--main',type=int,default=1_000_000)
p.add_argument('--pilot',type=int,default=10_000)
a=p.parse_args()
root=Path(__file__).resolve().parent.parent
code=root/'Code';data=root/'Data'
data.mkdir(exist_ok=True)
def invoke(name,*options):
    cmd=[sys.executable,str(code/name),*map(str,options)]
    print('RUN', ' '.join(cmd),flush=True)
    subprocess.run(cmd,cwd=root,check=True)
if not a.reuse_data:
    invoke('monte_carlo.py','--main',a.main,'--pilot',a.pilot,'--out',data)
invoke('table_4_accuracy.py','--data',data)
if not a.reuse_data:
    invoke('report_tables.py','--out',data)
invoke('figure_1_final.py')
invoke('figure_2_3_final.py')
invoke('validate_outputs.py','--out',data)
