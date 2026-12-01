"""Publication-quality reproduction of Figures 2 and 3 for MS Word.

Inputs: previously audited 5x5 Monte Carlo grids (no new simulation).
Same panels, colors, axes, and cell annotations as final November 2026 figures.
Outputs: PNG at 900 DPI (10,800 x 4,275 px), PNG at 600 DPI,
         SVG with vector text and axes (ideal for modern Microsoft Word).

Annotation convention:
 floor(abs(MMLA - MC) / MC_SE) if MC_SE > 0, else leave blank.
Color encodes absolute pricing difference (IDR), common vmin=0,vmax=0.0017.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MultipleLocator

ROOT=Path(__file__).resolve().parent.parent
SOURCE=ROOT/'Data'
OUT=ROOT/'Figures'
OUT.mkdir(exist_ok=True,parents=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    # Emit paths so SVG text is crisp on machines without this font.
    'svg.fonttype': 'path',
    'savefig.facecolor': 'white',
})

VMAX = 0.0017
SIGMAS = [0.01, 0.05, 0.10, 0.25, 0.50]


def create_grid(source_name, x_column, x_values, x_labels, xlabel, output_stem):
    df = pd.read_csv(SOURCE / source_name)
    fig = plt.figure(figsize=(12.0, 4.75), facecolor='white')
    gs = fig.add_gridspec(1, 3, width_ratios=[1,1,0.045], wspace=0.22,
                          left=0.07, right=0.875, top=0.89, bottom=0.23)
    axes = [fig.add_subplot(gs[0,0]), fig.add_subplot(gs[0,1])]
    cax = fig.add_subplot(gs[0,2])
    norm = Normalize(vmin=0, vmax=VMAX)
    cmap = plt.get_cmap('viridis')
    blanks = 0
    for ax, side, title in zip(axes, ['call','put'], ['(a) Call','(b) Put']):
        values = np.empty((5,5))
        labels = np.empty((5,5), dtype=object)
        for i,sigma in enumerate(SIGMAS):
            for j,x in enumerate(x_values):
                mask=(np.isclose(df['sigma'], sigma, rtol=1e-10, atol=1e-10)
                      & np.isclose(df[x_column], x, rtol=1e-10, atol=1e-10))
                assert mask.sum()==1, (source_name, side, sigma, x)
                row=df.loc[mask].iloc[0]
                delta=abs(row[f'error_{side}'])
                se=row[f'se_{side}']
                values[i,j]=delta
                if se<=0 or not np.isfinite(se):
                    labels[i,j]=''
                    blanks+=1
                else:
                    labels[i,j]=str(int(np.floor(delta/se)))
        ax.imshow(values, origin='lower', aspect='auto', cmap=cmap, norm=norm,
                  interpolation='nearest')
        for i in range(5):
            for j in range(5):
                a=labels[i,j]
                if a:
                    rgba=cmap(norm(values[i,j]))
                    lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
                    fg='#17212a' if lum>0.54 else 'white'
                    ax.text(j,i,a,ha='center',va='center',color=fg,
                            weight='semibold', fontsize=11)
        ax.set_title(title, fontweight='semibold', fontsize=12, pad=7)
        ax.set_xticks(range(5), x_labels)
        ax.set_yticks(range(5), [f'{s:.2f}' for s in SIGMAS])
        ax.set_xlabel(xlabel, fontsize=10.5, labelpad=8)
        ax.set_ylabel('Annual volatility' if side=='call' else '',fontsize=10.5,labelpad=6)
        ax.tick_params(labelsize=10)
        ax.set_xticks(np.arange(-.5,5,1),minor=True)
        ax.set_yticks(np.arange(-.5,5,1),minor=True)
        ax.grid(which='minor',color='white',alpha=.17,linewidth=.6)
        ax.tick_params(which='minor',bottom=False,left=False)
    bar=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax)
    bar.set_label('Absolute pricing difference (IDR)', fontsize=10.5, labelpad=8)
    bar.locator=MultipleLocator(.0004)
    bar.update_ticks()
    bar.ax.tick_params(labelsize=9)
    fig.text(.5,.06,
             r'Cell numbers: $\lfloor|z|\rfloor$ for $SE_{\rm MC}>0$ (including 0); blank: $SE_{\rm MC}=0$.',
             ha='center',va='center',fontsize=9.5)
    for dpi in (600,900):
        dest=OUT/f'{output_stem}_{dpi}DPI.png'
        fig.savefig(dest,dpi=dpi,facecolor='white')
        print(dest, dest.stat().st_size)
    dest=OUT/f'{output_stem}_Vector.svg'
    fig.savefig(dest,format='svg',facecolor='white')
    print(dest,dest.stat().st_size, 'blanks',blanks)
    plt.close(fig)

create_grid('grid_moneyness_volatility.csv','K_over_S0',
            [0.53141625,0.797124375,1.0628325,1.328540625,1.59424875],
            ['0.5314','0.7971','1.0628','1.3285','1.5942'],
            r'$K/S_0$', 'Figure_2_Moneyness_Volatility')
create_grid('grid_time_volatility.csv','To',
            [0.25,0.50,1.0,1.5,2.0],
            ['0.25','0.50','1.00','1.50','2.00'],
            r'Final observation time $T_o$ (years)', 'Figure_3_Time_Volatility')
