"""Regenerate final manuscript Figure 1 from the baseline GBM seed (20261017)."""
from pathlib import Path
import numpy as np
from scipy.stats import lognorm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

OUT = Path(__file__).resolve().parent.parent/'Figures'
OUT.mkdir(parents=True, exist_ok=True)
OUTPUT = OUT/'Figure_1_Distributional_Diagnostics'
S0 = 10000.0
r, q, sigma = 0.025, 0.0, 0.24982
T_o, delta_t, m = 0.5, 1.0/250.0, 5
N_PILOT, N_MAIN, SEED = 10_000, 1_000_000, 20261017
fixings = T_o - np.arange(m-1, -1, -1) * delta_t
rng = np.random.default_rng(SEED)
Z = rng.standard_normal((N_PILOT + N_MAIN, m))
dW = np.diff(np.r_[0.0, fixings])
W = np.cumsum(Z * np.sqrt(dW), axis=1)
A = np.exp(np.log(S0) + (r-q-sigma**2/2)*fixings + sigma*W[N_PILOT:]).mean(axis=1)
F = S0 * np.exp((r-q)*fixings)
M1 = F.mean()
M2 = np.einsum('i,ij,j->', F, np.exp(sigma**2*np.minimum.outer(fixings, fixings)), F) / m**2
v = np.log1p((M2 - M1*M1) / (M1*M1))
mu = np.log(M1) - v/2
fitted = lognorm(s=np.sqrt(v), scale=np.exp(mu))

p_all = np.linspace(0.0001, 0.9999, 1200)
q_fit_all = fitted.ppf(p_all)
q_mc_all = np.quantile(A, p_all)
p_lower = np.geomspace(0.0001, 0.01, 160)
p_upper = 1 - np.geomspace(0.0001, 0.01, 160)[::-1]
q_fit_low, q_mc_low = fitted.ppf(p_lower), np.quantile(A, p_lower)
q_fit_up, q_mc_up = fitted.ppf(p_upper), np.quantile(A, p_upper)

blue_fill, blue_point, burgundy = "#bdd3e5", "#235b89", "#9b2e33"
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'axes.titlesize':11, 'axes.labelsize':10,
                     'legend.fontsize':9, 'xtick.labelsize':9, 'ytick.labelsize':9, 'savefig.facecolor':'white', 'svg.fonttype':'path'})
fig, axs = plt.subplots(2, 2, figsize=(11.2, 7.6), gridspec_kw={'height_ratios':[1,0.78]})
fig.subplots_adjust(left=.09, right=.98, bottom=.10, top=.94, wspace=.30, hspace=.50)

ax = axs[0,0]
ax.hist(A, bins=90, range=(3500,19000), density=True, color=blue_fill, edgecolor='none', label='Monte Carlo')
x = np.linspace(3500,19000,700)
ax.plot(x, fitted.pdf(x), color=burgundy, lw=1.7, label='Fitted lognormal')
ax.set(xlabel='Settlement average', ylabel='Density', xlim=(3500,19000))
ax.xaxis.set_major_locator(MultipleLocator(5000))
ax.legend(loc='upper right', frameon=False)
ax.set_title('(a) Baseline histogram', loc='left')

ax = axs[0,1]
ax.scatter(q_fit_all,q_mc_all,s=8,color=blue_point,alpha=.72,linewidths=0, label='Monte Carlo quantiles')
lims = [min(q_fit_all.min(),q_mc_all.min()), max(q_fit_all.max(),q_mc_all.max())]
ax.plot(lims, lims, ls='--', lw=1.5, color=burgundy, label='Reference: y = x')
ax.set(xlabel='Fitted lognormal quantiles',ylabel='Monte Carlo quantiles')
ax.legend(loc='upper left', frameon=False)
ax.set_title('(b) Q–Q plot: 0.01%–99.99%', loc='left')

ax = axs[1,0]
ax.plot(q_fit_low, q_mc_low-q_fit_low, color=blue_point, lw=1.45, label='Monte Carlo − fitted')
ax.axhline(0, ls='--', color=burgundy, lw=1.25, label='No quantile difference')
ax.set(xlabel='Fitted lognormal quantiles', ylabel='Quantile difference (price units)')
ax.set_title('(c) Lower tail: 0.01%–1%', loc='left')
ax.set_ylim(-60, 100)
ax.grid(alpha=.14)

ax = axs[1,1]
ax.plot(q_fit_up, q_mc_up-q_fit_up, color=blue_point, lw=1.45)
ax.axhline(0, ls='--', color=burgundy, lw=1.25)
ax.set(xlabel='Fitted lognormal quantiles', ylabel='Quantile difference (price units)')
ax.set_title('(d) Upper tail: 99%–99.99%', loc='left')
ax.set_ylim(-60, 100)
ax.grid(alpha=.14)

for dpi in (600, 900):
    fn = OUT / f'{OUTPUT.name}_{dpi}DPI.png'
    fig.savefig(fn, dpi=dpi, bbox_inches='tight')
    print('Saved', fn)
fn = OUT / f'{OUTPUT.name}_Vector.svg'
fig.savefig(fn, format='svg', bbox_inches='tight')
print('Saved', fn)
plt.close(fig)
