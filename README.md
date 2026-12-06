# JMSCOWA — Supplementary Materials, Reproducible Code, Data, and Figures (updated 6 December 2026)

Paper: **A Closed-Form Lognormal Approximation and an Effective GBM Time for Average-Settled Structured Warrants**.

## Supplementary Material — Appendices A and B

The supplementary material accompanies the manuscript entitled **“A Closed-Form Lognormal Approximation and an Effective GBM Time for Average-Settled Structured Warrants”**, accepted for publication in the *Journal of Mathematics and Scientific Computing with Applications (JMSCOWA)*, Vol. 7, No. 2 (2026), Manuscript ID 1733.

- **[Supplementary Appendices A and B (PDF)](JMSCOWA%20Supplementary%20Material%20Appendices%20A-B.pdf)** — the complete supplementary document.
- **[Supplementary Appendices A and B (LaTeX Source)](JMSCOWA%20Supplementary%20Material%20Appendices%20A-B.tex)** — the editable LaTeX source used for typesetting.

**Appendix A — Implementation of the Ju and Curran Benchmarks**

Provides mathematical formulations, implementation procedures, and high-precision numerical results for the Ju sixth-order expansion and Curran sophisticated geometric-conditioning approximation, including Table A.1.

**Appendix B — Lower and Upper Bounds for Average-Settled Structured Warrants**

Presents three lower bounds and three upper bounds, their mathematical formulations and numerical procedures, and high-precision results in Table B.1.

The appendices provide supporting mathematical and numerical details referenced in the article. The computational code, simulation-generated data, and figures are maintained separately in the `Code/`, `Data/`, and `Figures/` directories.

## What's included

- `Code/` — analytical moment matching and option pricing, effective GBM time, Monte Carlo and geometric-average control variates, Ju/Curran implementations, six pricing bounds, high-precision Appendix verification, Table 4 accuracy diagnostics, and **final** figure-rendering scripts.
- `Figures/` — final Figure 1–3 artwork, including regenerated vector SVGs and PNGs at 300, 600, and 900 DPI. All three figures were re-rendered successfully from the original plotting scripts.
- `Data/` — reproducible baseline results, two 5×5 sensitivity grids, final Table 1–6 / Appendix A.1 and B.1 exports, simulation summary and detailed per-cell annotations for Figures 2–3.
- `Audit/` — original provenance and regeneration log, the archived original hash manifest, and a validation report. A refreshed hash manifest is in the repository root.
- `Code/numerical_stability_check.py` — additional validation of Equation (24) using `expm1`, `log1p`, and `logsumexp` from `common.py` against Tables 5–6 and 90-digit arithmetic.

## Run

Requires Python 3.10+; from the extracted ZIP directory:

```bash
python -m pip install -r requirements.txt
python Code/run_all.py --reuse-data
python Code/numerical_stability_check.py
```

The `--reuse-data` mode re-renders the final images using the included **audited 1,000,000-main-path** Monte Carlo CSVs and runs numerical checks; it does not rerun expensive sensitivity simulations or the already verified Appendix integrals.

To regenerate from the model and seeds, including both grids and tables:

```bash
python Code/run_all.py
```

The full simulation uses 10,000 independent pilot and 1,000,000 main paths, seeded 20261017 for the baseline and 20261018 for the sensitivity grids. 5 observations have 1/250 model-year spacing; the model-year convention has 250 trading days. Full-precision numerical results are preserved in the CSV/JSON files, with manuscript rounding handled separately.

Run intermediate computations if desired:

```bash
python Code/common.py
python Code/appendix_a.py
python Code/appendix_b.py
python Code/appendix_b_precise.py
python Code/monte_carlo.py --out Data
python Code/timegrid_only.py --out Data
python Code/report_tables.py --out Data
python Code/table_4_accuracy.py --data Data
python Code/figure_1_final.py
python Code/figure_2_3_final.py
python Code/validate_outputs.py --out Data
```

## Figure conventions (final, not intermediate)

- **Figure 1:** 4 panels, Monte Carlo histogram / QQ / lower and upper quantile deviations. Histogram x-axis upper 19000, both tail-deviation y-axes -60 to +100. Figure 1 is regenerated using the manuscript baseline seed; it does not require a saved simulation sample.
- **Figure 2:** five moneyness values on `K/S0` (`0.5314`, `0.7971`, `1.0628`, `1.3285`, `1.5942`) crossed with five annual volatilities. **Not** `K/K0`.
- **Figure 3:** final observation time `T_o` (0.25, 0.50, 1.00, 1.50, 2.00 years) crossed with the same volatilities.
- Both Figure 2–3 Call and Put panels share one absolute-price-difference color scale from 0 to 0.0017 IDR. Cell integers are floor(|z|) for SE_MC > 0, including zero; blank for SE_MC=0.
- In Table 4, grid relative errors exclude Monte Carlo reference prices <= IDR 0.01; this is a numerical reporting threshold, **not an exchange tick size**. Large standardized z-scores do not imply economically meaningful differences.

## Model/implementation boundaries

- The main numerical comparisons assume payment at `T_o`, to match the hypothetical preceding study; the actual contractual cash lag is treated separately in the paper. `common.py` uses this convention consistently.
- Exact first and second GBM average moments, but **approximate** distributional replacement and option pricing.
- `appendix_a.py` reconstructs the Ju sixth-order method **as specified in the manuscript Appendix A**. It is not claimed to prove algorithmic identity with every implementation of Ju's original method.
- The stochastic-strike feasible upper bound searches a one-parameter feasible allocation family and is **not** a global unrestricted optimum.
- The Sasongko Put price inferred from parity is deliberately **not** output as an independently simulated Put in final Table 3.
- Vector SVG is preferable to bitmaps in recent Microsoft Word. Use PNG 900 DPI if SVG isn't supported. Disable Word compression if necessary.

## File integrity

All source programs, underlying data, and figures are within this one archive, with relative paths. The source files and final figure choices were consolidated from the manuscript reproducibility bundles, not independently re-derived from scratch for this packaging task.


## Numerical stability (reviewer revision)

`Code/common.py` already implements the stability safeguards for Equation (24):
`numpy.expm1` and `numpy.log1p` at low squared volatility, and
`scipy.special.logsumexp` otherwise. The additional independent script
`Code/numerical_stability_check.py` verifies all 12 values from Tables 5 and 6
against 90-digit mpmath arithmetic (and checks the baseline).

```bash
python Code/numerical_stability_check.py
```

The original `report_tables.py` generates Tables 5 and 6 using multiprecision
`mpmath`. The production effective-time function and the independent audit
thus corroborate its values without modifying the paper's equations.

## Figures and fidelity

The image-upload interface transformed earlier raster images into smaller WEBP
previews; no such transformed files were used as the high-resolution outputs.
All three original figure-rendering scripts were executed successfully to
regenerate vector SVGs and genuine 600/900-DPI PNGs. For a smaller alternative,
300-DPI PNGs were also exported from the vector SVG files. SVG and PNG
versions preserve the same scientific panels and numerical annotations.

## Publication notes

This repository contains supplementary mathematical appendices, numerical code, figures, and hypothetical or simulation-generated research data.
Do not upload private API credentials. For exact binary equality of Monte Carlo
outputs, versions and implementation details of the RNG/numerical libraries may
also matter; the source includes fixed seeds, input parameters, sample sizes,
and a numerical regression script.
