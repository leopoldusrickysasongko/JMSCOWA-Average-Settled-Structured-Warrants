# Reproducibility validation — 1 December 2026

- Original code/data structure preserved, with Code/figure_1_final.py normalized from uploaded figure_1_final(1).py (identical SHA-256).
- Existing Code/common.py already uses numpy.expm1, numpy.log1p and scipy.special.logsumexp in effective_time(); no replacement of original pricing model was needed.
- New Code/numerical_stability_check.py evaluated all six Table 5 and six Table 6 rows against 90-digit mpmath arithmetic; all PASS to at least 12 displayed decimal places, plus baseline effective time 0.488801479171.
- Code/validate_outputs.py --out Data: PASS for analytical, Appendix A/B tabulated values, Monte Carlo baseline/grid regression, and effective time.
- Code/run_all.py --reuse-data: PASS; figure renderers regenerated Figure 1, 2 and 3 SVG and 600/900 DPI PNG; derived Table 4 diagnostics matched the original results.
- 300-DPI PNG copies exported from regenerated SVG artwork.
- The original 1,000,000-main-path Monte Carlo grids and high-precision Appendix benchmark integrals were not recomputed from scratch in this audit; --reuse-data uses the supplied recorded results, which were checked by regression assertions.
- This package has a refreshed SHA-256 file listing at repository root.

Validation environment: Python 3.14, NumPy 2.3.5, SciPy 1.17.0, mpmath 1.3.0, Matplotlib 3.10.8, pandas 2.2.3.
