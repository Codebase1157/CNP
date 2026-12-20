# Changelog

## [Unreleased]

### Added
- Stand-in arrays reproducing every published table value, so `make selftest`
  runs without data downloads.
- FFT path in `cnpfusion/ops/spatial.py` for the non-separable U1 (anisotropic
  PSF) and U2 (defocus disk) degradations.
- Weighted conformal risk control (Eq. 26) with a KDE weight.
- SAM* substituted-vector angle for Table X-c (a per-band SAM is undefined for
  one band).

### Fixed
- Pavia U pixel counts now consistent: 1,800 train + 200 calibration +
  40,776 test, summing to 42,776 labelled pixels.
- τ(c) now keeps pixels at the c-quantile of the heuristic, in line with
  Sec. V-K.
- Fig. 9 pixels declared in `configs/qualitative/figure_specs.yaml`.
- Fig. 15 renumbered to its first citation order.
- Stray "[" after the Table X-b sentence removed from the manuscript helpers.

## [0.1.0] - 2026-11-01

- Initial scaffold, operators, flow-matching model, calibration layer,
  18 baseline wrappers, Colab notebook, release checker.
