# Data contract

Every array that crosses a script boundary obeys these fixed shapes and paths.
Figures read from them; pipelines write to them.

## File layout

```
data/
├── raw/<dataset>/            provider files (not committed)
├── processed/<dataset>/      scenes as (H, W, C) .npy, float32, [0, 1]
├── srf/<sensor>.npy          spectral response matrix (C_M, C_H)
└── checksums/                raw_sha256.txt, processed_sha256.txt

splits/<dataset>.json         train / calibration / test indices + seed
results/logs/<run>/           per-scene JSON with every metric
results/tables/*.csv          aggregated Tables IV–XII
checkpoints/<dataset>/        pt / safetensors weights + SHA256SUMS
figures/generated/<fig>.png   final figures + .pdf + .json sidecar
```

## Array convention

| Quantity          | Shape                | Dtype    | Range   |
|-------------------|----------------------|----------|---------|
| HR-HSI            | (H, W, C_H)          | float32  | [0, 1]  |
| LR-HSI (after A)  | (H/R, W/R, C_H)      | float32  | [0, 1]  |
| HR-MSI (after P)  | (H, W, C_M)          | float32  | [0, 1]  |
| Fused prediction  | (H, W, C_H)          | float32  | [0, 1]  |
| Posterior samples | (K, H, W, C_H)       | float64  | real    |
| Uncertainty std   | (H, W, C_H)          | float32  | >= 0    |
| Sensor SRF P      | (C_M, C_H)           | float32  | >= 0    |

Bands are numbered from 1 in captions and in `configs/qualitative/figure_specs.yaml`.

## Flow-matching trajectory

`scripts/infer.py` can save the sampler's Euler trajectory to
`results/logs/<run>/<scene>/trajectory.npy` with shape `(T+1, H, W, C_H)`.
