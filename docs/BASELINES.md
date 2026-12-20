# Baselines

Eighteen methods are compared in Tables IV–VIII and X–XI. Each wrapper lives
under `baselines/wrappers/<name>.py`; the upstream code goes under
`baselines/third_party/<name>/` as a git submodule pinned at the commit SHA
below.

| Short name    | Paper tag      | Reference                              | Pinned SHA |
|---------------|----------------|----------------------------------------|-----------|
| HySure        | HySure [5]     | Simoes et al., IEEE TGRS 2015          | _TODO_    |
| CSTF          | CSTF [7]       | Li et al., IEEE TIP 2018               | _TODO_    |
| NLSTF         | NLSTF [9]      | Dian et al., IEEE TPAMI 2019           | _TODO_    |
| CS2DIPs       | CS2DIPs [23]   | Uezato et al., IEEE JSTSP 2020         | _TODO_    |
| SpectraLift   | SpectraLift [40]| Shah et al., IEEE TGRS 2023           | _TODO_    |
| TSR-ITNR      | TSR-ITNR [28]  | Xu et al., IEEE TIP 2022               | _TODO_    |
| MoGDCN        | MoGDCN [16]    | Zhang et al., IEEE TGRS 2022           | _TODO_    |
| 3DT-Net       | 3DT-Net [18]   | Yang et al., IEEE TGRS 2023            | _TODO_    |
| BDT           | BDT [12]       | Bandara et al., IEEE TGRS 2022         | _TODO_    |
| PSRT          | PSRT [13]      | Deng et al., IEEE TIM 2023             | _TODO_    |
| KNLNet        | KNLNet [14]    | Chen et al., IEEE TGRS 2023            | _TODO_    |
| FeINFN        | FeINFN [31]    | Wang et al., IEEE TNNLS 2024           | _TODO_    |
| LRTN          | LRTN [15]      | Liu et al., IEEE TIP 2022              | _TODO_    |
| SRLF          | SRLF [27]      | Hu et al., IEEE TGRS 2022              | _TODO_    |
| CAUWT         | CAUWT [21]     | Wang et al., IEEE TGRS 2024            | _TODO_    |
| SSA           | SSA [34]       | Li et al., IEEE TGRS 2024              | _TODO_    |
| HSR-Diff      | HSR-Diff [25]  | Wu et al., ICCV 2023                   | _TODO_    |
| DDIF          | DDIF [26]      | Cao et al., IEEE TPAMI 2024            | _TODO_    |

Two uncertainty baselines are built on top of CAUWT:

| Short name    | Description                           | Wrapper                    |
|---------------|---------------------------------------|----------------------------|
| MC dropout    | MC dropout over CAUWT, 32 forward passes | `baselines/wrappers/mc_dropout.py` |
| Deep ensemble | 5 CAUWT runs with different seeds     | `baselines/wrappers/deep_ensemble.py` |

The HSR-Diff sampler is also used in a 16-sample variant (`hsr_diff_samples`).
