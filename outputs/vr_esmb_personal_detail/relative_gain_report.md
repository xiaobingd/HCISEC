# Relative reconstruction score pilot
Personal wideband epoch-150 CycleGAN vs a shared ACC-only autoencoder with the same generator-pair topology and a single channel bottleneck. Shared training uses identity-balanced draws from U01 takes 1–3 and background take 2, 450 updates; no Audio for the shared reference. Calibrate impostor Q95 on take 4 and evaluate take 6 (40 genuine and 360 same-word impostors). Relative score is shared L1 minus personal L1. No ranking retraining or ACC192 fusion in this diagnostic.

| Score | EER | FAR | FRR | HTER | AUC |
|---|---:|---:|---:|---:|---:|
| Personal residual | 45.00% | 4.72% | 92.50% | 48.61% | .6328 |
| Shared ACC residual | 43.75% | 4.72% | 92.50% | 48.61% | .5439 |
| Relative gain | 41.39% | 3.33% | 92.50% | 47.92% | .5988 |

Relative score means: -.07636 genuine, -.08096 impostor. The shared ACC-only model has lower average reconstruction error on both groups, so this is a proxy and not a controlled comparison of shared versus personal paired CycleGANs.
