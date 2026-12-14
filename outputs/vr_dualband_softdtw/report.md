# Dual-band CycleGAN pilot
Two participants, separate personal models, 119 matched paired registrations and 80 previously used holdouts each. Three arms, 150 updates per identity. A high-only arm zeros low-band input; dual arms encode 0–100 and 100–400 Hz separately, with local temporal attention, predicting 0–8 kHz Audio. Soft arm mixes frame L1 and order-preserving banded Soft-DTW, using pooled 40 frames and a two-frame radius (~31 ms), with a time-offset cost. All evaluation L1 is unwarped. Two-person rank diagnostics, no locked-threshold FAR/FRR or ACC192 fusion.

| Arm | Audio own L1 U01/U02 | Audio EER | ACC cycle EER | ACC cycle own wins U01/U02 |
|---|---:|---:|---:|---:|
| High/hard | .28576/.32802 | 37.50% | 33.75% | 61/80,41/80 |
| Dual/hard | .27291/.31719 | 33.75% | 31.25% | 61/80,43/80 |
| Dual/soft | .27238/.31822 | 31.88% | 31.88% | 59/80,42/80 |

Cycle AUC: .720625/.740156/.723906. Audio AUC: .677188/.753594/.751406. Dual helped versus high-only; bounded soft alignment did not improve ACC-only scores versus dual/hard. Short runs and reused exploratory holdouts.
