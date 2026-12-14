# Wideband CycleGAN epoch 100
U01, strict same-word, 40 words. 120 genuine, 1080 impostor queries. Reused ACC192 whitened prototype baseline. Both arms fuse 75% baseline with 25% standardized supplemental score; per-arm threshold locked on calibration. Supplemental features use per-frequency temporal statistics of forward 0–8 kHz generated Audio or cycle ACC.

| Method | FAR | FRR | EER | HTER | AUC |
|---|---:|---:|---:|---:|---:|
| ACC192 | 6.85% | 5.00% | 5.69% | 5.93% | .9880 |
| + Generated Audio | 7.41% | 5.83% | 7.36% | 6.62% | .9841 |
| + Cycle ACC | 8.80% | 4.17% | 6.81% | 6.48% | .9857 |

False accepts/rejects: 74/6, 80/7, 95/5 respectively. Single target and weight.
