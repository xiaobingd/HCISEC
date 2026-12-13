# Wideband Audio 100-update pilot
U01, 40 words; 120 genuine and 1080 impostor queries. 100–400 Hz ACC input, 0–8 kHz target, same encoder trained on real enrollment Audio and same real Audio templates. Thresholds independently locked on calibration impostors.
 
| Query | EER | FAR | FRR | AUC |
|---|---:|---:|---:|---:|
| Real Audio | 10.97% | 6.11% | 20.00% | .9548 |
| Generated Audio | 48.98% | 7.31% | 89.17% | .5302 |

Generated full-band L1 .2751 versus fixed median .2561, on 80 generation holdout examples. This is the 100-update pilot, distinct from the ongoing 200-epoch run.
