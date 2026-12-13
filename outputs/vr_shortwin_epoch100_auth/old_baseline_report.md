# Epoch 100 against the historical ACC192 baseline
U01 strict same word, 40 words, takes 1–3 registration, 4–5 calibration, 6–8 query. Historical cached ACC192 whitened prototype margins. Fusion uses 75% ACC192 and 25% frozen low-band CycleGAN prototype score, standardized using calibration impostors. Per-arm Q95 locked on calibration. Matched sample set excludes one invalid registration take; whitening uses the first available registration take for that cell. Queries: 120 genuine, 1080 impostor.
 
| Method | FAR | FRR | EER | HTER |
|---|---:|---:|---:|---:|
| ACC192 | 6.85% | 5.00% | 5.69% | 5.93% |
| ACC192 plus cycle | 6.76% | 6.67% | 6.71% | 6.71% |

Fusion yields one fewer false accept and two extra false rejects. One target, one fusion weight.
