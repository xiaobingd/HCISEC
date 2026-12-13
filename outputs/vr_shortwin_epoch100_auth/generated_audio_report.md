# Generated Audio features at epoch 100
U01, 40-word strict same-word protocol, 120 genuine and 1080 impostor queries. Forward generated Audio 100–400 Hz: per-band time mean, standard deviation and four segment means (480 dimensions). Same 75/25 normalized score fusion and calibration rule as the cycle reconstruction control.
 
| Method | FAR | FRR | EER | HTER |
|---|---:|---:|---:|---:|
| ACC192 | 6.85% | 5.00% | 5.69% | 5.93% |
| ACC192 plus cycle ACC | 6.76% | 6.67% | 6.71% | 6.71% |
| ACC192 plus generated Audio | 7.13% | 6.67% | 6.44% | 6.90% |

The generated Audio branch adds three false accepts and two false rejects relative to the baseline. One target, one checkpoint and one fusion weight.
