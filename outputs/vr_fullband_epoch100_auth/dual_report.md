# Joint fusion at wideband epoch 100
U01 same-word, 120 genuine and 1080 impostor queries. Normalize each score by its calibration impostor scores, then combine ACC192 / generated Audio / cycle ACC at .75/.125/.125. Each condition uses a threshold locked on calibration impostor Q95.

| Arm | FAR | FRR | EER | HTER |
|---|---:|---:|---:|---:|
| ACC192 | 6.85% | 5.00% | 5.69% | 5.93% |
| Plus generated Audio | 7.41% | 5.83% | 7.36% | 6.62% |
| Plus cycle ACC | 8.80% | 4.17% | 6.81% | 6.48% |
| Joint fusion | 8.43% | 5.00% | 5.32% | 6.71% |

Joint fusion adds 17 false accepts at the locked threshold, with six false rejects in both baseline and fusion. One subject and one preset weight.
