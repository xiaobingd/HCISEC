# Short-window low-band CycleGAN authentication

One anonymous enrolled identity, 40 words, 9 impostor identities. Repeat 1–3 registration, 4–5 calibration, 6–8 query. 120 genuine and 1080 impostor queries. One invalid registration window excluded in both arms. Per-word balanced RBF SVM C=10, pooled per-arm calibration impostor Q95. ACC only at scoring; window boundaries came from the existing paired manifest. Frozen 100–400 Hz checkpoint at epoch 100. Raw and cycle statistics use temporal means, SD and four segment means.

| Method | FAR | FRR | HTER | EER | AUC |
|---|---:|---:|---:|---:|---:|
| Raw | 4.26% | 76.67% | 40.46% | 30.79% | .7624 |
| Raw plus cycle | 4.44% | 85.83% | 45.14% | 40.00% | .6436 |

This comparison measures one identity on the short-window narrow-band frontend, not the historical full ACC baseline.
