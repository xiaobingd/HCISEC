# Real versus generated Audio in the 100–400 Hz band

Single claimed identity, epoch 100 CycleGAN, same frozen Audio encoder and real Audio registration prototypes for both branches. Encoder and prototypes use real enrollment Audio. Calibration uses each branch's own impostor Q95. Same 120 genuine and 1080 impostor queries.

| Query | EER | FAR | FRR | HTER | AUC | Mean genuine margin | Mean impostor margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real Audio | 21.62% | 4.35% | 56.67% | 30.51% | .8751 | -.01381 | -.18672 |
| Generated Audio | 41.30% | 5.93% | 90.00% | 47.96% | .6429 | -.02550 | -.06524 |

The generated branch reduces separation mainly by moving impostor scores toward the claimed identity. Applies to this narrow band and checkpoint only.
