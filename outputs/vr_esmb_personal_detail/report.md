# Personal detail and selective reconstruction
Starting from the same wideband epoch-150 checkpoint, train three arms for 150 GPU updates with identical paired U01 takes 1–3. A control continues the original objective; detail adds temporal and frequency first-difference L1 on generated Audio and cycle ACC; detail_rank additionally applies a margin hinge to same-word owner versus background ACC cycle residuals. Background update samples are take 2; only ACC. Learning rates halved equally. Generation plots are two fixed held-out owner examples from takes 4–5; generation metrics cover all 80 owner holdouts. Residual-only diagnostic calibrates with 360 background take-4 examples and evaluates take 6 (40 genuine, 360 impostor). Encoder/prototype ACC192 fusion was not evaluated. This comparison uses one target and seed.

| Arm | Audio L1 | Audio detail L1 | Cycle L1 | Cycle detail L1 | Genuine residual | Impostor residual | EER | FAR | FRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Epoch 150 | .26266 | .24147 | .19186 | .23392 | .19294 | .19845 | 45.00% | 4.72% | 92.50% |
| Same-budget control | .26217 | .23829 | .19675 | .23741 | .19774 | .20353 | 40.00% | 4.72% | 87.50% |
| Detail | .26233 | .23753 | .19939 | .23861 | .20037 | .20614 | 40.56% | 4.44% | 90.00% |
| Detail + rank | .26244 | .23742 | .19931 | .23869 | .20035 | .20617 | 40.42% | 5.56% | 87.50% |

The extra losses yield a small improvement in local Audio differences, but they do not improve residual authentication versus the continuation control. Mean residual separation for control and detail+rank is .00579 and .00582. The nominal operating threshold is the same Q95 rule for all arms, calibrated separately. Weights and per-window spectra remain on the authorized instance.
