# VR shared-clock recut

Single participant, 40 words, 200 windows. Train repeats 1–3; held out repeats 4–5. Original ACC and continuous audio are sampled over the same 0.8 s host time window using IMU timestamps and PCM frame callbacks. The cache stores the shared windows and the lag separately. A single lag was selected on train by maximizing correct-minus-wrong-repeat log-energy envelope correlation in 100–400 Hz. The optimum pairs ACC(t) with Audio(t+90 ms).

| Held-out alignment | Same repeat r | Wrong repeat r | Same beats wrong |
|---|---:|---:|---:|
| Independent centers | -0.074 | -0.042 | 46.25% |
| Shared windows | -0.043 | -0.012 | 45.00% |
| Shared windows plus lag | 0.509 | 0.422 | 61.25% |

The independently centered and uncorrected shared windows have higher correlation at +120 ms (0.488 and 0.504). The corrected diagnostic's opposite-direction control uses -120 ms relative to the uncorrected shared window, so it is not a symmetric perturbation around the optimum. Approximate mapping, one participant, no hardware synchronization markers. No CycleGAN retraining in this diagnostic.

Run recut.py with the local project root. It requires the private manifest and source recordings and existing same-named work and outputs directories.
