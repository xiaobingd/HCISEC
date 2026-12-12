# Shared low-band CycleGAN
One anonymous VR participant, 120 train / 80 held-out clips, 100 updates per arm. Both domains use 100–400 Hz, 128 ms Hann, 10 ms hop, matched 80×80 grid, and train-selected +90 ms offset. Audio uses a train-only frequency background reference in both arms. ACC is either raw log magnitude or relative to its training background.

| ACC | Correct L1 | Training median L1 | Wrong repeat L1 | Correct wins |
|---|---:|---:|---:|---:|
| Raw | .287517 | .302111 | .318745 | 48/80 |
| Relative | .296399 | .302111 | .323832 | 49/80 |

Raw ACC improves 4.8% over fixed median in mean L1. Same-word wrong repeats use the other held-out take. Results are descriptive for one participant and one seed. No authentication evaluation.
