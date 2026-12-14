# Per-word fusion, wideband epoch 100
U01, 40 words. Repeats 1–3 enroll; repeat 4 normalizes scores and fits weights; repeat 5 locks thresholds using impostor Q95; repeats 6–8 evaluate (120 genuine, 1080 impostor). ACC192 fixed at 75%. Audio share of remaining 25% selected on a 0.1 grid by paired logistic ranking loss for each word, plus four times the mean across words. Global arm uses mean loss alone.

| Arm | FAR | FRR | EER | HTER |
|---|---:|---:|---:|---:|
| ACC192 | 6.48% | 5.00% | 5.69% | 5.74% |
| Equal fusion | 7.59% | 5.00% | 5.74% | 6.30% |
| Learned global | 5.83% | 6.67% | 6.81% | 6.25% |
| Per-word | 7.50% | 5.00% | 6.90% | 6.25% |

Global Audio share zero. 34 of 40 words select zero Audio share, mean Audio share 6.25% of supplemental weight. Each training word has one genuine weight-selection example. Compare only within this repeated calibration split; historical fixed scores used both repeats for threshold selection.
