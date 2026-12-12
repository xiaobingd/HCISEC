# CycleGAN alignment comparison

One anonymous participant, 40 words, 120 training and 80 held-out windows. Both runs used the same seed, 20 updates, ACC window 90–710 ms, train-only shared scaling and ESMB-style 80×80 frontend and ResNet64 generators. Audio was either cut at the same times or 90 ms later. The shift was selected in the prior envelope audit using training samples only. CPU fallback because the requested remote instance reported no visible GPU.

| Approximate band | Shared model L1 | Shared median L1 | Corrected model L1 | Corrected median L1 |
|---|---:|---:|---:|---:|
| Full | .317581 | .269995 | .295616 | .252414 |
| Below 2 kHz | .336405 | .273241 | .316441 | .252547 |
| Below 500 Hz | .354987 | .260051 | .345479 | .240515 |

ACC cycle L1 was .141789 and .141620 respectively. The shift changes the target time crop, so each arm's median spectrum is evaluated on its own target. Corrected raw L1 is lower, but its margin against the median does not improve consistently. These short runs do not evaluate authentication or establish a benefit at full training budget.
