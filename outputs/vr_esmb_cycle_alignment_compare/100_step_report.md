# CycleGAN alignment comparison through 100 updates

Same anonymous participant, 120 training and 80 held-out windows, same seed and models as the 20-update comparison. Both CPU arms ran from the same initialization with snapshots at 20, 50 and 100 updates.

| Updates | Shared full-band L1 | +90 ms full-band L1 | Shared below 500 Hz L1 | +90 ms below 500 Hz L1 |
|---:|---:|---:|---:|---:|
| 20 | .317581 | .295616 | .354987 | .345479 |
| 50 | .320506 | .277778 | .347748 | .268348 |
| 100 | .290963 | .264032 | .300951 | .259268 |

Full-band training median: .269995 shared and .252414 corrected. Below 500 Hz median: .260051 shared and .240515 corrected. At 100 updates the corrected model's excess over its median is smaller in both bands, but all endpoints remain above their own median. Different target crops make raw L1 alone insufficient. One participant and seed. No authentication evaluation.
