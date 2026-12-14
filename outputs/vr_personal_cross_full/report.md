# Matched personal CycleGAN cross-evaluation
 
Two independently initialized copies with identical seed and budget, 200 epochs and 6000 updates each. 119 matched word/take registration windows per participant, 80 held-out take 4–5 windows per participant. Shared training-only scaling, 100–400 Hz ACC, 0–8 kHz Audio. Matrix rows are model U01/U02 and columns are query U01/U02.
 
Paired Audio L1: [[.261257,.316269],[.287292,.308394]]. Own model wins 61/80 and 43/80; relative score AUC .682969, EER .343750.
 
ACC-only cycle L1: [[.215967,.221841],[.199279,.200524]]. Own model wins 0/80 and 80/80; relative score AUC .691719, EER .368750. U02 model has lower cycle L1 on every window. The difference carries ranking information but the zero threshold cannot express symmetric own-model advantage. This is a two-participant mechanism diagnostic without locked operating-point calibration or ACC192 fusion.
