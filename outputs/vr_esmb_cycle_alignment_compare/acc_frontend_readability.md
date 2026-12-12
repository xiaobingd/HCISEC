# ACC spectrogram readability

A fixed held-out Z-axis clip was plotted at 64, 128 and 192 ms Hann windows, 5 ms hop, 512-point FFT, 100–400 Hz, without display smoothing. Raw rows used a common training percentile reference; adjusted rows used each window's per-frequency training 20th percentile and a common 0–24 dB range. Longer windows resolve more frequency structure while spreading events in time. The adjusted display should not be interpreted as absolute power or proof of speech-specific detail.

A separate matched 100-update rerun used 192 ms, 5 ms hop and per-axis/frequency training background subtraction for model inputs. On 80 held-out clips, full-band Audio L1 increased from .264032 to .283667 and below-500 Hz L1 from .259268 to .274856. The intervention jointly changes window, hop and background so individual contributions are undetermined. Use background-adjusted panels for visual diagnosis; retain the prior model frontend based on this comparison.
