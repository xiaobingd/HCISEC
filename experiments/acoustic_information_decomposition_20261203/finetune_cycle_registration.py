"""Adapt both personal CycleGAN generators using paired enrollment recordings."""

import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from scipy.io import wavfile
import torch
from torch.nn import functional as F

import independent_original_vr_cycle as original


STEPS = 100
BATCH = 6


def enrollment_waveforms(sample_ids):
    manifest = original.replay.DATA / 'phrase_auth/source_manifest_private.json'
    rows = json.loads(manifest.read_text(encoding='gb18030'))
    by_id = {row['sample_id']: row for row in rows}
    assert len(by_id) == len(rows)
    result = []
    for sample_id in sample_ids:
        rate, pcm = wavfile.read(Path(by_id[sample_id]['audio_file']))
        assert rate == 48_000 and pcm.dtype == np.int16 and pcm.size
        if pcm.ndim == 2:
            pcm = pcm[:, 0]
        wave = resample_poly(pcm.astype(np.float32) / 32768, 1, 3)[:32_000]
        clip = np.zeros(32_000, dtype=np.float32)
        start = (len(clip) - len(wave)) // 2
        clip[start:start + len(wave)] = wave
        result.append(clip)
    return np.stack(result)


def enrollment_mel(sample_ids):
    return torch.from_numpy(np.stack([original.mel(clip) for clip in enrollment_waveforms(sample_ids)])[:, None])


def finetune(g, f, acc, enrollment, own_fit, sample_ids, owner):
    assert len(enrollment) == 30 and len(np.unique(enrollment)) == 30
    assert not np.intersect1d(enrollment, own_fit).size
    with np.load(original.OUT / 'frontend_private.npz') as front:
        np.testing.assert_array_equal(front['sample_id'], sample_ids)
        fit_audio = torch.from_numpy(front['audio'][own_fit])
    audio = enrollment_mel(sample_ids[enrollment])
    std = fit_audio.std(unbiased=False)
    assert std > 0
    audio = ((audio - fit_audio.mean()) / (3 * std)).clamp(-1, 1)

    g.train()
    f.train()
    weights = list(g.parameters()) + list(f.parameters())
    optimizer = torch.optim.Adam(weights, lr=2e-5, betas=(.5, .999))
    rng = np.random.default_rng(9900 + owner)
    for step in range(1, STEPS + 1):
        batch = rng.choice(len(enrollment), BATCH, replace=False)
        x, y = acc[batch], audio[batch]
        fake_y, fake_x = g(x), f(y)
        paired = F.l1_loss(fake_y, y) + F.l1_loss(fake_x, x)
        cycle = F.l1_loss(f(fake_y), x) + F.l1_loss(g(fake_x), y)
        loss = 10 * (paired + cycle)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 5, error_if_nonfinite=True)
        optimizer.step()
        if step % 25 == 0:
            print(f'U{owner:02} enrollment update {step}/{STEPS}', flush=True)
    g.eval()
    f.eval()
