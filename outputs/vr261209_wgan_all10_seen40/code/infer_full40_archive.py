"""Read direct and cycle encodings on the original CycleGAN front end."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from model_drop import GeneratorAccToAudio, GeneratorAudioToAcc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),required=True)
    p.add_argument("--mode",choices=("historical","registration"))
    a = p.parse_args()
    torch.set_num_threads(6 if a.device=="cpu" else 4)
    with np.load(a.work/"acc_input_private.npz",allow_pickle=False) as saved:
        x = torch.from_numpy(saved["acc"]).to(a.device)
        checksum = str(saved["id_sha256"])
        fitting = {"historical":saved["fit"],"registration":saved["registration"]}
    for mode,rows in fitting.items():
        if a.mode is not None and mode != a.mode:
            continue
        for uid in range(1,4):
            final = a.work/f"{mode}_u{uid:02}_private.npz"
            if final.exists():
                continue
            ck = torch.load(a.work/f"{mode}_u{uid:02}_gf.pt",map_location=a.device,weights_only=True)
            assert ck["owner"]==uid and ck["steps"]==(4550 if mode=="historical" else 2800)
            g = GeneratorAccToAudio().to(a.device).eval()
            f = GeneratorAudioToAcc().to(a.device).eval()
            g.load_state_dict(ck["G"])
            f.load_state_dict(ck["F"])
            if a.device=="cpu":
                g.to(memory_format=torch.channels_last)
                f.to(memory_format=torch.channels_last)
            layers = []
            for layer in g.model:
                if isinstance(layer,nn.ConvTranspose2d):
                    break
                layers.append(layer)
            encode = nn.Sequential(*layers)
            decode = g.model[len(layers):]
            normalizer = x[rows[uid-1]]
            z = ((x-normalizer.mean())/(3*normalizer.std(unbiased=False))).clamp(-1,1)
            def pool(h):
                return torch.cat((h.mean((2,3)),h.std((2,3),unbiased=False)),dim=1).cpu()
            direct,cycle = [],[]
            with torch.inference_mode():
                for i,batch in enumerate(z.split(32 if a.device=="cpu" else 16),1):
                    if a.device=="cpu":
                        batch = batch.contiguous(memory_format=torch.channels_last)
                    latent = encode(batch)
                    direct.append(pool(latent))
                    cycle.append(pool(encode(f(decode(latent)))))
                    if i%25==0:
                        print(f"{mode} U{uid:02} batch {i}",flush=True)
            with final.with_suffix(".tmp").open("wb") as stream:
                np.savez_compressed(stream,direct=torch.cat(direct).numpy(),cycle=torch.cat(cycle).numpy(),
                                    owner=uid,steps=ck["steps"],id_sha256=checksum)
            final.with_suffix(".tmp").replace(final)
            print(f"{mode} U{uid:02} inference complete",flush=True)


if __name__=="__main__":
    main()

