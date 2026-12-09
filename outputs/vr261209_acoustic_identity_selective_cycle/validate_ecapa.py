from validate_audio_teacher import ROOT,OUT,mei,audit
import sys,json
import numpy as np
import torch
from scipy import signal
from scipy.io import wavfile
from torch.nn import functional as F
sys.path[:0]=[str(ROOT/'work/audio_multiword_runtime'),str(ROOT/'work/verifier_deps')]
sys.path.append(str(ROOT/'work/esmb_audio_deps'))
from types import ModuleType
audio_io = ModuleType('torchaudio')
# SpeechBrain imports its file-I/O backend even though inference reads PCM via scipy.
audio_io.set_audio_backend = lambda _: None
sys.modules['torchaudio'] = audio_io
speechbrain = ModuleType('speechbrain')
speechbrain.__path__ = [str(ROOT/'work/audio_multiword_runtime/speechbrain')]
sys.modules['speechbrain'] = speechbrain
pretrained = ModuleType('speechbrain.pretrained')
pretrained.__path__ = [str(ROOT/'work/audio_multiword_runtime/speechbrain/pretrained')]
sys.modules['speechbrain.pretrained'] = pretrained
from speechbrain.lobes.features import Fbank
from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
from speechbrain.processing.features import InputNormalization

def main():
    torch.set_num_threads(2)
    ids,_,_,r,_,_=mei.base.protocol()
    records=json.loads((mei.base.replay.DATA/'phrase_auth/source_manifest_private.json').read_text(encoding='gb18030'))
    by_id={e['sample_id']:e for e in records}
    net=ECAPA_TDNN(input_size=80,channels=[1024,1024,1024,1024,3072],kernel_sizes=[5,3,3,3,1],
                   dilations=[1,2,3,4,1],attention_channels=128,lin_neurons=192)
    p=ROOT/'outputs/ecapa_voxceleb_20261103/model/embedding_model.ckpt'
    net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
    net.eval()
    fbank=Fbank(n_mels=80)
    norm=InputNormalization(norm_type='sentence',std_norm=False)
    segments=[]
    for idx in ids[r.ravel()]:
        fs,p=wavfile.read(by_id[idx]['audio_file'])
        assert fs==48000 and p.dtype==np.int16
        if p.ndim==2:
            p=p[:,0]
        segments.append(signal.resample_poly(p.astype('float32')/32768,1,3))
    features=[]
    with torch.inference_mode():
        for i in range(0,len(segments),8):
            chunk=segments[i:i+8]
            n=max(map(len,chunk))
            batch=torch.tensor(np.stack([np.pad(x,(0,n-len(x))) for x in chunk]))
            valid=torch.tensor([len(x)/n for x in chunk])
            z=F.normalize(net(norm(fbank(batch),valid),valid).squeeze(1))
            assert torch.isfinite(z).all()
            features.append(z)
            if (i+8)%200==0:print('A0',i+8,flush=True)
    out=audit(torch.cat(features),2,[0,1])
    (OUT/'ecapa_fold3_public.json').write_text(json.dumps(dict(A0=out,rate=48000,evaluation_audio_reads=0),indent=2))
    print(out['summary'],flush=True)
if __name__=='__main__':
    main()




