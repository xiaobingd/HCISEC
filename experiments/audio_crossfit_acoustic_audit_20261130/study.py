"""Cross-fitted training-word references and genuine acoustic descriptor audit."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/audio_phonetic_aware_contrastive_v2_20261130'))
from context import IdentityEncoder,SOURCE,OPT,sha,digest,tensor_hash,batch_indices
PRIVATE=ROOT/'outputs/vr261119_10x40_raw_acc/crossfit_acoustic_20261130'
OUT=ROOT/'outputs/vr261130_audio_crossfit_acoustic_audit'
V2=ROOT/'outputs/vr261119_10x40_raw_acc/phonetic_aware_contrastive_v2_20261130'
FOLDS=[list(map(int,a)) for a in np.array_split(np.random.default_rng(42).permutation(OPT),3)]

def spec():
 return dict(study='crossfit_reference_and_true_acoustics_feasibility',source_instruction='2026-11-30 user improvement image',
  fit_words=OPT,heldout_training_word_folds=FOLDS,reference_seed=42,reference_steps=1000,reference_fit_words_per_fold=8,
  reference='single192ACC;CEscale16+.1crosswordSupCon;AdamWlr.0003wd.01clip1;CPU4;normalization8fitwordsonly',
  audit_batch='1000episodes,roundrobin3folds;all4heldoutwords x10users x2windows;all comparisons within one reference space',
  shared_candidate='differentidentity,including sameword;referenceTop16;secondaryTop8;sharedrandomties;positive samepersondifferentword',
  frozen_comparator='previousv2 full12word B0 on same audit episodes;diagnostic only',
  acoustic=dict(source='training12words microphone PCM only',sample_rate=16000,frame_ms=100,hop_ms=20,nfft=4096,F0_Hz=[50,500],
   F0_method='normalized Hann-frame FFTautocorrelation,firstpeak>=.9maximum,parabolic interpolation',periodicity_threshold=.45,
   activity='frame RMSdB>=record20thpercentile+6dB;trainingAudio descriptors only,never ACC window positioning',
   primary_lowfreq='16equal bands50..490Hz;frame centeredlogratios removesgain;voicedframe median/IQR32dims',
   pitch='logF0 median/IQR/p10/p90,periodicitymedian/IQR,voicedfraction7dims',primary_combined='pitch7+lowfreq32',
   validity='atleast3clockvalidvoicedframes per fixed3sec IMUwindow;retain everyACC window;invalid acoustic rows flagged',
   alignment='reuse validated callbackclock mapping;no lagsearch;no physical-synchronization claim'),
  Audio_identity_audit='within each4word fold,rotate2wordsK4enroll,1cal,1query;feature preprocessing onlyother8words;Audio-onlydiagnostic not ACCauthentication gain',
  features=['dictionary391','CTC391','pitch7','lowfreq32','acoustic39'],
  analysis='peruser EER/HTER/FAR/FRR/AUC;content matched query impostors;no usermean crossmodal alignment',
  scope='only original12trainingwords;no originalDEV,registration,calibration,913queryAudio or scores;known10identities',
  stop='no studenttraining this feasibility study;report whethercrossfit restoreshinge and acoustics add identity beyond wordcounts',
  data_sha256=sha(SOURCE/'acc_private.npz'),previous_v2_descriptor_sha256=sha(V2/'descriptors_development_private.npz'),
  private_data_uploaded=False,innovation1_changed=False)

def lock():
 PRIVATE.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True);s=spec();p=OUT/'protocol_public.json'
 if p.exists():assert json.loads(p.read_text(encoding='utf-8'))==s
 else:p.write_text(json.dumps(s,indent=2),encoding='utf-8')
 return s
