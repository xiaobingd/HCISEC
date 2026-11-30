"""Immutable input roles and predeclared protocol for phonetic-aware negative sampling."""
import sys,json,hashlib,zipfile
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/audio_phonetic_cross_content_20261127'))
from common import Student,crossword_supcon
from train import batch_indices
from prepare_acc import OPT,DEV,REG,CAL,SHORT,LONG,CHINESE
SOURCE=ROOT/'outputs/vr261119_10x40_raw_acc/hierarchical_phonetic'
PRIVATE=ROOT/'outputs/vr261119_10x40_raw_acc/phonetic_aware_contrastive_v2_20261130'
OUT=ROOT/'outputs/vr261130_audio_phonetic_aware_contrastive_v2'
ARMS=['B0','B1','B2','B3','B4'];SEEDS=[42,43,44]
VOCAB=ROOT/'.runtime/models/wav2vec2-lv-60-espeak-cv-ft/vocab.json'
LEXICON=ROOT/'outputs/vr261127_audio_phonetic_cross_content/lexicon_public.json'
PLAN='fc61adc63064773fb008c10a92ee90cd501bb4c3'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def tensor_hash(state):return hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in state.values())).hexdigest()
def protocol():
 return dict(source_plan_commit=PLAN,source_plan_path='docs/experiments/2026-11-30-audio-phonetic-aware-contrastive-identity-plan.md',
  data_sha256=sha(SOURCE/'acc_private.npz'),teacher_cache_sha256=sha(SOURCE/'teacher_private.npz'),vocab_sha256=sha(VOCAB),lexicon_sha256=sha(LEXICON),
  encoder='single trainable147->64conv5GN8GELU->64conv3d2GELU->64conv3d3GELU;attention mean/std128->192L2;identity10scale16;no phoneme/GRL/supplement heads',
  development=dict(fit_words=OPT,dev_words=DEV,seed=42,K=4,folds=4,steps=1000),formal=dict(fit_words=OPT+DEV,seeds=SEEDS,K=12,query_windows=913,steps=1000),
  arms=dict(B0='CE+.1crosswordSupCon',B1='sharedfrozenB0Top16->ACCtop8',B2='sharedfrozenB0Top16->dictionaryTop8',B3='sharedfrozenB0Top16->AudioTop8',B4='sharedfrozenB0Top16->crossword-permutedAudioTop8'),
  triplet=dict(initial_topk=16,topk=8,margin=.2,weight=.1,equal_selected_weights=True,negative='different user AND commoneligibility;retain both sameword and crossword',
   positive='same user different word,one shared pregenerated positive peranchor',ties='shared pregenerated random candidate order,stable descending sort',
   invalid='same eligibility for all4auxiliary groups;retain all ACC inCE/SupCon/registration/query',ranking_detached=True),
  descriptor='full391nonblank CTC tokens;mass*maxConditional*valid*(mass>=.001);weighted mean thenL2;eps1e-8;wholeIPA tokens retained',
  permutation='peruser VALIDrows minimumrandomcost bipartite perfectmatching differentword;invalid rows fixed;validity mask unchanged;fail if impossible',
  optimizer='AdamWlr.0003wd.01clip1,CPU4,float32,noaugmentation;80=10usersx4commonwordsx2windows',
  sampling_rng=dict(batch='seed',positive='seed+5000',ties='seed+6000',permutation='seed+4000'),
  reference='B0 frozen after1000steps samefitwords;all auxiliary students start from sameINITIALstate asB0,not its finalweights;reference onlytraining',
  audit_guard=dict(near_tie_tolerance=1e-6,almost_all_tied_anchor_fraction=.99,maximum_B3_B2_or_B4_overlap=.95,require_each_user_valid_anchor=True,require_B3_reference_active_hinge=True,matching_required=True),
  development_gate='B3 marginEER<=eachB0/B1/B2/B4-.001 and HTER<=eachcontrol;then seeds43/44 average samegate and >=2/3B3EERbetterthanB1andB4',
  formal_gate='only after development confirmation;retrain all5fromscratch16words;noquery model selection',
  scoring='primary targetCosine-maxOther9registered;coefficient1;secondary rawcosine;separatecalibration;all thresholds lockbeforequery',
  thresholds='(genuineCalQ10+all9ImpostorCalQ95)/2;linearquantiles',
  stats='B3-vsB0/B1/B2/B4;10userclusters,10000bootstrap,1024signflips,Holm4;EERprimary',
  scope='closedset known10identities,historical developer/query pool exploratory;noqueryAudio/wordlabels in inference',
  private_files_uploaded=False,frozen_innovation1_modified=False)

def lock():
 PRIVATE.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True);spec=protocol();p=OUT/'protocol_public.json'
 original=json.loads((ROOT/'outputs/vr261127_audio_phonetic_cross_content/data_audit_public.json').read_text(encoding='utf-8'))
 assert spec['data_sha256']==original['data_sha256'],'Source immutable ACC cache changed'
 if p.exists():assert json.loads(p.read_text(encoding='utf-8'))==spec
 else:p.write_text(json.dumps(spec,indent=2),encoding='utf-8')
 return spec

class IdentityEncoder(nn.Module):
 def __init__(self,words=12):
  super().__init__()
  # Keep the historical active-module initialization order, discard all auxiliary heads.
  source=Student(392,words);self.backbone=source.backbone;self.attention=source.attention;self.identity=source.identity;self.classifier=source.classifier
 def forward(self,x,valid):
  h=self.backbone(x);a=self.attention(h).squeeze(1).masked_fill(~valid,-1e4).softmax(1)*valid.float();a/=a.sum(1,keepdim=True).clamp_min(1e-12)
  mean=(h*a[:,None]).sum(2);std=(((h-mean[:,:,None]).square()*a[:,None]).sum(2)+1e-6).sqrt()
  return F.normalize(self.identity(torch.cat([mean,std],1)),dim=1)

def selected_rows(path,key,rows):
 """Select requested rows without constructing any disallowed posterior rows."""
 rows=np.asarray(rows,dtype=int);assert np.all(np.diff(rows)>0)
 with zipfile.ZipFile(path) as archive,archive.open(key+'.npy') as stream:
  version=np.lib.format.read_magic(stream);shape,fortran,dtype=np.lib.format._read_array_header(stream,version)
  assert not fortran and not dtype.hasobject and rows[-1]<shape[0]
  nbytes=int(np.prod(shape[1:]))*dtype.itemsize;out=[];position=0
  for row in rows:
   if row>position:stream.seek(int(row-position)*nbytes,1)
   b=stream.read(nbytes);assert len(b)==nbytes;out.append(np.frombuffer(b,dtype=dtype).reshape(shape[1:]).copy());position=int(row)+1
 return np.stack(out)

def make_permutation(users,words,seed,valid=None):
 valid=np.ones(len(users),dtype=bool) if valid is None else np.asarray(valid,dtype=bool)
 rng=np.random.default_rng(seed+4000);donor=np.arange(len(users),dtype=int)
 for uid in np.unique(users):
  ii=np.flatnonzero((users==uid)&valid)
  if not len(ii):continue
  allowed=words[ii,None]!=words[ii][None,:];cost=np.where(allowed,rng.random(allowed.shape),np.inf)
  row,col=linear_sum_assignment(cost);assert len(row)==len(ii) and np.isfinite(cost[row,col]).all()
  donor[ii[row]]=ii[col]
 assert np.array_equal(np.sort(donor),np.arange(len(users))) and np.all(users[donor]==users) and np.all(words[donor][valid]!=words[valid])
 assert np.array_equal(valid[donor],valid) and np.array_equal(donor[~valid],np.flatnonzero(~valid))
 return donor

def sampling(users,words,fitwords,seed,steps=1000):
 batches=batch_indices(users,words,fitwords,seed,steps);positive=np.empty((steps,80),dtype='uint8');tie=np.empty((steps,80,80),dtype='uint8')
 prng=np.random.default_rng(seed+5000);trng=np.random.default_rng(seed+6000)
 for step,ii in enumerate(batches):
  u,w=users[ii],words[ii]
  for i in range(80):positive[step,i]=prng.choice(np.flatnonzero((u==u[i])&(w!=w[i])));tie[step,i]=trng.permutation(80)
 return batches,positive,tie
