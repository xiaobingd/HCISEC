"""Separate optimization study; historical models/reports remain immutable."""
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/audio_articulation_cross_content_20261128'))
from formal_train import SOURCE,Student,Complement,batch_indices,GROUPS,sha,digest
from prepare_acc import OPT,DEV
OUT=ROOT/'outputs/vr261130_audio_articulation_branch_identity'
PRIVATE=ROOT/'outputs/vr261119_10x40_raw_acc/articulation_branch_identity_20261130'
ARMS=['F0','F1','F2','S0','S1','S2']

def config():
 return dict(status='LOCKED_BEFORE_NEW_DEVELOPMENT_RESULTS',study='standalone_branch_identity',
  rationale='fit-only audit found fused hinge satisfied while supplement alone violated;test shortcut removal',
  fit_words=OPT,development_words=DEV,source_data_sha256=sha(SOURCE/'acc_private.npz'),
  source_teacher_sha256=sha(SOURCE/'teacher_private.npz'),audit_sha256=sha(OUT/'training_gradient_audit_public.json'),
  baseline='new pureACC12word1000steps per seed;no DEV training;same frontend and optimizer as previous baseline',
  candidate_steps=1500,stage1_steps=500,stage2_steps=1000,
  arms=dict(F0='identity loss on fused256,noAudio',F1='identity on fused256,correctAudio',F2='identity on fused256,time-shuffledAudio',
   S0='identity loss on standalone64,noAudio',S1='identity on standalone64,correctAudio',S2='identity on standalone64,time-shuffledAudio'),
  model='same Complement inference architecture;both temporary256and64 identity heads instantiated identically for all arms',
  identity='stage1 normalized CEscale16+.1crosswordSupCon;stage2 hingeMargin.2+.1crosswordSupCon',
  teacher='same5way confidence weighted manner CE;weights1 then.1;same mapping;no lambda scan',
  optimizer='AdamWlr.0003wd.01clip1;CPU4threads;batch80=10usersx4wordsx2windows;matchedinitandbatchesperseed',
  centers='EMA.95,final equal-user reestimate fit only',fusion_gamma=.5,
  evaluation='4development word folds;1queryword,1calword,2registrationwords x2windows/person;K4;closedset10identities',
  thresholds='(genuineCalQ10+all9impostorCalQ95)/2;all folds/models locked before development query scoring',
  primary='user-macro development crossword EER and HTER',
  round1_seed=42,confirmation_seeds=[43,44],
  continuation_gate='S1 EER and HTER each at least.001 lower than BASE,S0,S2,F1 on seed42;only then run independent seeds43/44;no913-query rescore this study',
  historical_development_reused=True,formal_query_scores_read=0,register_cal_query_Audio_reads=0,
  scope='bounded exploratory development,not blind or unseen-user validation')

def lock():
 PRIVATE.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True);spec=config();path=OUT/'protocol_public.json'
 if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==spec
 else:path.write_text(json.dumps(spec,ensure_ascii=False,indent=2),encoding='utf-8')
 return spec
