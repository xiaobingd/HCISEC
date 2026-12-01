import os
SEED=int(os.environ.get("ACOUSTIC_REVISIT_SEED","42"))
import importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sp=importlib.util.spec_from_file_location('residual_immutable_context',ROOT/'experiments/audio_phonetic_aware_contrastive_v2_20261130/context.py');base=importlib.util.module_from_spec(sp);sp.loader.exec_module(base)
SOURCE=base.SOURCE;OPT=base.OPT;DEV=base.DEV;IdentityEncoder=base.IdentityEncoder;sha=base.sha;digest=base.digest;tensor_hash=base.tensor_hash
PRIVATE=ROOT/f'outputs/vr261119_10x40_raw_acc/prediction_revisit_20261201/seed{SEED}'
OUT=ROOT/f'outputs/vr261201_audio_prediction_revisit/seed{SEED}'
CACHE=ROOT/'outputs/vr261119_10x40_raw_acc/crossfit_acoustic_20261130'
AUDIT=ROOT/'outputs/vr261130_audio_crossfit_acoustic_audit'
PLAN=ROOT/'docs/experiments/2026-11-30-acoustic-predictability-gated-residual-identity-plan.md'
FOLDS=[[0,10,7,13],[15,4,6,2],[5,14,1,11]]
ARMS=['P2','P3','P4','P5','W3','W4','W5']
def protocol():
 return dict(source_plan_commit='8d33bd2354dcd8eb035e410b25e2e994ad8ad826',plan_sha256=sha(PLAN),data_sha256=sha(SOURCE/'acc_private.npz'),acoustic_sha256=sha(CACHE/'acoustic_features_private.npz'),fit_words=OPT,heldout_folds=FOLDS,seed=SEED,revisit_weighted_Huber=[.25,.75],same_42_batches_and_target_permutations=True,
  models=dict(P0='valid8word globaltargetmean',P1='valid8word peridentitytargetmean;oracleonly',P2='frozen8wordACC192+192->64GELU->39',P3='trainable147->64CNN temporalmean/std128->64GELU->39;correcttarget',P4='P3sameword differentidentity target bijection',P5='P3sameidentitysameworddifferentwindowtargetderangement'),
  target='all39dimensions zscore byvalid8trainingwords only;std floor1e-6;invalid fillvalidtrainmedian,not supervised;equal7/32groupHuberdelta1',
  training='P2..P5 500steps AdamWlr.0003wd.01clip1;40=10users*2commonwords*2distinctwindows;matchedP3..P5initialization,batches,mask;CPU4;fixedlaststep',
  permutation='foldtrainonly:validsamewordacrossuserHungarianbijectionP4;validsameusersamewordcyclederangementP5;invalidfixed;unmatchableP5singletonremovedfromALLpredictorauxmaskonly',
  diagnostics='heldout4words realtargets only;macro user/word/fold MSE MAE R2 against8wordglobalmean;7/32groups;leaveoneout sameuserword residuals offlineonly;matchedwordidentitydistance',
  fusion='all621ACCretained,12tasks:2heldwordsK4registration,1cal,1query;pred39L2alone orL2([refACC192;.5*pred39L2]);realAudioonlyupperboundneverdeployed',
  scoring='fixedorderfloat64cosine;competitormargin target-maxother9;separatethresholds(genuineCalQ10+impostorCalQ95)/2 locked before anyqueryscore',
  gate='P3MSE<=.95P0and.95P4;P3fusionmarginEER<=ACC/P2fusion/P4fusion-.001 andHTER<=each;alluserscovered;thenstageBonly',
  scope='known10identities,3wordfoldsone42seed,historicaltrainingwordmechanismaudit;noDEVAudio,noqueryAudio,no913scores',innovation1_modified=False)
def lock():
 PRIVATE.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True);s=protocol();p=OUT/'protocol_public.json'
 if p.exists():assert json.loads(p.read_text())==s
 else:p.write_text(json.dumps(s,indent=2),encoding='utf-8')
 return s
