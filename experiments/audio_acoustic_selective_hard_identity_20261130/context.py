import importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sp=importlib.util.spec_from_file_location('immutable_selective_context',ROOT/'experiments/audio_phonetic_aware_contrastive_v2_20261130/context.py');base=importlib.util.module_from_spec(sp);sp.loader.exec_module(base)
SOURCE=base.SOURCE;OPT=base.OPT;DEV=base.DEV;IdentityEncoder=base.IdentityEncoder;sha=base.sha;digest=base.digest;tensor_hash=base.tensor_hash;crossword_supcon=base.crossword_supcon
PRIVATE=ROOT/'outputs/vr261119_10x40_raw_acc/acoustic_selective_hard_identity_20261130'
OUT=ROOT/'outputs/vr261130_audio_acoustic_selective_hard_identity'
CACHE=ROOT/'outputs/vr261119_10x40_raw_acc/crossfit_acoustic_20261130'
AUDIT=ROOT/'outputs/vr261130_audio_crossfit_acoustic_audit'
DESCRIPTOR=ROOT/'outputs/vr261119_10x40_raw_acc/phonetic_aware_contrastive_v2_20261130/descriptors_development_private.npz'
ARMS=['C0','C1','C2','C3','C4']
FOLDS=[[0,10,7,13],[15,4,6,2],[5,14,1,11]]
PLAN=ROOT/'docs/experiments/2026-11-30-acoustic-guided-selective-hard-identity-plan.md'
def protocol():
 return dict(source_plan_commit='06cd386e23cfc2ddb9e5b996379ab465c99526ee',source_plan_sha256=sha(PLAN),
  data_sha256=sha(SOURCE/'acc_private.npz'),acoustic_sha256=sha(CACHE/'acoustic_features_private.npz'),CTC_sha256=sha(DESCRIPTOR),
  fit_words=OPT,dev_words=DEV,folds=FOLDS,reference_count=3,reference_seed=42,reference_fit_words=8,reference_steps=1000,
  arms=dict(C0='CE+.1SupCon',C1='ACCtop3->ACCtop2',C2='ACCtop3->CTC_positive_margin_priority',C3='ACCtop3->true_acoustic39_positive_margin_priority',C4='ACCtop3->sameword_global_deranged_identity_acoustic39_positive_margin_priority'),
  task='80=10identities*4words*2windows;first2wordssupportK4,last2query40;roundrobin3referenceunseenfolds;all comparisons within one reference space',
  selection='sameTop3;teacherpriority dR<.2,dA>0,validqueryandall4prototypewindows;descendingdA;fillremainingbyreferencehardness;2perquery;sharedrandomties',
  permutation='fixedseed identityderangement,matchedword and withinuserword ordinalrank;cyclic reuse if count differs;invalid teacher relations use ACC fallback',
  training='freshmatchedinitialization1000steps;CEscale16+.1crosswordSupCon(temp.1)+.1prototypehinge(margin.2);C0hingeweight0;AdamWlr.0003wd.01clip1;CPU4;noaugmentation',
  teacher_only_selection=True,query_Audio_reads=0,formal_query_scores_read=0,
  development='197ACCwindows;4rotations2wordsK4registration/1cal/1query;separatelockedcosineandcompetitormarginthresholds',
  gate='C3marginEER<=C1andC4-.001,HTER<=both;then43/44samegateonmeanand2/3EERwins;reportC0/C2unchanged',
  candidate_gate='eachuservalidcandidate;C3priority>0;C3vsC2andC4Top2overlap<.95;otherwise stop beforetraining',
  stats='10userclusters;10000bootstrap;1024signflip;Holm4permetric;no repeatedwords or seeds as independentparticipants',
  scope='closedsethistoricallyexposeddevelopment;notfreshblindconfirmation',innovation1_modified=False)
def lock():
 PRIVATE.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True);spec=protocol();p=OUT/'protocol_public.json'
 if p.exists():assert json.loads(p.read_text(encoding='utf-8'))==spec
 else:p.write_text(json.dumps(spec,indent=2),encoding='utf-8')
 return spec
