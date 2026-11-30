import importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sp=importlib.util.spec_from_file_location('frozen_v2_context',ROOT/'experiments/audio_phonetic_aware_contrastive_v2_20261130/context.py');base=importlib.util.module_from_spec(sp);sp.loader.exec_module(base)
SOURCE=base.SOURCE;OPT=base.OPT;DEV=base.DEV;IdentityEncoder=base.IdentityEncoder;sha=base.sha;digest=base.digest;tensor_hash=base.tensor_hash;crossword_supcon=base.crossword_supcon
PRIVATE=ROOT/'outputs/vr261119_10x40_raw_acc/crossfit_acoustic_student_20261130'
OUT=ROOT/'outputs/vr261130_audio_crossfit_acoustic_student'
AUDIT=ROOT/'outputs/vr261130_audio_crossfit_acoustic_audit'
CACHE=ROOT/'outputs/vr261119_10x40_raw_acc/crossfit_acoustic_20261130'
ARMS=['B0','B1','B2','B3','B4']
def protocol():
 return dict(study='direct_ACCstudent_acoustic_selection_test',seed42_initial=True,fit_words=OPT,dev_words=DEV,
  arms=dict(B0='CE+.1SupCon',B1='crossfitACCtop16->ACCtop8',B2='sameTop16->CTCtop8',B3='sameTop16->acoustic39top8',B4='sameTop16->sameword_otheruser_permuted_acoustic39top8'),
  reference='3fixed8word references;eachbatch onlyreference-unseen4words;same frozen pool acrossgroups',
  training='all5 freshidenticalinitialization;1000steps;batch80;CEscale16+.1crosswordSupCon+.1tripletMargin.2(exceptB0);AdamWlr.0003wd.01clip1;CPU4',
  controls='same batches/positives/ties/eligibility/counts/weights;B4 preservesword and descriptor marginal,breaks identity',
  normalization='student12fitwordonly;acoustic39 foldother8wordonly',
  dev='197ACC-only windows;K4;4wordfolds;cosineandmargin separatelycalibrated beforequeries',
  gate='B3 marginEER beats eachB0/B1/B2/B4 by>=.001,HTERdoesnotincrease;then42/43/44confirmation beforeformal',
  formal913query_read=False,no_user_word_filter=True,
  source_crossfit_protocol_sha256=sha(AUDIT/'protocol_public.json'),data_sha256=sha(SOURCE/'acc_private.npz'))
def lock():
 PRIVATE.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True);s=protocol();p=OUT/'protocol_public.json'
 if p.exists():assert json.loads(p.read_text(encoding='utf-8'))==s
 else:p.write_text(json.dumps(s,indent=2),encoding='utf-8')
 return s
