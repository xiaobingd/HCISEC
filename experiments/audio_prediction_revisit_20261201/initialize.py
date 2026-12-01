import shutil,json
from context import ROOT,PRIVATE,OUT,lock,digest,sha,SEED
def run():
 spec=lock();old=ROOT/'outputs/vr261119_10x40_raw_acc/predictability_gated_residual_20261130';audit=json.loads((ROOT/'outputs/vr261130_audio_predictability_gated_residual/target_audit_public.json').read_text())
 for fold in range(3):
  source=old/f'targets_fold{fold}_private.npz';assert sha(source)==audit['folds'][fold]['target_cache_sha256'];dest=PRIVATE/source.name
  if not dest.exists():shutil.copyfile(source,dest)
  assert sha(dest)==sha(source)
 audit['protocol_sha256']=digest(spec);audit['reused_immutable_target_cache_and_sampling']=True
 (OUT/'target_audit_public.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
 if SEED==42:
  import torch
  for fold in range(3):
   for arm in ['P2','P3','P4','P5']:
    source=old/f'predictor_fold{fold}_{arm}_private.pt';dest=PRIVATE/source.name
    if dest.exists():continue
    state=torch.load(source,weights_only=True);old_protocol=state['protocol_sha256'];state['protocol_sha256']=digest(spec);state['source_checkpoint_sha256']=sha(source);torch.save(state,dest)
    info=json.loads((ROOT/'outputs/vr261130_audio_predictability_gated_residual'/f'predictor_fold{fold}_{arm}_training_public.json').read_text());info.update(checkpoint_sha256=sha(dest),reused_original_weights=True,source_checkpoint_sha256=sha(source),source_protocol_sha256=old_protocol)
    (OUT/f'predictor_fold{fold}_{arm}_training_public.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
if __name__=='__main__':run()
