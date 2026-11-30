"""v2 full-token descriptors; read only fit posterior rows and keep invalid rows fixed."""
import json
import numpy as np
from scipy.stats import spearmanr
from context import ROOT,SOURCE,PRIVATE,OUT,OPT,VOCAB,LEXICON,lock,digest,sha,selected_rows,make_permutation,sampling

def run():
 spec=lock();d=np.load(SOURCE/'acc_private.npz');u,w=d['user'],d['word'];fit=np.flatnonzero(np.isin(w,OPT));assert len(fit)==621
 meta=np.load(SOURCE/'teacher_private.npz');ci=meta['indices'];pick=np.flatnonzero(np.isin(w[ci],OPT));assert np.array_equal(ci[pick],fit)
 p=selected_rows(SOURCE/'teacher_private.npz','posterior',pick);valid=selected_rows(SOURCE/'teacher_private.npz','valid',pick)&d['valid'][fit]
 vocab=json.loads(VOCAB.read_text(encoding='utf-8'));V=len(vocab);assert p.shape==(621,146,V) and V==392
 mass=p[...,1:].sum(-1);q=p[...,1:]/np.maximum(mass[...,None],1e-8);weight=mass*q.max(-1)*valid*(mass>=.001);total=weight.sum(1)
 h=(q*weight[...,None]).sum(1)/np.maximum(total[:,None],1e-8);n=np.linalg.norm(h,axis=1);av=(total>1e-8)&(n>1e-8)&np.isfinite(h).all(1);h/=np.maximum(n[:,None],1e-8);h[~av]=0
 lex=json.loads(LEXICON.read_text(encoding='utf-8'))['lexicon'];dictionary=np.zeros((len(fit),V-1),dtype='float32');mapping=[]
 for word in OPT:
  phones=lex[str(word)]['phones'];tokens=[vocab[t] for t in phones if t in vocab and vocab[t]!=0];missing=[t for t in phones if t not in vocab or vocab[t]==0]
  c=np.bincount(tokens,minlength=V)[1:].astype('float32');n=np.linalg.norm(c)
  if n>1e-8:c/=n
  dictionary[w[fit]==word]=c;mapping.append(dict(word=word,mapped_token_count=len(tokens),missing_tokens=missing,valid=bool(n>1e-8)))
 dv=np.linalg.norm(dictionary,axis=1)>1e-8;donor=make_permutation(u[fit],w[fit],42,av);eligible=av&dv
 assert np.array_equal(av[donor],av)
 np.savez_compressed(PRIVATE/'descriptors_development_private.npz',indices=fit,audio=h.astype('float32'),dictionary=dictionary,audio_valid=av,dictionary_valid=dv,donor=donor,common_eligible=eligible)
 batches,pos,tie=sampling(u,w,OPT,42);np.savez_compressed(PRIVATE/'sampling_development_42_private.npz',batches=batches,positive=pos,tie_order=tie)
 a=h@h.T;dc=dictionary@dictionary.T;sh=h[donor]@h[donor].T;i,j=np.triu_indices(len(fit),1);v=av[i]&av[j];sw=w[fit][i]==w[fit][j];su=u[fit][i]==u[fit][j]
 stats=[]
 for sameword,sameuser in [(True,True),(True,False),(False,True),(False,False)]:
  k=v&(sw==sameword)&(su==sameuser);stats.append(dict(sameword=sameword,sameuser=sameuser,pairs=int(k.sum()),cosine_mean=float(a[i[k],j[k]].mean()),cosine_std=float(a[i[k],j[k]].std())))
 wordpairs=[]
 for ix,wa in enumerate(OPT):
  for wb in OPT[ix+1:]:
   aa=np.flatnonzero((w[fit]==wa)&av);bb=np.flatnonzero((w[fit]==wb)&av)
   if len(aa) and len(bb):wordpairs.append(dict(word_a=wa,word_b=wb,Audio=float(a[np.ix_(aa,bb)].mean()),dictionary=float(dc[np.ix_(aa,bb)].mean())))
 rho=float(spearmanr([r['Audio'] for r in wordpairs],[r['dictionary'] for r in wordpairs]).statistic)
 coverage=[dict(user=uid,word=word,ACC_windows=int(((u[fit]==uid)&(w[fit]==word)).sum()),
  eligible_windows=int((eligible&(u[fit]==uid)&(w[fit]==word)).sum())) for uid in range(1,11) for word in OPT]
 ta=json.loads((ROOT/'outputs/vr261127_audio_phonetic_cross_content/teacher_audit_public.json').read_text(encoding='utf-8'))
 report=dict(status='PASS',protocol_sha256=digest(spec),training_windows=621,dimensions=V-1,fit_words=OPT,Audio_invalid=int((~av).sum()),
  dictionary_invalid=int((~dv).sum()),all_ACC_retained=True,per_user_word_coverage=coverage,dictionary_mapping=mapping,pair_conditions=stats,
  wordpair_Audio_dictionary_Spearman=rho,wordpair_values=wordpairs,crossword_permutation_relation_mean_absolute_change=float(abs(a[i[v&~sw],j[v&~sw]]-sh[i[v&~sw],j[v&~sw]]).mean()),
  descriptor_sha256=sha(PRIVATE/'descriptors_development_private.npz'),sampling_sha256=sha(PRIVATE/'sampling_development_42_private.npz'),
  model='facebook/wav2vec2-lv-60-espeak-cv-ft',model_revision=ta['model_revision'],teacher_weights_sha256=ta['weight_sha256'],
  vocab_sha256=sha(VOCAB),teacher_cache_sha256=sha(SOURCE/'teacher_private.npz'),selected_posterior_rows=len(fit),unselected_posterior_rows_not_materialized=len(ci)-len(fit),
  permutation_validity_mask_exactly_preserved=True,invalid_rows_fixed=True,query_Audio_reads=0,development_Audio_descriptors_used=0,
  note='all relational statistics descriptive;automatic phone proxies,not human truth;candidate gate still required')
 (OUT/'teacher_audit_public.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print('V2_TEACHER_PASS',len(fit),int((~av).sum()),rho,flush=True)

if __name__=='__main__':run()
