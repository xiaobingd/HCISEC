"""Training-only manner mapping and posterior support audit. No query Audio."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/audio_phonetic_cross_content_20261127'))
from prepare_acc import OPT,DEV
OUT=ROOT/'outputs/vr261128_audio_articulation_cross_content'
PRIVATE=ROOT/'outputs/vr261119_10x40_raw_acc/hierarchical_phonetic'
CLASSES=['vowel','nasal','stop','fricative','approximant']
# Explicit whole IPA tokens; cross-manner composite schwa+l is excluded.
GROUPS=[['aɪ','aʊ','eɪ','iə','oʊ','uː','æ','ɔ','ə','ɛ','ɜː','ɪ'],['m','n','ŋ'],['p','b','t','d','k','ɡ'],['f','v','s','z','h'],['l','ɹ','w','j']]

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 vocab=json.loads((ROOT/'.runtime/models/wav2vec2-lv-60-espeak-cv-ft/vocab.json').read_text(encoding='utf-8'))
 mapping={p:i for i,g in enumerate(GROUPS) for p in g};M=np.zeros((392,5),dtype='float32')
 for phone,group in mapping.items():
  if phone in vocab:M[vocab[phone],group]=1
 lex=json.loads((ROOT/'outputs/vr261127_audio_phonetic_cross_content/lexicon_public.json').read_text(encoding='utf-8'))['lexicon']
 coverage={p for row in lex.values() for p in row['phones']};unknown=sorted(coverage-set(mapping));assert unknown==['əl']
 spec=dict(classes=CLASSES,whole_token_mapping=mapping,masked_composite={'əl':'vowel+approximant;no single-manner assignment'},scope='explicit tokens in allowed16words;all other tokens/specials excluded',query_results_used=False)
 blob=json.dumps(spec,ensure_ascii=False,sort_keys=True).encode();spec['sha256']=hashlib.sha256(blob).hexdigest()
 (OUT/'mapping_public.json').write_text(json.dumps(spec,ensure_ascii=False,indent=2),encoding='utf-8')
 data=np.load(PRIVATE/'acc_private.npz');cache=np.load(PRIVATE/'teacher_private.npz');ii=cache['indices'];p=cache['posterior'];valid=cache['valid'];m=p[...,1:].sum(-1)
 q=np.divide(p,m[...,None],out=np.zeros_like(p),where=m[...,None]>0);q[...,0]=0
 a=q@M;b=a.sum(-1);r=np.divide(a,b[...,None],out=np.zeros_like(a),where=b[...,None]>0)
 weight=m*q[...,1:].max(-1)*b*valid*(m>=.001)
 assert np.isfinite(r).all() and np.allclose(r[weight>0].sum(-1),1,atol=1e-5)
 rows=[]
 for stage,words in [('optimize',OPT),('final_train',OPT+DEV),('development',DEV)]:
  take=np.isin(data['word'][ii],words);freq=(r[take]*weight[take,:,None]).sum((0,1))/weight[take].sum();alpha=np.maximum(freq,.01)**-.5;alpha=np.minimum(alpha,alpha.min()*5);alpha/=alpha.mean()
  users=[int(len(set(data['user'][ii][take][((r[take,:,c]*weight[take]).sum(1)>0)]))) for c in range(5)]
  rows.append(dict(role=stage,frequency=freq.tolist(),balance_alpha=alpha.tolist(),covered_users=users,weighted_support=(r[take]*weight[take,:,None]).sum((0,1)).tolist()))
 assert all(v==10 for v in rows[0]['covered_users'])
 (OUT/'mapping_audit_public.json').write_text(json.dumps(dict(status='PASS',mapping_sha256=spec['sha256'],rows=rows,windows=len(ii),query_Audio_reads=0,masked_tokens=unknown),indent=2),encoding='utf-8')
 print(json.dumps(dict(status='PASS',rows=rows,masked_tokens=unknown)))
if __name__=='__main__':main()
