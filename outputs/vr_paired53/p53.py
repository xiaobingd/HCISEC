from core import *
torch.set_num_threads(1)
exec(Path('paired47.py').read_text().split("data=np.load")[0])
dest=Path("paired53")
dest.mkdir(exist_ok=True)
for seed in [42,43,44]:
 for arm in ['A1','A3','A4','A5']:
  for fold in range(3):
   path=dest/f'{arm}_{seed}_{fold}.npy'
   if path.exists():continue
   held=np.isin(w,folds[fold])
   n=np.load(f'normalization_fold{fold}_private.npz')
   assert np.array_equal(n['fit_indices'],idx[~held])
   a=ref['embeddings'][fold][held].astype(float)
   b=np.load(f'ref{fold}.npy').astype(float)
   m=ResidualPredictor(64,True)
   if arm=='A5':m.head[2]=nn.Linear(64,20)
   m.load_state_dict(load(f'{arm}_{seed}_{fold}.pt'))
   m.head[2]=nn.Identity()
   h,l=[unit(encode(m.eval(),j,n['mean'][None,:,None],n['std'][None,:,None])) for j in (idx[held],ev)]
   _,z,_,anchor=space(unit(np.c_[a,.5*h]),unit(np.c_[b,.5*l]),u[held],w[held])
   ans=np.array([np.column_stack([dual_column(z,plan[j],anchor[j]) for j in range(10)]) for plan in plans])
   assert np.allclose(ans[0],np.load(f'{arm}_{seed}_{fold}.npy'),atol=1e-6)
   np.save(path,ans)
   print(arm,seed,fold,flush=True)
