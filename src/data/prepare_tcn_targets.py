"""Create isolated alternative-cap targets from the preserved uncapped FD001 RUL table."""
from pathlib import Path
import numpy as np
import pandas as pd

def main():
 root=Path(__file__).resolve().parents[2];data=root/'data/processed';raw=pd.read_csv(data/'train_FD001_RUL.csv');dest=data/'tcn_experiments';dest.mkdir(exist_ok=True)
 for cap in (125,150,200,0):
  ys=[]
  for split in ('train','validation'):
   with np.load(data/f'{split}_FD001_sequences.npz',allow_pickle=False) as z:ids=z['engine_id']
   subset=raw[raw.engine_id.isin(np.unique(ids))].sort_values(['engine_id','cycle']); assert len(subset)==len(ids)
   target=subset.RUL.to_numpy(dtype=np.float32);ys.append(target if cap==0 else np.minimum(target,cap))
  with np.load(data/'train_FD001_sequences.npz',allow_pickle=False) as z:xt=z['X']
  with np.load(data/'validation_FD001_sequences.npz',allow_pickle=False) as z:xv=z['X']
  name='uncapped' if cap==0 else f'cap{cap}';np.savez_compressed(dest/f'{name}_sequences.npz',X_train=xt,y_train=ys[0],X_validation=xv,y_validation=ys[1])
  print(name,xt.shape,ys[0].shape,xv.shape,ys[1].shape,'max_targets',float(ys[0].max()),float(ys[1].max()))
if __name__=='__main__':main()
