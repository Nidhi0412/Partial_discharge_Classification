from pathlib import Path
import json,csv,hashlib,sys
from collections import Counter,defaultdict
import numpy as np
O=Path(__file__).resolve().parents[1]
AUDIT=json.loads((O/'SOURCE_AUDIT.json').read_text());PATHS={k:Path(v) for k,v in AUDIT['paths'].items()}
ROOT=PATHS['root'];PREP=PATHS['dataset_root'];CNN=PATHS['cnn_root'];RAW=PATHS['raw_root'];CFG=json.loads((O/'STUDY_CONFIG.json').read_text())
sys.path.insert(0,str(ROOT/'code'));sys.path.insert(0,str(PATHS['companion'].parent))
CELLS=['NP','NF','TP','TF'];WAVES=CFG['wavelets']
def read(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
 rows=list(rows);assert rows,str(p)+' empty';p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def guard():
 for n,h in json.loads((O/'protocol/FROZEN_HASHES.json').read_text()).items():assert sha(O/n)==h,n
 for p,h in AUDIT['source_hashes'].items():assert sha(p)==h,p
 for p,h in AUDIT['checkpoint_hashes'].items():assert sha(p)==h,p
PARENTS=read(PREP/'eligible_waveforms.csv');DEV=sorted([p for p in PARENTS if p['partition']=='development'],key=lambda r:r['recording_id']);IDS=[r['recording_id'] for r in DEV]
assert len(DEV)==271 and len(set(IDS))==271
FOLDS=np.array([int(p['validation_fold']) for p in DEV]);CELL=np.array([p['cell'] for p in DEV]);YM=np.array([int(p['material']=='Teflon') for p in DEV]);YG=np.array([int(p['electrode']=='Pointed') for p in DEV])
def counts():
 path=O/'protocol/matched_bootstrap_counts.npz'
 if path.exists():return np.load(path)['counts']
 rng=np.random.default_rng(42);a=np.zeros((10000,271),dtype=np.int16)
 for cell in CELLS:
  ix=np.where(CELL==cell)[0];draw=rng.integers(0,len(ix),size=(10000,len(ix)))
  for i,d in enumerate(draw):a[i,ix]=np.bincount(d,minlength=len(ix))
 np.savez_compressed(path,counts=a,recording_ids=np.array(IDS));return a
def bounds(a):return [float(x) for x in np.quantile(a,[.025,.975])]
def state(stage):
 p=O/'STATUS.json';d=json.loads(p.read_text());d['stage']=stage;d['completed'].append(stage);dump(p,d);print(stage,flush=True)
