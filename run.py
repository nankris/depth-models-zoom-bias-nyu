import os, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.update(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false', HF_HUB_DISABLE_XET='1')
OUT = str(Path(os.environ.get('VX_OUT', ROOT / 'results')).resolve())
os.makedirs(OUT,exist_ok=True)
def log(s):
 print(s,flush=True)
 with open(OUT+'/log.txt','a') as f: f.write(str(s)+'\n')
t0=time.time()

import io, tarfile, json, random, csv, hashlib, importlib.metadata
import numpy as np, h5py, torch, requests, cv2
cv2.setNumThreads(1)
from PIL import Image
from ultralytics import YOLO
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
import torch.nn.functional as F
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
device='cpu'
pilot=os.environ.get('VX_PILOT','1')=='1'
n=int(os.environ.get('VX_N', '3' if pilot else '200'))
revision='50579a0b591445f91bf7269b28611ad1cc6a05d2'
files=[]
for i in range(2):
 p=str(ROOT / 'data' / f'val-{i:06d}.tar')
 (ROOT / 'data').mkdir(exist_ok=True)
 url=f'https://huggingface.co/datasets/sayakpaul/nyu_depth_v2/resolve/{revision}/data/val-{i:06d}.tar'
 if not os.path.exists(p):
  log('Downloading '+url)
  with requests.get(url,stream=True,timeout=(30,180)) as r:
   r.raise_for_status()
   with open(p,'wb') as f:
    for chunk in r.iter_content(1024*1024): f.write(chunk)
 files.append(p)
items=[]
for p in files:
 with tarfile.open(p) as t:
  items.extend((p,m.name) for m in t.getmembers() if m.isfile() and m.name.endswith('.h5'))
assert len(items)==654, len(items)
indices=sorted(random.Random(42).sample(range(654),n))
samples=[]
for idx in indices:
 p,name=items[idx]
 with tarfile.open(p) as t, h5py.File(io.BytesIO(t.extractfile(name).read()),'r') as f:
  rgb=np.transpose(f['rgb'][:],(1,2,0)).astype('uint8'); gt=f['depth'][:].astype('float32')
 assert rgb.shape[:2]==gt.shape and np.nanmedian(gt)>0.1 and np.nanmedian(gt)<10
 samples.append((idx,name,rgb,gt))
log(f'Selected {n} samples; first depth range {np.nanmin(samples[0][3])} to {np.nanmax(samples[0][3])}; CPU')
rows=[]
model_id='depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf'
models=['yolo26n-depth','yolo26s-depth','depth-anything-v2-metric-small']
for model_name in models:
 log('Loading '+model_name)
 if model_name.startswith('yolo'):
  model=YOLO(model_name+'.pt')
 else:
  processor=AutoImageProcessor.from_pretrained(model_id,revision='8078d68a9c75a972131914f6afd0c1723be0da7f',use_fast=False)
  model=AutoModelForDepthEstimation.from_pretrained(model_id,revision='8078d68a9c75a972131914f6afd0c1723be0da7f').to(device).eval()
 for j,(idx,name,rgb,gt) in enumerate(samples):
  h,w=gt.shape
  for zoom in [1.,1.5,2.]:
   cw,ch=round(w/zoom),round(h/zoom); x=(w-cw)//2; y=(h-ch)//2
   im=Image.fromarray(rgb[y:y+ch,x:x+cw]).resize((w,h),Image.Resampling.BILINEAR)
   # Nearest neighbor preserves original depth labels and invalid pixels.
   target=np.asarray(Image.fromarray(gt[y:y+ch,x:x+cw]).resize((w,h),Image.Resampling.NEAREST))
   with torch.inference_mode():
    if model_name.startswith('yolo'):
     pred=model.predict(source=np.asarray(im)[:,:,::-1].copy(),imgsz=768,device="cpu",verbose=False)[0].depth.data.float().cpu().numpy().squeeze()
    else:
     inp=processor(images=im,return_tensors='pt').to(device)
     pred=F.interpolate(model(**inp).predicted_depth[:,None],size=(h,w),mode='bicubic',align_corners=False)[0,0].float().cpu().numpy()
   assert pred.shape==target.shape and np.isfinite(pred).all() and (pred>0).all(), (pred.shape, target.shape)
   valid=np.isfinite(target)&(target>0.1)&(target<10)
   assert valid.sum()>100
   p=pred[valid]; g=target[valid]; ratio=np.median(p/g); scale=np.median(g)/np.median(p); ps=p*scale
   rows.append(dict(model=model_name,index=idx,source=name,zoom=zoom,valid_pixels=int(valid.sum()),absrel=float(np.mean(abs(p-g)/g)),delta1=float(np.mean(np.maximum(p/g,g/p)<1.25)),ratio=float(ratio),scaled_absrel=float(np.mean(abs(ps-g)/g)),scaled_delta1=float(np.mean(np.maximum(ps/g,g/ps)<1.25))))
   if j==0 and zoom in (1.,2.): np.savez_compressed(f'{OUT}/example_{model_name}_{zoom}.npz',rgb=np.asarray(im),gt=target,pred=pred)
  if (j+1)%10==0 or j==0: log(f'{model_name}: {j+1}/{n}')
 del model

with open(OUT+'/per_image.csv','w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
summary={'n':n,'seed':42,'dataset_revision':revision,'model_revision': '8078d68a9c75a972131914f6afd0c1723be0da7f','hardware':'box CPU (8 vCPU, 4 threads used), no GPU','versions':{p:importlib.metadata.version(p) for p in ['ultralytics','transformers','torch']},'wall_seconds':time.time()-t0,'groups':{}}
for model_name in models:
 groups={}
 base={r['index']:r['ratio'] for r in rows if r['model']==model_name and r['zoom']==1.}
 for z in [1.,1.5,2.]:
  rr=[r for r in rows if r['model']==model_name and r['zoom']==z]
  groups[str(z)]={k:float(np.mean([r[k] for r in rr])) for k in ['absrel','delta1','ratio','scaled_absrel','scaled_delta1']}
  groups[str(z)]['zoom_shift']=float(np.median([r['ratio']/base[r['index']] for r in rr]))
 summary['groups'][model_name]=groups
with open(OUT+'/summary.json','w') as f: json.dump(summary,f,indent=2)

log('Completed in %.1f seconds'%(time.time()-t0))
