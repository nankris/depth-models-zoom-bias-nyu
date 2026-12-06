import json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p = str(Path(os.environ.get('VX_OUT', Path(__file__).resolve().parent / 'results')).resolve())
s=json.load(open(p+'/summary.json')); models=list(s['groups']); zs=['1.0','1.5','2.0']
x=np.arange(len(models)); width=.23
fig,ax=plt.subplots(figsize=(10,5))
for i,z in enumerate(zs): ax.bar(x+(i-1)*width,[s['groups'][m][z]['ratio'] for m in models],width,label=f'{z}×')
ax.axhline(1,color='black',linestyle='--',linewidth=1); ax.set_ylabel('Mean per-image median(prediction / ground truth)'); ax.set_xticks(x,models,rotation=10); ax.legend(title='Digital zoom'); ax.set_title('Depth scale bias across digital zoom levels'); fig.tight_layout(); fig.savefig(p+'/zoom_bias.png',dpi=180); plt.close(fig)
# Example RGB/GT/prediction grids are not shipped: the original NYU Depth V2 licence
# could not be verified. After a local run that writes the npz files, this block
# rebuilds results/example.png.
m=models[0]
full_path=f'{p}/example_{m}_1.0.npz'; zoom_path=f'{p}/example_{m}_2.0.npz'
if os.path.isfile(full_path) and os.path.isfile(zoom_path):
 full=np.load(full_path); zoom=np.load(zoom_path)
 fig,ax=plt.subplots(2,3,figsize=(12,7))
 for row,(d,label) in enumerate([(full,'Full'),(zoom,'2× crop')]):
  ax[row,0].imshow(d['rgb']); ax[row,0].set_title(label+' RGB')
  ax[row,1].imshow(d['gt'],cmap='magma',vmin=0,vmax=10); ax[row,1].set_title('Ground truth (m)')
  im=ax[row,2].imshow(d['pred'],cmap='magma',vmin=0,vmax=10); ax[row,2].set_title(m+' prediction (m)')
  for a in ax[row]: a.axis('off')
 fig.colorbar(im,ax=ax.ravel().tolist(),label='Depth (m)',shrink=.7); fig.savefig(p+'/example.png',dpi=150,bbox_inches='tight'); plt.close(fig)
else:
 print('Skipping example.png; npz files are not in the repo (NYU licence unverified).')
