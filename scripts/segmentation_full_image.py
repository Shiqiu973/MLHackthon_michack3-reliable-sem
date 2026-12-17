"""Whole-ROI CPU training. Requires segmentation_v2.py alongside this file."""
from pathlib import Path
import gc
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from segmentation_v2 import DinoV2, block, up, loss_fn, metrics, normalize, VIEWS

class FullUNet(nn.Module):
    def __init__(self,c=8):
        super().__init__()
        self.e1=block(1,c); self.e2=block(c,2*c); self.e3=block(2*c,4*c); self.b=block(4*c,8*c)
        self.d3=block(12*c,4*c); self.d2=block(6*c,2*c); self.d1=block(3*c,c); self.out=nn.Conv2d(c,1,1)
    def forward(self,x):
        a=self.e1(x); b=self.e2(F.max_pool2d(a,2)); c=self.e3(F.max_pool2d(b,2)); z=self.b(F.max_pool2d(c,2))
        for skip,dec in [(c,self.d3),(b,self.d2),(a,self.d1)]: z=dec(torch.cat([up(z,skip.shape[-2:]),skip],1))
        return self.out(z)

def image_tensor(image,size):
    a=np.asarray(normalize(image),dtype=np.float32)
    if a.ndim!=2 or a.shape[0]!=a.shape[1]: raise ValueError('Expected square grayscale ROI')
    x=torch.from_numpy(a)[None,None]
    return F.interpolate(x,size=(size,size),mode='bilinear',align_corners=False,antialias=True) if a.shape!=(size,size) else x

def sample(dataset,r,view,size,rng=None):
    roi=r['roi']; x=image_tensor(dataset.image(roi,view),size)
    y=torch.from_numpy(np.asarray(dataset.label(roi)>0,dtype=np.float32))[None,None]
    y=F.interpolate(y,size=(size,size),mode='nearest')
    if rng is not None:
        k=int(rng.integers(4)); x=torch.rot90(x,k,(-2,-1)); y=torch.rot90(y,k,(-2,-1))
        if rng.random()<.5: x=x.flip(-1); y=y.flip(-1)
        x=(x*float(rng.uniform(.85,1.15))+float(rng.uniform(-.08,.08))).clamp(0,1)
    return x,y

@torch.inference_mode()
def predict(model,image,size):
    model.eval(); x=image_tensor(image,size); p=model(x).sigmoid(); p=up(p,image.shape)[0,0].numpy(); return p>=.5,p,1-2*np.abs(p-.5)

def backbone_load():
    return torch.hub.load('facebookresearch/dinov2','dinov2_vits14').cpu().eval()

def make_model(method,c,backbone):
    return FullUNet(c) if method=='unet' else DinoV2(backbone)

def load_model(path,backbone=None):
    ck=torch.load(path,map_location='cpu'); method=ck['method']
    if method=='dino' and backbone is None: backbone=backbone_load()
    model=make_model(method,ck['base_channels'],backbone); model.load_state_dict(ck['state'],strict=method=='unet'); return model.eval(),ck['image_size']

def threshold_model(dataset,train):
    from reliable_sem.core import ThresholdModel
    return ThresholdModel('fitted').fit(train,dataset.image,dataset.label)

def threshold_mask(model,image,view):
    from reliable_sem.core import normalize,otsu
    a=normalize(image); t,bright=model.parameters[view]; return (a>(otsu(a) if t is None else t))==bright

def record(method,view,fold,held,roi,mask,y):
    err,dice=metrics(mask,y); return dict(model=method,view=view,fold=fold,specimen=held,roi=roi,mae_pp=err,dice=dice,gt_fraction=y.mean(),pred_fraction=mask.mean())

def run(dataset,output,views=VIEWS,fold_ids=None,methods=('unet','dino'),epochs=50,unet_size=1024,dino_size=518,base_channels=8,threads=4):
    assert unet_size>=8 and unet_size%8==0 and dino_size%14==0 and base_channels%4==0
    torch.set_num_threads(threads); root=Path(output)/'segmentation_full_image'; root.mkdir(parents=True,exist_ok=True)
    backbone=None; rows=[]; histories=[]
    for fold,(held,train,test) in enumerate(dataset.folds()):
        if fold_ids is not None and fold not in fold_ids: continue
        train=list(train); test=list(test); rng=np.random.default_rng(42+fold); order=rng.permutation(len(train)); nval=max(1,len(train)//4)
        assert len(train)>nval
        fit=[train[i] for i in order[nval:]]; val=[train[i] for i in order[:nval]]
        assert not ({r['roi'] for r in train}&{r['roi'] for r in test})
        baseline=threshold_model(dataset,train)
        for view in views:
            for r in test:
                roi=r['roi']; rows.append(record('threshold',view,fold,held,roi,threshold_mask(baseline,dataset.image(roi,view),view),dataset.label(roi)>0))
            for method in methods:
                rng=np.random.default_rng(42+fold); torch.manual_seed(42+fold)
                if method=='dino' and backbone is None: backbone=backbone_load()
                size=unet_size if method=='unet' else dino_size
                model=make_model(method,base_channels,backbone); opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
                folder=root/method/view/f'fold_{fold}'; folder.mkdir(parents=True,exist_ok=True); history=[]; best=float('inf')
                for epoch in range(1,epochs+1):
                    model.train(); losses=[]
                    for i in rng.permutation(len(fit)):
                        x,y=sample(dataset,fit[i],view,size,rng); opt.zero_grad(set_to_none=True); loss=loss_fn(model(x),y); loss.backward(); opt.step(); losses.append(loss.item()); del x,y,loss
                    model.eval(); vl=[]; vd=[]; vm=[]
                    with torch.no_grad():
                        for r in val:
                            x,y=sample(dataset,r,view,size); z=model(x); vl.append(loss_fn(z,y).item()); gt=dataset.label(r['roi'])>0; mask=up(z.sigmoid(),gt.shape)[0,0].numpy()>=.5; err,dice=metrics(mask,gt); vd.append(dice); vm.append(err); del x,y,z,gt,mask
                    row=dict(model=method,view=view,fold=fold,epoch=epoch,train_loss=np.mean(losses),val_loss=np.mean(vl),val_dice=np.mean(vd),val_mae_pp=np.mean(vm)); history.append(row)
                    pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
                    if row['val_loss']<best:
                        best=row['val_loss']; torch.save(dict(state={k:v.detach().cpu() for k,v in model.state_dict().items() if not k.startswith('backbone.')},method=method,base_channels=base_channels,image_size=size,epoch=epoch),folder/'best.pt')
                    print(f'{method} {view} fold {fold} epoch {epoch}/{epochs}: train={row["train_loss"]:.4f} val={row["val_loss"]:.4f} dice={row["val_dice"]:.3f}',flush=True)
                histories.extend(history); del model,opt; gc.collect(); model,size=load_model(folder/'best.pt',backbone)
                test_rows=[]
                for r in test:
                    roi=r['roi']; mask,p,u=predict(model,dataset.image(roi,view),size); test_rows.append(record(method,view,fold,held,roi,mask,dataset.label(roi)>0)); del mask,p,u
                rows.extend(test_rows); pd.DataFrame(test_rows).to_csv(folder/'test.csv',index=False); del model; gc.collect()
    df=pd.DataFrame(rows); df.to_csv(root/'results.csv',index=False); pd.DataFrame(histories).to_csv(root/'history.csv',index=False)
    return df.groupby(['model','view','fold'])[['mae_pp','dice']].mean().groupby(['model','view']).agg(['mean','std','count'])

def plot_comparison(output):
    root=Path(output)/'segmentation_full_image'; h=pd.read_csv(root/'history.csv'); df=pd.read_csv(root/'results.csv'); views=[v for v in VIEWS if v in df.view.unique()]
    fig,axes=plt.subplots(len(views),4,figsize=(16,3*len(views)),squeeze=False)
    for i,v in enumerate(views):
        for j,m in enumerate(['train_loss','val_loss','val_dice','val_mae_pp']):
            ax=axes[i,j]
            for method,s in h[h.view==v].groupby('model'):
                a=s.groupby('epoch')[m].agg(['mean','std']); x=a.index.to_numpy(); y=a['mean'].to_numpy(); sd=a['std'].fillna(0).to_numpy(); ax.plot(x,y,label=method); ax.fill_between(x,y-sd,y+sd,alpha=.15)
            ax.set(title=f'{v}: {m}',xlabel='Epoch'); ax.legend()
    fig.tight_layout(); fig.savefig(root/'training_curves.png',dpi=180); plt.show(); plt.close(fig)
    f=df.groupby(['view','model','fold'])[['mae_pp','dice']].mean().reset_index(); fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,m in zip(axes,['mae_pp','dice']):
        p=f.pivot_table(index='view',columns='model',values=m,aggfunc='mean').reindex(views); s=f.pivot_table(index='view',columns='model',values=m,aggfunc='std').reindex(index=p.index,columns=p.columns).fillna(0); p.plot.bar(ax=ax,yerr=s,rot=0,capsize=3); ax.set_ylabel(m)
    fig.tight_layout(); fig.savefig(root/'performance.png',dpi=180); plt.show(); plt.close(fig)

def visualize_comparison(dataset,output,fold=0,roi_idx=0):
    root=Path(output)/'segmentation_full_image'; held,train,test=list(dataset.folds())[fold]; roi=list(test)[roi_idx]['roi']; gt=dataset.label(roi)>0; baseline=threshold_model(dataset,list(train)); backbone=backbone_load(); fig,axes=plt.subplots(4,5,figsize=(17,13))
    for i,v in enumerate(VIEWS):
        image=dataset.image(roi,v); axes[i,0].imshow(image,cmap='gray'); axes[i,0].set_title(v); axes[i,1].imshow(gt,cmap='gray'); axes[i,1].set_title(f'GT {gt.mean()*100:.1f}%')
        for j,m in enumerate(['threshold','unet','dino'],2):
            if m=='threshold': mask=threshold_mask(baseline,image,v)
            else:
                model,size=load_model(root/m/v/f'fold_{fold}'/'best.pt',backbone); mask,p,u=predict(model,image,size); del model,p,u
            err,dice=metrics(mask,gt); axes[i,j].imshow(mask,cmap='gray',vmin=0,vmax=1); axes[i,j].set_title(f'{m}: {mask.mean()*100:.1f}%\nMAE {err:.2f} pp | Dice {dice:.3f}')
        for ax in axes[i]: ax.axis('off')
    fig.suptitle(f'{held}: {roi}'); fig.tight_layout(); fig.savefig(root/f'visualization_{fold}_{roi_idx}.png',dpi=180); plt.show(); plt.close(fig)
