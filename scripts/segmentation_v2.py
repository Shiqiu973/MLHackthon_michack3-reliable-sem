## purely claude generated code
import gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

VIEWS = ['bse_high','bse_low','se_high','se_low']

def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.ReLU(),nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.ReLU())

def up(x, size):
    return F.interpolate(x,size=size,mode='bilinear',align_corners=False)

class UNetV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1=block(1,16); self.e2=block(16,32); self.e3=block(32,64); self.b=block(64,128)
        self.d3=block(192,64); self.d2=block(96,32); self.d1=block(48,16); self.out=nn.Conv2d(16,1,1)
    def forward(self,x):
        a=self.e1(x); b=self.e2(F.max_pool2d(a,2)); c=self.e3(F.max_pool2d(b,2)); z=self.b(F.max_pool2d(c,2))
        for skip,dec in [(c,self.d3),(b,self.d2),(a,self.d1)]:
            z=dec(torch.cat([up(z,skip.shape[-2:]),skip],1))
        return self.out(z)

class DinoV2(nn.Module):
    def __init__(self,backbone):
        super().__init__(); self.backbone=backbone.requires_grad_(False).eval()
        self.local=block(1,16); self.local2=block(16,32)
        self.proj=nn.Conv2d(384,32,1); self.dec2=block(64,32); self.dec1=block(48,16); self.out=nn.Conv2d(16,1,1)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]); self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
    def forward(self,x):
        h,w=x.shape[-2:]; self.backbone.eval()
        with torch.no_grad():
            t=self.backbone.forward_features((x.repeat(1,3,1,1)-self.mean)/self.std)['x_norm_patchtokens']
            t=t.transpose(1,2).reshape(x.shape[0],384,h//14,w//14)
        a=self.local(x); b=self.local2(F.avg_pool2d(a,2)); z=self.proj(t)
        z=self.dec2(torch.cat([up(z,b.shape[-2:]),b],1)); z=self.dec1(torch.cat([up(z,a.shape[-2:]),a],1))
        return self.out(z)

def normalize(image):
    a=np.asarray(image); sample=a[::max(1,a.shape[0]//512),::max(1,a.shape[1]//512)]
    lo,hi=np.percentile(sample,[1,99]); return np.clip((a.astype(np.float32)-lo)/max(hi-lo,1e-6),0,1)

def loss_fn(z,y):
    p=z.sigmoid(); return F.binary_cross_entropy_with_logits(z,y)+1-(2*(p*y).sum()+1e-6)/(p.sum()+y.sum()+1e-6)

def patch(dataset,region,view,size,rng,augment=False):
    roi=region['roi']; a=normalize(dataset.image(roi,view)); y=np.asarray(dataset.label(roi))>0
    assert a.ndim==2 and a.shape==y.shape
    h,w=a.shape; i=int(rng.integers(max(h-size,0)+1)); j=int(rng.integers(max(w-size,0)+1))
    a=a[i:i+size,j:j+size]; y=y[i:i+size,j:j+size]; pad=((0,size-a.shape[0]),(0,size-a.shape[1]))
    a=np.pad(a,pad,mode='edge'); y=np.pad(y,pad,mode='edge')
    if augment:
        k=int(rng.integers(4)); a=np.rot90(a,k); y=np.rot90(y,k)
        if rng.random()<.5: a=a[:,::-1]; y=y[:,::-1]
        a=np.clip(a*rng.uniform(.85,1.15)+rng.uniform(-.08,.08),0,1)
    return torch.from_numpy(np.array(a,dtype=np.float32,copy=True))[None,None],torch.from_numpy(np.array(y,dtype=np.float32,copy=True))[None,None]

@torch.inference_mode()
def predict(model,image,size):
    a=normalize(image); h,w=a.shape; sums=np.zeros_like(a); weights=np.zeros_like(a)
    window=np.maximum(np.outer(np.hanning(size),np.hanning(size)),.01).astype(np.float32)
    def starts(n): return sorted(set(list(range(0,max(n-size,0)+1,size//2))+[max(n-size,0)]))
    device=next(model.parameters()).device; model.eval()
    for i in starts(h):
        for j in starts(w):
            p=a[i:i+size,j:j+size]; ph,pw=p.shape; p=np.pad(p,((0,size-ph),(0,size-pw)),mode='edge')
            x = torch.from_numpy(p).float()[None, None].to(device)

            z = model(x).sigmoid()[0, 0].cpu().numpy()[:ph, :pw]

            weight = window[:ph, :pw]
            sums[i:i+ph,j:j+pw]+=z*weight; weights[i:i+ph,j:j+pw]+=weight
    prob=sums/weights; return prob>=.5,prob,1-2*np.abs(prob-.5)

def metrics(mask,y):
    return float(abs(mask.mean()-y.mean())*100),float((2*np.logical_and(mask,y).sum()+1e-8)/(mask.sum()+y.sum()+1e-8))

def run(dataset,output,views=VIEWS,fold_ids=None,methods=('unet','dino'),epochs=40,steps=64,device='cpu',val_patches=16):
    torch.set_num_threads(2); device=torch.device(device); root=Path(output)/'segmentation_v2'; root.mkdir(parents=True,exist_ok=True)
    folds=list(dataset.folds()); backbone=None
    for fold,(held,train,test) in enumerate(folds):
        if fold_ids is not None and fold not in fold_ids: continue
        train=list(train); test=list(test); rng=np.random.default_rng(42+fold); order=rng.permutation(len(train)); nval=max(1,len(train)//4)
        assert len(train)>nval,'Need at least two training ROIs'
        fit=[train[i] for i in order[nval:]]; val=[train[i] for i in order[:nval]]
        assert not ({r['roi'] for r in fit}&{r['roi'] for r in val+test})
        assert not ({r['roi'] for r in val}&{r['roi'] for r in test})
        for view in views:
            for method in methods:
                torch.manual_seed(42+fold); rng=np.random.default_rng(42+fold)
                folder=root/method/view/f'fold_{fold}'; folder.mkdir(parents=True,exist_ok=True)
                if method=='dino' and backbone is None: backbone=torch.hub.load('facebookresearch/dinov2','dinov2_vits14').to(device).eval()
                size=256 if method=='unet' else 224
                model=(UNetV2() if method=='unet' else DinoV2(backbone)).to(device)
                opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
                # Fixed validation patches, separate ROIs; bounded memory.
                vrng=np.random.default_rng(100+fold); fixed=[patch(dataset,val[k%len(val)],view,size,vrng) for k in range(val_patches)]
                history=[]; best=float('inf')
                for epoch in range(1,epochs+1):
                    model.train(); losses=[]
                    for _ in range(steps):
                        x,y=patch(dataset,fit[int(rng.integers(len(fit)))],view,size,rng,True); x=x.to(device); y=y.to(device)
                        opt.zero_grad(set_to_none=True); loss=loss_fn(model(x),y); loss.backward(); opt.step(); losses.append(loss.item())
                    model.eval(); vl=[]; vd=[]; vm=[]
                    with torch.no_grad():
                        for x,y in fixed:
                            x=x.to(device); y=y.to(device); z=model(x); vl.append(loss_fn(z,y).item()); m=z.sigmoid()>=.5
                            err,dice=metrics(m.cpu().numpy(),y.cpu().numpy()>0); vm.append(err); vd.append(dice)
                    row=dict(epoch=epoch,train_loss=np.mean(losses),val_loss=np.mean(vl),val_dice=np.mean(vd),val_mae_pp=np.mean(vm)); history.append(row)
                    pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
                    if row['val_loss']<best:
                        best=row['val_loss']; state={k:v.detach().cpu() for k,v in model.state_dict().items() if not k.startswith('backbone.')}
                        torch.save(dict(state=state,method=method,view=view,fold=fold,held_out=str(held),epoch=epoch,fit_rois=[r['roi'] for r in fit],val_rois=[r['roi'] for r in val]),folder/'best.pt')
                    print(f'{method} {view} fold {fold} epoch {epoch}/{epochs}: train {row["train_loss"]:.4f} val {row["val_loss"]:.4f} Dice {row["val_dice"]:.3f} MAE {row["val_mae_pp"]:.2f}',flush=True)
                plot_history(folder/'history.csv',show=False)
                ck=torch.load(folder/'best.pt',map_location=device); model.load_state_dict(ck['state'],strict=(method=='unet')); model.eval()
                rows=[]
                for r in test:
                    roi=r['roi']; mask,prob,unc=predict(model,dataset.image(roi,view),size); y=dataset.label(roi)>0; err,dice=metrics(mask,y)
                    rows.append(dict(model=method,view=view,fold=fold,specimen=held,roi=roi,mae_pp=err,dice=dice,gt_fraction=y.mean(),pred_fraction=mask.mean())); del mask,prob,unc,y
                pd.DataFrame(rows).to_csv(folder/'test.csv',index=False); del model,opt,fixed,ck; gc.collect()
    return summarize(output)

def plot_history(path,show=True):
    path=Path(path); df=pd.read_csv(path); fig,ax=plt.subplots(1,3,figsize=(12,3.5)); best=df.loc[df.val_loss.idxmin(),'epoch']
    ax[0].plot(df.epoch,df.train_loss,label='Train'); ax[0].plot(df.epoch,df.val_loss,label='Validation'); ax[0].legend(); ax[0].set_ylabel('BCE + Dice loss')
    ax[1].plot(df.epoch,df.val_dice); ax[1].set_ylabel('Validation Dice'); ax[2].plot(df.epoch,df.val_mae_pp); ax[2].set_ylabel('Validation patch MAE (pp)')
    for a in ax: a.axvline(best,ls='--',color='gray'); a.set_xlabel('Epoch')
    fig.tight_layout(); fig.savefig(path.parent/'loss_curves.png',dpi=160)
    if show: plt.show()
    plt.close(fig)

def summarize(output):
    root=Path(output)/'segmentation_v2'; paths=list(root.glob('*/*/fold_*/test.csv'))
    if not paths: return pd.DataFrame()
    df=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True); df.to_csv(root/'results.csv',index=False)
    folds=df.groupby(['model','view','fold'])[['mae_pp','dice']].mean(); summary=folds.groupby(['model','view']).agg(['mean','std','count']); summary.to_csv(root/'summary.csv'); return summary
