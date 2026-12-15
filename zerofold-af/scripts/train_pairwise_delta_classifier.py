"""Train an order-equivariant direct pair classifier on antibody embedding deltas.

Class 0: sequence 1 is weaker; class 1: sequence 1 is stronger.
The model never concatenates the two antibody vectors. It classifies their
difference and antisymmetrizes the margin so swapping the pair flips the class.
"""
import hashlib, json, time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, roc_auc_score

from train_pairwise_ranker import ROOT, PAIR, CACHE, build_features

OUT = ROOT / 'models/pairwise_delta_classifier_v1'


def save(path, obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2)); tmp.replace(path)


def antibody_delta(indices, chain_indices, features):
    vh1=np.asarray(features[chain_indices[indices,0]],np.float32)
    vl1=np.asarray(features[chain_indices[indices,1]],np.float32)
    vh2=np.asarray(features[chain_indices[indices,2]],np.float32)
    vl2=np.asarray(features[chain_indices[indices,3]],np.float32)
    # Pooling is already represented by each chain mean. Join VH+VL within
    # each antibody, then subtract antibody 2 from antibody 1.
    return np.concatenate((vh1,vl1),axis=1)-np.concatenate((vh2,vl2),axis=1)


class DeltaComparator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(2304,256),nn.GELU(),nn.Dropout(.2),
                               nn.Linear(256,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,2))

    def forward(self, delta):
        margin=.5*(self.net(delta)-self.net(-delta)) # [batch, target]
        return torch.stack((-margin,margin),dim=-1) # [batch, target, class]


def main():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required')
    OUT.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4); torch.manual_seed(42); np.random.seed(42)
    begun=time.time(); build_features()
    x=np.load(CACHE/'pair_indices.npy',mmap_mode='r')
    preference=np.load(CACHE/'pair_labels.npy',mmap_mode='r')
    splits=np.load(CACHE/'pair_splits.npy',mmap_mode='r')
    targets=np.load(CACHE/'pair_targets.npy',mmap_mode='r')
    features=np.load(CACHE/'mean_features.npy',mmap_mode='r')
    labels=1-preference # class 1 = sequence 1 is experimentally better
    train=np.flatnonzero(splits==0); val=np.flatnonzero(splits==1); test=np.flatnonzero(splits==2)
    model=DeltaComparator().cuda(); opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
    rng=np.random.default_rng(42); batch=512; epochs=50; patience=5; best=float('inf'); bad=0; history=[]
    target_names=('HER2','VEGF')
    digest=hashlib.sha256()
    with PAIR.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): digest.update(chunk)
    save(OUT/'config.json',{'dataset':str(PAIR),'data_sha256':digest.hexdigest(),
        'architecture':'frozen ESMC-600M mean VH/VL embeddings; delta=(VH1,VL1)-(VH2,VL2); antisymmetric two-target comparator',
        'class_definition':{'0':'sequence 1 weaker; sequence 2 stronger','1':'sequence 1 stronger; sequence 2 weaker'},
        'order_constraint':'P(class1|d)=1-P(class1|-d) by construction',
        'masked_loss':'each pair contributes CE only for its labeled target; target losses averaged equally per batch',
        'batch_size':batch,'max_epochs':epochs,'early_stopping':'mean target validation CE patience=5','seed':42})

    def predict(indices):
        model.eval(); logits=[]; ys=[]; ts=[]
        with torch.inference_mode():
            for start in range(0,len(indices),batch):
                ix=indices[start:start+batch]
                logits.extend(model(torch.from_numpy(antibody_delta(ix,x,features)).cuda()).cpu().numpy())
                ys.extend(labels[ix].tolist()); ts.extend(targets[ix].tolist())
        return np.asarray(logits),np.asarray(ys),np.asarray(ts)

    for epoch in range(epochs):
        model.train(); order=rng.permutation(len(train)); total=0.; seen=0
        for start in range(0,len(order),batch):
            ix=train[order[start:start+batch]]
            logits=model(torch.from_numpy(antibody_delta(ix,x,features)).cuda())
            task=torch.as_tensor(targets[ix].astype(np.int64),device='cuda')
            truth=torch.as_tensor(labels[ix].astype(np.int64),device='cuda')
            losses=[]
            for t in (0,1):
                use=task==t
                if torch.any(use): losses.append(F.cross_entropy(logits[use,t,:],truth[use]))
            loss=torch.stack(losses).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
            total+=float(loss.detach())*len(ix); seen+=len(ix)
            if start and start%(2000*batch)==0: print('epoch',epoch+1,'step',start//batch,'loss',total/seen,flush=True)
        vl,vy,vt=predict(val); task_metrics={}; losses=[]
        for t,name in enumerate(target_names):
            use=vt==t; z=vl[use,t,:]; truth=vy[use]
            ce=float(F.cross_entropy(torch.tensor(z),torch.tensor(truth,dtype=torch.long)))
            pred=z.argmax(1); losses.append(ce)
            task_metrics[name]={'n':int(use.sum()),'loss':ce,'accuracy':float(accuracy_score(truth,pred)),
                                'class1_auc':float(roc_auc_score(truth,z[:,1]))}
        val_loss=float(np.mean(losses)); row={'epoch':epoch+1,'train_loss':total/seen,'validation_loss':val_loss,'validation_by_target':task_metrics}
        history.append(row); print('validation',row,flush=True)
        if val_loss<best: best=val_loss; bad=0; torch.save(model.state_dict(),OUT/'best_delta_comparator.pt')
        else: bad+=1
        if bad>=patience: break
    model.load_state_dict(torch.load(OUT/'best_delta_comparator.pt',map_location='cuda',weights_only=True))
    z,ty,tt=predict(test); results={}
    for t,name in enumerate(target_names):
        use=tt==t; truth=ty[use]; logits=z[use,t,:]
        results[name]={'n_train':int(np.sum(targets[train]==t)),'n_validation':int(np.sum(targets[val]==t)),
            'n_test':int(use.sum()),'accuracy':float(accuracy_score(truth,logits.argmax(1))),
            'class1_auc':float(roc_auc_score(truth,logits[:,1]))}
        save(OUT/f'{name.lower()}_results.json',results[name]); print(name,'test',results[name],flush=True)
    save(OUT/'results.json',{'status':'completed','elapsed_seconds':time.time()-begun,
        'checkpoint_epoch':min(history,key=lambda r:r['validation_loss'])['epoch'],'history':history,
        'targets':results,'architecture':'direct pairwise delta classifier with exact swap equivariance'})


if __name__=='__main__': main()
