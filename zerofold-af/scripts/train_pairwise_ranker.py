"""Train two frozen-ESMC pairwise preference heads from pairwise_preference_v1."""
import csv, gzip, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/processed_archive_v1'
PAIR=DATA/'pairwise_preference_v1/pairs.csv.gz'
OLD=DATA/'counterselection_esmc600m_v1'
OUT=ROOT/'models/pairwise_rank_multitask_v1'
CACHE=DATA/'pairwise_preference_v1/features'
AA='ACDEFGHIKLMNPQRSTVWY'

def save(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)

def build_features():
    CACHE.mkdir(parents=True,exist_ok=True)
    seq_path=CACHE/'sequences.txt';feat_path=CACHE/'mean_features.npy';meta=CACHE/'complete.json'
    pairs_path=CACHE/'pair_indices.npy';labels_path=CACHE/'pair_labels.npy';split_path=CACHE/'pair_splits.npy';target_path=CACHE/'pair_targets.npy'
    if not meta.exists():
        seq_to_id={};seqs=[];rows=0
        with gzip.open(PAIR,'rt') as f:
            for r in csv.DictReader(f):
                for k in ('sequence_1_heavy','sequence_1_light','sequence_2_heavy','sequence_2_light'):
                    s=r[k]
                    if s not in seq_to_id:seq_to_id[s]=len(seqs);seqs.append(s)
                rows+=1
        with seq_path.open('w') as f:f.write('\n'.join(seqs)+'\n')
        pairs=np.lib.format.open_memmap(pairs_path,mode='w+',dtype=np.int32,shape=(rows,4))
        labels=np.lib.format.open_memmap(labels_path,mode='w+',dtype=np.uint8,shape=(rows,))
        splits=np.lib.format.open_memmap(split_path,mode='w+',dtype=np.uint8,shape=(rows,))
        targets=np.lib.format.open_memmap(target_path,mode='w+',dtype=np.uint8,shape=(rows,))
        split_code={'train':0,'validation':1,'test':2};target_code={'HER2':0,'VEGF':1}
        with gzip.open(PAIR,'rt') as f:
            for i,r in enumerate(csv.DictReader(f)):
                pairs[i]=[seq_to_id[r[k]] for k in ('sequence_1_heavy','sequence_1_light','sequence_2_heavy','sequence_2_light')]
                labels[i]=int(r['preference']);splits[i]=split_code[r['split']];targets[i]=target_code[r['target']]
                if i and i%1000000==0:print('indexed pairs',i,flush=True)
        pairs.flush();labels.flush();splits.flush();targets.flush()
        save(meta,dict(pair_rows=rows,unique_chains=len(seqs),sequence_sha256=hashlib.sha256(seq_path.read_bytes()).hexdigest()))
    sequences=seq_path.read_text().splitlines();seq_to_id={s:i for i,s in enumerate(sequences)}
    sequence_digest=hashlib.sha256(seq_path.read_bytes()).hexdigest()
    feature_done=CACHE/'features_complete.json'
    if feature_done.exists() and json.loads(feature_done.read_text()).get('sequence_sha256')==sequence_digest:
        print('reusing completed frozen ESMC feature cache',flush=True)
        return sequences
    features=np.lib.format.open_memmap(feat_path,mode='w+' if not feat_path.exists() else 'r+',dtype=np.float16,shape=(len(sequences),1152))
    # Seed feature rows from the existing exact-sequence ESMC cache.
    old_ids={}
    with open(DATA/'counterselection_v1/paired_labels.csv') as f:
        from numpy.lib.format import open_memmap
        ids=np.load(OLD/'pair_chain_ids.npy',mmap_mode='r')
        for row,chain_ids in zip(csv.DictReader(f),ids):
            for s,i in ((row['vh'],int(chain_ids[0])),(row['vl'],int(chain_ids[1]))):old_ids.setdefault(s,i)
    old_features=np.load(OLD/'features.npy',mmap_mode='r');missing=[]
    for i,s in enumerate(sequences):
        j=old_ids.get(s)
        if j is None:missing.append(i)
        else:features[i]=old_features[j]
    print('unique chains',len(sequences),'reused',len(sequences)-len(missing),'to encode',len(missing),flush=True)
    if missing:
        from esm.models.esmc import ESMC
        from esm.tokenization import get_esmc_model_tokenizers
        tokenizer=get_esmc_model_tokenizers()
        encoder=ESMC(d_model=1152,n_heads=18,n_layers=36,tokenizer=tokenizer,use_flash_attn=False).eval()
        encoder.load_state_dict(torch.load(ROOT.parent/'.research-tools/esmc-600m-2024-12/esmc_600m_2024_12_v0.pth',map_location='cpu',weights_only=True),strict=True)
        encoder.requires_grad_(False).cuda()
        for start in range(0,len(missing),16):
            ids_batch=missing[start:start+16];ss=[sequences[i] for i in ids_batch]
            tokens=tokenizer(ss,return_tensors='pt',padding=True)['input_ids'].cuda()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):z=encoder(sequence_tokens=tokens).embeddings
            for k,idx in enumerate(ids_batch):features[idx]=z[k,1:len(sequences[idx])+1].float().mean(0).cpu().numpy().astype(np.float16)
            if start and start%2048==0:features.flush();print('encoded',start,'/',len(missing),flush=True)
        features.flush();del encoder;torch.cuda.empty_cache()
    save(feature_done,dict(unique_chains=len(sequences),sequence_sha256=sequence_digest,feature='ESMC-600M mean residue embedding float16',source='reused exact cached embeddings plus ESMC inference',pair_rows=json.loads(meta.read_text())['pair_rows']))
    return sequences

class Head(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(2304,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,64),nn.GELU(),nn.Linear(64,2))
    def forward(self,x):return self.net(x).squeeze(-1)

def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42)
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required')
    begun=time.time();sequences=build_features();del sequences
    x=np.load(CACHE/'pair_indices.npy',mmap_mode='r');y=np.load(CACHE/'pair_labels.npy',mmap_mode='r');sp=np.load(CACHE/'pair_splits.npy',mmap_mode='r');tg=np.load(CACHE/'pair_targets.npy',mmap_mode='r');feat=np.load(CACHE/'mean_features.npy',mmap_mode='r')
    train=np.flatnonzero(sp==0);val=np.flatnonzero(sp==1);test=np.flatnonzero(sp==2)
    model=Head().cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01);best=float('inf');bad=0
    history=[];rng=np.random.default_rng(42);batch=512;epochs=50;patience=5
    names=('HER2','VEGF')
    save(OUT/'config.json',dict(data_file=str(PAIR),model='shared MLP trunk with simultaneous HER2/VEGF pairwise score outputs',
        label_mask='each pair contributes loss only to its labeled target',optimizer='AdamW lr=1e-4 weight_decay=.01',
        batch_size=batch,max_epochs=epochs,early_stopping='mean target-specific validation BCE patience=5',seed=42,
        targets=list(names),encoder='frozen ESMC-600M mean residue embedding'))
    def predict(indices):
        model.eval();scores=[];labels=[];targets=[]
        with torch.inference_mode():
            for start in range(0,len(indices),batch):
                ix=indices[start:start+batch];a=np.asarray(feat[x[ix,0]],np.float32);b=np.asarray(feat[x[ix,1]],np.float32);c=np.asarray(feat[x[ix,2]],np.float32);d=np.asarray(feat[x[ix,3]],np.float32)
                p=model(torch.from_numpy(np.concatenate([a,b],1)).cuda());q=model(torch.from_numpy(np.concatenate([c,d],1)).cuda())
                scores.extend((q-p).cpu().numpy());labels.extend(y[ix].tolist());targets.extend(tg[ix].tolist())
        return np.asarray(scores),np.asarray(labels),np.asarray(targets)
    for epoch in range(epochs):
        model.train();order=rng.permutation(len(train));loss_sum=0.;seen=0
        for start in range(0,len(order),batch):
            ix=train[order[start:start+batch]]
            a=np.asarray(feat[x[ix,0]],np.float32);b=np.asarray(feat[x[ix,1]],np.float32);c=np.asarray(feat[x[ix,2]],np.float32);d=np.asarray(feat[x[ix,3]],np.float32)
            s1=model(torch.from_numpy(np.concatenate([a,b],1)).cuda());s2=model(torch.from_numpy(np.concatenate([c,d],1)).cuda());diff=s2-s1
            target_ids=np.asarray(tg[ix],dtype=np.int64);labels=torch.zeros((len(ix),2),device='cuda');mask=torch.zeros_like(labels)
            row_ids=torch.arange(len(ix),device='cuda');labels[row_ids,torch.as_tensor(target_ids,device='cuda')]=torch.as_tensor(y[ix],device='cuda',dtype=torch.float32);mask[row_ids,torch.as_tensor(target_ids,device='cuda')]=1.
            loss_mat=F.binary_cross_entropy_with_logits(diff,labels,reduction='none');loss=(loss_mat*mask).sum()/mask.sum()
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            loss_sum+=float(loss.detach())*len(ix);seen+=len(ix)
            if start and start%(2000*batch)==0:print('joint','epoch',epoch+1,'step',start//batch,'loss',loss_sum/seen,flush=True)
        vs,vy,vt=predict(val);target_losses={};target_acc={}
        for target,name in enumerate(names):
            keep=vt==target;target_losses[name]=float(F.binary_cross_entropy_with_logits(torch.tensor(vs[keep,target]),torch.tensor(vy[keep],dtype=torch.float32)))
            target_acc[name]=float(accuracy_score(vy[keep],vs[keep,target]>0))
        vl=float(np.mean(list(target_losses.values())))
        history.append(dict(epoch=epoch+1,train_loss=loss_sum/seen,validation_loss=vl,validation_loss_by_target=target_losses,validation_accuracy_by_target=target_acc))
        print('joint validation',history[-1],flush=True)
        if vl<best:best=vl;bad=0;torch.save(model.state_dict(),OUT/'multitarget_best.pt')
        else:bad+=1
        if bad>=patience:break
    model.load_state_dict(torch.load(OUT/'multitarget_best.pt',map_location='cuda',weights_only=True));ts,ty,tt=predict(test);results={}
    for target,name in enumerate(names):
        keep=tt==target;results[name]=dict(n_train=int(np.sum(tg[train]==target)),n_validation=int(np.sum(tg[val]==target)),n_test=int(np.sum(tg[test]==target)),
            test_pairwise_accuracy=float(accuracy_score(ty[keep],ts[keep,target]>0)),test_auc=float(roc_auc_score(ty[keep],ts[keep,target])))
        save(OUT/f'{name.lower()}_results.json',results[name]);print(name,'test',results[name],flush=True)
    save(OUT/'results.json',dict(status='completed',elapsed_seconds=time.time()-begun,targets=results,history=history,
        encoder='frozen ESMC-600M',seed=42,architecture='shared trunk; simultaneous two-target output; masked pairwise BCE'))

if __name__=='__main__':main()
