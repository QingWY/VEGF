"""Train separate HER2 and VEGF binary heads on binary_binding_v1."""
import csv, gzip, hashlib, json, time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data/processed_archive_v1'
BIN = DATA / 'binary_binding_v1'
PAIR_CACHE = DATA / 'pairwise_preference_v1/features'
CACHE = BIN / 'features'
OUT = ROOT / 'models/binary_binding_multitask_v1'
ENCODER_WEIGHTS = ROOT.parent / '.research-tools/esmc-600m-2024-12/esmc_600m_2024_12_v0.pth'


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def prepare_cache():
    CACHE.mkdir(parents=True, exist_ok=True)
    seq_file, feat_file, sample_file = CACHE/'sequences.txt', CACHE/'mean_features.npy', CACHE/'samples.json'
    if not sample_file.exists():
        sequences, ids = [], {}
        rows = 0
        with gzip.open(BIN/'binary_binding.csv.gz', 'rt') as f:
            for row in csv.DictReader(f):
                for key in ('vh', 'vl'):
                    if row[key] not in ids:
                        ids[row[key]] = len(sequences); sequences.append(row[key])
                rows += 1
        seq_file.write_text('\n'.join(sequences)+'\n')
        x = np.lib.format.open_memmap(CACHE/'sample_chains.npy', mode='w+', dtype=np.int32, shape=(rows,2))
        y = np.lib.format.open_memmap(CACHE/'sample_labels.npy', mode='w+', dtype=np.uint8, shape=(rows,))
        split = np.lib.format.open_memmap(CACHE/'sample_splits.npy', mode='w+', dtype=np.uint8, shape=(rows,))
        target = np.lib.format.open_memmap(CACHE/'sample_targets.npy', mode='w+', dtype=np.uint8, shape=(rows,))
        sc = {'train':0, 'validation':1, 'test':2}; tc = {'HER2':0, 'VEGF':1}
        with gzip.open(BIN/'binary_binding.csv.gz', 'rt') as f:
            for i, row in enumerate(csv.DictReader(f)):
                x[i] = ids[row['vh']], ids[row['vl']]
                y[i], split[i], target[i] = int(row['label']), sc[row['split']], tc[row['target']]
        for a in (x,y,split,target): a.flush()
        digest = hashlib.sha256(seq_file.read_bytes()).hexdigest()
        save(sample_file, {'rows':rows,'unique_chains':len(sequences),'sequence_sha256':digest})
    else:
        sequences = seq_file.read_text().splitlines()
    sample_meta = json.loads(sample_file.read_text())
    digest = hashlib.sha256(seq_file.read_bytes()).hexdigest()
    if digest != sample_meta['sequence_sha256']:
        raise RuntimeError('Binary sample cache does not match sequence list')

    done = CACHE/'features_complete.json'
    if done.exists() and json.loads(done.read_text()).get('sequence_sha256') == digest:
        return
    pair_sequences = (PAIR_CACHE/'sequences.txt').read_text().splitlines()
    pair_ids = {s:i for i,s in enumerate(pair_sequences)}
    pair_features = np.load(PAIR_CACHE/'mean_features.npy', mmap_mode='r')
    features = np.lib.format.open_memmap(feat_file, mode='w+', dtype=np.float16, shape=(len(sequences),1152))
    missing = []
    for i, seq in enumerate(sequences):
        j = pair_ids.get(seq)
        if j is None: missing.append(i)
        else: features[i] = pair_features[j]
    print('binary unique chains',len(sequences),'reused',len(sequences)-len(missing),'to encode',len(missing),flush=True)
    if missing:
        from esm.models.esmc import ESMC
        from esm.tokenization import get_esmc_model_tokenizers
        tokenizer = get_esmc_model_tokenizers()
        encoder = ESMC(d_model=1152,n_heads=18,n_layers=36,tokenizer=tokenizer,use_flash_attn=False).eval()
        encoder.load_state_dict(torch.load(ENCODER_WEIGHTS,map_location='cpu',weights_only=True),strict=True)
        encoder.requires_grad_(False).cuda()
        for start in range(0,len(missing),16):
            batch_ids = missing[start:start+16]; batch = [sequences[i] for i in batch_ids]
            tokens = tokenizer(batch,return_tensors='pt',padding=True)['input_ids'].cuda()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16): z=encoder(sequence_tokens=tokens).embeddings
            for j,i in enumerate(batch_ids):
                features[i] = z[j,1:len(sequences[i])+1].float().mean(0).cpu().numpy().astype(np.float16)
            if start and start%2048==0: features.flush();print('encoded',start,'/',len(missing),flush=True)
        features.flush();del encoder;torch.cuda.empty_cache()
    save(done,{'unique_chains':len(sequences),'sequence_sha256':digest,'feature':'frozen ESMC-600M mean residue embedding float16'})


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(2304,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,64),nn.GELU(),nn.Linear(64,2))
    def forward(self,x): return self.net(x)


def main():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required')
    OUT.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4); torch.manual_seed(42); np.random.seed(42)
    begun=time.time(); prepare_cache()
    save(OUT/'config.json',{'dataset':str(BIN/'binary_binding.csv.gz'),'encoder':'frozen ESMC-600M mean residue embeddings',
        'model':'shared MLP trunk with simultaneous HER2/VEGF outputs on concatenated VH/VL embeddings',
        'label_mask':'each row contributes loss only to its labeled target','batch_size':1024,
        'max_epochs':50,'early_stopping':'validation BCE patience=5','seed':42,
        'data_audit':json.loads((BIN/'audit.json').read_text())})
    x=np.load(CACHE/'sample_chains.npy',mmap_mode='r'); y=np.load(CACHE/'sample_labels.npy',mmap_mode='r')
    split=np.load(CACHE/'sample_splits.npy',mmap_mode='r'); target=np.load(CACHE/'sample_targets.npy',mmap_mode='r')
    feat=np.load(CACHE/'mean_features.npy',mmap_mode='r'); results={}; names=('HER2','VEGF')
    train=np.flatnonzero(split==0); val=np.flatnonzero(split==1); test=np.flatnonzero(split==2)
    model=Head().cuda(); opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
    rng=np.random.default_rng(42); batch=1024; best=float('inf'); bad=0; history=[]
    def predict(indices):
        model.eval(); scores=[]
        with torch.inference_mode():
            for st in range(0,len(indices),batch):
                ix=indices[st:st+batch]; a=np.asarray(feat[x[ix,0]],np.float32); b=np.asarray(feat[x[ix,1]],np.float32)
                scores.extend(model(torch.from_numpy(np.concatenate([a,b],1)).cuda()).cpu().numpy())
        return np.asarray(scores)
    for epoch in range(50):
        model.train(); order=rng.permutation(len(train)); total=0.; seen=0
        for st in range(0,len(order),batch):
            ix=train[order[st:st+batch]]; a=np.asarray(feat[x[ix,0]],np.float32); b=np.asarray(feat[x[ix,1]],np.float32)
            inputs=torch.from_numpy(np.concatenate([a,b],1)).cuda(); target_ids=np.asarray(target[ix],dtype=np.int64)
            labels=torch.zeros((len(ix),2),device='cuda'); mask=torch.zeros_like(labels); row_ids=torch.arange(len(ix),device='cuda')
            target_tensor=torch.as_tensor(target_ids,device='cuda'); labels[row_ids,target_tensor]=torch.as_tensor(y[ix],device='cuda',dtype=torch.float32); mask[row_ids,target_tensor]=1.
            opt.zero_grad(set_to_none=True); loss_mat=F.binary_cross_entropy_with_logits(model(inputs),labels,reduction='none'); loss=(loss_mat*mask).sum()/mask.sum(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); total+=float(loss.detach())*len(ix); seen+=len(ix)
        vs=predict(val); target_losses={}; target_metrics={}
        for t,name in enumerate(names):
            keep=target[val]==t; vy=np.asarray(y[val[keep]],np.int32); prob=vs[keep,t]
            target_losses[name]=float(F.binary_cross_entropy_with_logits(torch.tensor(prob),torch.tensor(vy,dtype=torch.float32)))
            target_metrics[name]={'accuracy':float(accuracy_score(vy,prob>0)),'auroc':float(roc_auc_score(vy,prob))}
        vl=float(np.mean(list(target_losses.values()))); item={'epoch':epoch+1,'train_loss':total/seen,'validation_loss':vl,'validation_loss_by_target':target_losses,'validation_metrics_by_target':target_metrics}
        history.append(item); print('joint',item,flush=True)
        if vl<best: best=vl; bad=0; torch.save(model.state_dict(),OUT/'multitarget_best.pt')
        else: bad+=1
        if bad>=5: break
    model.load_state_dict(torch.load(OUT/'multitarget_best.pt',map_location='cuda',weights_only=True)); ts=predict(test)
    for t,name in enumerate(names):
        keep=target[test]==t; ty=np.asarray(y[test[keep]],np.int32); prob=ts[keep,t]
        results[name]={'n_train':int(np.sum(target[train]==t)),'n_validation':int(np.sum(target[val]==t)),'n_test':int(np.sum(target[test]==t)),
            'test_accuracy':float(accuracy_score(ty,prob>0)),'test_balanced_accuracy':float(balanced_accuracy_score(ty,prob>0)),
            'test_auroc':float(roc_auc_score(ty,prob))}
        save(OUT/f'{name.lower()}_results.json',results[name]); print(name,'test',results[name],flush=True)
    save(OUT/'results.json',{'status':'completed','elapsed_seconds':time.time()-begun,'encoder':'frozen ESMC-600M','targets':results,
        'history':history,'architecture':'shared trunk; simultaneous two-target output; masked BCE'})


if __name__=='__main__': main()
