"""Few-shot bH-1 adaptation with a variant-disjoint pairwise test set.

Ten named bH-1 variants form the support set. Fine-tuning pairs have both
endpoints in that set; evaluation pairs have neither endpoint in it.
Crossing pairs are excluded to prevent antibody-level leakage.
"""
import csv, hashlib, json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_pairwise_delta_classifier import DeltaComparator
from train_pairwise_ranker import CACHE

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/processed_archive_v1'
PAIR_DIR=DATA/'pairwise_preference_v1'
INPUT=PAIR_DIR/'bh1_test_pairs.csv'
FEATURE_DIR=PAIR_DIR/'features'
BASE_MODEL=ROOT/'models/pairwise_delta_classifier_v1/best_delta_comparator.pt'
OUT=ROOT/'models/bh1_10_variant_finetune_v1'
ENCODER_WEIGHTS=ROOT.parent/'.research-tools/esmc-600m-2024-12/esmc_600m_2024_12_v0.pth'
SUPPORT_VARIANTS={
    'bH1',
    'bH1_H_D98F','bH1_H_D98K','bH1_H_D98M','bH1_H_D98W','bH1_H_D98Y',
    'bH1_H_G99D','bH1_H_G99R','bH1_H_Y52R',
    'bH1_H_Y33W',
}


def chain_features(rows):
    seqs=sorted({r[k] for r in rows for k in ('better_heavy','better_light','worse_heavy','worse_light')})
    cache_seqs=(FEATURE_DIR/'sequences.txt').read_text().splitlines(); cache_ids={s:i for i,s in enumerate(cache_seqs)}
    cache=np.load(FEATURE_DIR/'mean_features.npy',mmap_mode='r')
    result={s:np.asarray(cache[cache_ids[s]],np.float32) for s in seqs if s in cache_ids}
    missing=[s for s in seqs if s not in cache_ids]
    saved=OUT/'bh1_chain_features.npz'
    if missing and saved.exists():
        old=np.load(saved)
        for s,z in zip(old['sequences'].tolist(),old['features']): result[s]=z.astype(np.float32)
        missing=[s for s in missing if s not in result]
    if missing:
        from esm.models.esmc import ESMC
        from esm.tokenization import get_esmc_model_tokenizers
        tokenizer=get_esmc_model_tokenizers(); encoder=ESMC(d_model=1152,n_heads=18,n_layers=36,tokenizer=tokenizer,use_flash_attn=False).eval()
        encoder.load_state_dict(torch.load(ENCODER_WEIGHTS,map_location='cpu',weights_only=True),strict=True); encoder.requires_grad_(False).cuda()
        for start in range(0,len(missing),16):
            batch=missing[start:start+16]; tokens=tokenizer(batch,return_tensors='pt',padding=True)['input_ids'].cuda()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16): z=encoder(sequence_tokens=tokens).embeddings
            for j,s in enumerate(batch): result[s]=z[j,1:len(s)+1].float().mean(0).cpu().numpy().astype(np.float32)
        del encoder; torch.cuda.empty_cache()
        all_saved=sorted(set(result)-set(cache_seqs))
        np.savez_compressed(saved,sequences=np.asarray(all_saved),features=np.stack([result[s] for s in all_saved]))
    return result,seqs,len(missing)


def deltas(rows,features):
    out=[]
    for r in rows:
        a=np.concatenate((features[r['better_heavy']],features[r['better_light']]))
        b=np.concatenate((features[r['worse_heavy']],features[r['worse_light']]))
        out.append(a-b)
    return np.asarray(out,np.float32)


def predict(model, rows, features, device):
    if not rows: return np.empty((0,),dtype=np.int64)
    target_id={'HER2':0,'VEGF':1}; pred=[]
    model.eval()
    with torch.inference_mode():
        for start in range(0,len(rows),512):
            batch=rows[start:start+512]; x=torch.from_numpy(deltas(batch,features)).to(device)
            z=model(x).cpu().numpy()
            for j,r in enumerate(batch): pred.append(int(np.argmax(z[j,target_id[r['target']]])))
    return np.asarray(pred,dtype=np.int64)


def main():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required')
    OUT.mkdir(parents=True,exist_ok=True)
    with INPUT.open() as f: rows=list(csv.DictReader(f))
    available={r[k] for r in rows for k in ('better_variant','worse_variant')}
    absent=sorted(SUPPORT_VARIANTS-available)
    if absent: raise ValueError(f'Support variants absent from measured pair data: {absent}')
    train=[]; test=[]; crossing=[]
    for r in rows:
        a=r['better_variant'] in SUPPORT_VARIANTS; b=r['worse_variant'] in SUPPORT_VARIANTS
        if a and b: train.append(r)
        elif not a and not b: test.append(r)
        else: crossing.append(r)
    counts={t:{'support_pairs':sum(r['target']==t for r in train),'test_pairs':sum(r['target']==t for r in test),
        'crossing_pairs_excluded':sum(r['target']==t for r in crossing),
        'support_variants':len({r[k] for r in train if r['target']==t for k in ('better_variant','worse_variant')}),
        'test_variants':len({r[k] for r in test if r['target']==t for k in ('better_variant','worse_variant')})} for t in ('HER2','VEGF')}
    features,all_seqs,encoded=chain_features(rows)
    device=torch.device('cuda'); base=DeltaComparator().to(device); base.load_state_dict(torch.load(BASE_MODEL,map_location=device,weights_only=True),strict=True)
    initial={t:predict(base,[r for r in test if r['target']==t],features,device) for t in ('HER2','VEGF')}

    tuned=DeltaComparator().to(device); tuned.load_state_dict(torch.load(BASE_MODEL,map_location=device,weights_only=True),strict=True)
    # Few-shot adaptation is restricted to the target-specific output projection;
    # the ESMC features and comparison trunk remain frozen.
    for p in tuned.parameters(): p.requires_grad_(False)
    head=tuned.net[-1]; head.weight.requires_grad_(True)
    base_weight=head.weight.detach().clone()
    optimizer=torch.optim.AdamW([head.weight],lr=5e-4,weight_decay=.05)
    target_id={'HER2':0,'VEGF':1}; x=torch.from_numpy(deltas(train,features)).to(device)
    task=torch.tensor([target_id[r['target']] for r in train],device=device,dtype=torch.long)
    # The supplied pair table puts the experimentally stronger antibody first.
    labels=torch.ones(len(train),device=device,dtype=torch.long)
    history=[]
    for epoch in range(20):
        tuned.eval(); logits=tuned(x); losses=[]
        for t in (0,1):
            use=task==t
            if torch.any(use): losses.append(F.cross_entropy(logits[use,t,:],labels[use]))
        anchor=F.mse_loss(head.weight,base_weight)
        loss=torch.stack(losses).mean()+.1*anchor
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        history.append({'epoch':epoch+1,'support_loss':float(loss.detach()),'anchor_penalty':float(anchor.detach())})
    after={t:predict(tuned,[r for r in test if r['target']==t],features,device) for t in ('HER2','VEGF')}
    summary={'status':'completed','protocol':'10 fixed bH-1 variants for fine-tuning; test pairs have both variants outside support; crossing pairs excluded',
        'support_variants':sorted(SUPPORT_VARIANTS),'variant_split_seed':None,'total_pair_rows':len(rows),
        'n_support_pair_rows':len(train),'n_test_pair_rows':len(test),'n_crossing_pair_rows_excluded':len(crossing),
        'n_chains_encoded_now':encoded,'base_checkpoint':str(BASE_MODEL),'fine_tuning':'final target output weights only; frozen ESMC embeddings and comparator trunk; 20 epochs; lr=5e-4; weight decay=.05; anchor MSE coefficient=.1',
        'class_definition':{'0':'sequence 1 weaker; sequence 2 stronger','1':'sequence 1 stronger; sequence 2 weaker'},
        'targets':{},'history':history}
    scored=[]
    for t in ('HER2','VEGF'):
        group=[r for r in test if r['target']==t]; before=initial[t]; after_t=after[t]
        summary['targets'][t]={**counts[t],'baseline_accuracy':float(np.mean(before==1)),'finetuned_accuracy':float(np.mean(after_t==1)),
            'baseline_correct':int(np.sum(before==1)),'finetuned_correct':int(np.sum(after_t==1))}
        for r,p0,p1 in zip(group,before,after_t):
            item=dict(r); item.update(baseline_predicted_class=int(p0),baseline_correct=int(p0==1),
                finetuned_predicted_class=int(p1),finetuned_correct=int(p1==1)); scored.append(item)
    with (OUT/'heldout_bh1_pairs_scored.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(scored[0])); w.writeheader(); w.writerows(scored)
    torch.save(tuned.state_dict(),OUT/'finetuned_delta_comparator.pt')
    summary['base_sha256']=hashlib.sha256(BASE_MODEL.read_bytes()).hexdigest()
    (OUT/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
