"""Evaluate antisymmetric delta comparator on measured bH-1 variant pairs."""
import csv,hashlib,json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score

from train_pairwise_delta_classifier import DeltaComparator
from train_pairwise_ranker import CACHE

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/processed_archive_v1'
PAIR_DIR=DATA/'pairwise_preference_v1'
INPUT=PAIR_DIR/'bh1_test_pairs.csv'
FEATURE_DIR=PAIR_DIR/'features'
MODEL_DIR=ROOT/'models/pairwise_delta_classifier_v1'
WEIGHTS=MODEL_DIR/'best_delta_comparator.pt'
OUTPUT=MODEL_DIR/'bh1_pairs_scored.csv'
SUMMARY=MODEL_DIR/'bh1_metrics.json'
ENCODER_WEIGHTS=ROOT.parent/'.research-tools/esmc-600m-2024-12/esmc_600m_2024_12_v0.pth'


def main():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required')
    with INPUT.open() as f: rows=list(csv.DictReader(f))
    if not rows or any(float(r['score_difference'])<=0 for r in rows): raise ValueError('Expected measured better-first pair rows')
    seqs=sorted({r[k] for r in rows for k in ('better_heavy','better_light','worse_heavy','worse_light')})
    cached=(FEATURE_DIR/'sequences.txt').read_text().splitlines(); ids={s:i for i,s in enumerate(cached)}
    cache=np.load(FEATURE_DIR/'mean_features.npy',mmap_mode='r')
    vectors={s:np.asarray(cache[ids[s]],np.float32) for s in seqs if s in ids}; missing=[s for s in seqs if s not in ids]
    if missing:
        from esm.models.esmc import ESMC
        from esm.tokenization import get_esmc_model_tokenizers
        tok=get_esmc_model_tokenizers(); enc=ESMC(d_model=1152,n_heads=18,n_layers=36,tokenizer=tok,use_flash_attn=False).eval()
        enc.load_state_dict(torch.load(ENCODER_WEIGHTS,map_location='cpu',weights_only=True),strict=True); enc.requires_grad_(False).cuda()
        for start in range(0,len(missing),16):
            batch=missing[start:start+16]; ids_t=tok(batch,return_tensors='pt',padding=True)['input_ids'].cuda()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16): z=enc(sequence_tokens=ids_t).embeddings
            for i,s in enumerate(batch): vectors[s]=z[i,1:len(s)+1].float().mean(0).cpu().numpy().astype(np.float32)
        del enc; torch.cuda.empty_cache()
    model=DeltaComparator().cuda().eval(); model.load_state_dict(torch.load(WEIGHTS,map_location='cuda',weights_only=True),strict=True)
    target_id={'HER2':0,'VEGF':1}; scored=[]
    with torch.inference_mode():
        for start in range(0,len(rows),512):
            batch=rows[start:start+512]; delta=[]
            for r in batch:
                ab1=np.concatenate((vectors[r['better_heavy']],vectors[r['better_light']]))
                ab2=np.concatenate((vectors[r['worse_heavy']],vectors[r['worse_light']]))
                delta.append(ab1-ab2)
            logits=model(torch.from_numpy(np.stack(delta)).cuda()).cpu().numpy()
            for i,r in enumerate(batch):
                t=target_id[r['target']]; probs=torch.softmax(torch.tensor(logits[i,t]),dim=-1).numpy()
                item=dict(r); item.update(predicted_class=int(np.argmax(logits[i,t])),p_class0=float(probs[0]),p_class1=float(probs[1]),
                    margin=float(logits[i,t,1]-logits[i,t,0]),correct=int(np.argmax(logits[i,t])==1))
                scored.append(item)
    with OUTPUT.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(scored[0])); w.writeheader(); w.writerows(scored)
    seqs_train=(FEATURE_DIR/'sequences.txt').read_text().splitlines(); ix=np.load(FEATURE_DIR/'pair_indices.npy',mmap_mode='r'); sp=np.load(FEATURE_DIR/'pair_splits.npy',mmap_mode='r')
    train=np.flatnonzero(sp==0); train_h=np.unique(np.concatenate((ix[train,0],ix[train,2]))); train_hv={seqs_train[int(i)] for i in train_h}
    result={}
    for target in ('HER2','VEGF'):
        sel=[r for r in scored if r['target']==target]
        no=[r for r in sel if r['better_heavy'] not in train_hv and r['worse_heavy'] not in train_hv]
        assays={}
        for assay in sorted({r['assay'] for r in sel}):
            g=[r for r in sel if r['assay']==assay]
            assays[assay]={'n_pairs':len(g),'accuracy':float(np.mean([r['correct'] for r in g]))}
        result[target]={'n_pair_records':len(sel),'n_variants':len({r[k] for r in sel for k in ('better_variant','worse_variant')}),
            'correct':sum(r['correct'] for r in sel),'accuracy':float(np.mean([r['correct'] for r in sel])),
            'n_pairs_without_exact_training_VH_overlap':len(no),'accuracy_without_exact_training_VH_overlap':float(np.mean([r['correct'] for r in no])),
            'by_assay':assays}
    metrics={'status':'completed','evaluation':'bH-1 measured pairwise comparisons; experimentally better variant is sequence 1',
        'n_pair_records':len(scored),'n_unique_chains':len(seqs),'n_chains_encoded_now':len(missing),
        'model_weights':str(WEIGHTS),'model_sha256':hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
        'class_definition':{'0':'sequence 1 weaker; sequence 2 stronger','1':'sequence 1 stronger; sequence 2 weaker'},
        'swap_constraint':'The comparator guarantees swapping sequence order swaps class probabilities.',
        'targets':result,'interpretation':'Pair records share variants and are not independent observations.'}
    SUMMARY.write_text(json.dumps(metrics,indent=2)+'\n'); print(json.dumps(metrics,indent=2))


if __name__=='__main__': main()
