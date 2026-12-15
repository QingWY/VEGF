"""Evaluate the direct two-class pair classifier on bH-1 measurements."""
import csv, hashlib, json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score

from train_pairwise_classifier import PairClassifier, pair_features
from train_pairwise_ranker import CACHE

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data/processed_archive_v1'
PAIR_DIR = DATA / 'pairwise_preference_v1'
INPUT = PAIR_DIR / 'bh1_test_pairs.csv'
FEATURE_DIR = PAIR_DIR / 'features'
MODEL_DIR = ROOT / 'models/pairwise_classifier_v1'
WEIGHTS = MODEL_DIR / 'best_multitarget_classifier.pt'
OUTPUT = MODEL_DIR / 'bh1_pairs_scored.csv'
SUMMARY = MODEL_DIR / 'bh1_metrics.json'
ENCODER_WEIGHTS = ROOT.parent / '.research-tools/esmc-600m-2024-12/esmc_600m_2024_12_v0.pth'


def load_pair_rows():
    with INPUT.open() as f: rows = list(csv.DictReader(f))
    if not rows: raise RuntimeError(f'No rows in {INPUT}')
    if any(float(r['score_difference']) <= 0 for r in rows):
        raise ValueError('Expected positive measured better-vs-worse score differences')
    return rows


def main():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required')
    rows = load_pair_rows()
    seqs = sorted({r[k] for r in rows for k in ('better_heavy','better_light','worse_heavy','worse_light')})
    cached = (FEATURE_DIR/'sequences.txt').read_text().splitlines(); id_by_seq={s:i for i,s in enumerate(cached)}
    cache=np.load(FEATURE_DIR/'mean_features.npy',mmap_mode='r')
    vectors={s:np.asarray(cache[id_by_seq[s]],np.float32) for s in seqs if s in id_by_seq}
    missing=[s for s in seqs if s not in id_by_seq]
    if missing:
        from esm.models.esmc import ESMC
        from esm.tokenization import get_esmc_model_tokenizers
        tokenizer=get_esmc_model_tokenizers(); encoder=ESMC(d_model=1152,n_heads=18,n_layers=36,tokenizer=tokenizer,use_flash_attn=False).eval()
        encoder.load_state_dict(torch.load(ENCODER_WEIGHTS,map_location='cpu',weights_only=True),strict=True); encoder.requires_grad_(False).cuda()
        for start in range(0,len(missing),16):
            batch=missing[start:start+16]; tokens=tokenizer(batch,return_tensors='pt',padding=True)['input_ids'].cuda()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16): z=encoder(sequence_tokens=tokens).embeddings
            for j,s in enumerate(batch): vectors[s]=z[j,1:len(s)+1].float().mean(0).cpu().numpy().astype(np.float32)
        del encoder; torch.cuda.empty_cache()

    # Pair rows have measured-better antibody first and measured-weaker antibody second.
    # Thus the expected classifier output is class 1; after swapping order it is class 0.
    model=PairClassifier().cuda().eval(); model.load_state_dict(torch.load(WEIGHTS,map_location='cuda',weights_only=True),strict=True)
    target_ids={'HER2':0,'VEGF':1}; scored=[]
    with torch.inference_mode():
        for start in range(0,len(rows),512):
            batch=rows[start:start+512]
            ids=np.asarray([target_ids[r['target']] for r in batch],np.int64)
            fwd=[]; rev=[]
            for r in batch:
                fwd.append(np.concatenate((vectors[r['better_heavy']],vectors[r['better_light']],vectors[r['worse_heavy']],vectors[r['worse_light']])))
                rev.append(np.concatenate((vectors[r['worse_heavy']],vectors[r['worse_light']],vectors[r['better_heavy']],vectors[r['better_light']])))
            lf=model(torch.from_numpy(np.stack(fwd)).cuda()).cpu().numpy()
            lr=model(torch.from_numpy(np.stack(rev)).cuda()).cpu().numpy()
            for i,r in enumerate(batch):
                t=ids[i]; pf=torch.softmax(torch.tensor(lf[i,t]),dim=-1).numpy(); pr=torch.softmax(torch.tensor(lr[i,t]),dim=-1).numpy()
                item=dict(r); item.update(predicted_class=int(np.argmax(lf[i,t])),p_class0=float(pf[0]),p_class1=float(pf[1]),
                    reversed_predicted_class=int(np.argmax(lr[i,t])),reversed_p_class0=float(pr[0]),reversed_p_class1=float(pr[1]),
                    correct=int(np.argmax(lf[i,t])==1),reverse_correct=int(np.argmax(lr[i,t])==0),
                    swap_consistent=int(np.argmax(lf[i,t])==1 and np.argmax(lr[i,t])==0),
                    symmetrized_p_class1=float((pf[1]+pr[0])/2),
                    symmetrized_correct=int((pf[1]+pr[0])/2 > .5))
                for other,name in ((0,'HER2'),(1,'VEGF')):
                    prob=torch.softmax(torch.tensor(lf[i,other]),dim=-1).numpy(); item[f'{name.lower()}_p_class1']=float(prob[1])
                scored.append(item)

    with OUTPUT.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(scored[0])); w.writeheader(); w.writerows(scored)
    training_seqs=(FEATURE_DIR/'sequences.txt').read_text().splitlines()
    pair_indices=np.load(FEATURE_DIR/'pair_indices.npy',mmap_mode='r'); splits=np.load(FEATURE_DIR/'pair_splits.npy',mmap_mode='r')
    train=np.flatnonzero(splits==0); train_h_ids=np.unique(np.concatenate((pair_indices[train,0],pair_indices[train,2])))
    train_heavy={training_seqs[int(i)] for i in train_h_ids}
    result={}
    for target in ('HER2','VEGF'):
        sel=[r for r in scored if r['target']==target]
        no_overlap=[r for r in sel if r['better_heavy'] not in train_heavy and r['worse_heavy'] not in train_heavy]
        assays={}
        for assay in sorted({r['assay'] for r in sel}):
            group=[r for r in sel if r['assay']==assay]
            assays[assay]={'n_pairs':len(group),'accuracy_better_first':float(np.mean([r['correct'] for r in group])),
                           'accuracy_swapped_order':float(np.mean([r['reverse_correct'] for r in group])),
                           'accuracy_balanced_over_both_orders':float(np.mean([r['correct']+r['reverse_correct'] for r in group])/2),
                           'accuracy_symmetrized_probability':float(np.mean([r['symmetrized_correct'] for r in group])),
                           'swap_consistency':float(np.mean([r['swap_consistent'] for r in group]))}
        result[target]={'n_pair_records':len(sel),'n_variants':len({r[k] for r in sel for k in ('better_variant','worse_variant')}),
            'accuracy_better_first':float(np.mean([r['correct'] for r in sel])),
            'accuracy_swapped_order':float(np.mean([r['reverse_correct'] for r in sel])),
            'accuracy_balanced_over_both_orders':float(np.mean([r['correct']+r['reverse_correct'] for r in sel])/2),
            'accuracy_symmetrized_probability':float(np.mean([r['symmetrized_correct'] for r in sel])),
            'swap_consistency':float(np.mean([r['swap_consistent'] for r in sel])),
            'n_pairs_without_exact_training_VH_overlap':len(no_overlap),
            'accuracy_better_first_without_exact_training_VH_overlap':float(np.mean([r['correct'] for r in no_overlap])),
            'accuracy_balanced_without_exact_training_VH_overlap':float(np.mean([r['correct']+r['reverse_correct'] for r in no_overlap])/2),
            'accuracy_symmetrized_without_exact_training_VH_overlap':float(np.mean([r['symmetrized_correct'] for r in no_overlap])),
            'by_assay':assays}
    summary={'status':'completed','evaluation':'strict bH-1 measured pairwise comparisons',
        'n_pair_records':len(scored),'n_unique_input_chains':len(seqs),'n_chains_encoded_now':len(missing),
        'model_weights':str(WEIGHTS),'model_sha256':hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
        'class_definition':{'0':'sequence 1 weaker; sequence 2 stronger','1':'sequence 1 stronger; sequence 2 weaker'},
        'targets':result,'interpretation':'Primary order-balanced accuracy evaluates both orders of each measured pair; pair records share variants and are not independent samples. Better-first accuracy alone is biased because all labels in the source file put the experimentally better variant first.'}
    SUMMARY.write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
