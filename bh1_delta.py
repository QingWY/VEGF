"""Matched bH1 VEGF165 or HER2 few-shot diagnostic, without source pretraining."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from importlib.metadata import version

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from trunk import WEIGHTS, encode, load

ROOT = Path(__file__).resolve().parent
BIS = ROOT.parent/'bispec'
DATA = BIS/'data/processed_archive_v1'
SPLITS = BIS/'reports/vegf_delta_v2/baseline'


def rows(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def inputs(target='VEGF'):
    if target == 'HER2':
        return her2_inputs()
    antigen = ''.join((ROOT/'vegfa165.fasta').read_text().splitlines()[1:])
    if len(antigen) != 165:
        raise ValueError('Expected mature VEGF165')
    records = rows(DATA/'bh1_evaluation/bh1_primary_evaluation_v3.csv')
    data = {r['variant']: r for r in records if r['target']=='VEGF' and
            r['dataset']=='ADAPT2017_S1_Appendix' and r['binding_status']=='measured_relative_affinity'}
    chains = {k:[r['vh'],r['vl'],antigen,antigen] for k,r in data.items()}
    if len(set(tuple(v) for v in chains.values())) != 36 or len(data)!=36:
        raise ValueError('Expected 36 distinct antibody pairs')
    splits = []
    for j in (1,2,3):
        groups = []
        for role in ('support','test'):
            pair = [(r['better'],r['worse']) for r in rows(SPLITS/f'split{j}_{role}.csv')]
            if not all(float(data[a]['fold_KD_parent_over_mutant']) >
                       float(data[b]['fold_KD_parent_over_mutant']) for a,b in pair):
                raise ValueError('Label direction mismatch')
            groups.append(pair)
        train,test = ({k for p in group for k in p} for group in groups)
        if train & test or len(train)!=10 or len(test)!=26:
            raise ValueError('Variant leakage or unexpected size')
        splits.append(groups)
    return chains,splits


def her2_inputs():
    antigen = ''.join((ROOT/'her2_domain_iv_511_652.fasta').read_text().splitlines()[1:])
    if len(antigen) != 142:
        raise ValueError('Expected HER2 511-652')
    data = {r['variant']:r for r in rows(DATA/'bh1_evaluation/bh1_primary_evaluation_v3.csv')
            if r['target']=='HER2' and r['dataset']=='ADAPT2017_S1_Appendix'
            and r['binding_status']=='measured_relative_affinity'}
    chains = {k:[r['vh'],r['vl'],antigen] for k,r in data.items()}
    if len(data)!=31 or len(set(map(tuple,chains.values())))!=31:
        raise ValueError('Expected 31 unique HER2 antibody pairs')
    order = sorted(chains)
    np.random.default_rng(20261214).shuffle(order)
    fold = {k:float(r['fold_KD_parent_over_mutant']) for k,r in data.items()}
    splits = []
    for offset in (0,10,20):
        support = order[offset:offset+10]
        test = sorted(set(order)-set(support))
        splits.append([[(a,b) for a in pool for b in pool if fold[a]>fold[b]]
                       for pool in (support,test)])
    return chains,splits


def esmc(chains):
    cache = DATA/'pairwise_preference_v1/features'
    feat = np.load(cache/'mean_features.npy', mmap_mode='r')
    needed = {s for v in chains.values() for s in v[:2]}
    vectors = {s:feat[i].astype('f') for i,s in enumerate((cache/'sequences.txt').read_text().splitlines())
               if s in needed}
    with np.load(BIS/'models/bh1_10_variant_finetune_v1/bh1_chain_features.npz') as f:
        for s,v in zip(f['sequences'].tolist(),f['features']):
            vectors.setdefault(s,v.astype('f'))
    return {k:np.concatenate([vectors[h],vectors[l]]) for k,(h,l,*_) in chains.items()}


def extract(chains, args):
    cache = ROOT/'cache'
    cache.mkdir(exist_ok=True)
    with WEIGHTS.open('rb') as f:
        ck = hashlib.file_digest(f, 'sha256').hexdigest()
    config = dict(weights=ck, boltz=version('boltz'), recycling=args.recycles,
                  msa='query_only', templates=False, device=args.device,
                  code=hashlib.sha256((ROOT/'trunk.py').read_bytes()).hexdigest())
    model, vectors = None, {}
    for name,seq in sorted(chains.items()):
        meta = dict(config, chains=seq)
        key = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
        path = cache/f'{key}.npy'
        if not path.exists():
            if model is None:
                model = load(args.device)
            torch.manual_seed(42)
            np.random.seed(42)
            v = encode(model,seq,args.recycles)
            path.with_suffix('.json').write_text(json.dumps(meta,indent=2))
            tmp = path.with_suffix('.partial.npy')
            np.save(tmp,v)
            tmp.replace(path)
        vectors[name] = np.load(path,allow_pickle=False)
        if vectors[name].shape != (1408,) or not np.isfinite(vectors[name]).all():
            raise ValueError(f'Invalid features for {name}')
        print(name,key,flush=True)
    return vectors


def fit(vectors, split, seed, initial_state=None):
    def diffs(pairs):
        return torch.from_numpy(np.stack([vectors[a]-vectors[b] for a,b in pairs])).float()
    support, test = map(diffs,split)
    # One positive scalar estimated only from the support set preserves antisymmetry.
    scale = support.square().mean().sqrt().clamp_min(1e-8)
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(support.shape[1],256),nn.GELU(),nn.Dropout(.2),
                        nn.Linear(256,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,1))
    if initial_state is not None:
        net.load_state_dict(initial_state, strict=True)
    def logit(x):
        return (net(x/scale)-net(-x/scale)).flatten()
    opt = torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=.01)
    both = torch.cat([support,-support])
    label = torch.cat([torch.ones(len(support)),torch.zeros(len(support))])
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(logit(both), label)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    net.eval()
    with torch.no_grad():
        z = logit(test)
        torch.testing.assert_close(z,-logit(-test))
        acc = ((z>0).float()+.5*(z==0)).mean().item()
    return dict(seed=seed, n=len(test), accuracy=acc, scale=scale.item(),
                probabilities=z.sigmoid().tolist()),net.state_dict()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['probe','boltz','esmc'])
    p.add_argument('--target',choices=['VEGF','HER2'],default='VEGF')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--recycles',type=int,choices=range(4),default=3)
    p.add_argument('--out',type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    chains,splits = inputs(args.target)
    if args.mode=='probe':
        extract(dict(sorted(chains.items())[:1]),args)
        return
    out = args.out or ROOT/'results'/args.target/args.mode
    if out.exists():
        p.error('Output exists. Choose a fresh --out path.')
    vectors = esmc(chains) if args.mode=='esmc' else extract(chains,args)
    out.mkdir(parents=True,exist_ok=False)
    report = dict(target=args.target, antigen=next(iter(chains.values()))[2:], mode=args.mode, recycles=args.recycles if args.mode=='boltz' else None,
                  device=args.device, splits=splits, results=[])
    for j,split in enumerate(splits,1):
        for seed in [42,43,44]:
            r,weights = fit(vectors,split,seed)
            r['split'] = j
            print(j,seed,r['accuracy'])
            torch.save(weights,out/f'split{j}_seed{seed}.pt')
            report['results'].append(r)
    report['mean_accuracy'] = float(np.mean([r['accuracy'] for r in report['results']]))
    (out/'results.json').write_text(json.dumps(report,indent=2))
    print('mean',report['mean_accuracy'])


if __name__ == '__main__':
    main()
