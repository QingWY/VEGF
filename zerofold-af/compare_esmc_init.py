"""Matched random / source-initialized ESMC delta MLP experiment."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import bh1_delta as b

sys.path.insert(0,str(b.BIS))
from train_pairwise_delta_classifier import DeltaComparator

checkpoint=b.BIS/'models/pairwise_delta_classifier_v1/best_delta_comparator.pt'
out=b.ROOT/'reports/esmc_init'


def check_overlap(chains):
    cache=b.DATA/'pairwise_preference_v1/features'
    ids={s:i for i,s in enumerate((cache/'sequences.txt').read_text().splitlines())}
    x=np.load(cache/'pair_indices.npy',mmap_mode='r')
    splits=np.load(cache/'pair_splits.npy',mmap_mode='r')
    keys=[ids[h]*len(ids)+ids[l] for h,l,*_ in chains.values() if h in ids and l in ids]
    if keys:
        for i in range(0,len(x),100000):
            a=x[i:i+100000][splits[i:i+100000]==0].reshape(-1,2)
            assert not np.isin(a[:,0].astype('int64')*len(ids)+a[:,1],keys).any()
    print('source train VH+VL overlap: 0')


def run():
    torch.set_num_threads(2)
    sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert sha==json.loads(checkpoint.with_name('bh1_metrics.json').read_text())['model_sha256']
    original=DeltaComparator().eval()
    original.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    metrics=[]
    for target,index in [('VEGF',1),('HER2',0)]:
        chains,splits=b.inputs(target)
        check_overlap(chains)
        vectors=b.esmc(chains)
        ref=json.loads((b.ROOT/'results'/target/'esmc/results.json').read_text())
        assert ref['splits']==json.loads(json.dumps(splits))
        state={k:(v[index:index+1].clone() if k.startswith('6.') else v.clone())
               for k,v in original.net.state_dict().items()}
        probe=torch.nn.Sequential(*list(original.net.children())[:-1],torch.nn.Linear(64,1))
        probe.load_state_dict(state)
        probe.eval()
        d=torch.from_numpy(np.stack([vectors[i]-vectors[j] for i,j in splits[0][0]]))
        with torch.no_grad():
            logits=original(d)[:,index]
            torch.testing.assert_close((probe(d)-probe(-d)).flatten(),logits[:,1]-logits[:,0],atol=1e-5,rtol=1e-5)
        folder=b.ROOT/'results'/target/'esmc_pretrained'
        folder.mkdir(exist_ok=False)
        report=dict(target=target,mode='esmc_pretrained',checkpoint=str(checkpoint),sha256=sha,
                    head_index=index,splits=splits,results=[])
        for old in ref['results']:
            j,seed=old['split'],old['seed']
            split=splits[j-1]
            baseline,_=b.fit(vectors,split,seed)
            assert baseline['accuracy']==old['accuracy']
            np.testing.assert_allclose(baseline['probabilities'],old['probabilities'],atol=1e-6)
            new,weights=b.fit(vectors,split,seed,state)
            assert baseline['scale']==new['scale']
            new['split']=j
            torch.save(weights,folder/f'split{j}_seed{seed}.pt')
            report['results'].append(new)
            metrics.append(dict(target=target,split=j,seed=seed,n=new['n'],scale=new['scale'],
                     random=baseline['accuracy'],pretrained=new['accuracy'],
                     delta_pp=100*(new['accuracy']-baseline['accuracy'])))
        report['mean_accuracy']=float(np.mean([r['accuracy'] for r in report['results']]))
        (folder/'results.json').write_text(json.dumps(report,indent=2))
        for j in [1,2,3,0]:
            rows=[v for v in metrics if v['target']==target and (not j or v['split']==j)]
            print(target,j,*[round(np.mean([v[k] for v in rows])*100,3) for k in ['random','pretrained']])
    with (out/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=metrics[0].keys())
        w.writeheader()
        w.writerows(metrics)


if __name__=='__main__':
    run()
