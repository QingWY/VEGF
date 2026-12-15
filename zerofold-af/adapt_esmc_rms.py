"""Use only the source validation-selected MLP, then reproduce matched bH1 conditions."""
import csv
import hashlib
import json

import numpy as np
import torch
from torch import nn

import bh1_delta as b
from pretrain_esmc_rms import DeltaComparator, OUT, NAMES, save


def main():
    torch.set_num_threads(2)
    source=json.loads((OUT/'source.json').read_text())
    cfg=json.loads((OUT/'config.json').read_text())
    sha=hashlib.sha256((OUT/'best.pt').read_bytes()).hexdigest()
    model=DeltaComparator().eval()
    model.load_state_dict(torch.load(OUT/'best.pt',map_location='cpu',weights_only=True))
    metrics=[]
    for idx,name in enumerate(NAMES):
        base=b.ROOT/'results'/name
        chains,splits=b.inputs(name)
        vectors=b.esmc(chains)
        refs=[json.loads((base/mode/'results.json').read_text()) for mode in ('esmc','esmc_pretrained')]
        assert all(r['splits']==json.loads(json.dumps(splits)) for r in refs)
        state={k:(v[idx:idx+1].clone() if k.startswith('6.') else v.clone())
               for k,v in model.net.state_dict().items()}
        probe=nn.Sequential(*list(model.net.children())[:-1],nn.Linear(64,1)).eval()
        probe.load_state_dict(state)
        folder=base/'esmc_rms_pretrained'
        folder.mkdir(exist_ok=False)
        report=dict(target=name,mode=folder.name,source_sha256=sha,source_epoch=source['best_epoch'],
                    head_index=idx,splits=splits,results=[])
        for j,split in enumerate(splits,1):
            train,test=split
            key=lambda pairs:{tuple(chains[k][:2]) for pair in pairs for k in pair}
            assert not key(train)&key(test)
            xt=torch.from_numpy(np.stack([vectors[i]-vectors[k] for i,k in test])).float()
            with torch.no_grad():
                probe.load_state_dict(state)
                x=xt/cfg['train_rms'][idx]
                logits=model(x)[:,idx]
                margin=logits[:,1]-logits[:,0]
                torch.testing.assert_close((probe(x)-probe(-x)).flatten(),margin,atol=1e-4,rtol=1e-5)
                unadapted=((margin>0).float()+.5*(margin==0)).mean().item()
            for seed in (42,43,44):
                random,old=[next(a for a in r['results'] if (a['split'],a['seed'])==(j,seed)) for r in refs]
                new,weights=b.fit(vectors,split,seed,state)
                assert new['scale']==random['scale']==old['scale']
                new['split']=j
                file=folder/f'split{j}_seed{seed}.pt'
                torch.save(weights,file)
                with torch.no_grad():
                    probe.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
                    x=xt/new['scale']
                    p=(probe(x)-probe(-x)).flatten().sigmoid()
                    np.testing.assert_allclose(p.numpy(),new['probabilities'],atol=1e-6)
                    assert abs(((p>.5).float()+.5*(p==.5)).mean().item()-new['accuracy'])<1e-6
                report['results'].append(new)
                metrics.append(dict(target=name,split=j,seed=seed,n=len(test),bh1_rms=new['scale'],
                    random=random['accuracy'],old_pretraining=old['accuracy'],rms_before=unadapted,
                    rms_after=new['accuracy']))
        report['mean_accuracy']=float(np.mean([v['accuracy'] for v in report['results']]))
        (folder/'results.json').write_text(json.dumps(report,indent=2))
        for j in [1,2,3,0]:
            rows=[v for v in metrics if v['target']==name and (not j or v['split']==j)]
            print(name,j,{k:round(np.mean([v[k] for v in rows])*100,3)
                         for k in ['random','old_pretraining','rms_before','rms_after']})
    with (OUT/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]))
        w.writeheader()
        w.writerows(metrics)


if __name__=='__main__':
    main()
