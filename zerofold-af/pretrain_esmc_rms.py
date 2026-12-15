"""Fresh mixed ESMC delta MLP, equal task losses and train-only RMS."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import bh1_delta as b
from compare_esmc_init import DeltaComparator, check_overlap

CACHE=b.DATA/'pairwise_preference_v1/features'
OUT=b.ROOT/'reports/esmc_rms'
NAMES=['HER2','VEGF']
BATCH=512


def save(name,data):
    tmp=OUT/(name+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(OUT/name)


def main():
    start=time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    if (OUT/'best.pt').exists():
        raise FileExistsError('Existing source weights')
    meta=json.loads((CACHE/'features_complete.json').read_text())
    assert hashlib.sha256((CACHE/'sequences.txt').read_bytes()).hexdigest()==meta['sequence_sha256']
    def arr(name):
        return np.load(CACHE/(name+'.npy'),mmap_mode='r')
    x,y,t,s,e=map(arr,('pair_indices','pair_labels','pair_targets','pair_splits','mean_features'))
    assert len(x)==len(y)==len(t)==len(s)==meta['pair_rows'] and e.shape==(meta['unique_chains'],1152)
    assert x.min()>=0 and x.max()<len(e) and y.max()==t.max()==1 and s.max()==2
    counts=np.bincount(3*t+s).reshape(2,3)
    print('counts',counts,flush=True)
    assert counts.tolist()==[[5256884,655929,657980],[1748597,216076,219644]]
    for name in NAMES:
        check_overlap(b.inputs(name)[0])
    # Enforce split isolation for complete VH+VL antibodies.
    keys=[]
    for group in range(3):
        ends=x[s==group].reshape(-1,2)
        k=np.unique(ends[:,0].astype(np.int64)*len(e)+ends[:,1])
        assert all(not len(np.intersect1d(k,other,assume_unique=True)) for other in keys)
        keys.append(k)
    del ends
    print('split isolation ok',list(map(len,keys)),flush=True)
    while True:
        free,util=map(int,subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],
            '--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).split(','))
        if free>=5548 and util<=50:break
        time.sleep(10)
    torch.cuda.set_per_process_memory_fraction(3500*1024**2/torch.cuda.get_device_properties(0).total_memory)
    print('loading frozen features')
    features=torch.from_numpy(e.copy()).cuda()
    print('loaded features')
    pairs=torch.from_numpy(x.copy()).cuda()
    labels=torch.tensor(1-y,device='cuda',dtype=torch.float32)
    targets=torch.tensor(t,device='cuda',dtype=torch.long)
    train,val,test=[torch.tensor(np.flatnonzero(s==group),device='cuda') for group in range(3)]
    print('computing RMS')
    def delta(ix):
        q=features.index_select(0,pairs.index_select(0,ix).flatten()).reshape(-1,2,2304).float()
        return q[:,0]-q[:,1]
    sums=torch.zeros(2,dtype=torch.float64,device='cuda')
    for step_i,ix in enumerate(train.split(4096)):
        if step_i%500==0: print('RMS step',step_i)
        d=delta(ix).square().mean(1)
        task=targets[ix]
        sums+=torch.stack([(d*(1-task)).double().sum(),(d*task).double().sum()])
    scale=(sums/torch.tensor(counts[:,0],device='cuda')).sqrt().float()
    assert torch.isfinite(scale).all() and (scale>0).all()
    print('train rms',scale.tolist(),flush=True)
    cfg=dict(seed=42,batch=BATCH,lr=.0001,weight_decay=.01,clip=1.,patience=5,max_epochs=50,
             optimizer='AdamW fused',source_counts=counts.tolist(),targets=NAMES,cache=meta,
             train_rms=scale.tolist(),torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0),
             script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save('config.json',cfg)
    model=DeltaComparator().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01,fused=True,capturable=True)
    def losses(ix):
        task=targets[ix]
        z=delta(ix)/scale[task,None]
        a=model.net(z)-model.net(-z)
        logits=a.gather(1,task[:,None]).flatten()
        return F.binary_cross_entropy_with_logits(logits,labels[ix],reduction='none'),logits,task
    @torch.no_grad()
    def evaluate(index):
        model.eval()
        terms=torch.zeros((2,3),device='cuda',dtype=torch.float64)
        for ix in index.split(4096):
            loss,logits,task=losses(ix)
            good=((logits>0)==labels[ix]).float()
            mask=torch.stack((1-task,task)).float()
            terms+=(mask[:,:,None]*torch.stack([loss,good,torch.ones_like(loss)],1)).sum(1).double()
        return {name:dict(n=int(n),accuracy=correct/n,ce=ce/n) for name,(ce,correct,n) in zip(NAMES,terms.tolist())}
    total=torch.zeros((),device='cuda')
    def step(ix):
        opt.zero_grad(set_to_none=True)
        loss,_,task=losses(ix)
        mask=torch.stack((1-task,task)).float()
        size=mask.sum(1)
        value=(((mask*loss).sum(1))/size.clamp_min(1)).sum()/(size>0).sum()
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        total.add_(value.detach()*len(ix))
    best=float('inf')
    history=[]
    # Capture fixed-size steps once. The three eager warmup steps use real batches.
    static=train[:BATCH].clone()
    graph=None
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for epoch in range(1,51):
            model.train()
            total.zero_()
            perm=torch.as_tensor(rng.permutation(len(train)),device='cuda')
            order=train[perm]
            for i,ix in enumerate(order.split(BATCH)):
                if len(ix)!=BATCH or (epoch==1 and i<3):
                    step(ix)
                else:
                    static.copy_(ix)
                    if graph is None:
                        graph=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph,stream=stream):
                            step(static)
                    graph.replay()
            assert int(opt.state[next(model.parameters())]['step'].item())==epoch*((len(train)+BATCH-1)//BATCH)
            metrics=evaluate(val)
            avg=float(np.mean([m['ce'] for m in metrics.values()]))
            row=dict(epoch=epoch,train_loss=total.item()/len(train),val_ce=avg,validation=metrics,
                     elapsed_s=time.monotonic()-start)
            history.append(row)
            print(row,flush=True)
            save('history.json',history)
            if avg<best:
                best=avg
                best_epoch=epoch
                torch.save(model.state_dict(),OUT/'pending.pt')
                (OUT/'pending.pt').replace(OUT/'best.pt')
            if epoch-best_epoch>=5:break
        model.load_state_dict(torch.load(OUT/'best.pt',weights_only=True,map_location='cuda'))
        final=dict(best_epoch=best_epoch,test=evaluate(test),elapsed_s=time.monotonic()-start,
                   reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
        save('source.json',final)
        print(final,flush=True)


if __name__=='__main__':
    main()
