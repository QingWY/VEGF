"""Train a direct, multitarget binary classifier on ordered antibody pairs.

Class 0: sequence 1 is weaker and sequence 2 is stronger.
Class 1: sequence 1 is stronger and sequence 2 is weaker.
"""
import hashlib, json, time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, roc_auc_score

from train_pairwise_ranker import ROOT, DATA, PAIR, CACHE, build_features

OUT = ROOT / 'models/pairwise_classifier_v1'


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


class PairClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(4608, 256), nn.GELU(), nn.Dropout(.2),
                                  nn.Linear(256, 64), nn.GELU(), nn.Dropout(.1),
                                  nn.Linear(64, 4))

    def forward(self, pair_embedding):
        return self.body(pair_embedding).view(-1, 2, 2)


def pair_features(ix, chain_indices, features):
    # Each antibody embedding is concat(mean ESMC VH, mean ESMC VL).
    ab1 = np.concatenate((np.asarray(features[chain_indices[ix, 0]], np.float32),
                          np.asarray(features[chain_indices[ix, 1]], np.float32)), axis=1)
    ab2 = np.concatenate((np.asarray(features[chain_indices[ix, 2]], np.float32),
                          np.asarray(features[chain_indices[ix, 3]], np.float32)), axis=1)
    return np.concatenate((ab1, ab2), axis=1)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4); torch.manual_seed(42); np.random.seed(42)
    begun = time.time(); build_features()
    x = np.load(CACHE/'pair_indices.npy', mmap_mode='r')
    preference = np.load(CACHE/'pair_labels.npy', mmap_mode='r')
    splits = np.load(CACHE/'pair_splits.npy', mmap_mode='r')
    targets = np.load(CACHE/'pair_targets.npy', mmap_mode='r')
    features = np.load(CACHE/'mean_features.npy', mmap_mode='r')
    labels = 1 - preference  # class 1 means sequence 1 is better
    train = np.flatnonzero(splits == 0); val = np.flatnonzero(splits == 1); test = np.flatnonzero(splits == 2)
    model = PairClassifier().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    rng = np.random.default_rng(42); batch = 512; max_epochs = 50; patience = 5
    target_names = ('HER2', 'VEGF'); best = float('inf'); bad = 0; history = []
    digest = hashlib.sha256()
    with PAIR.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            digest.update(chunk)
    data_sha = digest.hexdigest()
    save(OUT/'config.json', {'dataset': str(PAIR), 'data_sha256': data_sha,
        'architecture': 'frozen ESMC-600M mean VH/VL embeddings; concat antibody1 and antibody2; MLP 4608-256-64-4',
        'outputs': 'simultaneous HER2 and VEGF two-class logits',
        'class_definition': {'0': 'sequence 1 weaker; sequence 2 stronger', '1': 'sequence 1 stronger; sequence 2 weaker'},
        'masked_loss': 'each training pair contributes cross-entropy only to its labeled target; target losses are averaged equally per batch',
        'batch_size': batch, 'max_epochs': max_epochs, 'early_stopping': 'mean target validation CE patience=5', 'seed': 42})

    def predict(indices):
        model.eval(); logits=[]; ys=[]; ts=[]
        with torch.inference_mode():
            for start in range(0, len(indices), batch):
                ix = indices[start:start+batch]
                inputs = torch.from_numpy(pair_features(ix, x, features)).cuda()
                logits.extend(model(inputs).cpu().numpy()); ys.extend(labels[ix].tolist()); ts.extend(targets[ix].tolist())
        return np.asarray(logits), np.asarray(ys), np.asarray(ts)

    for epoch in range(max_epochs):
        model.train(); order = rng.permutation(len(train)); loss_sum=0.; seen=0
        for start in range(0, len(order), batch):
            ix = train[order[start:start+batch]]
            inputs = pair_features(ix, x, features)
            truth_np = labels[ix].astype(np.int64).copy()
            # Randomly reverse pair order and invert the class to enforce label semantics.
            flip = rng.random(len(ix)) < .5
            left = inputs[flip, :2304].copy(); inputs[flip, :2304] = inputs[flip, 2304:]; inputs[flip, 2304:] = left
            truth_np[flip] = 1 - truth_np[flip]
            logits = model(torch.from_numpy(inputs).cuda())
            task = torch.as_tensor(targets[ix].astype(np.int64), device='cuda')
            truth = torch.as_tensor(truth_np, device='cuda')
            # Mask missing target labels; average target-specific losses equally.
            task_losses=[]
            for target_id in (0, 1):
                use = task == target_id
                if torch.any(use):
                    task_losses.append(F.cross_entropy(logits[use, target_id, :], truth[use]))
            loss = torch.stack(task_losses).mean()
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
            loss_sum += float(loss.detach()) * len(ix); seen += len(ix)
            if start and start % (2000*batch) == 0:
                print('epoch', epoch+1, 'step', start//batch, 'loss', loss_sum/seen, flush=True)

        val_logits, val_y, val_t = predict(val); target_metrics={}; target_losses=[]
        for target_id, name in enumerate(target_names):
            use = val_t == target_id; pred_logits = val_logits[use, target_id, :]
            truth = val_y[use]; ce = float(F.cross_entropy(torch.tensor(pred_logits), torch.tensor(truth, dtype=torch.long)))
            pred = pred_logits.argmax(1)
            target_losses.append(ce)
            target_metrics[name] = {'n': int(use.sum()), 'loss': ce,
                'accuracy': float(accuracy_score(truth, pred)),
                'class1_auc': float(roc_auc_score(truth, pred_logits[:, 1]))}
        val_loss = float(np.mean(target_losses))
        record={'epoch':epoch+1,'train_loss':loss_sum/seen,'validation_loss':val_loss,'validation_by_target':target_metrics}
        history.append(record); print('validation', record, flush=True)
        if val_loss < best:
            best=val_loss; bad=0; torch.save(model.state_dict(), OUT/'best_multitarget_classifier.pt')
        else:
            bad += 1
        if bad >= patience: break

    model.load_state_dict(torch.load(OUT/'best_multitarget_classifier.pt', map_location='cuda', weights_only=True))
    test_logits, test_y, test_t = predict(test); results={}
    for target_id, name in enumerate(target_names):
        use=test_t==target_id; pred_logits=test_logits[use,target_id,:]; truth=test_y[use]; pred=pred_logits.argmax(1)
        results[name]={'n_train':int(np.sum(targets[train]==target_id)), 'n_validation':int(np.sum(targets[val]==target_id)),
            'n_test':int(use.sum()), 'accuracy':float(accuracy_score(truth,pred)),
            'class1_auc':float(roc_auc_score(truth,pred_logits[:,1]))}
        save(OUT/f'{name.lower()}_results.json',results[name]); print(name,'test',results[name],flush=True)
    save(OUT/'results.json',{'status':'completed','elapsed_seconds':time.time()-begun,
        'checkpoint_epoch':min(history,key=lambda r:r['validation_loss'])['epoch'],
        'history':history,'targets':results,'class_definition':{'0':'sequence 1 weaker; sequence 2 stronger','1':'sequence 1 stronger; sequence 2 weaker'}})


if __name__ == '__main__':
    main()
