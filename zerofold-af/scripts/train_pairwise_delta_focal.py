"""Train the original pairwise delta model with focal loss and test on bH-1.

Uses the same source split, model, frozen ESMC features, and antisymmetric
pairwise comparator as train_pairwise_delta_classifier.py. Focal alpha is not
used because the source training classes are essentially exactly balanced.
"""
import csv, hashlib, json, time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, roc_auc_score

from train_pairwise_delta_classifier import (
    ROOT, PAIR, CACHE, DeltaComparator, antibody_delta, build_features,
)
from finetune_bh1_10_variants import INPUT as BH1_INPUT, SUPPORT_VARIANTS, chain_features, deltas

OUT = ROOT / 'models/pairwise_delta_focal_v1'
BH1_CE_METRICS = ROOT / 'models/bh1_10_variant_finetune_v1/metrics.json'


def focal_loss(logits, targets, gamma=2.0):
    ce = F.cross_entropy(logits, targets, reduction='none')
    pt = torch.exp(-ce)
    return ((1.0 - pt).pow(gamma) * ce).mean()


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    begun = time.time()

    build_features()
    pair_indices = np.load(CACHE / 'pair_indices.npy', mmap_mode='r')
    preference = np.load(CACHE / 'pair_labels.npy', mmap_mode='r')
    splits = np.load(CACHE / 'pair_splits.npy', mmap_mode='r')
    targets = np.load(CACHE / 'pair_targets.npy', mmap_mode='r')
    features = np.load(CACHE / 'mean_features.npy', mmap_mode='r')
    labels = 1 - preference.astype(np.int64)  # class 1 means sequence 1 is stronger
    train = np.flatnonzero(splits == 0)
    val = np.flatnonzero(splits == 1)
    test = np.flatnonzero(splits == 2)
    dev = torch.device('cuda')
    model = DeltaComparator().to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    rng = np.random.default_rng(42)
    batch, max_epochs, patience, gamma = 512, 50, 5, 2.0
    target_names = ('HER2', 'VEGF')

    sha = hashlib.sha256()
    with PAIR.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            sha.update(chunk)
    digest = sha.hexdigest()
    # bH-1 uses the previously established 10-variant support/test split.
    with BH1_INPUT.open() as f:
        bh_rows = list(csv.DictReader(f))
    bh_test, bh_crossing = [], []
    for row in bh_rows:
        a = row['better_variant'] in SUPPORT_VARIANTS
        b = row['worse_variant'] in SUPPORT_VARIANTS
        if not a and not b:
            bh_test.append(row)
        elif a != b:
            bh_crossing.append(row)
    bh_features, _, bh_encoded = chain_features(bh_rows)

    cfg = {'dataset': str(PAIR), 'data_sha256': digest,
        'architecture': 'frozen ESMC-600M mean VH/VL embeddings; delta=(VH1,VL1)-(VH2,VL2); antisymmetric two-target comparator',
        'loss': 'multitask focal cross entropy; gamma=2; alpha=None because source classes are balanced',
        'source_split': 'existing train/validation/test row split, unchanged',
        'optimizer': 'AdamW lr=1e-4 weight_decay=.01', 'batch_size': batch,
        'max_epochs': max_epochs, 'early_stopping': 'mean target validation focal loss patience=5',
        'seed': 42}
    (OUT / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')

    def predict_source(indices):
        model.eval(); all_logits=[]; ys=[]; ts=[]
        with torch.inference_mode():
            for start in range(0, len(indices), batch):
                ix = indices[start:start+batch]
                logits = model(torch.from_numpy(antibody_delta(ix, pair_indices, features)).to(dev))
                all_logits.append(logits.cpu().numpy())
                ys.extend(labels[ix].tolist()); ts.extend(targets[ix].tolist())
        return np.concatenate(all_logits), np.asarray(ys), np.asarray(ts)

    best, bad, history = float('inf'), 0, []
    best_ckpt = OUT / 'best_focal_comparator.pt'
    for epoch in range(max_epochs):
        model.train()
        order = rng.permutation(train)
        loss_sum, seen = 0.0, 0
        for start in range(0, len(order), batch):
            ix = order[start:start+batch]
            logits = model(torch.from_numpy(antibody_delta(ix, pair_indices, features)).to(dev))
            task = torch.as_tensor(targets[ix].astype(np.int64), device=dev)
            truth = torch.as_tensor(labels[ix].astype(np.int64), device=dev)
            losses = []
            for target_id in (0, 1):
                use = task == target_id
                if torch.any(use):
                    losses.append(focal_loss(logits[use, target_id, :], truth[use], gamma))
            loss = torch.stack(losses).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(ix); seen += len(ix)
            if start and start % (2000 * batch) == 0:
                print('train', {'epoch': epoch+1, 'rows': start, 'loss': loss_sum/seen}, flush=True)

        val_logits, val_y, val_t = predict_source(val)
        val_by_target, target_losses = {}, []
        for target_id, name in enumerate(target_names):
            use = val_t == target_id
            z = torch.as_tensor(val_logits[use, target_id, :], device=dev)
            y = torch.as_tensor(val_y[use], device=dev)
            vloss = float(focal_loss(z, y, gamma))
            pred = z.argmax(-1).cpu().numpy()
            val_by_target[name] = {'n': int(use.sum()), 'focal_loss': vloss,
                                   'accuracy': float(accuracy_score(val_y[use], pred))}
            target_losses.append(vloss)
        val_loss = float(np.mean(target_losses))
        record = {'epoch': epoch+1, 'train_loss': loss_sum/seen,
                  'validation_focal_loss': val_loss, 'validation_by_target': val_by_target}
        history.append(record)
        print('validation', record, flush=True)
        if val_loss < best:
            best, bad = val_loss, 0
            torch.save(model.state_dict(), best_ckpt)
        else:
            bad += 1
        if bad >= patience:
            break

    model.load_state_dict(torch.load(best_ckpt, map_location=dev, weights_only=True))
    test_logits, test_y, test_t = predict_source(test)
    source_results = {}
    for tid, name in enumerate(target_names):
        use = test_t == tid
        z = test_logits[use, tid, :]
        source_results[name] = {'n': int(use.sum()),
            'accuracy': float(accuracy_score(test_y[use], z.argmax(1))),
            'class1_auc': float(roc_auc_score(test_y[use], z[:, 1]))}

    bh_results = {}
    for tid, name in enumerate(target_names):
        group = [r for r in bh_test if r['target'] == name]
        x = torch.from_numpy(deltas(group, bh_features)).to(dev)
        model.eval()
        with torch.inference_mode():
            z = model(x)[:, tid, :].cpu().numpy()
        bh_results[name] = {'n': len(group), 'accuracy': float(np.mean(z.argmax(1) == 1)),
                            'correct': int(np.sum(z.argmax(1) == 1))}

    ce_reference = None
    if BH1_CE_METRICS.exists():
        old = json.loads(BH1_CE_METRICS.read_text())
        ce_reference = {t: {'accuracy': old['targets'][t]['baseline_accuracy'],
                            'n': old['targets'][t]['test_pairs']} for t in target_names}
    result = {'status': 'completed', 'elapsed_seconds': time.time()-begun,
        'source_test': source_results, 'bh1_zero_shot_variant_disjoint_test': bh_results,
        'bh1_crossing_pairs_excluded': len(bh_crossing), 'bh1_chains_encoded_now': bh_encoded,
        'cross_entropy_source_model_bh1_reference': ce_reference,
        'checkpoint_epoch': min(history, key=lambda x: x['validation_focal_loss'])['epoch'],
        'history': history, 'config': cfg}
    (OUT / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
