"""MAML across the original pairwise training datasets; adapt/evaluate on bH-1.

Source meta-training uses only rows with split=train from pairs.csv.gz. The
separate bH-1 table is used for 10-variant support adaptation and variant-
disjoint evaluation. ESMC embeddings and pair features are frozen.
"""
import csv, gzip, json, random, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.func import functional_call

from train_pairwise_delta_classifier import (
    ROOT, PAIR, CACHE, DeltaComparator, antibody_delta,
)
from finetune_bh1_10_variants import INPUT as BH1_INPUT, SUPPORT_VARIANTS, chain_features, deltas

OUT = ROOT / 'models/source_meta_bh1_v1'
BASE = ROOT / 'models/pairwise_delta_classifier_v1/best_delta_comparator.pt'
SEED = 20261203
TRAIN_RESERVOIR = 30000
VAL_RESERVOIR = 5000


def collect_source_indices():
    """Reservoir-sample row indices by (dataset, target, split) in one pass."""
    rng = random.Random(SEED)
    reservoirs, seen = defaultdict(list), defaultdict(int)
    limits = {'train': TRAIN_RESERVOIR, 'validation': VAL_RESERVOIR}
    with gzip.open(PAIR, 'rt') as f:
        for row_idx, row in enumerate(csv.DictReader(f)):
            split = row['split']
            if split not in limits:
                continue
            key = (row['dataset'], row['target'], split)
            seen[key] += 1
            buf, cap = reservoirs[key], limits[split]
            if len(buf) < cap:
                buf.append(row_idx)
            else:
                j = rng.randrange(seen[key])
                if j < cap:
                    buf[j] = row_idx
    result = {}
    for (dataset, target, split), ids in reservoirs.items():
        result.setdefault((dataset, target), {})[split] = np.asarray(ids, dtype=np.int64)
    summary = {}
    for task, splits in result.items():
        summary[f'{task[0]}|{task[1]}'] = {
            'train_rows_seen': seen[(task[0], task[1], 'train')],
            'train_rows_sampled': len(splits.get('train', [])),
            'validation_rows_seen': seen[(task[0], task[1], 'validation')],
            'validation_rows_sampled': len(splits.get('validation', [])),
        }
    return result, summary


def sample_rows(pool, n, rng):
    return rng.choice(pool, size=min(n, len(pool)), replace=False)


def make_batch(indices, pair_indices, labels, target_ids, chain_features_arr, device):
    x = torch.from_numpy(antibody_delta(indices, pair_indices, chain_features_arr)).to(device)
    y = torch.as_tensor(1 - np.asarray(labels[indices], dtype=np.int64), device=device)
    t = torch.as_tensor(target_ids[indices].astype(np.int64), device=device)
    return x, y, t


def task_loss(params, model, batch, target_id):
    x, y, _ = batch
    logits = functional_call(model, params, (x,))[:, target_id, :]
    return F.cross_entropy(logits, y)


def adapt_params(model, init_params, batch, steps, lr, target_filter=None):
    params = {k: v.detach().clone().requires_grad_(True) for k, v in init_params.items()}
    for _ in range(steps):
        x, y, t = batch
        losses = []
        ids = (0, 1) if target_filter is None else (target_filter,)
        for target_id in ids:
            use = t == target_id
            if torch.any(use):
                logits = functional_call(model, params, (x[use],))[:, target_id, :]
                losses.append(F.cross_entropy(logits, y[use]))
        loss = torch.stack(losses).mean()
        grads = torch.autograd.grad(loss, tuple(params.values()))
        params = {k: (v - lr * g).detach().requires_grad_(True)
                  for (k, v), g in zip(params.items(), grads)}
    return params


def heldout_accuracy(model, params, rows, feature_dict, device):
    if not rows:
        return float('nan')
    x = torch.from_numpy(deltas(rows, feature_dict)).to(device)
    target_ids = np.asarray([0 if r['target'] == 'HER2' else 1 for r in rows], np.int64)
    y = torch.ones(len(rows), dtype=torch.long, device=device)
    pred = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(rows), 512):
            logits = functional_call(model, params, (x[start:start+512],))
            tids = torch.as_tensor(target_ids[start:start+512], device=device)
            pred.extend(logits[torch.arange(len(tids), device=device), tids].argmax(-1).cpu().tolist())
    return float(np.mean(np.asarray(pred) == y.cpu().numpy()))


def eval_by_target(model, params, rows, feature_dict, device):
    out = {}
    for target_id, name in enumerate(('HER2', 'VEGF')):
        group = [r for r in rows if r['target'] == name]
        if not group:
            out[name] = {'n': 0, 'accuracy': None}
            continue
        x = torch.from_numpy(deltas(group, feature_dict)).to(device)
        with torch.no_grad():
            pred = functional_call(model, params, (x,))[:, target_id, :].argmax(-1).cpu().numpy()
        out[name] = {'n': len(group), 'accuracy': float(np.mean(pred == 1))}
    return out


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    begun = time.time()

    # Load bH-1 rows and make the same fixed, variant-disjoint 10-variant split.
    with BH1_INPUT.open() as f:
        bh_rows = list(csv.DictReader(f))
    support, test, crossing = [], [], []
    for r in bh_rows:
        a = r['better_variant'] in SUPPORT_VARIANTS
        b = r['worse_variant'] in SUPPORT_VARIANTS
        (support if a and b else test if not a and not b else crossing).append(r)
    features, _, encoded = chain_features(bh_rows)

    # Pair cache arrays are aligned row-for-row with the source gzip CSV.
    pair_indices = np.load(CACHE / 'pair_indices.npy', mmap_mode='r')
    labels = np.load(CACHE / 'pair_labels.npy', mmap_mode='r')
    target_ids = np.load(CACHE / 'pair_targets.npy', mmap_mode='r')
    split_ids = np.load(CACHE / 'pair_splits.npy', mmap_mode='r')
    chain_emb = np.load(CACHE / 'mean_features.npy', mmap_mode='r')
    task_pools, source_counts = collect_source_indices()
    tasks = sorted(k for k, v in task_pools.items()
                   if 'train' in v and 'validation' in v and len(v['train']) >= 64 and len(v['validation']) >= 64)
    if len(tasks) < 2:
        raise RuntimeError(f'Need at least two source tasks; found {tasks}')
    dev = torch.device('cuda')

    # Source initialization is the existing comparator trained on the original
    # train split; MAML now learns a rapid-adaptation initialization across the
    # independently labelled source datasets.
    base_model = DeltaComparator().to(dev)
    base_model.load_state_dict(torch.load(BASE, map_location=dev, weights_only=True), strict=True)
    base_model.eval()
    base_params = {k: v.detach().clone() for k, v in base_model.named_parameters()}
    meta_model = DeltaComparator().to(dev)
    meta_model.load_state_dict(torch.load(BASE, map_location=dev, weights_only=True), strict=True)
    meta_opt = torch.optim.AdamW(meta_model.parameters(), lr=1e-5, weight_decay=0.01)
    inner_lr, inner_steps, shots, query_n = 2e-5, 3, 16, 32
    episodes, eval_every = 600, 100
    rng = np.random.default_rng(SEED)
    task_target = {k: (0 if k[1] == 'HER2' else 1) for k in tasks}
    history = []

    # Validation meta-loss: each episode adapts on source train rows, queries on
    # the same dataset's original validation split.
    def validation_meta_loss(params):
        values = []
        meta_model.eval()
        for key in tasks:
            tr = task_pools[key]['train']; va = task_pools[key]['validation']
            target_id = task_target[key]
            for _ in range(2):
                si = sample_rows(tr, shots, rng)
                qi = sample_rows(va, 256, rng)
                sb = make_batch(si, pair_indices, labels, target_ids, chain_emb, dev)
                qb = make_batch(qi, pair_indices, labels, target_ids, chain_emb, dev)
                fast = adapt_params(meta_model, params, sb, inner_steps, inner_lr, target_id)
                values.append(float(task_loss(fast, meta_model, qb, target_id).detach()))
        return float(np.mean(values))

    best_val = float('inf')
    best_path = OUT / 'best_source_meta.pt'
    for ep in range(episodes):
        meta_model.train()
        key = tasks[int(rng.integers(len(tasks)))]
        target_id = task_target[key]
        pool = task_pools[key]['train']
        picked = sample_rows(pool, shots + query_n, rng)
        sb = make_batch(picked[:shots], pair_indices, labels, target_ids, chain_emb, dev)
        qb = make_batch(picked[shots:], pair_indices, labels, target_ids, chain_emb, dev)
        init = {k: v.detach().clone().requires_grad_(True) for k, v in meta_model.named_parameters()}
        fast = init
        for _ in range(inner_steps):
            loss = task_loss(fast, meta_model, sb, target_id)
            grads = torch.autograd.grad(loss, tuple(fast.values()))
            fast = {k: (v - inner_lr * g).detach().requires_grad_(True)
                    for (k, v), g in zip(fast.items(), grads)}
        qloss = task_loss(fast, meta_model, qb, target_id)
        qgrads = torch.autograd.grad(qloss, tuple(fast.values()))
        meta_opt.zero_grad(set_to_none=True)
        for p, g in zip(meta_model.parameters(), qgrads):
            p.grad = g.detach()
        # Keep the learned initialization close to the supervised source model.
        anchor = sum((p - base_params[n]).pow(2).mean() for n, p in meta_model.named_parameters())
        anchor_grads = torch.autograd.grad(0.01 * anchor, tuple(meta_model.parameters()))
        for p, g in zip(meta_model.parameters(), anchor_grads):
            p.grad.add_(g.detach())
        torch.nn.utils.clip_grad_norm_(meta_model.parameters(), 5.0)
        meta_opt.step()

        if (ep + 1) % eval_every == 0:
            val = validation_meta_loss({k: v.detach() for k, v in meta_model.named_parameters()})
            row = {'episode': ep + 1, 'query_loss': float(qloss.detach()), 'validation_meta_loss': val}
            history.append(row)
            print('meta validation', row, flush=True)
            if val < best_val:
                best_val = val
                torch.save(meta_model.state_dict(), best_path)

    if not best_path.exists():
        torch.save(meta_model.state_dict(), best_path)
    meta_model.load_state_dict(torch.load(best_path, map_location=dev, weights_only=True))
    base_model.eval(); meta_model.eval()
    base_init = {k: v.detach().clone().requires_grad_(True) for k, v in base_model.named_parameters()}
    meta_init = {k: v.detach().clone().requires_grad_(True) for k, v in meta_model.named_parameters()}

    # Adapt both source initialization and meta initialization on the same 54
    # bH-1 support pairs and identical optimizer budget; evaluate on disjoint
    # antibody variants only. Also report zero-shot meta transfer.
    support_delta = torch.from_numpy(deltas(support, features)).to(dev)
    support_y = torch.ones(len(support), dtype=torch.long, device=dev)
    support_t = torch.tensor([0 if r['target'] == 'HER2' else 1 for r in support], device=dev)
    support_batch = (support_delta, support_y, support_t)
    zero_shot = eval_by_target(meta_model, meta_init, test, features, dev)
    base_zero_shot = eval_by_target(base_model, base_init, test, features, dev)
    adapted_base = adapt_params(base_model, base_init, support_batch, 5, inner_lr)
    adapted_meta = adapt_params(meta_model, meta_init, support_batch, 5, inner_lr)
    adapted_base_scores = eval_by_target(base_model, adapted_base, test, features, dev)
    adapted_meta_scores = eval_by_target(meta_model, adapted_meta, test, features, dev)

    results = {
        'status': 'completed',
        'protocol': 'MAML meta-trained on original pairwise train split across dataset-target tasks; bH-1 used only for support adaptation and variant-disjoint testing',
        'source_tasks': [f'{d}|{t}' for d, t in tasks],
        'source_sampling': {'reservoir_train_per_task': TRAIN_RESERVOIR, 'reservoir_validation_per_task': VAL_RESERVOIR,
            'task_counts': source_counts, 'meta_episodes': episodes, 'support_shots': shots,
            'query_pairs_per_episode': query_n, 'inner_steps': inner_steps, 'inner_lr': inner_lr,
            'outer_optimizer': 'FOMAML query-gradient update with AdamW', 'outer_lr': 1e-5,
            'early_selection': 'lowest episodic validation loss across original validation splits', 'seed': SEED},
        'bh1_split': {'support_variants': sorted(SUPPORT_VARIANTS), 'support_pairs': len(support),
            'test_pairs': len(test), 'crossing_pairs_excluded': len(crossing),
            'test_pairs_by_target': {t: sum(r['target'] == t for r in test) for t in ('HER2','VEGF')}},
        'bh1_zero_shot_source_model': base_zero_shot,
        'bh1_zero_shot_meta_model': zero_shot,
        'bh1_5step_support_adapted_source_model': adapted_base_scores,
        'bh1_5step_support_adapted_meta_model': adapted_meta_scores,
        'adaptation': {'support_pairs': len(support), 'steps': 5, 'inner_lr': inner_lr,
            'updated': 'all comparator parameters; frozen ESMC chain embeddings', 'n_bh1_chains_encoded_now': encoded},
        'validation_history': history,
        'source_checkpoint': str(BASE),
    }
    torch.save(meta_model.state_dict(), OUT / 'best_source_meta.pt')
    torch.save({k: v.detach().cpu() for k, v in adapted_meta.items()}, OUT / 'bh1_adapted_meta_state.pt')
    (OUT / 'metrics.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
