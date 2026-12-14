"""Episodic meta-initialization from the 54 bH-1 support pairs.

The frozen ESMC encoder and comparator trunk produce pairwise delta features.
Differentiable task adaptation is meta-trained on repeated support/query splits of
the 54 support rows, then adapted on all 54 rows and evaluated on the same
variant-disjoint held-out pair set as the few-shot baseline.
"""
import csv, hashlib, json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from finetune_bh1_10_variants import (
    BASE_MODEL, INPUT, OUT, SUPPORT_VARIANTS, chain_features, deltas,
)
from train_pairwise_delta_classifier import DeltaComparator

META_OUT = OUT / 'meta_learning_v1'
SEED = 20261202


def accuracy(weight, feature_delta, targets):
    if len(targets) == 0:
        return np.nan
    m = feature_delta @ weight.T
    pred = (m[np.arange(len(targets)), targets] > 0).astype(np.int64)
    return float(np.mean(pred == 1))


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    META_OUT.mkdir(parents=True, exist_ok=True)

    with INPUT.open() as f:
        rows = list(csv.DictReader(f))
    support, test, crossing = [], [], []
    for r in rows:
        a = r['better_variant'] in SUPPORT_VARIANTS
        b = r['worse_variant'] in SUPPORT_VARIANTS
        (support if a and b else test if not a and not b else crossing).append(r)
    features, _, encoded = chain_features(rows)
    dev = torch.device('cuda')

    model = DeltaComparator().to(dev)
    model.load_state_dict(torch.load(BASE_MODEL, map_location=dev, weights_only=True), strict=True)
    model.eval()
    all_delta = deltas(support + test, features)
    with torch.inference_mode():
        x = torch.from_numpy(all_delta).to(dev)
        # Exact swap-antisymmetric trunk representation for each pair.
        pair_features = 0.5 * (model.net[:-1](x) - model.net[:-1](-x))
    # Materialize a regular tensor: autograd must save these fixed features
    # while differentiating the small output projection during meta-updates.
    pair_features = pair_features.clone()
    y = torch.ones(len(support), dtype=torch.float32, device=dev)
    t = torch.tensor([0 if r['target'] == 'HER2' else 1 for r in support], device=dev)
    q_t = np.asarray([0 if r['target'] == 'HER2' else 1 for r in test], dtype=np.int64)
    test_phi = pair_features[len(support):]

    base_w = model.net[-1].weight.detach().clone()
    base_acc = {name: accuracy(base_w.detach().cpu().numpy(),
                               test_phi.detach().cpu().numpy()[q_t == idx],
                               q_t[q_t == idx])
                for idx, name in enumerate(('HER2', 'VEGF'))}

    # Repeated episodes split each target's bH-1 support rows into a tiny
    # inner support and a disjoint query. The outer objective learns an
    # initialization whose one-task update also works on query rows.
    rng = np.random.default_rng(SEED)
    meta_w = base_w.detach().clone().requires_grad_(True)
    meta_opt = torch.optim.Adam([meta_w], lr=2e-3)
    episode_log = []
    episodes, inner_steps, inner_lr = 160, 3, 1e-2
    per_target = {i: torch.nonzero(t == i, as_tuple=False).flatten().cpu().numpy()
                  for i in (0, 1)}
    for ep in range(episodes):
        fast = meta_w
        query_losses = []
        chosen = {}
        for target_id in (0, 1):
            ids = per_target[target_id]
            n_shot = min(3 if target_id == 0 else 6, len(ids) - 1)
            order = rng.permutation(ids)
            si = torch.as_tensor(order[:n_shot], device=dev)
            qi = torch.as_tensor(order[n_shot:], device=dev)
            chosen[target_id] = (si, qi)
            # Target-specific rows update only that target's output projection.
            for _ in range(inner_steps):
                margin = pair_features[si] @ fast[target_id]
                loss = F.binary_cross_entropy_with_logits(margin, torch.ones_like(margin))
                grad = torch.autograd.grad(loss, fast, create_graph=True)[0]
                mask = torch.zeros_like(fast); mask[target_id] = 1
                fast = fast - inner_lr * grad * mask
            qm = pair_features[qi] @ fast[target_id]
            query_losses.append(F.binary_cross_entropy_with_logits(qm, torch.ones_like(qm)))
        qloss = torch.stack(query_losses).mean()
        anchor = (meta_w - base_w).pow(2).mean()
        objective = qloss + 0.05 * anchor
        meta_opt.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_([meta_w], 5.0)
        meta_opt.step()
        if (ep + 1) % 20 == 0:
            episode_log.append({'episode': ep + 1, 'query_loss': float(qloss.detach()),
                                'anchor_mse': float(anchor.detach())})

    # Adapt the learned initialization on all 54 support pairs, then evaluate
    # exclusively on pairs whose two variants were absent from those 10.
    tuned_w = meta_w.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([tuned_w], lr=inner_lr)
    for _ in range(20):
        margins = (pair_features[:len(support)] * tuned_w[t]).sum(dim=1)
        loss = F.binary_cross_entropy_with_logits(margins, y)
        anchor = (tuned_w - meta_w.detach()).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        (loss + 0.1 * anchor).backward()
        opt.step()

    tuned_np = tuned_w.detach().cpu().numpy()
    phi_np = test_phi.detach().cpu().numpy()
    metrics = {'status': 'completed', 'protocol': 'episodic meta-initialization from 54 bH-1 support pairs; final adaptation on all 54; held-out pairs have both variants outside the 10 support variants',
        'support_variants': sorted(SUPPORT_VARIANTS), 'support_pairs': len(support),
        'support_pairs_by_target': {name: int(np.sum(t.cpu().numpy() == idx)) for idx, name in enumerate(('HER2','VEGF'))},
        'heldout_pairs': len(test), 'crossing_pairs_excluded': len(crossing),
        'heldout_pairs_by_target': {name: int(np.sum(q_t == idx)) for idx, name in enumerate(('HER2','VEGF'))},
        'meta_learning': {'algorithm': 'differentiable episodic MAML on final two-target output projection',
            'episodes': episodes, 'inner_steps_per_episode': inner_steps,
            'inner_support_shots': {'HER2': 3, 'VEGF': 6}, 'inner_lr': inner_lr,
            'outer_optimizer': 'Adam', 'outer_lr': 2e-3, 'outer_query': 'remaining support rows per target',
            'seed': SEED, 'frozen': 'ESMC embeddings and comparator trunk; only final target output matrix is meta-trained'},
        'base_accuracy': {}, 'meta_finetuned_accuracy': {}, 'base_checkpoint': str(BASE_MODEL),
        'source_finetune_metrics': str(OUT / 'metrics.json'), 'n_chains_encoded_now': encoded,
        'episode_history_every_20': episode_log}
    for idx, name in enumerate(('HER2', 'VEGF')):
        use = q_t == idx
        metrics['base_accuracy'][name] = base_acc[name]
        metrics['meta_finetuned_accuracy'][name] = accuracy(tuned_np, phi_np[use], q_t[use])
    metrics['base_sha256'] = hashlib.sha256(BASE_MODEL.read_bytes()).hexdigest()

    scored = []
    base_margin = (test_phi @ base_w.T).detach().cpu().numpy()
    tune_margin = (test_phi @ tuned_w.T).detach().cpu().numpy()
    for i, r in enumerate(test):
        tid = q_t[i]
        item = dict(r)
        item.update(base_margin=float(base_margin[i, tid]),
                    meta_finetuned_margin=float(tune_margin[i, tid]),
                    base_correct=bool(base_margin[i, tid] > 0),
                    meta_finetuned_correct=bool(tune_margin[i, tid] > 0))
        scored.append(item)
    with (META_OUT / 'heldout_bh1_pairs_scored.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(scored[0])); w.writeheader(); w.writerows(scored)
    torch.save(tuned_w.detach().cpu(), META_OUT / 'meta_finetuned_output_weight.pt')
    (META_OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
