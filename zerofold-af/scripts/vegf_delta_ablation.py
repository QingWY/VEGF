"""VEGF-only source ablations and independent, fixed-step bH1 adaptation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from train_pairwise_delta_classifier import DeltaComparator, antibody_delta, save
from train_pairwise_ranker import ROOT, CACHE

PAIR = CACHE.parent
BH = PAIR / 'bh1_test_pairs.csv'
PARENT = PAIR.parent / 'bh1_evaluation/bh1_primary_evaluation_v3.csv'
EXTRA = ROOT / 'models/bh1_10_variant_finetune_v1/bh1_chain_features.npz'
BASE = ROOT / 'models/pairwise_delta_classifier_v1/best_delta_comparator.pt'
SOURCES = {'exp1': '5A12-final-sort', 'exp2': 'G6.31-DMS'}
SPLITS = ['train', 'validation', 'test']


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def table(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def source(name, seqs, variants):
    # counts.csv follows the exact append order of build_pairwise_preference.py.
    def load(k):
        return np.load(CACHE / ('pair_' + k + '.npy'), mmap_mode='r')
    x, y, t, s = map(load, ('indices', 'labels', 'targets', 'splits'))
    pos, groups, seen = 0, {}, set()
    ids = {v: i for i, v in enumerate(seqs)}
    def key(h, l):
        return ids.get(h, -1) * len(seqs) + ids.get(l, -1) if h in ids and l in ids else -1
    bh = {key(*v) for v in variants.values()}
    g6 = {key(r['heavy'], r['light'][:-1]) for r in
          read(ROOT / 'data/raw_sources_v1/koenig2017mutational_kd_g6.csv')}
    g6.discard(-1)
    for r in read(PAIR / 'counts.csv'):
        start = pos
        pos += int(r['sampled_pairs'])
        if r['dataset'] != SOURCES[name]:
            continue
        split = r['split']
        ix = np.arange(start, pos)
        require(r['target'] == 'VEGF' and np.all(t[ix] == 1) and
                np.all(s[ix] == SPLITS.index(split)) and np.all(y[ix] <= 1), 'cache alignment')
        ends = x[start:pos].reshape(-1, 2)
        keys = set(np.unique(ends[:, 0].astype(np.int64) * len(seqs) + ends[:, 1]))
        require(not keys.intersection(seen | bh), 'source split or bH1 sequence overlap')
        require(keys <= g6 if name == 'exp2' else keys.isdisjoint(g6), 'G6 identity mismatch')
        seen.update(keys)
        groups[split] = ix
    require(pos == len(x) and set(groups) == set(SPLITS), 'wrong cache version')
    return x, y, groups


def bh_data(seqs, emb):
    records = read(PARENT)
    parent = next(r for r in records if r['variant'] == 'bH1')
    ref = parent['vh'] + parent['vl']
    data = {r['variant']: r for r in records if r['target'] == 'VEGF'
            and r['dataset'] == 'ADAPT2017_S1_Appendix'
            and r['binding_status'] == 'measured_relative_affinity'}
    variants = {k: (r['vh'], r['vl']) for k, r in data.items()}
    require(len(set(variants.values())) == len(variants) == 36, 'unexpected variants')
    nmut = {}
    for k, (h, l) in variants.items():
        require(len(h) == len(parent['vh']) and len(l) == len(parent['vl']), 'indel')
        nmut[k] = sum(a != b for a, b in zip(h + l, ref))
    needed = {s for v in variants.values() for s in v}
    vectors = {s: emb[i].astype('f') for i, s in enumerate(seqs) if s in needed}
    with np.load(EXTRA, allow_pickle=False) as f:
        for s, z in zip(f['sequences'].tolist(), f['features']):
            vectors.setdefault(s, z.astype('f'))
    z = {k: np.concatenate([vectors[h], vectors[l]]) for k, (h, l) in variants.items()}
    pairs = [(r['better_variant'], r['worse_variant']) for r in read(BH) if r['target'] == 'VEGF']
    fold = {k: float(r['fold_KD_parent_over_mutant']) for k, r in data.items()}
    require(len(pairs) == 627 and set(pairs) == {(i, j) for i in data for j in data
            if fold[i] > fold[j]}, 'pair orientation or coverage')
    delta = torch.from_numpy(np.stack([z[i] - z[j] for i, j in pairs]))
    require(torch.isfinite(delta).all().item(), 'invalid bH1 embeddings')
    return variants, nmut, pairs, delta


def partitions(nmut, pairs, out):
    # Fixed split independent of model seed, affinity and baseline predictions.
    rng = np.random.default_rng(20261214)
    supports = [set() for _ in range(3)]
    for count, size in [(1, 4), (2, 4), (3, 2)]:
        names = sorted(k for k in nmut if nmut[k] == count)
        rng.shuffle(names)
        for j, support in enumerate(supports):
            support.update(names[j*size:(j+1)*size])
    result = []
    for j, support in enumerate(supports, 1):
        test = set(nmut) - support
        require(len(support) == 10 and len(test) == 26, 'split size')
        table(out / f'split{j}_variants.csv',
              [dict(variant=k, mutations=nmut[k], role='support' if k in support else 'test')
               for k in sorted(nmut)])
        indices = []
        for role, pool in [('support', support), ('test', test)]:
            ix = [i for i, (a, b) in enumerate(pairs) if a in pool and b in pool]
            table(out / f'split{j}_{role}.csv',
                  [dict(better=pairs[i][0], worse=pairs[i][1]) for i in ix])
            indices.append(ix)
        result.append(indices)
    return result


def batch(x, y, emb, ix, device):
    d = torch.from_numpy(antibody_delta(ix, x, emb)).to(device)
    labels = torch.as_tensor(1 - y[ix].astype(np.int64), device=device)
    return d, labels


@torch.no_grad()
def evaluate(model, x, y, emb, ix, device):
    model.eval()
    loss = correct = 0
    for start in range(0, len(ix), 512):
        d, labels = batch(x, y, emb, ix[start:start+512], device)
        logits = model(d)[:, 1]
        loss += F.cross_entropy(logits, labels, reduction='sum').item()
        correct += (logits.argmax(1) == labels).sum().item()
    return dict(n=len(ix), ce=loss/len(ix), accuracy=correct/len(ix))


def step(model, opt, d, labels):
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(d)[:, 1], labels)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()


def train(model, source_data, emb, args, path):
    x, y, groups = source_data
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    rng = np.random.default_rng(args.seed)
    best, history = float('inf'), []
    for epoch in range(1, 51):
        model.train()
        order = rng.permutation(groups['train'])
        for start in range(0, len(order), 512):
            step(model, opt, *batch(x, y, emb, order[start:start+512], args.device))
        val = evaluate(model, x, y, emb, groups['validation'], args.device)
        history.append(val)
        print('epoch', epoch, val, flush=True)
        if val['ce'] < best:
            best, best_epoch = val['ce'], epoch
            torch.save(model.state_dict(), path)
        if epoch - best_epoch >= 5:
            break
    model.load_state_dict(torch.load(path, map_location=args.device, weights_only=True))
    return dict(best_epoch=best_epoch, validation=history,
                test=evaluate(model, x, y, emb, groups['test'], args.device))


@torch.no_grad()
def score(model, d):
    model.eval()
    logits = model(d)[:, 1]
    require(torch.allclose(logits, model(-d)[:, 1].flip(1), atol=1e-5), 'swap failure')
    return logits.softmax(1)[:, 1].cpu().numpy()


def metrics(prob, ix, pairs, nmut):
    def stat(rows):
        good = int((prob[rows] > .5).sum())
        return dict(n=len(rows), correct=good, accuracy=good/len(rows))
    same = [i for i in ix if nmut[pairs[i][0]] == nmut[pairs[i][1]]]
    return dict(all=stat(ix), same_mutation_count=stat(same),
                different_mutation_count=stat(sorted(set(ix)-set(same))))


def adapt(model, d, support, seed):
    # All stored pairs are better-first. Include the reversed order with label 0.
    torch.manual_seed(seed)
    x = d[support]
    labels = torch.cat([x.new_ones(len(x)), x.new_zeros(len(x))]).long()
    both = torch.cat([x, -x])
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    for _ in range(30):
        step(model, opt, both, labels)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiment', choices=['baseline', *SOURCES])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--check', action='store_true', help='audit only, no optimization')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    exp = args.experiment
    out = args.out or ROOT / 'models/vegf_delta_v2' / f'{exp}_seed{args.seed}'
    out.mkdir(parents=True, exist_ok=False)
    for name in ['complete', 'features_complete']:
        require(json.loads((CACHE / f'{name}.json').read_text())['sequence_sha256']
                == digest(CACHE / 'sequences.txt'), 'sequence cache mismatch')
    seqs = (CACHE / 'sequences.txt').read_text().splitlines()
    emb = np.load(CACHE / 'mean_features.npy', mmap_mode='r')
    variants, nmut, pairs, delta = bh_data(seqs, emb)
    splits = partitions(nmut, pairs, out)
    report = dict(experiment=exp, seed=args.seed, device=args.device, torch=str(torch.__version__),
                  split_seed=20261214, support_test_counts=[[len(x), len(y)] for x, y in splits],
                  adaptation=dict(steps=30, lr=1e-4, optimizer='AdamW', both_orders=True),
                  hashes={f.name: digest(f) for f in [Path(__file__), ROOT/'train_pairwise_delta_classifier.py',
                          PAIR/'counts.csv', BH, PARENT, EXTRA, CACHE/'complete.json']})
    if exp != 'baseline':
        src = source(exp, seqs, variants)
        report['source'] = SOURCES[exp]
        report['counts'] = {k: len(v) for k, v in src[2].items()}
        print(report['source'], report['counts'])
    print('support/test pairs', report['support_test_counts'])
    save(out/'config.json', report)
    if args.check and exp != 'baseline':
        return
    model = DeltaComparator().to(args.device)
    path = BASE if exp == 'baseline' else out/'source_best.pt'
    if exp != 'baseline':
        report['source_metrics'] = train(model, src, emb, args, path)
    state = torch.load(path, map_location=args.device, weights_only=True)
    model.load_state_dict(state)
    report['checkpoint_sha256'] = digest(path)
    delta = delta.to(args.device)
    before = score(model, delta)
    report['before_full'] = metrics(before, list(range(len(pairs))), pairs, nmut)
    print('full before', report['before_full'])
    if exp == 'baseline':
        require(report['before_full']['all']['correct'] == 142, 'historical baseline mismatch')
    report['splits'] = []
    for j, (support, test) in enumerate(splits, 1):
        result = dict(split=j, before=metrics(before, test, pairs, nmut))
        if not args.check:
            model.load_state_dict(state)
            adapt(model, delta, support, args.seed+j)
            torch.save(model.state_dict(), out/f'split{j}_adapted.pt')
            after = score(model, delta)
            result['after'] = metrics(after, test, pairs, nmut)
            result['gain'] = result['after']['all']['accuracy'] - result['before']['all']['accuracy']
            table(out/f'split{j}_predictions.csv', [
                dict(better=pairs[i][0], worse=pairs[i][1], before=float(before[i]),
                     after=float(after[i])) for i in test])
        report['splits'].append(result)
        print(result, flush=True)
    if not args.check:
        report['mean_gain'] = float(np.mean([r['gain'] for r in report['splits']]))
    save(out/'results.json', report)


if __name__ == '__main__':
    main()
