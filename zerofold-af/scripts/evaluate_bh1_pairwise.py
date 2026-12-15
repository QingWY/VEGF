"""Evaluate the multitarget pairwise model on measured bH-1 variant comparisons."""
import csv, gzip, json, hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from train_pairwise_ranker import Head

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data/processed_archive_v1'
PAIR_DIR = DATA / 'pairwise_preference_v1'
INPUT = PAIR_DIR / 'bh1_test_pairs.csv'
FEATURE_DIR = PAIR_DIR / 'features'
MODEL_DIR = ROOT / 'models/pairwise_rank_multitask_v1'
WEIGHTS = MODEL_DIR / 'multitarget_best.pt'
OUTPUT = MODEL_DIR / 'bh1_test_pairs_scored.csv'
SUMMARY = MODEL_DIR / 'bh1_metrics.json'
ENCODER_WEIGHTS = ROOT.parent / '.research-tools/esmc-600m-2024-12/esmc_600m_2024_12_v0.pth'


def read_pairs():
    with INPUT.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f'No pair records in {INPUT}')
    if any(float(r['score_difference']) <= 0 for r in rows):
        raise ValueError('Expected positive measured better-vs-worse score differences')
    return rows


def load_features(sequences):
    cached_sequences = (FEATURE_DIR / 'sequences.txt').read_text().splitlines()
    cache_ids = {s: i for i, s in enumerate(cached_sequences)}
    cache_features = np.load(FEATURE_DIR / 'mean_features.npy', mmap_mode='r')
    result = {s: np.asarray(cache_features[cache_ids[s]], dtype=np.float32) for s in sequences if s in cache_ids}
    missing = [s for s in sequences if s not in cache_ids]
    if missing:
        from esm.models.esmc import ESMC
        from esm.tokenization import get_esmc_model_tokenizers
        tokenizer = get_esmc_model_tokenizers()
        encoder = ESMC(d_model=1152, n_heads=18, n_layers=36, tokenizer=tokenizer, use_flash_attn=False).eval()
        encoder.load_state_dict(torch.load(ENCODER_WEIGHTS, map_location='cpu', weights_only=True), strict=True)
        encoder.requires_grad_(False).cuda()
        for start in range(0, len(missing), 16):
            batch = missing[start:start+16]
            tokens = tokenizer(batch, return_tensors='pt', padding=True)['input_ids'].cuda()
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                z = encoder(sequence_tokens=tokens).embeddings
            for j, seq in enumerate(batch):
                result[seq] = z[j, 1:len(seq)+1].float().mean(0).cpu().numpy().astype(np.float32)
        del encoder
        torch.cuda.empty_cache()
    return result, len(missing)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for ESMC feature extraction and model inference')
    rows = read_pairs()
    sequences = sorted({r[k] for r in rows for k in ('better_heavy', 'better_light', 'worse_heavy', 'worse_light')})
    features, encoded = load_features(sequences)
    training_sequences = (FEATURE_DIR / 'sequences.txt').read_text().splitlines()
    pair_ids = np.load(FEATURE_DIR / 'pair_indices.npy', mmap_mode='r')
    pair_splits = np.load(FEATURE_DIR / 'pair_splits.npy', mmap_mode='r')
    train_rows = np.flatnonzero(pair_splits == 0)
    training_heavy_ids = np.unique(np.concatenate((pair_ids[train_rows, 0], pair_ids[train_rows, 2])))
    training_heavy = {training_sequences[int(i)] for i in training_heavy_ids}
    model = Head().cuda().eval()
    model.load_state_dict(torch.load(WEIGHTS, map_location='cuda', weights_only=True), strict=True)
    target_idx = {'HER2': 0, 'VEGF': 1}
    output_rows = []
    with torch.inference_mode():
        for start in range(0, len(rows), 512):
            batch = rows[start:start+512]
            bh = np.stack([features[r['better_heavy']] for r in batch])
            bl = np.stack([features[r['better_light']] for r in batch])
            wh = np.stack([features[r['worse_heavy']] for r in batch])
            wl = np.stack([features[r['worse_light']] for r in batch])
            better = model(torch.from_numpy(np.concatenate([bh, bl], axis=1)).cuda())
            worse = model(torch.from_numpy(np.concatenate([wh, wl], axis=1)).cuda())
            diff = (better - worse).cpu().numpy()
            for i, r in enumerate(batch):
                ti = target_idx[r['target']]
                item = dict(r)
                item['better_score'] = float(better[i, ti].cpu())
                item['worse_score'] = float(worse[i, ti].cpu())
                item['score_margin'] = float(diff[i, ti])
                item['correct'] = int(diff[i, ti] > 0)
                item['other_target_better_score'] = float(better[i, 1-ti].cpu())
                item['other_target_worse_score'] = float(worse[i, 1-ti].cpu())
                output_rows.append(item)

    fields = list(output_rows[0])
    with OUTPUT.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(output_rows)

    summaries = {}
    for target in ('HER2', 'VEGF'):
        selected = [r for r in output_rows if r['target'] == target]
        by_assay = {}
        for assay in sorted({r['assay'] for r in selected}):
            subset = [r for r in selected if r['assay'] == assay]
            by_assay[assay] = {'n_pairs': len(subset), 'correct': sum(r['correct'] for r in subset),
                               'pairwise_accuracy': float(np.mean([r['correct'] for r in subset]))}
        unique = {}
        for r in selected:
            key = (r['assay'], r['better_heavy'], r['better_light'], r['worse_heavy'], r['worse_light'])
            unique[key] = r['correct']
        no_vh_overlap = [r for r in selected if r['better_heavy'] not in training_heavy and r['worse_heavy'] not in training_heavy]
        summaries[target] = {'n_pair_records': len(selected), 'pairwise_accuracy': float(np.mean([r['correct'] for r in selected])),
                             'correct': sum(r['correct'] for r in selected), 'n_unique_assay_comparisons': len(unique),
                             'unique_comparison_accuracy': float(np.mean(list(unique.values()))), 'by_assay': by_assay,
                             'n_pairs_without_exact_training_VH_overlap': len(no_vh_overlap),
                             'pairwise_accuracy_without_exact_training_VH_overlap': float(np.mean([r['correct'] for r in no_vh_overlap]))}
    metrics = {'status': 'completed', 'evaluation': 'strict bH-1 measured pairwise variant comparisons',
               'n_pair_records': len(output_rows), 'n_unique_input_chains': len(sequences),
               'n_chains_encoded_now': encoded, 'model_weights': str(WEIGHTS),
               'model_sha256': hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
               'pair_data': str(INPUT), 'targets': summaries,
               'interpretation': 'Pairwise accuracy compares predicted score ordering with measured better/worse labels; score margins are not binding probabilities.'}
    SUMMARY.write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
