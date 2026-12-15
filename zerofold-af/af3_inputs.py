"""Build query-only AlphaFold 3 inputs for pairwise antibody ranking."""
import argparse
import json
from pathlib import Path



def make_input(name, chains, seed=42):
    if not 3 <= len(chains) <= 26:
        raise ValueError('Expected VH, VL and antigen chain(s)')
    if any(not seq or set(seq) - set('ACDEFGHIKLMNPQRSTVWY') for seq in chains):
        raise ValueError('Noncanonical or empty protein sequence')
    return {
        'name': name,
        'modelSeeds': [seed],
        'sequences': [
            {'protein': {'id': chr(65 + i), 'sequence': seq,
                         'unpairedMsa': '', 'pairedMsa': '', 'templates': []}}
            for i, seq in enumerate(chains)
        ],
        'dialect': 'alphafold3',
        'version': 1,
    }


def main():
    from bh1_delta import inputs
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', choices=['VEGF', 'HER2'], default='VEGF')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    chains, _ = inputs(args.target)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, seqs in sorted(chains.items()):
        path = args.out / f'{args.target.lower()}_{name}.json'
        path.write_text(json.dumps(make_input(f'{args.target}_{name}', seqs, args.seed), indent=2))
    print(f'Wrote {len(chains)} AF3 inputs to {args.out}')


if __name__ == '__main__':
    main()
