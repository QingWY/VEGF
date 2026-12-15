"""Query-only AF3 embeddings via the official inference runner.

Stock AF3 also runs diffusion before saving embeddings; this is not trunk-only.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from af3_inputs import make_input

ROOT = Path(__file__).resolve().parent
AF3_CODE = Path(os.environ.get('AF3_CODE', ROOT / '../../alphafast/code')).resolve()
MODEL_DIR = Path(os.environ.get('AF3_MODEL_DIR', ROOT / '../../alphafast/models')).resolve()
WEIGHTS = MODEL_DIR / 'af3.bin.zst'


def load(device):
    if device != 'cuda':
        raise ValueError('AF3 inference requires a supported accelerator')
    if not (AF3_CODE / 'run_alphafold.py').is_file():
        raise FileNotFoundError(f'AF3 code missing: {AF3_CODE}')
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f'AF3 weights missing: {WEIGHTS}')
    return None


def encode(model, chains, recycles):
    del model
    with tempfile.TemporaryDirectory(prefix='zerofold-af-') as temp:
        root = Path(temp)
        input_path = root / 'input.json'
        output_path = root / 'output'
        input_path.write_text(json.dumps(make_input('zerofold_af', chains)))
        cmd = [sys.executable, str(AF3_CODE / 'run_alphafold.py'),
               f'--json_path={input_path}', f'--output_dir={output_path}',
               f'--model_dir={MODEL_DIR}', '--run_data_pipeline=false',
               '--run_inference=true', '--save_embeddings=true',
               '--num_diffusion_samples=1', f'--num_recycles={recycles}']
        subprocess.run(cmd, check=True)
        paths = list(output_path.rglob('*embeddings.npz'))
        if len(paths) != 1:
            raise RuntimeError(f'Expected one embeddings file, found {paths}')
        with np.load(paths[0]) as data:
            single = data['single_embeddings'].astype(np.float32)
            pair = data['pair_embeddings'].astype(np.float32)
        n = sum(map(len, chains))
        if single.shape != (n, 384) or pair.shape != (n, n, 128):
            raise ValueError(f'Unexpected AF3 shapes: {single.shape}, {pair.shape}')
        h, l = map(len, chains[:2])
        ab = h + l
        pooled = np.concatenate((single[:h].mean(0), single[h:ab].mean(0),
                                 single[ab:].mean(0), pair[:ab, ab:].mean((0, 1)),
                                 pair[ab:, :ab].mean((0, 1))))
        if pooled.shape != (1408,) or not np.isfinite(pooled).all():
            raise ValueError('Invalid AF3 features')
        return pooled
