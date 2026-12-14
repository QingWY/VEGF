"""CPU smoke test with synthetic features only."""
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from vegf_delta_ablation import DeltaComparator, train, adapt, score


def test_synthetic():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    x = np.arange(96).reshape(24, 4)
    y = np.arange(24) % 2
    features = rng.normal(size=(96, 1152)).astype('f')
    groups = dict(zip(('train', 'validation', 'test'), np.split(np.arange(24), 3)))
    model = DeltaComparator()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/'synthetic.pt'
        res = train(model, (x, y, groups), features, Namespace(seed=7, device='cpu'), path)
        assert res['test']['n'] == 8
        state = torch.load(path, weights_only=True, map_location='cpu')
        delta = torch.randn(16, 2304)
        before = score(model, delta)
        adapt(model, delta, list(range(8)), 42)
        assert not np.allclose(before, score(model, delta))
        model.load_state_dict(state)
        np.testing.assert_allclose(before, score(model, delta))
        np.testing.assert_allclose(before, 1-score(model, -delta), atol=1e-6)


if __name__ == '__main__':
    test_synthetic()
    print('synthetic test passed')
