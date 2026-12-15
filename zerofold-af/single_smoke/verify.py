import json
import sys
from pathlib import Path
import numpy as np

if len(sys.argv) > 2:
    source = Path(sys.argv[2])
else:
    source, = Path(sys.argv[1]).rglob("*_data.json")
chains = json.loads(source.read_text())["sequences"]
lengths = [len(c["protein"]["sequence"]) for c in chains]
n = sum(lengths)
path, = Path(sys.argv[1]).rglob("*embeddings.npz")
print(path)
with np.load(path) as data:
    for key, shape in [('single_embeddings', (n,384)), ('pair_embeddings',(n,n,128))]:
        x = data[key]
        std = x.astype(np.float32).std()
        print(key, x.shape, x.dtype, 'std', std)
        if x.shape != shape or not np.isfinite(x).all() or not std > 0:
            raise ValueError(key)
    if lengths == [40, 50]:
        blocks = {'A': slice(0, 40), 'B': slice(40, 90)}
        for i, a in blocks.items():
            print('single', i, data['single_embeddings'][a].shape)
            for j, b in blocks.items():
                print('pair', i+j, data['pair_embeddings'][a, b].shape)
