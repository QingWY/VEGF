"""Frozen, query-only Boltz-2. Inputs are VH, VL and the target chain(s)."""
import json
import tempfile
from pathlib import Path

import torch

CACHE = Path(__file__).resolve().parents[1]/'.boltz'
WEIGHTS = CACHE/'boltz2_conf.ckpt'


def load(device):
    from boltz.model.models.boltz2 import Boltz2
    from boltz.main import Boltz2DiffusionParams, PairformerArgsV2, MSAModuleArgs, BoltzSteeringParams
    from dataclasses import asdict
    from unittest.mock import patch
    # Use the installed CLI's inference settings instead of stale training arguments.
    # Skip costly random initialization only for parameters overwritten by strict loading.
    with patch('boltz.model.layers.initialize.trunc_normal_init_', lambda *a, **kw: None):
        model = Boltz2.load_from_checkpoint(str(WEIGHTS), map_location='cpu',
            strict=True, ema=False, use_kernels=False, predict_args={},
            diffusion_process_args=asdict(Boltz2DiffusionParams()),
            pairformer_args=asdict(PairformerArgsV2()),
            msa_args=asdict(MSAModuleArgs(subsample_msa=False, num_subsampled_msa=1,
                                         use_paired_feature=True)),
            steering_args=asdict(BoltzSteeringParams()))
    model.skip_run_structure = True
    model.confidence_prediction = model.affinity_prediction = False
    model.use_templates = False
    model.run_trunk_and_structure = True
    if device == 'cuda':
        # Heads are unused in trunk-only mode. Limit attention workspace on shared GPUs.
        del model.structure_module, model.diffusion_conditioning
        if hasattr(model, 'confidence_module'):
            del model.confidence_module
        def chunk(module, args, kwargs):
            kwargs['chunk_size'] = 32
            return args, kwargs
        for layer in model.pairformer_module.layers:
            for att in (layer.tri_att_start, layer.tri_att_end):
                att.register_forward_pre_hook(chunk, with_kwargs=True)
    return model.eval().requires_grad_(False).to(device)


def features(chains):
    from boltz.main import process_inputs, Manifest, Boltz2InferenceDataModule
    if not 3 <= len(chains) <= 26 or any(not s or set(s)-set('ACDEFGHIKLMNPQRSTVWY') for s in chains):
        raise ValueError('Expected VH, VL and canonical antigen chain(s)')
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        target = root/'complex.yaml'
        target.write_text(json.dumps(dict(version=1, sequences=[
            dict(protein=dict(id=chr(65+i), sequence=s, msa='empty'))
            for i,s in enumerate(chains)])))
        process_inputs([target], root, CACHE/'ccd.pkl', CACHE/'mols', '', 'greedy',
                       use_msa_server=False, boltz2=True)
        p = root/'processed'
        manifest = Manifest.load(p/'manifest.json')
        if len(manifest.records) != 1 or any(c.msa_id != -1 for c in manifest.records[0].chains):
            raise ValueError('Unexpected MSA or missing record')
        dm = Boltz2InferenceDataModule(manifest, p/'structures', p/'msa', CACHE/'mols',
            num_workers=0, constraints_dir=p/'constraints', extra_mols_dir=p/'mols')
        batch = next(iter(dm.predict_dataloader()))
        if batch['msa'].shape[1] != 1:
            raise ValueError('Expected query row only')
        if int(batch['token_pad_mask'].sum()) != sum(map(len,chains)):
            raise ValueError('Unexpected tokens')
        return batch


@torch.inference_mode()
def encode(model, chains, recycles):
    device = next(model.parameters()).device
    b = {k:v.to(device) if torch.is_tensor(v) else v for k,v in features(chains).items()}
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        out = model(b, recycling_steps=recycles)
    if 'sample_atom_coords' in out:
        raise RuntimeError('Unexpected structure decoding')
    s, z = out['s'][0].float(), out['z'][0].float()
    h,l = map(len, chains[:2])
    n = sum(map(len,chains))
    ids = b['asym_id'][0,:n]
    blocks = ids.split(list(map(len,chains)))
    if len(ids.unique()) != len(blocks) or any(len(v.unique()) != 1 for v in blocks):
        raise ValueError('Incorrect chain mapping')
    ab = h+l
    pooled = torch.cat([s[:h].mean(0),s[h:ab].mean(0),s[ab:n].mean(0),
                        z[:ab,ab:n].mean((0,1)),z[ab:n,:ab].mean((0,1))])
    if pooled.shape != (1408,) or not pooled.isfinite().all():
        raise ValueError('Invalid trunk features')
    print('S',tuple(s.shape),'Z',tuple(z.shape),'pooled',tuple(pooled.shape),flush=True)
    return pooled.float().cpu().numpy()


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.manual_seed(42)
    m = load('cpu')
    encode(m, ['ACDEFGHI','KLMNPQ','RSTVWY','RSTVWY'], 0)
