#!/bin/bash
set -eu
cd "$(dirname "$0")"
af="${AF3_CODE:-$PWD/cache/alphafast}"
if [[ -z ${AF3_CODE:-} && ! -f "$af/run_alphafold.py" ]]; then af="$HOME/project/alphafast"; fi
models="${AF3_MODEL_DIR:-$HOME/models/alphafast}"
[[ -f "$af/run_alphafold.py" ]] || { echo "Missing runner in $af" >&2; exit 1; }
[[ -d "$models" ]] || { echo "Missing model directory: $models" >&2; exit 1; }
unset PYTHONPATH
unset LD_LIBRARY_PATH
sp="$CONDA_PREFIX/lib/python3.12/site-packages"
mkdir -p "$sp/share"
if [[ ! -e "$sp/share/libcifpp" && -f cache/libcifpp/components.cif ]]; then ln -s "$PWD/cache/libcifpp" "$sp/share/libcifpp"; fi
export JAX_PLATFORMS=cuda
export PYTHONNOUSERSITE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
out=$(mktemp -d results.XXXXXXXX)
echo "Output: $out"
python -c "import jax,alphafold3,sys;print(sys.executable,alphafold3.__file__,jax.devices())"
python -u "$af/run_alphafold.py" --json_path="${1:-input.json}" --output_dir="$out" --model_dir="$models" --run_data_pipeline=false --run_inference=true --save_embeddings=true --num_diffusion_samples=1 --num_recycles=1 --buckets=128 --flash_attention_implementation=xla
python verify.py "$out" "${1:-input.json}"
