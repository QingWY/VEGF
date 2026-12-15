#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
revision=2cd8c52d9fe520c4cd3ac8f3bce95528603b38d0
source_dir=cache/alphafast
if [[ -e pixi.toml ]] && ! cmp -s pixi.toml.example pixi.toml; then
    echo "Existing pixi.toml differs. Use a fresh checkout to avoid overwriting local settings." >&2
    exit 1
fi
mkdir -p cache
if [[ ! -e "$source_dir" ]]; then
    git clone https://github.com/RomeroLab/alphafast.git "$source_dir"
    git -C "$source_dir" checkout --detach "$revision"
fi
if [[ ! -d "$source_dir/.git" || $(git -C "$source_dir" rev-parse HEAD) != "$revision" ]] ||
   ! git -C "$source_dir" diff --quiet HEAD --; then
    echo "Expected a clean AlphaFast checkout at $revision in $source_dir" >&2
    exit 1
fi
unset PYTHONPATH LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1
[[ -f pixi.toml ]] || cp pixi.toml.example pixi.toml
[[ -f pixi.lock ]] || cp pixi.lock.example pixi.lock
pixi install --locked
pixi run build_data
pixi run python -c 'import alphafold3.cpp, jax; print(jax.__version__, jax.devices("gpu"))'
