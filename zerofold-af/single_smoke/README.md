# 用 Pixi 验证 AlphaFast 的 AF3 中间表示

从 VEGF 仓库根目录进入 `zerofold-af/single_smoke`。这里的两个测试只依赖 AlphaFast 和 JAX，不使用 PyTorch、bispec、外部 MSA 检索或模板数据库。运行器会执行完整推理，包括扩散。测试只检查数组形状、有限性和非零方差。

## 新机器首次安装

本机验证环境为 Linux x86-64、glibc 2.35、Pixi 0.70.2、Python 3.12 和 RTX 4090。模板要求 glibc 2.34 或更高。请先安装 [Pixi](https://pixi.sh/)、Git、C++20 编译器和兼容 CUDA 12 的 NVIDIA 驱动。参阅固定版本的 [AlphaFast 构建说明](https://github.com/RomeroLab/alphafast/blob/2cd8c52d9fe520c4cd3ac8f3bce95528603b38d0/docs/building.md)。首次安装需要联网访问 GitHub、conda-forge、PyPI 和化学组分数据源。

```bash
cd zerofold-af/single_smoke
pixi --version
nvidia-smi
bash bootstrap.sh
```

脚本将 AlphaFast 固定在提交 `2cd8c52d9fe520c4cd3ac8f3bce95528603b38d0`，在本地生成 pixi.toml 和 pixi.lock，编译 C++ 扩展，构建 CCD 数据并检查 JAX GPU。遇到不同的本机配置会停止，避免覆盖。已安装的机器可直接跳到运行步骤。

也可以在全新目录中手动执行以下等价步骤。从本测试目录开始，以下命令与 bootstrap.sh 二选一。

```bash
git clone https://github.com/RomeroLab/alphafast.git cache/alphafast
git -C cache/alphafast checkout --detach 2cd8c52d9fe520c4cd3ac8f3bce95528603b38d0
cp pixi.toml.example pixi.toml
unset PYTHONPATH LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1
cp pixi.lock.example pixi.lock
pixi install --locked
pixi run build_data
pixi run python -c 'import alphafold3.cpp, jax; print(jax.__version__, jax.devices("gpu"))'
```

[Pixi 模板](pixi.toml.example) 固定 JAX 和 jaxlib 0.8.1、NumPy 2.5.1、Tokamax 0.0.8、RDKit 2024.3.5 和 dm-haiku 0.0.16。其余依赖使用 [可移植锁文件](pixi.lock.example) 中的版本。本机原有环境用本地 wheel 和 CCD 缓存安装，原锁文件包含绝对路径，不能用于其他机器。

## 权重与运行

权重需按 [AF3 模型参数条款](https://github.com/RomeroLab/alphafast/blob/2cd8c52d9fe520c4cd3ac8f3bce95528603b38d0/WEIGHTS_TERMS_OF_USE.md) 单独取得。本机使用 `~/models/alphafast/af3.bin`。可设置 AF3_MODEL_DIR 指向权重所在目录。默认使用 cache/alphafast 中的运行器，找不到时回退到 ~/project/alphafast。AF3_CODE 可显式指定包含 run_alphafold.py 的目录，请使用相同版本。

```bash
export AF3_MODEL_DIR="$HOME/models/alphafast"
export CUDA_VISIBLE_DEVICES=0
pixi run smoke
pixi run smoke two_chain.json
```

每次运行都会打印独立的 results.* 目录，并自动执行 verify.py。也可执行 `pixi run python verify.py 结果目录` 复查。输出文件位于 `seed-42_embeddings/*embeddings.npz`。

| 输入 | single_embeddings | pair_embeddings |
| --- | --- | --- |
| input.json，40 个残基 | (40, 384) | (40, 40, 128) |
| two_chain.json，40 和 50 个残基 | (90, 384) | (90, 90, 128) |

两个例子均为占位序列。默认使用一次 recycle、一个扩散样本和 seed 42。运行脚本清除外部 PYTHONPATH 和 LD_LIBRARY_PATH，强制使用 CUDA。若缺失 components.cif，请检查 AlphaFast 原生扩展安装和 libcifpp 数据，补齐后重新执行 `pixi run build_data`。

## Git 提交范围

提交模板、可移植锁文件、构建脚本、测试输入、运行和验证脚本及文档。保留本机的 .pixi、cache、pixi.toml、pixi.lock、权重、日志及结果目录，不将它们加入 Git。其他用户需要从模板重新安装。此流程不配置上层 bh1_delta.py 训练入口。
