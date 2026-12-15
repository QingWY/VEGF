> 单链和双链的独立 Pixi 测试见 [环境构建与运行说明](single_smoke/README.md)。下文描述原始训练入口。

# AF3 pairwise adapter

`sh run_bh1.sh probe` extracts one AF3 feature vector; `sh run_bh1.sh af3`
extracts all vectors and trains the copied pairwise delta head. The adapter
uses the local AF3 checkout at `../../alphafast/code` and weight directory
`../../alphafast/models` by default. Set `AF3_CODE` and `AF3_MODEL_DIR` to
override these paths, and `PYTHON` to select the AF3 Python environment.

Input chains have `unpairedMsa=""`, `pairedMsa=""`, and `templates=[]`; the
AF3 data pipeline is disabled. The runner saves final single and pair trunk
embeddings, which are pooled into the existing 1408-dimensional pairwise input.
The stock AF3 runner also performs diffusion and confidence prediction before
writing the embeddings. This is an adapter to test elsewhere, but it is not
yet the compute-saving trunk-only ZeroFold workflow.

No new pretrained model weights are required beyond `af3.bin.zst`. The bh-1
data loader still requires the sibling `bispec` archive and split CSV files.
This checkout has not been runtime-tested in an AF3 Python environment.
