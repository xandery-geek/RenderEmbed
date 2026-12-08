# Pixel as the Common Language: Unified Multimodal Embedding via Visual Rendering (RenderEmbed)

<p align="center">
  <a href="https://arxiv.org/abs/2611.30069"><img src="https://img.shields.io/badge/arXiv-2611.30069-b31b1b.svg" alt="arXiv"></a>
  <a href="https://creativecommons.org/licenses/by/4.0/"><img src="https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg" alt="License"></a>
</p>

## Overview

> RenderEmbed instantiates the **unification before encoding paradigm** for unified multimodal embedding, enabling diverse modality configurations to jointly optimize the same end-to-end visual encoding pathway.

![RenderEmbed Paradigm](figures/paradigm.png)

> The framework uses **Visual Substrate Rendering** to convert heterogeneous inputs into a common visual substrate for encoding with a VLM. From the resulting visual tokens, **Progressive Hierarchical Anchor Encoding** produces compact retrieval representations by interleaving learnable anchors and fusing their states across layers, retaining broad context and fine-grained cues. **Interventional Rendering Learning** trains these representations to remain sensitive to content changes and stable across rendering variations through complementary semantic and rendering interventions.

![RenderEmbed Framework](figures/framework.png)

## Environment

### Create the main environment:

```bash
conda create -n renderembed python=3.10 -y
conda activate renderembed
pip install -r requirements.txt
```

Optional, for faster attention when caching backbone embeddings:

```bash
conda install -c nvidia/label/cuda-12.4.0 cuda-toolkit
pip install flash_attn==2.7.4.post1 --no-build-isolation --no-cache-dir
```

## Data Preparation

The download script supports resumable downloads and skips image directories that have already been extracted. Archives are removed after successful extraction unless `--keep-archives` is passed.

### MMEB evaluation data

Download and extract the MMEB evaluation images (about 7 GB):

```bash
bash scripts/experiments/prepare_images.sh \
  --eval-images-dir data/MMEB-eval/images \
  --groups eval
```

Convert the 36 official `TIGER-Lab/MMEB-eval` subsets to the BEIR-style layout used by the evaluator:

```bash
python scripts/experiments/convert_mmeb_eval_to_beir.py \
  --output-dir data/MMEB-eval-beir-v3
```

The conversion downloads the dataset metadata through Hugging Face `datasets` and writes one `MMEB-eval-<subset>-beir-v3` directory per task. The resulting paths match `scripts/configs/qwen2_5/benchmark_mmeb.yaml`:

```text
data/
├── MMEB-eval/
│   └── images/
│       ├── DocVQA/
│       └── ...
└── MMEB-eval-beir-v3/
    ├── MMEB-eval-DocVQA-beir-v3/
    │   ├── corpus/
    │   ├── queries/
    │   └── qrels/
    └── ...
```

Both commands can be rerun safely. Existing converted subsets are skipped; pass `--overwrite` to `convert_mmeb_eval_to_beir.py` only when they need to be rebuilt.

### MoCa-CL-Pairs training data

Download all images required by the default training configuration:

```bash
bash scripts/experiments/prepare_images.sh \
  --images-dir data/MoCa-CL-Pairs/images
```

The training rows are loaded from `moca-embed/MoCa-CL-Pairs` by Hugging Face `datasets`; the command above prepares the local images referenced by those rows. Their layout matches the `image_root: data/MoCa-CL-Pairs` setting in `scripts/configs/qwen2_5/renderqwen25.yaml`:

```text
data/MoCa-CL-Pairs/
└── images/
    ├── ImageNet_1K/
    ├── ArxivQA/
    ├── mbeir_images/
    │   └── oven_images/
    └── ...
```

## Training
```bash
bash scripts/configs/qwen2_5/train.sh \
  <config-file.yaml> # scripts/configs/qwen2_5/renderqwen25.yaml
```

## Evaluation

Run evaluation commands from the repository root. `<training-output-dir>` must contain the `training_config.yaml` saved during training. Existing dataset entries in the metrics file are skipped, so interrupted evaluations can be resumed safely. Append `--rewrite` to recompute every dataset.

### MMEB Benchmark

Run on one GPU with the convenience wrapper:

```bash
bash scripts/configs/qwen2_5/eval.sh \
  scripts/configs/qwen2_5/benchmark_mmeb.yaml \
  <training-output-dir>
```

Run dataset-parallel evaluation on two GPUs:

```bash
torchrun --standalone --nproc_per_node=2 \
  --module scripts.eval.evaluate_vidore \
  scripts/configs/qwen2_5/benchmark_mmeb.yaml \
  <training-output-dir>
```

Each process loads one model replica on its local GPU and evaluates a disjoint round-robin shard of the pending datasets. Completed results are written to `mmeb_metrics.rank<N>.json` and merged into `mmeb_metrics.json` by rank 0. Rank files left by an interrupted run are merged automatically on the next launch. The `OMP_NUM_THREADS` warning printed by `torchrun` is expected.


## Citation

If you find this work is useful, please cite using this BibTeX:

```tex
@article{yuan2026pixel,
  title={Pixel as the Common Language: Unified Multimodal Embedding via Visual Rendering},
  author={Yuan, Xu and Wu, Pangjing and Fan, Wenqi and Li, Qing},
  journal={arXiv preprint arXiv:2611.30069},
  year={2026}
}
```

## Acknowledgments
We thank the following open-source projects:

- [ColPali](https://github.com/illuin-tech/colpali)
- [MoCa](https://github.com/haon-chen/MoCa)
- [MetaEmbed](https://github.com/facebookresearch/MetaEmbed)


## License
The code is released under the [Apache 2.0 license](./LICENSE).
