# CLIP vs TDA vs FreeTTA Experimental Analysis Pipeline

Compares frozen CLIP, cache-based TDA-style adaptation, and FreeTTA/online-EM-style adaptation on ImageNet, EuroSAT, Oxford Pets, Caltech101, and DTD.

## Install
```bash
conda create -n cliptta python=3.10 -y
conda activate cliptta
pip install -r requirements.txt
```

## Run
```bash
python -m clip_tta_analysis.run_experiment \
  --data-root /path/to/data \
  --datasets eurosat pets caltech101 dtd imagenet \
  --output-root outputs \
  --clip-model ViT-B-16 \
  --pretrained openai \
  --batch-size 1 \
  --device cuda
```

For ImageNet, expected layout is torchvision ImageFolder style:
`/path/to/data/imagenet/val/<class_folder>/*.JPEG`.
Other datasets are downloaded by torchvision when possible.

Outputs per dataset:
- `samples.csv`: per-sample labels, predictions, confidence, entropy, correctness
- `logits_clip.npy`, `logits_tda.npy`, `logits_ftta.npy`
- `stream_stats.csv`: rolling metrics + internal TDA/FreeTTA traces
- PNG plots
- `summary.md`

Important: TDA and FreeTTA here are faithful analysis implementations of the public algorithmic ideas, not a byte-for-byte copy of any official repo. Use the official repos/configs if you need exact paper reproduction.
