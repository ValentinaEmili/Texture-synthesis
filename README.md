# Unconditional Texture Synthesis using Generative Models on a Small Dataset

This project studies which parts of a two-stage generative pipeline (VQGAN + Transformer) are really needed to generate textures when the dataset is small.

In the first stage, a codebook model turns each 256x256 texture into 16x16 discrete codes. In the second stage, a GPT-like Transformer learns to predict the codes one by one. New textures are sampled code by code and decoded into images.

Dataset: [Describable Textures Dataset](https://www.robots.ox.ac.uk/~vgg/data/dtd/), official split 1 (1880 train, 1880 val and 1880 test images, 47 classes).

## Project structure
```text
Texture-synthesis/
│
├── config.py               settings of all the experiments
├── dataset.py              DTD dataset and transforms
├── figures.py              figures of the report
│
├── codebook/               first stage
│   ├── model.py            autoencoder, quantizer and discriminator
│   ├── training.ipynb
│   └── evaluation.ipynb
│
├── generation/             second stage
│   ├── codes.py            images -> sequences of codes
│   ├── transformer.py
│   ├── training.ipynb
│   └── evaluation.ipynb
│
└── results/                tables and figures
```

## Experiments

First stage (`codebook`):

| name | description |
|---|---|
| `taming_vqgan` | VQGAN of Taming Transformers, with half of the channels |
| `vqgan` | our VQGAN: normalized codes, restart of the unused codes, warm-up of the discriminator |
| `vqgan_no_warmup` | `vqgan` without the warm-up |
| `vqvae` | `vqgan` without the discriminator |
| `vqvae_l1` | `vqvae` without the perceptual loss |
| `vqvae_256`, `vqvae_512`, `vqvae_2048` | `vqvae` with a different codebook size (default 1024) |
| `vqvae_seed1`, `vqgan_seed1` | second seed |

Second stage (`generation`):

| name | codes of | description |
|---|---|---|
| `taming_transformer` | `taming_vqgan` | training recipe of Taming Transformers |
| `taming_transformer_vqvae` | `vqvae` | same recipe, better codebook |
| `transformer_uncond` | `vqvae` | our recipe, without the class |
| `transformer_uncond_vqgan` | `vqgan` | same as `transformer_uncond`, other codebook |
| `transformer_uncond_vqvae_l1` | `vqvae_l1` | same as `transformer_uncond`, other codebook |
| `transformer` | `vqvae` | our recipe, with the class |
