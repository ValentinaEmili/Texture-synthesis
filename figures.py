# figures of the report, from the trained models (runs/) and their results (results/)
# python figures.py --data path/to/dtd
import argparse
import os
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import CODEBOOK, TRANSFORMER
from dataset import DTD_Dataset, get_transform
from codebook.model import load_codebook
from generation.codes import get_codes
from utils import load_json, to_image

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def plot_grid(rows, row_names, path, col_names=None):
    # rows: list of batches of images
    n = len(rows[0])
    fig, axes = plt.subplots(len(rows), n, figsize=(2 * n, 2.1 * len(rows)), squeeze=False)
    for r, images in enumerate(rows):
        for c in range(n):
            axes[r, c].imshow(to_image(images[c]).permute(1, 2, 0))
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
        axes[r, 0].set_ylabel(row_names[r], fontsize=14)
    if col_names:
        for c in range(n):
            axes[-1, c].set_xlabel(col_names[c], fontsize=14)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


@torch.no_grad()
def plot_reconstructions(names, test_dataset, runs, path):
    images = torch.stack([test_dataset[i][0] for i in range(0, len(test_dataset), len(test_dataset) // 8)][:8])
    rows = [images]
    for name in names:
        model = load_codebook(name, runs, device)
        rows.append(model(images.to(device))[0])
    plot_grid(rows, ['original'] + names, path)


def plot_samples(names, test_dataset, runs, path):
    # the i-th sample has the class of the i-th test image
    idx = np.linspace(0, len(test_dataset) - 1, 8).astype(int)
    rows = []
    for name in names:
        codes = torch.from_numpy(np.load(f'results/generation/{name}_samples.npy')).long()
        rows.append(load_codebook(TRANSFORMER[name]['codebook'], runs, device).decode(codes[idx].to(device)))
    plot_grid(rows, names, path, [test_dataset.classes[test_dataset.labels[i]] for i in idx])


def plot_nearest(name, data_path, runs, path):
    # samples and the training crops with the most codes in common
    cfg = TRANSFORMER[name]
    train_codes = get_codes(cfg, data_path, runs, device)['train'][0]
    samples = torch.from_numpy(np.load(f'results/generation/{name}_samples.npy')).long()
    samples = samples[np.linspace(0, len(samples) - 1, 6).astype(int)]

    nearest, overlaps = [], []
    for z in samples:
        overlap = (train_codes == z).float().mean(1)
        nearest.append(train_codes[overlap.argmax()])
        overlaps.append(f'{100 * overlap.max().item():.0f}% same codes')

    model = load_codebook(cfg['codebook'], runs, device)
    rows = [model.decode(samples.to(device)), model.decode(torch.stack(nearest).to(device))]
    plot_grid(rows, ['sample', 'nearest train crop'], path, overlaps)


def plot_history(names, metrics, runs, path):
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        for name in names:
            history = load_json(os.path.join(runs, name, 'history.json'))
            ax.plot([h['step'] for h in history], [h[metric] for h in history], label=name)
        ax.set_title(f'validation {metric}', fontsize=14)
        ax.set_xlabel('step', fontsize=12)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_code_usage(names, path):
    plt.figure(figsize=(7, 4))
    for name in names:
        counts = np.sort(np.load(f'results/codebook/{name}_code_counts.npy'))[::-1]
        plt.semilogy(np.arange(1, len(counts) + 1), counts / counts.sum() + 1e-8, label=name)
    plt.xlabel('codes, from the most to the least used', fontsize=12)
    plt.ylabel('frequency on the test set', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_codebook_size(names, path):
    sizes = [CODEBOOK[name]['num_embeddings'] for name in names]
    scores = [load_json(f'results/codebook/{name}.json') for name in names]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, metric in zip(axes, ('PSNR', 'LPIPS', 'rFID', 'codebook_ppl')):
        ax.plot(sizes, [s[metric] for s in scores], 'o-')
        ax.set_xscale('log', base=2)
        ax.set_xlabel('codebook size', fontsize=12)
        ax.set_title(metric, fontsize=14)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/dtd')
    parser.add_argument('--runs', default='runs')
    parser.add_argument('--out', default='results/figures')
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    test_dataset = DTD_Dataset(args.data, 'test', get_transform(256, 288))
    models = ['taming_vqgan', 'vqgan', 'vqvae', 'vqvae_l1']
    sizes = ['vqvae_k256', 'vqvae_k512', 'vqvae', 'vqvae_k2048']
    transformers = list(TRANSFORMER)

    # codebook
    plot_reconstructions(models, test_dataset, args.runs, f'{args.out}/reconstructions.png')
    plot_history(models, ['LPIPS', 'PSNR', 'codebook_ppl'], args.runs, f'{args.out}/codebook_training.png')
    plot_code_usage(models, f'{args.out}/code_usage.png')
    plot_reconstructions(sizes, test_dataset, args.runs, f'{args.out}/codebook_size_images.png')
    plot_codebook_size(sizes, f'{args.out}/codebook_size.png')

    # generation
    plot_samples(transformers, test_dataset, args.runs, f'{args.out}/samples.png')
    plot_history(transformers, ['val_bits'], args.runs, f'{args.out}/transformer_training.png')
    for name in transformers:
        plot_nearest(name, args.data, args.runs, f'{args.out}/nearest_{name}.png')
