import json
import os
import random
import numpy as np
import torch
from PIL import Image
from torch_fidelity import calculate_metrics

# CODEBOOK
base_codebook = dict(
    seed=0, img_size=256, resize=288, batch_size=8, steps=20000, # original paper 30,000
    channels=64, num_embeddings=1024, beta=0.25,
    use_lpips=True, use_disc=True,
    disc_weight=0.8, disc_start=6666 # 1/3 of total steps
)

taming_vqgan = dict(base_codebook, quantizer='taming', embedding_dim=256, lr=4.5e-6 * 8, disc_warmup=0, max_lambda=1e4)
vqgan = dict(base_codebook, quantizer='normalized', embedding_dim=32, lr=1e-4, disc_warmup=2000, max_lambda=1.0)
vqvae = dict(vqgan, use_disc=False)

CODEBOOK = {
    'taming_vqgan': taming_vqgan,
    'vqgan': vqgan,
    'vqgan_no_warmup': dict(vqgan, disc_warmup=0, max_lambda=1e4),
    'vqvae': vqvae,
    'vqvae_l1': dict(vqvae, use_lpips=False),

    # tests with multiple codebook size
    'vqvae_256': dict(vqvae, num_embeddings=256),
    'vqvae_512': dict(vqvae, num_embeddings=512),
    'vqvae_2048': dict(vqvae, num_embeddings=2048),

    # second seed
    'vqvae_seed1': dict(vqvae, seed=1),
    'vqgan_seed1': dict(vqgan, seed=1),
}

# TRANSFORMER
base_transformer = dict(
    seed=0, n_layers=12, heads=8, embed_dim=512,  # Taming Transformers paper used (n_layer, heads, embed_dim) = (24, 16, 1024)
    batch_size=32, steps=20000,
    n_crops=32,                                   # multiple random crops to overcome the limited dataset
)

taming_transformer = dict(base_transformer, conditional=False, start_token='code0', pos='1d', dropout=0.0, augment=False,
                          lr=4.5e-6 * 32, weight_decay=0.01, warmup=0, cosine=False, grad_clip=None, class_drop=0.0)
custom_transformer = dict(base_transformer, conditional=False, start_token='learned', pos='2d', dropout=0.1, augment=True,
                          lr=3e-4, weight_decay=0.1, warmup=1000, cosine=True, grad_clip=1.0, class_drop=0.1)

TRANSFORMER = {
    'taming_transformer': dict(taming_transformer, codebook='taming_vqgan'),
    'taming_transformer_vqvae': dict(taming_transformer, codebook='vqvae'),
    'transformer_uncond': dict(custom_transformer, codebook='vqvae', class_drop=0.0),

    # same transformer on the other codebooks
    'transformer_uncond_vqgan': dict(custom_transformer, codebook='vqgan', class_drop=0.0),
    'transformer_uncond_vqvae_l1': dict(custom_transformer, codebook='vqvae_l1', class_drop=0.0),

    # ablation test for conditional generation
    'transformer': dict(custom_transformer, codebook='vqvae', conditional=True),
}

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_requires_grad(model, requires_grad):
    for param in model.parameters():
        param.requires_grad = requires_grad


def save_json(data, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=1)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def to_image(x):
    # [-1, 1] -> [0, 1]
    return ((x.detach().float().clamp(-1, 1) + 1) / 2).cpu()


def save_images(images, folder, start=0):
    os.makedirs(folder, exist_ok=True)
    images = (to_image(images) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
    for i, img in enumerate(images):
        Image.fromarray(img).save(os.path.join(folder, f'{start + i:05d}.png'))


def save_dataset(loader, folder):
    # saves the real images as png, to compute the FID
    n = 0
    for data, _ in loader:
        save_images(data, folder, n)
        n += len(data)


def compute_fid_kid(real_folder, fake_folder):
    n = min(len(os.listdir(real_folder)), len(os.listdir(fake_folder)))
    scores = calculate_metrics(input1=real_folder, input2=fake_folder, cuda=torch.cuda.is_available(),
                               fid=True, kid=True, kid_subset_size=min(1000, n), verbose=False)
    return (scores['frechet_inception_distance'], scores['kernel_inception_distance_mean'],
            scores['kernel_inception_distance_std'])