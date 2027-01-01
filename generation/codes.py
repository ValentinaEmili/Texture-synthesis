"""
The Transformer never sees pixels, only sequences of codebook indices. This file turns images into sequences of code numbers.
"""

import os
import torch

from config import CODEBOOK
from dataset import DTD_Dataset, get_transform, get_loader
from codebook.model import load_codebook


def augment(data, generator):
    # random flip and random rotation of 0, 90, 180 or 270 degrees
    images = []
    for img in data:
        if torch.rand((), generator=generator) < 0.5:
            img = img.flip(-1)
        k = int(torch.randint(0, 4, (), generator=generator))
        images.append(torch.rot90(img, k, dims=(-2, -1)))
    return torch.stack(images)


@torch.no_grad()
def encode(model, dataset, device, use_augment=False, seed=0):
    generator = torch.Generator().manual_seed(seed)
    all_codes, all_labels = [], []
    for data, labels in get_loader(dataset, 64, seed=seed):
        if use_augment:
            data = augment(data, generator)
        with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
            all_codes.append(model.encode(data.to(device)).cpu())
        all_labels.append(labels)
    return torch.cat(all_codes), torch.cat(all_labels)


def get_codes(cfg, data_path, runs, device):
    # returns {'train': (codes, labels), 'val': (codes, labels), 'test': (codes, labels)}
    name = cfg['codebook']
    path = os.path.join(runs, 'codes', f"{name}_{cfg['n_crops']}{'_aug' if cfg['augment'] else ''}.pt")
    if os.path.exists(path):
        return torch.load(path)

    model = load_codebook(name, runs, device)
    img_size, resize = CODEBOOK[name]['img_size'], CODEBOOK[name]['resize']
    train_dataset = DTD_Dataset(data_path, 'train', get_transform(img_size, resize, train=True, flips=False))

    # different random crops of each training image
    crops = []
    for i in range(cfg['n_crops']):
        print(f"encoding the training images, crop {i + 1}/{cfg['n_crops']}", flush=True)
        crops.append(encode(model, train_dataset, device, cfg['augment'], seed=i))

    codes = {'train': (torch.cat([c for c, _ in crops]), torch.cat([y for _, y in crops]))}
    for split in ('val', 'test'):
        codes[split] = encode(model, DTD_Dataset(data_path, split, get_transform(img_size, resize)), device)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(codes, path)
    return codes