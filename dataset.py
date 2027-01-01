import os
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset, DataLoader

class DTD_Dataset(Dataset):
    def __init__(self, root, split, transform):
        with open(os.path.join(root, 'labels', f'{split}1.txt')) as f:
            names = [line.strip() for line in f if line.strip()]

        self.files = [os.path.join(root, 'images', name) for name in names]
        self.classes = sorted({name.split('/')[0] for name in names})
        self.labels = [self.classes.index(name.split('/')[0]) for name in names]
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert('RGB')
        return self.transform(img), self.labels[idx]


def get_transform(img_size, resize, train=False, flips=True):
    transformations = [transforms.Resize(resize)]
    if train:
        transformations.append(transforms.RandomCrop(img_size))
        if flips:
            transformations += [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()]
    else:
        transformations.append(transforms.CenterCrop(img_size))
    transformations += [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]    # [-1, 1]
    return transforms.Compose(transformations)


def get_loader(dataset, batch_size, shuffle=False, seed=0):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=4, generator=torch.Generator().manual_seed(seed))