# FID and KID between the real validation images and the real test images:
# the score that a perfect generator would get
# python real_images.py --data path/to/dtd
import argparse
import shutil

from dataset import DTD_Dataset, get_transform, get_loader
from config import save_dataset, compute_fid_kid, save_json

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/dtd')
    args = parser.parse_args()

    for split in ('val', 'test'):
        loader = get_loader(DTD_Dataset(args.data, split, get_transform(256, 288)), 32)
        save_dataset(loader, f'temp/real_images/{split}')

    fid, kid, kid_std = compute_fid_kid('temp/real_images/val', 'temp/real_images/test')
    shutil.rmtree('temp/real_images')
    print(f"FID {fid:.2f} | KID {kid:.5f} +- {kid_std:.5f}")
    save_json({'FID': fid, 'KID': kid, 'KID_std': kid_std}, 'results/real_images.json')
