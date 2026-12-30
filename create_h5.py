"""Pack the training images into the .h5 file that database.py reads.

    python create_h5.py Datasets/training Datasets/training/data.h5

The training folder must hold images/*.png and groundtruth/*.png with matching file names.
80% of the pairs go into "train", the rest into "test". Images are stored as 8-bit RGB and
ground truths as booleans (road = True); database.py scales the images to 0-1.
"""
import argparse
import pathlib

import h5py
import numpy as np
from PIL import Image


def load_pairs(folder):
    """Returns the images (N, H, W, 3) and road masks (N, H, W), paired by file name."""
    folder = pathlib.Path(folder)
    images = {p.name: p for p in folder.glob("images/*.png")}
    masks = {p.name: p for p in folder.glob("groundtruth/*.png")}
    if not images:
        raise SystemExit(f"No images found in {folder / 'images'}")
    if images.keys() != masks.keys():
        raise SystemExit(f"Images and ground truths do not match: {sorted(images.keys() ^ masks.keys())[:5]}")
    names = sorted(images)
    x = np.stack([np.array(Image.open(images[n]).convert("RGB")) for n in names])
    y = np.stack([np.array(Image.open(masks[n]).convert("L")) > 10 for n in names])
    return x, y


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("training_folder")
    parser.add_argument("h5_path")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    args = parser.parse_args()

    x, y = load_pairs(args.training_folder)
    split = int(args.train_ratio * len(x))
    with h5py.File(args.h5_path, "w") as h5file:
        for name, part in (("train", slice(None, split)), ("test", slice(split, None))):
            h5file[name] = x[part]
            h5file[name + "_groundtruth"] = y[part]
            # one mean and standard deviation per colour channel
            h5file[name + "_mean"] = x[part].mean(axis=(0, 1, 2), keepdims=True).reshape(1, 3)
            h5file[name + "_std"] = x[part].std(axis=(0, 1, 2), keepdims=True).reshape(1, 3)
    print(f"{split} training and {len(x) - split} test images -> {args.h5_path}")


if __name__ == "__main__":
    main()
