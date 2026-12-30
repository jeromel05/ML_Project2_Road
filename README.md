# Road segmentation from satellite images

Finding roads in satellite images, pixel by pixel. This was a group project for the Machine Learning course (CS-433) at EPFL in 2019, by Luc Michels, Grégoire van Oldeneel and Jérôme Lüscher.

**Result: F1 score of 0.908** on the AIcrowd test set, with a U-Net trained on only 100 labelled images. The method and all experiments are in the [final report](CS_433_FINAL%20REPORT.pdf).

The final model is a Keras U-Net, in [`scripts/`](scripts). The rest of the repository is the earlier work that led to it: logistic regression, small PyTorch networks and a PyTorch U-Net.

## The task

The training set has 100 satellite images (400 × 400 pixels) with hand-labelled roads. The test set has 50 images of 608 × 608 pixels. Predictions are scored with the [F1 score](https://en.wikipedia.org/wiki/F1_score) on blocks of 16 × 16 pixels, because only about 21% of the training pixels are road and plain accuracy would be misleading.

## The final model

1. **Patches:** images are cut into overlapping 128 × 128 patches, which gives far more training data.
2. **Augmentation:** patches are randomly rotated (up to 45°) and changed in brightness, so diagonal and shaded roads are recognised.
3. **Network:** a 4-level U-Net with dilated convolutions and dropout, trained with Adam and binary cross-entropy.
4. **Prediction:** overlapping patch predictions are averaged, cut off at 0.3, and small isolated spots are removed.

Selected results from the report (all are 4-level U-Nets on patches, except where noted):

| Augmentation | F1 validation | F1 test set |
|---|---|---|
| None, without patches | 0.796 | – |
| None | 0.973 | 0.868 |
| Flips | 0.963 | 0.876 |
| Rotation | 0.942 | 0.871 |
| Rotation, 5-level U-Net | 0.924 | 0.904 |
| **Rotation, brightness** (final model) | **0.942** | **0.908** |

The validation score is a poor guide to the test score: the model without augmentation did best on validation and worse on the test set, which has more diagonal roads.

## Files

| Path | What |
|---|---|
| `CS_433_FINAL REPORT.pdf` | The report |
| `scripts/src/run.py` | The final model: trains it (or loads saved weights), predicts the test images and writes `submission.csv` |
| `scripts/utilities/` | The Keras U-Nets with 4 and 5 levels, patches, augmentation and post-processing |
| `network.py` | PyTorch networks: U-Net and a small encoder-decoder |
| `create_h5.py` | Packs the training images into one `.h5` file |
| `database.py` | Reads that file, with random rotations and crops |
| `helpers.py` | F1 score and loss, predictions, submission file. The prediction functions need a CUDA GPU |
| `simplest_nn.ipynb`, `simplest_longer_nn.ipynb` | First small PyTorch network, on a CPU and on Google Colab |
| `src/` | Logistic regression on hand-made features |
| `tf_aerial_images.py`, `mask_to_submission.py`, `submission_to_mask.py`, `src/segment_aerial_images.ipynb` | Example code provided by the course |

## Run the final model

The code was written for TensorFlow 1. It also runs on TensorFlow 2.15, the last version with Keras 2, which needs Python 3.9 to 3.11:

```bash
pip install "tensorflow==2.15.*" "numpy<2" scikit-learn scikit-image scipy matplotlib h5py pillow
mkdir -p data/models data/results
cd scripts/src
python run.py
```

First put the course's `training/` and `test_set_images/` folders into `data/` (see below for where the data comes from). Training needs a GPU and about 18 GB of memory. The trained weights are not in the repository. If you have them as `data/models/keras_model_patch128_final.hdf5`, `python run.py True` skips the training.

`run.py` is not set up exactly like the best model in the report. To get closer to it, change these settings:

| Setting | In the code | In the report |
|---|---|---|
| Epochs (`epochs` in `run.py`) | 1 | up to 500, with early stopping |
| Dilation (`dilation_rate` of `unet_4_layers`) | 1 | 2 |
| Random flips (`create_train_test_generators` in `helpers.py`) | always on | off |

## Try the PyTorch code

```bash
pip install torch torchvision h5py pillow matplotlib scipy
python create_h5.py Datasets/training Datasets/training/data.h5
```

`Datasets/training` must hold the course's `images/` and `groundtruth/` folders. The data isn't included; it came from the [AIcrowd challenge](https://www.aicrowd.com/challenges/epfl-ml-road-segmentation).

```python
import torch
from database import load_dataset
from network import UNet

images, roads = next(iter(load_dataset("Datasets/training/data.h5", training=True)))
net = UNet(n_channels=3, n_classes=1).to(images.device)
loss = torch.nn.BCEWithLogitsLoss()(net(images), roads)  # UNet returns logits
```

## Credits

The U-Net in `network.py` is adapted from [milesial/Pytorch-UNet](https://github.com/milesial/Pytorch-UNet).
