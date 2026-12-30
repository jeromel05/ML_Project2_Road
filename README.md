# Road segmentation from satellite images

Finding roads in satellite images, pixel by pixel, with a U-Net trained on only 100 labelled images.

**F1 score of 0.908** on the test set of the AIcrowd challenge.

<p align="center">
  <img src="figures/prediction.png" width="720" alt="Left: predicted roads in white on black, with a few small pink spots. Right: the same roads in red on top of the satellite image.">
  <br>
  <em>A test image. Left: the prediction, with small spots that are removed afterwards in pink. Right: the result on top of the satellite image.</em>
</p>

Group project by Luc Michels, Grégoire van Oldeneel and Jérôme Lüscher for the Machine Learning course (CS-433) at EPFL, 2019. The [final report](CS_433_FINAL%20REPORT.pdf) describes the method and all experiments.

## The task

- **Training:** 100 satellite images of 400 × 400 pixels, with the roads marked.
- **Test:** 50 larger images, 608 × 608 pixels, with more diagonal roads than the training images.
- **Score:** the [F1 score](https://en.wikipedia.org/wiki/F1_score) on blocks of 16 × 16 pixels. Most of each image is not road, so plain accuracy would be misleading.

## How it works

1. **Patches:** images are cut into overlapping 128 × 128 patches. This gives more training data and works for any image size.
2. **Augmentation:** patches are randomly rotated (up to 45°), flipped and changed in brightness, so that diagonal and shaded roads are found too.
3. **Network:** a 4-level [U-Net](https://arxiv.org/abs/1505.04597) with dilated convolutions and dropout, written in Keras and trained with Adam and binary cross-entropy.
4. **Prediction:** each pixel gets the average of all patches that cover it. Averages of 0.3 or more count as road, and small isolated spots are removed.

Looking at the mistakes guided the choice of augmentation. Shadows, for example, left gaps in the predicted roads, which is why we added the brightness changes:

<p align="center">
  <img src="figures/shaded_roads.png" width="720" alt="Predicted roads with gaps marked by red boxes, next to the satellite image, where buildings cast shadows on the road at the same places.">
  <br>
  <em>Before the brightness changes: the road is missed where buildings shade it (red boxes).</em>
</p>

## Results

Selected results from the report:

| Network | Augmentation | F1 validation | F1 test |
|---|---|---|---|
| 4 levels, whole images | None | 0.796 | – |
| 4 levels | None | 0.973 | 0.868 |
| 4 levels | Flips | 0.963 | 0.876 |
| 4 levels | Rotation | 0.942 | 0.871 |
| 5 levels | Rotation | 0.924 | 0.904 |
| **4 levels** (final model) | **Rotation, flips, brightness** | **0.942** | **0.908** |

- **Patches:** cutting the images into patches raised the validation score from 0.796 to 0.973.
- **Validation was a poor guide to the test score.** The model without augmentation did best on validation but near the bottom on the test set. Besides the extra diagonal roads in the test set, a possible reason is that `run.py` validates on patches that overlap with training patches.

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
| Validation split (`run.py`) | 20% of the patches, which overlap with training patches | 20 of the 100 images |
| Smallest spot kept (`threshold` in `run.py`) | more than 16 × 16 pixels | 32 × 16 pixels |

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

## Files

The final model is in [`scripts/`](scripts). The rest is the earlier work that led to it: logistic regression, small PyTorch networks and a PyTorch U-Net.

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

## Credits and license

The U-Net in `network.py` is adapted from [milesial/Pytorch-UNet](https://github.com/milesial/Pytorch-UNet), which is under GPL-3.0. This project is therefore also under the [GPL-3.0](LICENSE): you can use, change and share it, as long as you share your version under the same license.

The course's example code (listed under [Files](#files)) and its satellite images belong to their authors and are not covered by this license.
