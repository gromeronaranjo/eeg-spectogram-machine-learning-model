# EEG spectrogram classification

PyTorch experiments that classify EEG spectrogram images as alcoholic or non-alcoholic subjects.

## Data

7,200 spectrogram images (5,750 in the original training folder, 1,450 in the original test folder), one per electrode channel and recording. Images and trained weights are not in this repository.

## Notebooks

| Notebook | What it does |
| --- | --- |
| `notebooks/cnn_attention_svm.ipynb` | Residual CNN, a CNN with self-attention, and SVMs on the CNN features |
| `notebooks/experiments/unet_classifier.ipynb` | A U-Net shaped classifier. No final score saved |
| `notebooks/experiments/band_power_features.ipynb` | Early experiments on tabular band-power data |

## Results, and how much to trust them

| Model | Saved score |
| --- | --- |
| CNN with self-attention | 74.5% accuracy, F1 0.73 |
| SVM on CNN features | 81.0% accuracy. **Not valid, see below** |

* Each model is fitted on its training split only, and the 74.5% is scored on images that model did not train on.
* The CNN notebooks merge the original train and test folders and split them again at random, so images from the same person, and probably the same recording, land on both sides. The 74.5% is also the best score seen on that split during training.
* The SVM itself is fitted on the original training folder and scored on the original test folder. The CNN that produces its features, however, was trained on the re-split data, which includes most of that test folder. The 81% is inflated by that leak.
* These numbers do not show how the model would do on a new person. That needs a split by subject.

## Running it

The main notebook was written for Google Colab with a CUDA GPU. Put the images in `data/Train/` and `data/Test/`, each with `alcoholic/` and `non_alcoholic/` folders, and change the Drive path in the first cell.
