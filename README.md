# EEG spectrogram classification with spatial attention

A residual CNN classifies individual EEG spectrograms using the dataset’s two labels, `alcoholic` and `non_alcoholic`. Each input represents one electrode channel from one recording.

## Results

The best recorded checkpoint classified **537 of 721 images correctly**. The model first reached that score between epochs 106 and 110.

| Evaluation | Accuracy | F1 |
| --- | ---: | ---: |
| Best checkpoint by accuracy | **74.48%** | **0.7294** |
| Last logged check, epoch 115 | 71.57% | 0.6954 |

The [training notebook](notebooks/cnn_attention_svm.ipynb) randomly assigns 90% of the images to training and 10% to evaluation. It records metrics every 500 updates and saves the checkpoint with the highest accuracy. F1 uses `alcoholic` as the positive class with a probability threshold of 0.5. These scores describe performance on that image split. Performance on unseen participants remains unmeasured.

## Model

Four residual blocks expand the feature maps from 64 to 512 channels. After the third block, a spatial attention layer compares time–frequency locations using 128-channel queries, keys and values. A residual connection adds the result back to the feature map. Global average pooling, dropout and a linear layer produce a single logit.

The run used AdamW with an initial learning rate of 0.0001, batches of four and binary cross-entropy with logits. Training augmentations include small affine transformations and random erasing.

## Running the experiment

Install the [dependencies](requirements.txt) and open the [notebook](notebooks/cnn_attention_svm.ipynb) in Colab. Set the working directory to the folder containing [arguments.yaml](notebooks/arguments.yaml) and the following image directories.

```text
data/
├── Train/
│   ├── alcoholic/
│   └── non_alcoholic/
└── Test/
    ├── alcoholic/
    └── non_alcoholic/
```

Run the image preparation and split cells, then the `CNNAttention` definition, training loop and continuation cells. The PNGs and trained weights are external to the repository. The split is randomized on each run.
