# Training and evaluation

The training pipeline uses the existing `Dataset/Training` and `Dataset/Testing`
folders. VGG16 and AlexNet use frozen ImageNet feature extractors with a newly
trained global-pooling classifier. The Testing folder is not used for training,
validation, checkpoint selection, or early stopping.

## Train both transfer-learning models

From the project root, install the project dependencies and run:

```powershell
uv sync
python -m training.main vgg16 --epochs 12 --batch-size 16 --patience 4
python -m training.main alexnet --epochs 12 --batch-size 16 --patience 4
python -m streamlit run app.py
```

The first run downloads the official ImageNet weights for each architecture
(TorchVision reuses its local cache on later runs). If VGG16 cannot download its
weights because of an internet or DNS failure, training continues with randomly
initialized VGG16 weights and trains the full network from scratch. The
connection warning and the model's training mode are saved in the run status and
shown in the dashboard. To choose this mode without trying to download weights,
run `python -m training.main vgg16 --no-pretrained`.

Training selects checkpoints by validation loss and then automatically
evaluates the selected checkpoint on all of `Dataset/Testing`. The app shows
measured metrics only after that evaluation has completed. If a run is
interrupted, its status and completed epoch history remain visible, but no
unfinished test metrics are published.

To re-evaluate a saved checkpoint without retraining:

```powershell
python -m training.evaluate vgg16
python -m training.evaluate alexnet
```

Optional CLI settings include `--lr`, `--weight-decay`, `--checkpoint`, and
`--test-dir`. Use `python -m training.main --help` or
`python -m training.evaluate --help` for the full options.

## Data and preprocessing

* Training and validation are a deterministic, stratified 80/20 split of
  `Dataset/Training`, using `SEED` (default `42`).
* `Dataset/Testing` is used only by the evaluation command and both models use
  the same complete test folders.
* Folder order is validated as `glioma`, `meningioma`, `notumor`, `pituitary`.
* Both pretrained backbones receive RGB images resized to 224×224 and normalized
  with ImageNet mean and standard deviation. Training-time flips and small
  rotations are not applied to validation or testing images.
* With pretrained weights, convolutional feature extractors stay frozen; only
  the four-class classifier is optimized, and extracted features are cached.
  VGG16 fallback/scratch training instead optimizes the full network.

## Outputs

| Model | Checkpoint | Training/evaluation artifacts |
| --- | --- | --- |
| VGG16 | `models/vgg16_brain_mri.pth` | `results/transfer_learning/vgg16/` |
| AlexNet | `models/alexnet_brain_mri.pth` | `results/transfer_learning/alexnet/` |

Each results folder contains per-epoch `training_history.json`, `epochs.csv`,
actual `training_curves.png`, `eval_metrics.json`, `confusion_matrix.png`,
`roc_auc.png`, and `status.json`. Metrics include accuracy, macro/weighted
precision, recall, F1, a classification report, per-class support, confusion
matrix, and one-vs-rest ROC-AUC where defined.

The unchanged Custom CNN checkpoint remains `models/model_38`. If you explicitly
train the Custom CNN with this pipeline, its new checkpoint is saved separately
as `models/custom_cnn_retrained.pth`.

## Custom CNN ROC-AUC and precision-recall

Evaluate the shipped `models/model_38` checkpoint on every image in
`Dataset/Testing` and write the probabilities, true labels, per-class metrics,
and plots without retraining:

```powershell
python -m training.evaluate custom_cnn --checkpoint models/model_38
```

Artifacts are saved under `results/transfer_learning/custom_cnn/`:

* `prediction_probabilities.csv` — one row per test image and one probability
  column per class.
* `true_labels.csv` — the matching image paths and ground-truth labels.
* `roc_auc.png` and `precision_recall.png` — one-vs-rest curves for all four
  classes.
* `eval_metrics.json` — per-class ROC-AUC and average precision, macro averages,
  and evaluation metadata.

The original notebook checkpoint has five output neurons but only four dataset
classes. Evaluation uses the four class outputs in the order recorded by the
notebook's saved confusion matrix and normalizes their logits over those four
classes; the unused fifth output is excluded. The app shows these full-test
curves on the Model Performance page, separately from the notebook's
656-image accuracy/confusion-matrix results.

## Custom CNN training history

The shipped notebook includes its actual per-epoch console output. Export those
recorded values without retraining:

```powershell
python -m training.export_notebook_history
```

This writes `epochs.csv` and `training_curves.png` to
`results/transfer_learning/custom_cnn/`. Accuracy columns in the CSV are
percentages. When training through `training.main`, the history CSV and plot
are saved after each completed epoch automatically.

Run the app with `python -m streamlit run app.py` and open **Model Performance**
to view the epoch table and charts or download `epochs.csv`.

## Configuration

Defaults can also be supplied through environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `SEED` | `42` | Reproducible train/validation split |
| `EPOCHS` | `12` | Maximum epochs |
| `LR` | `1e-3` | Adam learning rate |
| `BATCH_SIZE` | `16` | Image feature-extraction batch size |
| `PATIENCE` | `4` | Early-stopping patience |
| `WEIGHT_DECAY` | `1e-4` | Adam weight decay |
| `USE_AMP` | `1` | Mixed precision on CUDA; disabled automatically on CPU |

PyTorch uses CUDA when available and otherwise runs on CPU. The model pages
reflect live status files and do not claim results for a model whose evaluation
has not completed.
