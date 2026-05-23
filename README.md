# ResNet18 Feature Extraction on CIFAR-10

Fine-tuning a pretrained ResNet18 (ImageNet) on the CIFAR-10 dataset using a **feature extraction** strategy — only the final classification layer is retrained while the entire backbone stays frozen.

---

## Setup

| Item | Value |
|---|---|
| Model | ResNet18 (pretrained on ImageNet) |
| Dataset | CIFAR-10 (10 classes, 60 000 images) |
| Strategy | Feature extraction — FC layer only |
| Device | CPU |
| Input size | 64 × 64 (upscaled from 32 × 32) |
| Transforms | Resize → ToTensor → Normalize (ImageNet stats) |
| Augmentation | None |

---

## Data Splits

| Split | Samples |
|---|---|
| Train | 45 000 |
| Validation | 5 000 |
| Test | 10 000 |

---

## Hyperparameters

| Parameter | Value |
|---|---|
| Batch size | 64 |
| Epochs | 15 (max) |
| Early stopping patience | 5 |
| Optimizer | SGD |
| Learning rate | 1e-3 |
| Momentum | 0.9 |
| Weight decay | 1e-4 |
| LR scheduler | StepLR (step=5, γ=0.1) |

---

## Model Architecture

ResNet18 with all layers frozen. Only the final fully-connected layer was replaced and trained:

```
Original FC : Linear(512 → 1000)   [frozen / discarded]
New FC      : Linear(512 → 10)     [trained]
```

| | Count |
|---|---|
| Total parameters | 11 181 642 |
| Trainable parameters | 5 130 (0.046%) |
| Frozen parameters | 11 176 512 |

---

## Training Results

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | LR | Note |
|---|---|---|---|---|---|---|
| 1 | 1.3247 | 0.5539 | 1.0849 | 0.6394 | 0.001000 | ✔ saved |
| 2 | 1.0975 | 0.6285 | 1.0504 | 0.6508 | 0.001000 | ✔ saved |
| 3 | 1.0596 | 0.6427 | 1.0368 | 0.6558 | 0.001000 | ✔ saved |
| 4 | 1.0429 | 0.6455 | 1.0141 | 0.6652 | 0.001000 | ✔ saved |
| 5 | 1.0333 | 0.6479 | 1.0265 | 0.6590 | 0.001000 | no imp 1/5 |
| 6 | 1.0032 | 0.6600 | 0.9953 | 0.6672 | 0.000100 | ✔ saved |
| 7 | 1.0018 | 0.6582 | 1.0091 | 0.6634 | 0.000100 | no imp 1/5 |
| 8 | 0.9989 | 0.6616 | 1.0069 | 0.6648 | 0.000100 | no imp 2/5 |
| 9 | 0.9968 | 0.6608 | 0.9973 | 0.6714 | 0.000100 | no imp 3/5 |
| **10** | **0.9960** | **0.6598** | **0.9907** | **0.6666** | 0.000100 | **✔ saved (best)** |
| 11 | 0.9935 | 0.6630 | 1.0070 | 0.6646 | 0.000010 | no imp 1/5 |
| 12 | 0.9931 | 0.6629 | 1.0005 | 0.6636 | 0.000010 | no imp 2/5 |
| 13 | 0.9933 | 0.6634 | 0.9909 | 0.6676 | 0.000010 | no imp 3/5 |
| 14 | 0.9946 | 0.6622 | 1.0089 | 0.6602 | 0.000010 | no imp 4/5 |
| 15 | 0.9915 | 0.6628 | 0.9972 | 0.6668 | 0.000010 | no imp 5/5 |

> Early stopping triggered at epoch 15 (patience exhausted).  
> Best checkpoint saved at **epoch 10** — val loss `0.9907`, val accuracy **66.66%**.

---

## Key Observations

- **Fast convergence in early epochs** — val accuracy jumped from 63.9% → 66.5% in the first 4 epochs at LR=1e-3.
- **LR decay helped** — the StepLR drop at epoch 6 (1e-3 → 1e-4) pushed val loss to its best value (0.9907 at epoch 10).
- **Plateaued after epoch 10** — the second LR drop (epoch 11, 1e-4 → 1e-5) brought no further improvement; early stopping correctly terminated training at epoch 15.
- **Train/Val gap is small** — train acc (~66%) and val acc (~67%) are very close, indicating no overfitting, as expected when only a single linear layer is trained.

---

## Output Files

| File | Description |
|---|---|
| `resnet18_cifar10_finetune.ipynb` | Full training notebook |
| `best_model.pth` | Best model weights (epoch 10) |
| `training_curves.png` | Loss & accuracy plots |
| `confusion_matrix.png` | Per-class confusion matrix on test set |

---

## Training Curves

Loss and accuracy tracked across all 15 epochs for both train and validation sets. The dashed vertical line marks the best epoch (epoch 10).

![Training Curves](training_curves.png)

---

## Confusion Matrix

Per-class prediction breakdown on the held-out test set.

![Confusion Matrix](confusion_matrix.png)

---

## CIFAR-10 Classes

`airplane · automobile · bird · cat · deer · dog · frog · horse · ship · truck`
