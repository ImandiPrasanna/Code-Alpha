# Character Recognition Model

A deep learning project that recognises **36 character classes** (digits 0–9 and uppercase letters A–Z) from images using a fine-tuned **ResNet-18** model trained on a combined MNIST + EMNIST dataset. Designed to run on Google Colab with GPU acceleration.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Data Pipeline](#data-pipeline)
- [Model Architecture](#model-architecture)
- [Training](#training)
- [Inference](#inference)
- [Evaluation](#evaluation)
- [Dependencies](#dependencies)

---

## Project Overview

**Task:** Build an image classification model that identifies handwritten or printed characters — digits (0–9) and uppercase letters (A–Z) — from grayscale images.

| Class Range | Characters |
|-------------|-----------|
| 0 – 9 | Digits (from MNIST) |
| 10 – 35 | Uppercase Letters A–Z (from EMNIST) |

**Total classes:** 36  
**Architecture:** Pretrained ResNet-18 with a custom classification head  
**Framework:** PyTorch  
**Hardware:** GPU (CUDA) — T4 on Google Colab

---

## Dataset

Two publicly available datasets are combined:

| Dataset | Split | Source | Classes |
|---------|-------|--------|---------|
| **MNIST** | Train: 60,000 / Test: 10,000 | `torchvision.datasets.MNIST` | Digits 0–9 |
| **EMNIST Letters** | Train: ~124,800 / Test: ~20,800 | `torchvision.datasets.EMNIST(split='letters')` | Letters A–Z |

Both datasets are downloaded automatically via `torchvision` on first run.

### Label Mapping

EMNIST Letters originally uses labels 1–26 (A–Z). A custom wrapper shifts them to **10–35** so they are contiguous with MNIST's 0–9 labels:

```
EMNIST label → (label - 1) + 10
```

---

## Project Structure

```
character-recognition/
│
├── Character_Recognition.ipynb     # Main Colab notebook
├── best_36class_model.pth          # Best model weights (saved during training)
├── data/                           # Auto-downloaded MNIST & EMNIST data
└── README.md                       # Project documentation
```

---

## Installation

### Local Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd character-recognition
   ```

2. **Install dependencies**
   ```bash
   pip install torch torchvision tqdm scikit-learn seaborn matplotlib
   ```

3. **Run the notebook**
   ```bash
   jupyter notebook Character_Recognition.ipynb
   ```

### Google Colab (Recommended)

1. Upload `Character_Recognition.ipynb` to Colab.
2. Set runtime to **GPU** (Runtime → Change runtime type → T4 GPU).
3. Run all cells — datasets download automatically.

---

## Data Pipeline

### Preprocessing (applied to all images)

```
Resize → (224, 224)           # Match ResNet-18 input size
Grayscale → 3 channels        # ResNet expects 3-channel input
ToTensor                      # Convert PIL image to tensor
Normalize (mean=0.5, std=0.5) # Standardise pixel values to [-1, 1]
```

### DataLoader Configuration

| Parameter | Value |
|-----------|-------|
| Batch size | 64 |
| Train shuffle | True |
| Test shuffle | False |

The final combined datasets are created via `ConcatDataset([mnist, emnist])`.

---

## Model Architecture

**Base:** `torchvision.models.resnet18(pretrained=True)` — pretrained on ImageNet

**Modification:** The final fully-connected layer is replaced to output 36 classes:

```python
model.fc = nn.Linear(model.fc.in_features, 36)
```

This transfer learning approach leverages ImageNet feature representations while adapting the classifier head to the character recognition task.

---

## Training

| Hyperparameter | Value |
|---------------|-------|
| Epochs | 25 |
| Batch size | 64 |
| Optimiser | Adam (`lr=0.001`) |
| Loss function | CrossEntropyLoss |
| LR Scheduler | StepLR (`step_size=7`, `gamma=0.1`) |

### Training Loop

Each epoch:
1. **Train** — forward pass, compute loss, backpropagate, update weights
2. **Evaluate** — run on test set with `torch.no_grad()`
3. **Checkpoint** — save model weights if test accuracy improves (`best_36class_model.pth`)

Progress is displayed per-batch using `tqdm`.

---

## Inference

After training, load the best saved model and predict on any image:

```python
import string

classes = list(string.digits) + list(string.ascii_uppercase)
# ['0','1',...,'9','A','B',...,'Z']

model.load_state_dict(torch.load("best_36class_model.pth"))
model.eval()

def predict_image(image):
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)
    return classes[predicted.item()], confidence.item()
```

**Sample usage:**
```python
pred_char, conf = predict_image(sample_img)
print("Predicted:", pred_char)
print("Confidence:", round(conf * 100, 2), "%")
```

The function returns the **predicted character** and its **softmax confidence score**.

---

## Evaluation

### Confusion Matrix

A 36×36 confusion matrix is computed over the full test set using `sklearn.metrics.confusion_matrix` and visualised as a heatmap with `seaborn`:

```
Axes: True label (Y) vs Predicted label (X)
Classes: ['0','1',...,'9','A','B',...,'Z']
Colormap: Blues
Figure size: 14×14
```

This provides a detailed breakdown of per-class prediction accuracy and common misclassifications (e.g., distinguishing 'O' from '0', or 'I' from '1').

---

## Dependencies

| Library | Purpose |
|---------|---------|
| `torch` | Core deep learning framework |
| `torchvision` | Datasets (MNIST, EMNIST) and pretrained models (ResNet-18) |
| `tqdm` | Training progress bar |
| `scikit-learn` | Confusion matrix computation |
| `seaborn` | Confusion matrix heatmap visualisation |
| `matplotlib` | Plotting |

Install all at once:
```bash
pip install torch torchvision tqdm scikit-learn seaborn matplotlib
```

---

## Notes

- The notebook was developed on **Google Colab with a T4 GPU**. Running on CPU is possible but significantly slower given the 25-epoch training loop over 180,000+ combined samples.
- The `ModuleNotFoundError: No module named 'torch'` in cell 1's output is a Colab environment issue resolved by restarting the runtime after installing PyTorch — it does not affect the notebook logic.
- EMNIST Letters uses labels 1–26 (not 0–25), so the `EMNIST36` wrapper class is critical to avoid label collisions with MNIST digits.
- The saved model file `best_36class_model.pth` stores only the **state dict** (weights), not the full model — always reconstruct the architecture before loading.
