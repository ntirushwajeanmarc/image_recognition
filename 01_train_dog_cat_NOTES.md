# Deep-dive notes: `01_train_dog_cat.ipynb`

Audience: students and engineers who already know basic Python and want the **math**, **API semantics**, and **design choices** behind each line.

Conventions: scalars in italics in prose, vectors bold when useful. PyTorch uses row conventions for batches: a batch of images is a tensor of shape \((B, C, H, W)\) (batch, channels, height, width).

---

## Cell 0 — Title (markdown)

- **Binary image classification**: each input is an image; the label is one of two classes (here: cat vs dog). Mathematically, the model implements a function \(f_\theta : \mathbb{R}^{C \times H \times W} \rightarrow \mathbb{R}^2\) (two logits before softmax), trained so that the predicted class matches the label.

- **Transfer learning**: start from weights trained on a large source task (ImageNet, 1000 classes) and adapt them to this small target task (2 classes). Idea: early layers learn generic edges/textures; only the later layers and the new “head” need strong adjustment.

- **ResNet-18**: residual network with 18 layers (in the usual counting used by torchvision). Skip connections ease optimization of deep nets (see Cell 4).

---

## Cell 1 — Google Drive and project layout

| Line / block | Explanation |
|--------------|-------------|
| `from google.colab import drive` | Colab-specific API to attach your Google Drive as a filesystem under `/content/drive`. |
| `drive.mount('/content/drive')` | OAuth flow in the browser; after success, files persist in *your* Drive (unlike `/tmp` in Colab). |
| `import os` | Standard library for paths, directory creation, listing. |
| `ROOT = '/content/drive/MyDrive/dog_cat_demo'` | All artifacts (data, checkpoints, plots) live under one folder for reproducibility and easy backup. |
| `os.makedirs(f'{ROOT}/checkpoints', exist_ok=True)` | Creates `checkpoints/` if missing. `exist_ok=True` avoids errors if the folder already exists. |
| Comments on folder structure | Training code expects **`ImageFolder` layout**: one subfolder per class name (`cats/`, `dogs/`), each containing images. `torchvision.datasets.ImageFolder` infers labels from directory names. |
| `print('Drive mounted.')` | Simple confirmation after interactive mount. |

**Why Drive?** Colab VMs are ephemeral; saving to Drive keeps `best_model.pth` and plots after the session ends.

---

## Cell 2 — Optional dataset download (Oxford-IIIT Pet)

| Line / block | Explanation |
|--------------|-------------|
| `import subprocess, os, zipfile` | `subprocess` runs shell commands (`wget`, `tar`). `zipfile` is imported but unused in this version—harmless leftover. |
| `DATA_DIR = f'{ROOT}/data'` | Root for `ImageFolder`: must contain **only** class subfolders (plus no stray checkpoint dirs—see Cell 3). |
| `DOG_DIR`, `CAT_DIR` | Absolute paths to the two class folders. |
| `os.makedirs(..., exist_ok=True)` | Ensures empty folders exist before counting or copying files. |
| `if len(os.listdir(DOG_DIR)) < 10` | Heuristic: if you already have ≥10 dog images, skip download (assumes you curated data yourself). |
| `wget ... images.tar.gz` | Downloads the **Oxford-IIIT Pet** image archive (37 pet breeds; filenames encode species and breed). |
| `tar -xzf ... -C /tmp/pets/` | Decompresses `.tar.gz` into `/tmp/pets/`. Typical layout: `images/` with files like `beagle_123.jpg`. |
| `dog_breeds`, `cat_breeds` | Lists of **filename prefixes** for breeds (must match actual filenames in that dataset). |
| `glob.glob(f'/tmp/pets/images/{breed}_*.jpg')[:50]` | Per breed, up to 50 images. Glob matches `breed_` + arbitrary middle + `.jpg`. |
| `shutil.copy(f, DOG_DIR)` | Copies file into `dogs/`; label for training will be “dogs” (folder name). |
| Same for cats | Builds a balanced-ish subset without manual uploads. |
| `print(f'Dogs: ... Cats: ...')` | `os.listdir` counts files; hidden files (e.g. `.DS_Store`) would be counted as “images”—usually negligible on Colab/Linux. |

**ML note:** This is **not** the original Kaggle Dogs vs Cats dataset; it is a **convenience subset** from Oxford Pets. For publication or strict comparability, document the exact source and splits.

---

## Cell 3 — Device, hyperparameters, transforms, `DataLoader`

### Imports

| Import | Role |
|--------|------|
| `torch` | Core tensors, autograd, device placement. |
| `torchvision.transforms as T` | Deterministic and random image preprocessing. |
| `datasets`, `models` | `ImageFolder` and pretrained ResNet. |
| `DataLoader`, `random_split` | Batched loading and train/val partition. |
| `torch.nn as nn` | Modules and losses (used more in next cells). |
| `shutil` | Remove `.ipynb_checkpoints` under `DATA_DIR` if present. |

### Hyperparameters

| Symbol | Value | Meaning |
|--------|-------|---------|
| `DEVICE` | `'cuda'` or `'cpu'` | Where tensors live. GPU enables fast matmul for convolutions. `cuda.is_available()` is False on CPU-only machines. |
| `BATCH_SIZE` | 32 | Number of images per optimizer step. Larger batches → lower gradient noise, more memory. Effective noise scales \(\sim 1/\sqrt{B}\) in many analyses. |
| `EPOCHS` | 10 | One epoch = one full pass over the training subset. |
| `LR` | `3e-4` | Base learning rate \(\eta\) for AdamW. Transfer learning often uses \(10^{-4}\)–\(10^{-3}\) for fine-tuning. |
| `IMG_SIZE` | 224 | Height and width after crop. Matches **ImageNet** pretrained ResNet expectation. |
| `VAL_SPLIT` | 0.2 | 20% of samples for validation; used for early monitoring and model selection (here: save best checkpoint by val accuracy). |

### Training transforms (`train_tf`)

Applied **on the fly** each time an image is read (stochastic augmentation).

1. **`RandomResizedCrop(224)`**  
   - Randomly samples a crop with area in \([0.08, 1.0]\) of the image and aspect ratio in \([3/4, 4/3]\) (defaults), then resizes to \(224 \times 224\).  
   - **Why:** scale and position invariance; regularizes the network so it does not memorize exact framing.

2. **`RandomHorizontalFlip()`**  
   - Flips left–right with default probability 0.5.  
   - **Why:** mirror symmetry for natural photos; equivalent to doubling data diversity for symmetric objects.

3. **`ColorJitter(0.2, 0.2, 0.2)`**  
   - Random brightness, contrast, saturation jitter (defaults for hue may apply—see torchvision docs).  
   - **Why:** robustness to lighting and camera settings.

4. **`ToTensor()`**  
   - Converts PIL/ndarray \(H \times W \times C\) uint8 in \([0,255]\) to float tensor \(C \times H \times W\) in \([0, 1]\).

5. **`Normalize(mean, std)`**  
   - Per channel: \(x' = (x - \mu_c) / \sigma_c\) with ImageNet statistics  
     \(\mu = [0.485, 0.456, 0.406]\), \(\sigma = [0.229, 0.224, 0.225]\).  
   - **Why:** Pretrained weights were trained with this normalization; matching it keeps activations in a familiar range for BatchNorm layers.

### Validation transforms (`val_tf`)

- **`Resize(256)`** then **`CenterCrop(224)`**: standard ImageNet-style **ten-crop** alternative for single-crop eval—one deterministic center crop at fixed scale. No randomness so metrics are repeatable.

### Dataset and split

| Code | Explanation |
|------|-------------|
| `shutil.rmtree(checkpoint_path)` | Jupyter can create `.ipynb_checkpoints` inside `data/`; `ImageFolder` would treat it as a **third class**. Removing it avoids wrong labels and broken training. |
| `full_ds = datasets.ImageFolder(DATA_DIR)` | Walks immediate subdirectories of `DATA_DIR`; each subdir name = class name. Classes are **sorted alphabetically**: `cats` → index 0, `dogs` → index 1 (if those are the only folders). |
| `n_val = int(len(full_ds) * VAL_SPLIT)` | Integer number of validation images; `int` truncates (slight imbalance vs exact 0.2 possible). |
| `n_train = len(full_ds) - n_val` | Remainder goes to training. |
| `random_split(..., generator=...manual_seed(42))` | **Reproducible** random partition: same seed → same train/val assignment across runs. |

**Important subtlety:** `train_ds` and `val_ds` are **subsets** of the same `ImageFolder` object. The code then does:

```python
train_ds.dataset.transform = train_tf
val_ds.dataset.transform   = val_tf
```

`random_split` returns `Subset` objects; `.dataset` is the underlying `ImageFolder`. **Both subsets share one `transform` attribute** on that dataset. So the **last assignment wins** for both train and val if you set them in sequence—this is a known footgun. In practice, many tutorials still run because `val_ds` is evaluated after `train_ds` in the loop but the **shared** transform may end up identical for both. *Correct* pattern: use separate `ImageFolder` instances or wrap with different transforms per subset. Students should verify with a print of `id(full_ds)` and test whether train augmentations fire on validation. *(This notebook follows the common tutorial pattern; be aware of the shared-reference issue.)*

| `DataLoader(..., shuffle=True/False)` | Training: shuffle breaks correlation between batch order and labels. Validation: order irrelevant; `shuffle=False` for stable logging. |
| `num_workers=2` | Subprocesses prefetch batches in parallel; 0 = main process only. On Colab, 2 is typical; Windows needs `if __name__ == '__main__'` guard for workers > 0. |

---

## Cell 4 — ResNet-18, loss, optimizer, scheduler

### Model

```python
model = models.resnet18(weights='IMAGENET1K_V1')
model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
model = model.to(DEVICE)
```

- **ResNet** (He et al.): blocks use **residual mappings**. Instead of learning \(\mathcal{H}(\mathbf{x})\) directly, a block learns \(\mathcal{F}(\mathbf{x})\) and outputs \(\mathbf{y} = \mathcal{F}(\mathbf{x}) + \mathbf{x}\) (when dimensions match; otherwise \(\mathbf{x}\) is projected). This makes it easier to learn identity-like updates and train very deep nets.

- **`resnet18`**: smaller, faster than ResNet-50; good for teaching and limited data.

- **`weights='IMAGENET1K_V1'`**: loads weights trained on ImageNet-1K (1.2M images, 1000 classes). The final layer was `Linear(512, 1000)` (for 512-dim penultimate features in ResNet-18).

- **`model.fc = nn.Linear(..., 2)`**: replaces the 1000-way classifier with a **2-way linear layer**: \(\mathbf{z} = \mathbf{W}\mathbf{h} + \mathbf{b}\), \(\mathbf{W} \in \mathbb{R}^{2 \times 512}\), \(\mathbf{h}\) is the global pooled feature vector. **All earlier conv/BN layers** still carry ImageNet knowledge.

### Loss — `CrossEntropyLoss`

For one sample with true class \(y \in \{0,1\}\) and logits \(\mathbf{z} = (z_0, z_1)\):

\[
\ell = -\log \frac{e^{z_y}}{\sum_j e^{z_j}} = -z_y + \log\sum_j e^{z_j}
\]

This is **multiclass logistic / softmax + NLL**. PyTorch’s `CrossEntropyLoss` expects **raw logits** (not probabilities); it applies `log_softmax` internally for numerical stability (log-sum-exp trick).

**Information theory view:** Minimizing average cross-entropy aligns predicted distribution \(q\) with one-hot target \(p\); equivalent to maximum likelihood for a categorical model.

### Optimizer — `AdamW`

**Adam** (adaptive moment): maintains per-parameter exponential moving averages of gradients (first moment) and squared gradients (second moment), with bias correction. **AdamW** decouples **weight decay** from the gradient adaptation: weight decay is applied directly to weights (L2-style shrinkage) rather than mixed into the Adam gradient term—often better generalization with transformers and many CNN fine-tuning setups.

Update (conceptually): parameters \(\theta\) get steps using estimates \(\hat{m}_t, \hat{v}_t\) of mean and variance of gradients; **weight decay** subtracts \(\lambda \theta\) with `weight_decay=1e-4` here (\(\lambda = 10^{-4}\)).

### Scheduler — `CosineAnnealingLR(..., T_max=EPOCHS)`

Per epoch after optimizer steps, learning rate is scaled along a **half-cosine**:

\[
\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\frac{\pi t}{T_{\max}}\right)\right)
\]

with default \(\eta_{\min}=0\). So LR starts at `LR`, smoothly decreases to ~0 by the last epoch. **Why:** large steps early for fast progress; small steps late for fine convergence in a flat region of the loss.

---

## Cell 5 — Training loop (optimization math)

### Training phase

| Step | Math / autograd |
|------|-----------------|
| `model.train()` | Enables **dropout** (ResNet-18 has none in the standard torchvision definition) and sets **BatchNorm** to use batch statistics (mean/var per batch) and update running stats. |
| `imgs.to(DEVICE), labels.to(DEVICE)` | Non-blocking transfer to GPU when possible. |
| `optimizer.zero_grad()` | Clears `.grad` from previous iteration; PyTorch accumulates grads by default. |
| `loss = criterion(model(imgs), labels)` | Forward pass: \(\mathcal{L} = \frac{1}{B}\sum_{i=1}^B \ell^{(i)}\) (mean by default for `CrossEntropyLoss`). |
| `loss.backward()` | **Backpropagation** (reverse-mode AD): computes \(\partial \mathcal{L}/\partial \theta\) for all parameters. |
| `optimizer.step()` | Applies AdamW update using those gradients. |
| `train_loss += loss.item()` | `item()` pulls a Python float from a scalar tensor; accumulates for epoch average. |

**SGD view:** One batch step approximates the true gradient of the full training loss; noise in the estimate acts as implicit regularization.

### Validation phase

| Step | Explanation |
|------|-------------|
| `model.eval()` | BatchNorm uses **running** mean/variance; dropout off. |
| `torch.no_grad()` | Disables autograd: no graph built → less memory, faster. |
| `out = model(imgs)` | Logits shape \((B, 2)\). |
| `out.argmax(1)` | Predicted class \(\hat{y}_i = \arg\max_j z_{ij}\). |
| `(out.argmax(1) == labels).sum().item()` | Count of correct predictions in the batch. |
| `acc = correct / n_val` | **Validation accuracy** = fraction of validation images classified correctly. |

### Logging and checkpointing

- **Epoch averages:** `train_loss / len(train_loader)` is mean loss per batch (each batch loss is already mean over batch in PyTorch default).

- **`scheduler.step()`** after the epoch updates LR for next epoch.

- **`torch.save(model.state_dict(), ...)`** saves **learned parameters only** (weights/biases), not architecture. Loading requires instantiating the same model class then `load_state_dict`.

- **Best model:** saved when validation accuracy improves; avoids overwriting with a worse epoch (simple form of **model selection** on the validation set).

**Caveat:** Tuning repeatedly on validation metrics and then reporting that same number as “final performance” **optimistically biases** the estimate. For honest reporting, use a held-out **test** set never used during training or model selection.

---

## Cell 6 — Plots and metadata

| Block | Explanation |
|-------|-------------|
| `plt.subplots(1, 2, ...)` | Two axes: loss curves and accuracy curve. |
| `history['train_loss']` etc. | One point per epoch; **train loss** should generally decrease; **val loss** decreasing then rising may indicate **overfitting**. |
| `plt.savefig(..., dpi=120)` | Rasterized figure to PNG on Drive. |
| `json.dump({...}, open(...,'w'))` | Saves `classes`, `IMG_SIZE`, `best_acc` for the inference notebook to stay consistent (e.g. same normalization and class order). |

---

## Concept map (how pieces connect)

1. **Images** → transforms → tensor batch \((B,3,224,224)\) normalized like ImageNet.  
2. **ResNet backbone** → 512-d features → **linear head** → 2 logits.  
3. **Cross-entropy** compares logits to integer labels.  
4. **AdamW** minimizes loss; **cosine LR** schedules step size.  
5. **Validation accuracy** selects `best_model.pth` for deployment/inference.

---

## Further reading (canonical sources)

- ResNet: He et al., *Deep Residual Learning for Image Recognition* (CVPR 2016).  
- Adam / AdamW: Kingma & Ba (Adam); Loshchilov & Hutter (AdamW, decoupled weight decay).  
- ImageNet preprocessing: torchvision model docs (why 224 and those normalize constants).

---

*These notes match the notebook structure as of the version that uses Oxford-IIIT Pet download, ResNet-18, and a 80/20 `random_split`. If you change hyperparameters or data source, update the narrative accordingly.*
