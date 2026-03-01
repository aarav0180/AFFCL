# AF-FCL — Accurate Forgetting for Heterogeneous Federated Continual Learning

Implementation of **PreciseFCL**, a federated continual learning framework that uses
normalizing flows to model each client's feature distribution and enable accurate,
targeted forgetting across tasks and clients.

---

## Table of Contents

1. [Overview](#overview)
2. [Project Structure](#project-structure)
3. [Installation](#installation)
4. [Dataset Preparation](#dataset-preparation)
5. [Running Experiments](#running-experiments)
6. [Quick Smoke-Test](#quick-smoke-test)
7. [Argument Reference](#argument-reference)
8. [Output Files](#output-files)
9. [References](#references)

---

## Overview

AF-FCL addresses **federated continual learning (FCL)**: multiple clients collaboratively
train a shared model on a sequence of tasks, while mitigating both *catastrophic forgetting*
(within a client) and *data-heterogeneity drift* (across clients).

**Key components**

| Component | File | Role |
|-----------|------|------|
| Server (`FedPrecise`) | `FLAlgorithms/servers/serverPreciseFCL.py` | Aggregates client models, coordinates tasks |
| Client (`UserPreciseFCL`) | `FLAlgorithms/users/userPreciseFCL.py` | Local training, flow training, KD |
| Model (`PreciseModel`) | `FLAlgorithms/PreciseFCLNet/model.py` | CNN/ResNet classifier + normalizing flow |
| Classifier backbone | `FLAlgorithms/PreciseFCLNet/classify_net.py` | `S_ConvNet` (EMNIST/MSF) · `Resnet_plus` (CIFAR-100) |
| Normalizing flow | `nflows/` | Affine-coupling flow with residual nets |
| Data split | `create_data_split.py` | Downloads datasets, builds per-client/per-task indices |

---

## Project Structure

```
AF-FCL/
├── main.py                    # Entry point
├── create_data_split.py       # Dataset download + split generation
├── run.sh                     # Convenience launcher
├── requirements.txt
├── ResNet.py                  # ResNet-18 + CBAM (used for CIFAR-100)
├── FLAlgorithms/
│   ├── servers/
│   │   ├── serverbase.py      # Base server (aggregation, evaluation helpers)
│   │   └── serverPreciseFCL.py
│   ├── users/
│   │   ├── userbase.py        # Base user (data loaders, test helpers)
│   │   └── userPreciseFCL.py
│   └── PreciseFCLNet/
│       ├── model.py           # PreciseModel: classifier + flow + training logic
│       └── classify_net.py    # S_ConvNet, Resnet_plus
├── nflows/                    # Normalizing-flow library (local copy)
├── utils/
│   ├── dataset.py             # Dataset loaders + split loader
│   ├── model_utils.py         # Model factory, data reader helpers
│   ├── meter.py               # Loss/accuracy tracking
│   └── utils.py               # Seed setup, logging helpers
└── datasets/                  # Auto-created; raw datasets downloaded here
    └── PreciseFCL/
        └── data_split/        # Auto-created split .pkl files
```

---

## Installation

### 1 — Clone the repository

```bash
git clone <repo-url>
cd AF-FCL
```

### 2 — Create a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3 — Install PyTorch

Choose the command that matches your hardware from https://pytorch.org/get-started/locally/.

```bash
# GPU (CUDA 11.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CPU-only
pip install torch torchvision
```

### 4 — Install remaining dependencies

```bash
pip install -r requirements.txt
```

---

## Dataset Preparation

All datasets are downloaded automatically on the first run.  
Split files (which determine per-client / per-task data assignment) are also created
automatically if they do not already exist.

You can also create them manually in advance:

```bash
# One dataset at a time
python create_data_split.py --dataset MNIST-SVHN-FASHION --num_clients 10 --num_tasks 6
python create_data_split.py --dataset EMNIST-Letters      --num_clients 8  --num_tasks 6
python create_data_split.py --dataset CIFAR100            --num_clients 10 --num_tasks 4

# All default configurations at once
python create_data_split.py --all
```

Split files are saved to `datasets/PreciseFCL/data_split/`.

**Dataset overview**

| Dataset | Classes | Train | Test | Default clients | Default tasks |
|---------|---------|-------|------|----------------|--------------|
| MNIST-SVHN-FASHION | 20 | ~193 k | ~46 k | 10 | 6 |
| EMNIST-Letters | 26 | 124 k | 20.8 k | 8 | 6 |
| CIFAR-100 | 100 | 50 k | 10 k | 10 | 4 |

> **Note on MNIST-SVHN-FASHION**: MNIST (0–9) and SVHN (0–9) share label space;
> FashionMNIST labels are offset to 10–19, giving 20 total classes.

---

## Running Experiments

`main.py` auto-downloads the dataset and auto-generates the split file if either is missing.

### MNIST-SVHN-FASHION

```bash
python main.py \
  --dataset        MNIST-SVHN-FASHION \
  --num_clients    10 \
  --num_tasks      6 \
  --num_glob_iters 60 \
  --local_epochs   100 \
  --lr             1e-4 \
  --flow_lr        1e-3 \
  --k_loss_flow    0.1 \
  --k_flow_lastflow 0 \
  --flow_explore_theta 0 \
  --fedprox_k      0.001 \
  --device         cuda \
  --target_dir_name output
``` 

### EMNIST-Letters

```bash
python main.py \
  --dataset        EMNIST-Letters \
  --num_clients    8 \
  --num_tasks      6 \
  --num_glob_iters 60 \
  --local_epochs   100 \
  --lr             1e-4 \
  --flow_lr        1e-4 \
  --k_loss_flow    0.5 \
  --k_flow_lastflow 0.4 \
  --flow_explore_theta 0 \
  --device         cuda \
  --target_dir_name output_emnist
```

### EMNIST-Letters (shuffled label order)

```bash
python main.py \
  --dataset        EMNIST-Letters-shuffle \
  --num_clients    8 \
  --num_tasks      6 \
  --num_glob_iters 60 \
  --local_epochs   100 \
  --lr             1e-4 \
  --flow_lr        1e-3 \
  --k_loss_flow    0.05 \
  --k_flow_lastflow 0.02 \
  --flow_explore_theta 0.5 \
  --device         cuda \
  --target_dir_name output_emnist_shuffle
```

### EMNIST-Letters with `M` noisy clients

```bash
M=2
python main.py \
  --dataset              EMNIST-Letters-malicious \
  --num_clients          8 \
  --num_tasks            6 \
  --malicious_client_num $M \
  --num_glob_iters       60 \
  --local_epochs         100 \
  --lr                   1e-4 \
  --flow_lr              1e-3 \
  --k_loss_flow          0.5 \
  --k_flow_lastflow      0.1 \
  --flow_explore_theta   0.5 \
  --device               cuda \
  --target_dir_name      output_emnist_noisy
```

### CIFAR-100

```bash
python main.py \
  --dataset        CIFAR100 \
  --num_clients    10 \
  --num_tasks      4 \
  --num_glob_iters 40 \
  --local_epochs   400 \
  --lr             1e-3 \
  --flow_lr        5e-3 \
  --k_loss_flow    0.5 \
  --k_flow_lastflow 0.1 \
  --flow_explore_theta 0.1 \
  --fedprox_k      0.001 \
  --device         cuda \
  --target_dir_name output_cifar
```

### Using the bash launcher

```bash
bash run.sh           # full MNIST-SVHN-FASHION run (GPU 0)
bash run.sh emnist    # EMNIST-Letters
bash run.sh cifar     # CIFAR-100
bash run.sh test      # quick smoke-test (see below)
```

---

## Quick Smoke-Test

Runs with **2 clients, 2 tasks, 4 global rounds, 2 local epochs** on CPU — completes in a
few minutes and verifies the whole pipeline (download → split → train → evaluate).

```bash
python main.py \
  --dataset        MNIST-SVHN-FASHION \
  --num_clients    2 \
  --num_tasks      2 \
  --num_glob_iters 4 \
  --local_epochs   2 \
  --flow_epoch     1 \
  --batch_size     32 \
  --device         cpu \
  --seed           42 \
  --debug \
  --target_dir_name output_test
```

Or simply:

```bash
bash run.sh test
```

---

## Argument Reference

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | `MNIST-SVHN-FASHION` | Dataset to use |
| `--datadir` | `datasets/PreciseFCL/` | Root data directory |
| `--data_split_file` | *(auto)* | Relative path (inside `--datadir`) to split `.pkl`. Auto-generated if absent. |
| `--num_clients` | `10` | Number of federated clients (used for auto split) |
| `--num_tasks` | `6` | Number of CL tasks (used for auto split) |
| `--seed` | `2571` | Random seed |
| `--device` | `cpu` | `cpu` or `cuda` |
| `--num_glob_iters` | `60` | Total global communication rounds |
| `--local_epochs` | `100` | Local training epochs per round |
| `--batch_size` | `64` | Mini-batch size |
| `--lr` | `1e-4` | Classifier learning rate |
| `--flow_lr` | `1e-4` | Normalizing-flow learning rate |
| `--k_loss_flow` | `0.1` | Weight of flow-guided loss |
| `--k_kd_feature` | `0.5` | Feature-level KD loss weight |
| `--k_kd_output` | `0.1` | Output-level KD loss weight |
| `--k_kd_last_cls` | `0.2` | KD against last-task classifier weight |
| `--k_flow_lastflow` | `0.4` | Flow replay from previous task weight |
| `--flow_explore_theta` | `0.2` | Flow exploration vs. exploitation balance |
| `--fedprox_k` | `0` | FedProx regularization coefficient |
| `--classifier_global_mode` | `all` | Which classifier parts receive global model: `all`, `head`, `extractor`, `none` |
| `--malicious_client_num` | `0` | Number of noisy clients (for `EMNIST-Letters-malicious`) |
| `--target_dir_name` | `output_dir` | Directory for logs, checkpoints and results |
| `--debug` | *(flag)* | Print logs to stdout only (no file) |

---

## Output Files

All outputs are written to `--target_dir_name` (default `output_dir/`):

```
output_dir/
├── run.log          # Training log
├── args.json        # All arguments used for this run
└── pickle.pkl       # Per-round train/test metrics (accuracy, loss per client/task)
```

The `pickle.pkl` file contains:
- `train[round][client_id]` — per-round per-client training metrics
- `test[round]` — global/per-task accuracy and loss

---

## References

- **Code structure** based on [FedCIL](https://github.com/daiqing98/FedCIL)
- **Normalizing flow** implementation from [nflows](https://github.com/bayesiains/nflows)
