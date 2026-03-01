#!/usr/bin/env python3
"""
Script to download datasets and create federated continual learning data splits.

Usage:
    # Create split for a specific dataset
    python create_data_split.py --dataset MNIST-SVHN-FASHION --num_clients 10 --num_tasks 6

    # Create splits for ALL supported datasets
    python create_data_split.py --all

    # Quick test split (tiny, for sanity checking)
    python create_data_split.py --dataset MNIST-SVHN-FASHION --num_clients 2 --num_tasks 2 --seed 42
"""

import os
import sys
import pickle
import argparse
import numpy as np
import random

import torch
import torchvision.datasets as datasets
from torchvision import transforms


def setup_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def get_indices_by_class(labels):
    """Group dataset global indices by integer class label."""
    class_indices = {}
    for idx, label in enumerate(labels):
        lbl = int(label.item() if hasattr(label, "item") else label)
        if lbl not in class_indices:
            class_indices[lbl] = []
        class_indices[lbl].append(idx)
    return class_indices


def create_federated_split(train_labels, test_labels, num_clients, num_tasks, seed=2571):
    """
    Build a federated continual-learning split.

    Strategy
    --------
    * Class-incremental: the full label space is divided into `num_tasks` disjoint groups.
    * All clients share the same class group per task (homogeneous task assignment).
    * Within each task the data for each class is distributed evenly across clients.
    * `client_y_list[c][t]` is computed from the *actual* label intersections of the
      train and test splits so that `testify_client_y_list` always passes.

    Returns
    -------
    dict with keys:
        train_inds     : list[list[list[int]]]  (clients × tasks × indices)
        test_inds      : list[list[list[int]]]  (clients × tasks × indices)
        client_y_list  : list[list[list[int]]]  (clients × tasks × sorted label list)
        task_classes   : list[list[int]]         (tasks × classes assigned to that task)
    """
    setup_seed(seed)

    train_labels_int = [int(y.item() if hasattr(y, "item") else y) for y in train_labels]
    test_labels_int  = [int(y.item() if hasattr(y, "item") else y) for y in test_labels]

    unique_classes = sorted(set(train_labels_int))
    num_classes = len(unique_classes)

    # Shuffle and divide classes into tasks
    classes_shuffled = unique_classes.copy()
    random.shuffle(classes_shuffled)

    task_classes = []
    base_size = num_classes // num_tasks
    remainder = num_classes % num_tasks
    idx = 0
    for t in range(num_tasks):
        size = base_size + (1 if t < remainder else 0)
        task_classes.append(classes_shuffled[idx: idx + size])
        idx += size

    train_class_map = get_indices_by_class(train_labels_int)
    test_class_map  = get_indices_by_class(test_labels_int)

    train_inds   = [[[] for _ in range(num_tasks)] for _ in range(num_clients)]
    test_inds    = [[[] for _ in range(num_tasks)] for _ in range(num_clients)]
    client_y_list = [[[] for _ in range(num_tasks)] for _ in range(num_clients)]

    train_arr = np.array(train_labels_int)
    test_arr  = np.array(test_labels_int)

    for t_idx, classes in enumerate(task_classes):
        for cls in classes:
            # ---- train ----
            tr_idx = list(train_class_map.get(cls, []))
            random.shuffle(tr_idx)
            for c_idx, split in enumerate(np.array_split(tr_idx, num_clients)):
                train_inds[c_idx][t_idx].extend(split.tolist())

            # ---- test ----
            te_idx = list(test_class_map.get(cls, []))
            random.shuffle(te_idx)
            for c_idx, split in enumerate(np.array_split(te_idx, num_clients)):
                test_inds[c_idx][t_idx].extend(split.tolist())

    # Compute client_y_list as the *intersection* of train & test label sets
    # so that testify_client_y_list passes for both splits.
    for c_idx in range(num_clients):
        for t_idx in range(num_tasks):
            tr_cls = set(int(train_arr[i]) for i in train_inds[c_idx][t_idx]) \
                     if train_inds[c_idx][t_idx] else set()
            te_cls = set(int(test_arr[i])  for i in test_inds[c_idx][t_idx])  \
                     if test_inds[c_idx][t_idx] else set()

            common = tr_cls & te_cls  # keep only classes present in BOTH splits

            # Filter indices to the common set only
            train_inds[c_idx][t_idx] = [i for i in train_inds[c_idx][t_idx]
                                         if int(train_arr[i]) in common]
            test_inds[c_idx][t_idx]  = [i for i in test_inds[c_idx][t_idx]
                                         if int(test_arr[i])  in common]

            client_y_list[c_idx][t_idx] = sorted(common)

    return {
        "train_inds":    train_inds,
        "test_inds":     test_inds,
        "client_y_list": client_y_list,
        "task_classes":  task_classes,
    }


# ---------------------------------------------------------------------------
# Dataset loaders (download=True)
# ---------------------------------------------------------------------------

def _repeat3(x):
    return x.repeat(3, 1, 1)


def load_raw_dataset(dataset_name, datadir):
    """
    Download (if needed) and return (data_train, data_test) for `dataset_name`.
    Each element supports `ds[i]` → (tensor_or_pil, int_label).
    """
    os.makedirs(datadir, exist_ok=True)
    repeat_transform = transforms.Lambda(_repeat3)

    if dataset_name in ("EMNIST-Letters", "EMNIST-Letters-malicious", "EMNIST-Letters-shuffle"):
        data_train = datasets.EMNIST(
            datadir, "letters", download=True, train=True,
            transform=transforms.ToTensor(),
            target_transform=lambda x: x - 1,
        )
        data_test = datasets.EMNIST(
            datadir, "letters", download=True, train=False,
            transform=transforms.ToTensor(),
            target_transform=lambda x: x - 1,
        )

    elif dataset_name == "CIFAR100":
        data_train = datasets.CIFAR100(datadir, download=True, train=True)
        data_test  = datasets.CIFAR100(datadir, download=True, train=False)

    elif dataset_name == "MNIST-SVHN-FASHION":
        # MNIST  – labels 0-9, padded to 32×32, single channel → 3-channel
        mnist_train = datasets.MNIST(
            datadir, train=True, download=True,
            transform=transforms.Compose([
                transforms.Pad(2, fill=0),
                transforms.ToTensor(),
                transforms.Normalize((0.1,), (0.2752,)),
                repeat_transform,
            ]),
        )
        mnist_test = datasets.MNIST(
            datadir, train=False, download=True,
            transform=transforms.Compose([
                transforms.Pad(2, fill=0),
                transforms.ToTensor(),
                transforms.Normalize((0.1,), (0.2752,)),
                repeat_transform,
            ]),
        )
        # SVHN – labels 0-9, native 32×32 colour
        svhn_train = datasets.SVHN(
            datadir, split="train", download=True,
            transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.4377, 0.4438, 0.4728], [0.198, 0.201, 0.197]),
            ]),
        )
        svhn_test = datasets.SVHN(
            datadir, split="test", download=True,
            transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.4377, 0.4438, 0.4728], [0.198, 0.201, 0.197]),
            ]),
        )
        # FashionMNIST – labels offset to 10-19, padded to 32×32 → 3-channel
        fashion_train = datasets.FashionMNIST(
            datadir, train=True, download=True,
            transform=transforms.Compose([
                transforms.Pad(2, fill=0),
                transforms.ToTensor(),
                transforms.Normalize((0.2190,), (0.3318,)),
                repeat_transform,
            ]),
            target_transform=lambda x: x + 10,
        )
        fashion_test = datasets.FashionMNIST(
            datadir, train=False, download=True,
            transform=transforms.Compose([
                transforms.Pad(2, fill=0),
                transforms.ToTensor(),
                transforms.Normalize((0.2190,), (0.3318,)),
                repeat_transform,
            ]),
            target_transform=lambda x: x + 10,
        )

        data_train, data_test = [], []
        for ds in (mnist_train, svhn_train, fashion_train):
            data_train += [ds[i] for i in range(len(ds))]
        for ds in (mnist_test, svhn_test, fashion_test):
            data_test += [ds[i] for i in range(len(ds))]

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    return data_train, data_test


def _extract_labels(data):
    """Return a flat Python list of int labels from any dataset-like object."""
    labels = []
    for i in range(len(data)):
        lbl = data[i][1]
        labels.append(int(lbl.item() if hasattr(lbl, "item") else lbl))
    return labels


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def create_and_save_split(dataset_name, datadir, num_clients, num_tasks, seed=2571):
    """
    Download the dataset, create the federated-CL split, persist it and
    return the *relative* path (relative to `datadir`) of the saved file.
    """
    print(f"\n[Split] Dataset   : {dataset_name}")
    print(f"[Split] Clients   : {num_clients}  |  Tasks: {num_tasks}  |  Seed: {seed}")

    data_train, data_test = load_raw_dataset(dataset_name, datadir)
    print(f"[Split] Samples   : {len(data_train)} train  /  {len(data_test)} test")

    train_labels = _extract_labels(data_train)
    test_labels  = _extract_labels(data_test)

    unique = sorted(set(train_labels))
    print(f"[Split] Classes   : {len(unique)}  ({unique[0]}..{unique[-1]})")

    split = create_federated_split(train_labels, test_labels, num_clients, num_tasks, seed)

    # Show task class breakdown
    for t_i, cls in enumerate(split["task_classes"]):
        print(f"[Split]   Task {t_i}  → classes {cls}")

    # Persist
    split_dir = os.path.join(datadir, "data_split")
    os.makedirs(split_dir, exist_ok=True)
    ds_tag = dataset_name.replace("-", "_")
    filename = f"{ds_tag}_split_cn{num_clients}_tn{num_tasks}_s{seed}.pkl"
    filepath = os.path.join(split_dir, filename)
    with open(filepath, "wb") as f:
        pickle.dump(split, f)

    rel_path = os.path.join("data_split", filename)
    print(f"[Split] Saved  →  {filepath}")
    print(f"[Split] Arg    →  --data_split_file {rel_path}")
    return rel_path


def get_or_create_split(dataset_name, datadir, num_clients, num_tasks, seed=2571):
    """
    Return the relative split-file path, creating the file first if absent.
    Used internally by main.py for auto-generation.
    """
    ds_tag = dataset_name.replace("-", "_")
    filename = f"{ds_tag}_split_cn{num_clients}_tn{num_tasks}_s{seed}.pkl"
    rel_path = os.path.join("data_split", filename)
    full_path = os.path.join(datadir, rel_path)

    if not os.path.exists(full_path):
        create_and_save_split(dataset_name, datadir, num_clients, num_tasks, seed)

    return rel_path


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download datasets and create federated-CL data-split files."
    )
    parser.add_argument(
        "--dataset", type=str, default="MNIST-SVHN-FASHION",
        choices=["EMNIST-Letters", "EMNIST-Letters-malicious",
                 "EMNIST-Letters-shuffle", "CIFAR100", "MNIST-SVHN-FASHION"],
    )
    parser.add_argument("--datadir", type=str, default="datasets/PreciseFCL/",
                        help="Root directory where datasets are stored / downloaded.")
    parser.add_argument("--num_clients", type=int, default=10,
                        help="Number of federated clients.")
    parser.add_argument("--num_tasks", type=int, default=6,
                        help="Number of continual-learning tasks.")
    parser.add_argument("--seed", type=int, default=2571)
    parser.add_argument(
        "--all", action="store_true",
        help="Create default splits for every supported dataset.",
    )
    args = parser.parse_args()

    if args.all:
        configs = [
            ("MNIST-SVHN-FASHION", 10, 6),
            ("EMNIST-Letters",     8,  6),
            ("CIFAR100",           10, 4),
        ]
        for ds, nc, nt in configs:
            try:
                create_and_save_split(ds, args.datadir, nc, nt, args.seed)
            except Exception as exc:
                print(f"[ERROR] {ds}: {exc}", file=sys.stderr)
    else:
        create_and_save_split(
            args.dataset, args.datadir, args.num_clients, args.num_tasks, args.seed
        )
