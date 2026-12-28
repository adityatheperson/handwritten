"""MNIST dataset downloading, reproducible splitting, DataLoader construction,
and sample visualization utilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset, random_split
from torchvision import datasets

from config import DataConfig
from data.human_font_dataset import build_human_handwriting_corpus
from data.preprocessing import get_emnist_transform, get_mnist_transform
from utils.seed import make_torch_generator
from utils.visualization import plot_dataset_samples


@dataclass
class MNISTSplits:
    """Container for train, validation, and test splits."""

    train: Dataset
    val: Dataset
    test: Dataset


@dataclass
class MNISTDataLoaders:
    """Container for train, validation, and test PyTorch DataLoaders."""

    train: DataLoader
    val: DataLoader
    test: DataLoader


def load_mnist_datasets(config: DataConfig | None = None) -> MNISTSplits:
    """Download/cache EMNIST Balanced (or MNIST) and split training data reproducibly into train and val.

    The original held-out test set is preserved untouched for final evaluation.

    Args:
        config: Optional ``DataConfig`` specifying directory, dataset_name, split sizes, and random seed.

    Returns:
        ``MNISTSplits`` containing ``train``, ``val``, and ``test`` datasets.

    Raises:
        ValueError: If configured train + val split sizes do not sum to the full training set size.
    """
    cfg = config or DataConfig()
    dataset_root = Path(cfg.dataset_dir)
    dataset_root.mkdir(parents=True, exist_ok=True)

    ds_name = (cfg.dataset_name or "human_handwriting").strip().lower()

    if ds_name == "human_handwriting":
        tr_ds, val_ds, te_ds = build_human_handwriting_corpus(
            dataset_dir=dataset_root,
            samples_per_class=1000,
            seed=cfg.seed,
        )
        return MNISTSplits(train=tr_ds, val=val_ds, test=te_ds)

    if ds_name == "hybrid_62":
        # 50/50 Hybrid of clean 62-class Human Handwriting Corpus + 62-class EMNIST ByClass
        tr_human, val_human, te_human = build_human_handwriting_corpus(
            dataset_dir=dataset_root,
            samples_per_class=1000,
            seed=cfg.seed,
        )
        transform = get_emnist_transform()
        emnist_train_full = datasets.EMNIST(
            root=str(dataset_root),
            split="byclass",
            train=True,
            download=True,
            transform=transform,
        )
        emnist_test_full = datasets.EMNIST(
            root=str(dataset_root),
            split="byclass",
            train=False,
            download=True,
            transform=transform,
        )
        gen = make_torch_generator(cfg.seed)
        perm_tr = torch.randperm(len(emnist_train_full), generator=gen)
        emnist_tr_sub = Subset(emnist_train_full, perm_tr[:55_000].tolist())
        emnist_val_sub = Subset(emnist_train_full, perm_tr[55_000:61_200].tolist())
        perm_te = torch.randperm(len(emnist_test_full), generator=gen)
        emnist_te_sub = Subset(emnist_test_full, perm_te[:6_200].tolist())

        return MNISTSplits(
            train=ConcatDataset([tr_human, emnist_tr_sub]),
            val=ConcatDataset([val_human, emnist_val_sub]),
            test=ConcatDataset([te_human, emnist_te_sub]),
        )

    if ds_name == "mnist" or cfg.num_classes == 10:
        transform = get_mnist_transform()
        reliable_mirrors = [
            "https://ossci-datasets.s3.amazonaws.com/mnist/",
            "https://storage.googleapis.com/cvdf-datasets/mnist/",
        ]
        for mirror in reliable_mirrors:
            if mirror not in datasets.MNIST.mirrors:
                datasets.MNIST.mirrors.insert(0, mirror)

        full_train = datasets.MNIST(
            root=str(dataset_root),
            train=True,
            download=True,
            transform=transform,
        )
        test_dataset = datasets.MNIST(
            root=str(dataset_root),
            train=False,
            download=True,
            transform=transform,
        )
        train_len = cfg.train_size if (cfg.train_size + cfg.val_size == len(full_train)) else 55_000
        val_len = cfg.val_size if (cfg.train_size + cfg.val_size == len(full_train)) else 5_000
    else:
        split_name = "balanced"
        if "byclass" in ds_name or cfg.num_classes == 62:
            split_name = "byclass"
        elif "letters" in ds_name or cfg.num_classes == 26:
            split_name = "letters"

        transform = get_emnist_transform()
        full_train = datasets.EMNIST(
            root=str(dataset_root),
            split=split_name,
            train=True,
            download=True,
            transform=transform,
        )
        test_dataset = datasets.EMNIST(
            root=str(dataset_root),
            split=split_name,
            train=False,
            download=True,
            transform=transform,
        )
        if cfg.train_size + cfg.val_size == len(full_train):
            train_len = cfg.train_size
            val_len = cfg.val_size
        else:
            val_len = min(10_000, len(full_train) // 10)
            train_len = len(full_train) - val_len

    generator = make_torch_generator(cfg.seed)
    train_subset, val_subset = random_split(
        full_train,
        [train_len, val_len],
        generator=generator,
    )

    return MNISTSplits(train=train_subset, val=val_subset, test=test_dataset)


def get_mnist_dataloaders(
    batch_size: int = 64,
    config: DataConfig | None = None,
    eval_batch_size: int | None = None,
) -> MNISTDataLoaders:
    """Create reproducible PyTorch DataLoaders for MNIST train, validation, and test splits.

    Args:
        batch_size: Training mini-batch size.
        config: Optional ``DataConfig`` instance.
        eval_batch_size: Optional batch size for validation and test loaders (defaults to ``batch_size``).

    Returns:
        ``MNISTDataLoaders`` containing ``train``, ``val``, and ``test`` DataLoaders.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    cfg = config or DataConfig()
    splits = load_mnist_datasets(cfg)
    val_bs = eval_batch_size if (eval_batch_size is not None and eval_batch_size > 0) else batch_size

    shuffle_generator = make_torch_generator(cfg.seed)

    train_loader = DataLoader(
        splits.train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        generator=shuffle_generator,
    )
    val_loader = DataLoader(
        splits.val,
        batch_size=val_bs,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )
    test_loader = DataLoader(
        splits.test,
        batch_size=val_bs,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )

    return MNISTDataLoaders(train=train_loader, val=val_loader, test=test_loader)


def visualize_random_mnist_samples(
    dataset: Dataset | None = None,
    count: int = 20,
    seed: int = 42,
    output_path: str | Path | None = None,
    config: DataConfig | None = None,
) -> Image.Image:
    """Sample random digits from the dataset and render a labeled grid image.

    Args:
        dataset: Optional dataset to sample from. If None, loads the MNIST training split.
        count: Number of random samples to visualize.
        seed: Random seed for reproducible sample selection.
        output_path: Optional file path to save the figure as a PNG.
        config: Optional ``DataConfig``.

    Returns:
        Rendered ``PIL.Image.Image`` showing the sampled digits and labels.
    """
    if count <= 0:
        raise ValueError(f"Sample count must be positive, got {count}.")

    target_dataset = dataset if dataset is not None else load_mnist_datasets(config).train
    total = len(target_dataset)
    count = min(count, total)

    gen = make_torch_generator(seed)
    indices = torch.randperm(total, generator=gen)[:count].tolist()

    images_list: list[torch.Tensor] = []
    labels_list: list[int] = []
    for idx in indices:
        img, lbl = target_dataset[idx]
        images_list.append(img)
        labels_list.append(int(lbl))

    batch_images = torch.stack(images_list, dim=0)
    return plot_dataset_samples(
        images=batch_images,
        labels=labels_list,
        output_path=output_path,
        nrow=min(5, count),
        title="MNIST Dataset Random Samples",
    )
