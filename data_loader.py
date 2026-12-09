"""
data_loader.py - Memuat dataset "MNIST as .jpg" (Kaggle), membentuk input 28x28x3,
normalisasi /255, dan stratified split 80:20 dengan satu seed tetap.
"""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

import config as cfg

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass
class DataBundle:
    x_train: np.ndarray   # (N_train, 28, 28, 3) float32 0-1
    x_val: np.ndarray
    y_train: np.ndarray   # label integer (N,)
    y_val: np.ndarray


def _find_training_root(dataset_dir: Path) -> Path:
    """Dukung struktur Kaggle: trainingSet/trainingSet/0..9 maupun trainingSet/0..9 atau 0..9 langsung."""
    for cand in (dataset_dir / "trainingSet" / "trainingSet",
                 dataset_dir / "trainingSet", dataset_dir):
        if cand.is_dir() and all((cand / str(c)).is_dir() for c in range(cfg.NUM_CLASSES)):
            return cand
    raise FileNotFoundError(
        f"Folder kelas 0..9 tidak ditemukan di {dataset_dir}. "
        "Letakkan 'trainingSet' dari Kaggle (MNIST as .jpg) di folder dataset/. "
        "testSet tidak dipakai (tanpa label).")


def _list_images(root: Path):
    paths, labels = [], []
    for label in range(cfg.NUM_CLASSES):
        files = sorted(p for p in (root / str(label)).iterdir()
                       if p.suffix.lower() in IMAGE_EXTENSIONS)
        paths += files
        labels += [label] * len(files)
    return paths, np.array(labels, dtype=np.int64)


def _load_image(path: Path) -> np.ndarray:
    # convert("RGB") menyalin kanal tunggal ke 3 kanal bila sumber grayscale.
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    expected = (*cfg.IMAGE_SIZE, 3)
    if arr.shape != expected:
        raise ValueError(f"Ukuran gambar {path} = {arr.shape}, diharapkan {expected}")
    return arr


def _print_distribution(title: str, y: np.ndarray):
    counts = Counter(y.tolist())
    print(f"{title} (total {len(y)}): " +
          ", ".join(f"{c}:{counts.get(c, 0)}" for c in range(cfg.NUM_CLASSES)))


def load_data() -> DataBundle:
    root = _find_training_root(cfg.DATASET_DIR)
    paths, labels = _list_images(root)
    print(f"[DATA] Folder data: {root}")
    print(f"[DATA] Jumlah gambar berlabel ditemukan: {len(paths)}")
    if len(paths) != cfg.EXPECTED_TOTAL:
        print(f"[DATA][PERINGATAN] Jumlah aktual {len(paths)} != rencana {cfg.EXPECTED_TOTAL}. "
              "Pembagian 80:20 dihitung dari jumlah aktual.")
    _print_distribution("[DATA] Distribusi kelas", labels)

    if cfg.MAX_IMAGES and cfg.MAX_IMAGES < len(paths):   # hanya mode smoke-test
        idx, _ = train_test_split(np.arange(len(paths)), train_size=cfg.MAX_IMAGES,
                                  stratify=labels, random_state=cfg.SPLIT_SEED)
        idx = np.sort(idx)
        paths, labels = [paths[i] for i in idx], labels[idx]
        print(f"[DATA][SMOKE] Subset {len(paths)} gambar")

    x = np.stack([_load_image(p) for p in paths]).astype(np.float32) / 255.0   # normalisasi /255

    idx_train, idx_val = train_test_split(
        np.arange(len(x)), test_size=cfg.VAL_FRACTION,
        stratify=labels, shuffle=True, random_state=cfg.SPLIT_SEED)
    data = DataBundle(x[idx_train], x[idx_val], labels[idx_train], labels[idx_val])

    print(f"[DATA] Bentuk input: {data.x_train.shape[1:]}  | latih: {len(data.x_train)}  | validasi: {len(data.x_val)}")
    _print_distribution("[DATA] Distribusi latih", data.y_train)
    _print_distribution("[DATA] Distribusi validasi", data.y_val)
    return data
