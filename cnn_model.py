"""
cnn_model.py - Arsitektur dasar CNN (Tabel 3.2 proposal) + kompilasi sesuai H7 dan H8.

Arsitektur TETAP; hanya H1-H8 yang berubah:
Input 28x28x3 -> Conv2D(32,3x3,ReLU) -> Conv2D(64,3x3,ReLU) -> Dropout(H3) -> MaxPool(2x2)
-> Flatten -> BatchNorm -> Dense(H1,H6) -> Dense(H2,H6) -> Dropout(H4) -> Dense(10,softmax)
H7 = optimizer (learning rate bawaan Keras), H8 = loss, H5 = batch size (dipakai saat fit).
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import config as cfg

SPARSE_LOSS = "sparse_categorical_crossentropy"


def label_mode_for_loss(loss_name: str) -> str:
    """Sparse CE memakai label integer; tujuh loss lain memakai one-hot (proposal, III.1)."""
    return "sparse" if loss_name == SPARSE_LOSS else "onehot"


def prepare_labels(y: np.ndarray, loss_name: str) -> np.ndarray:
    if label_mode_for_loss(loss_name) == "sparse":
        return y
    return keras.utils.to_categorical(y, num_classes=cfg.NUM_CLASSES)


def build_cnn(hp: dict) -> keras.Model:
    act = hp["H6"]  # diterapkan pada KEDUA dense layer (asumsi proposal)
    model = keras.Sequential([
        layers.Input(shape=(*cfg.IMAGE_SIZE, 3)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.Dropout(hp["H3"]),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.BatchNormalization(),
        layers.Dense(hp["H1"], activation=act),
        layers.Dense(hp["H2"], activation=act),
        layers.Dropout(hp["H4"]),
        layers.Dense(cfg.NUM_CLASSES, activation="softmax"),
    ])
    return model


def build_and_compile(hp: dict) -> keras.Model:
    """Bangun + kompilasi. Optimizer dibuat dari nama (learning rate bawaan).
    Metrik akurasi eksplisit sesuai bentuk label agar seragam untuk semua kandidat."""
    model = build_cnn(hp)
    if label_mode_for_loss(hp["H8"]) == "sparse":
        metric = keras.metrics.SparseCategoricalAccuracy(name="accuracy")
    else:
        metric = keras.metrics.CategoricalAccuracy(name="accuracy")
    model.compile(optimizer=keras.optimizers.get(hp["H7"]),
                  loss=keras.losses.get(hp["H8"]),
                  metrics=[metric])
    return model


def library_versions() -> dict:
    return {"tensorflow": tf.__version__, "keras": getattr(keras, "__version__", "n/a")}
