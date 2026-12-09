"""
evaluator.py - Evaluasi kandidat (5 epoch) dan pelatihan akhir (50 epoch).
Tanpa caching: setiap pemanggilan = satu proses pelatihan.
"""
import gc
import time

import numpy as np
from tensorflow import keras

import config as cfg
from cnn_model import build_and_compile, prepare_labels


def _clean_message(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}".replace("\n", " ").replace("\r", " ")[:300]


def evaluate_candidate(hp: dict, data, epochs: int = None) -> dict:
    """Latih satu kandidat dan kembalikan hasil. Tidak pernah melempar exception.

    Gagal bila: error kompilasi/pelatihan, atau akurasi validasi tidak finit / di luar [0,1].
    Kandidat gagal -> fitness = 0 (tidak boleh jadi best global, tidak memberi deposit).
    """
    epochs = epochs or cfg.CANDIDATE_EPOCHS
    start = time.perf_counter()
    result = {"status": "valid", "error_message": "", "validation_accuracy": np.nan,
              "validation_loss": np.nan, "fitness": 0.0}
    try:
        model = build_and_compile(hp)
        y_tr = prepare_labels(data.y_train, hp["H8"])
        y_va = prepare_labels(data.y_val, hp["H8"])
        model.fit(data.x_train, y_tr, batch_size=int(hp["H5"]), epochs=epochs,
                  shuffle=True, verbose=0)
        m = model.evaluate(data.x_val, y_va, batch_size=cfg.EVAL_BATCH_SIZE,
                           verbose=0, return_dict=True)
        acc, loss = float(m["accuracy"]), float(m["loss"])
        if not np.isfinite(acc) or not (0.0 <= acc <= 1.0):
            raise ValueError(f"Akurasi validasi tidak valid: {acc}")
        result.update(validation_accuracy=acc, validation_loss=loss, fitness=acc)  # f(x)=val acc
    except Exception as exc:  # satu kandidat gagal tidak boleh menghentikan eksperimen
        result.update(status="failed", error_message=_clean_message(exc),
                      validation_accuracy=np.nan, validation_loss=np.nan, fitness=0.0)
    finally:
        keras.backend.clear_session()
        gc.collect()
    result["execution_time"] = time.perf_counter() - start
    return result


def train_final_model(hp: dict, data, seed: int, model_path, epochs: int = None):
    """Latih konfigurasi terbaik selama FINAL_EPOCHS TANPA early stopping.
    Mengembalikan (history_dict, waktu_detik). Metrik dilaporkan dari epoch terakhir."""
    epochs = epochs or cfg.FINAL_EPOCHS
    keras.utils.set_random_seed(seed)          # reproduksi pelatihan akhir
    start = time.perf_counter()
    try:
        model = build_and_compile(hp)
        y_tr = prepare_labels(data.y_train, hp["H8"])
        y_va = prepare_labels(data.y_val, hp["H8"])
        history = model.fit(data.x_train, y_tr, validation_data=(data.x_val, y_va),
                            batch_size=int(hp["H5"]), epochs=epochs, shuffle=True, verbose=0)
        elapsed = time.perf_counter() - start
        model.save(model_path)
        return history.history, elapsed
    finally:
        keras.backend.clear_session()
        gc.collect()
