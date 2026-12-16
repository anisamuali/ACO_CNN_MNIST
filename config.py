"""
config.py - Semua konstanta eksperimen di satu tempat.

Nilai-nilai ACO mengikuti proposal (Tabel 3.3). JANGAN diubah tanpa persetujuan.
Modul lain memakai `import config as cfg` lalu `cfg.NAMA` agar mode smoke-test
(`enable_smoke_mode`) dapat menimpa nilai saat runtime.
"""
from pathlib import Path

# ----------------------------------------------------------------- Path
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
DEFAULT_ANTS = 20            # jumlah semut bawaan; dapat diganti dengan `python main.py --ants N`


def dirs_for(n_ants, smoke=False):
    """Folder hasil/model/grafik per kondisi jumlah semut, mis. results_ants10."""
    tag = f"ants{n_ants}" + ("_smoke" if smoke else "")
    return BASE_DIR / f"results_{tag}", BASE_DIR / f"models_{tag}", BASE_DIR / f"plots_{tag}"


RESULTS_DIR, MODELS_DIR, PLOTS_DIR = dirs_for(DEFAULT_ANTS)

# ----------------------------------------------------------------- Dataset
IMAGE_SIZE = (28, 28)
NUM_CLASSES = 10
EXPECTED_TOTAL = 42_000      # hanya untuk pengecekan; jumlah aktual selalu dihitung ulang
VAL_FRACTION = 0.20          # 80% latih : 20% validasi (stratified)
SPLIT_SEED = 42              # SATU pembagian data untuk ketiga seed
MAX_IMAGES = None            # None = semua data (hanya diisi pada mode smoke-test)

# ----------------------------------------------------------------- Parameter ACO (Tabel 3.3)
SEEDS = [42, 123, 2024]      # nilai seed tidak ditetapkan proposal; ini pilihan implementasi
N_ANTS = DEFAULT_ANTS        # satu-satunya parameter yang dibandingkan (10 vs 20); sisanya TETAP
N_ITERATIONS = 5
TAU0 = 1.0
ALPHA = 1.0
BETA = 1.0
RHO = 0.25
Q = 1.0
ETA = 1.0                    # informasi heuristik sama untuk semua opsi
CANDIDATE_EPOCHS = 5
FINAL_EPOCHS = 50
EVAL_BATCH_SIZE = 512        # batch untuk model.evaluate (tidak memengaruhi hasil)
STD_DDOF = 1                 # simpangan baku sampel (n-1); proposal tidak menetapkan

# ----------------------------------------------------------------- Ruang pencarian H1-H8
SEARCH_SPACE = {
    "H1": [16, 32, 64, 128, 256, 512, 1024, 2048],                 # neuron dense 1
    "H2": [16, 32, 64, 128, 256, 512, 1024, 2048],                 # neuron dense 2
    "H3": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],                # dropout 1
    "H4": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],                # dropout 2
    "H5": [16, 32, 64, 128, 256, 512, 1024, 2048],                 # batch size
    "H6": ["relu", "sigmoid", "softplus", "softsign",
           "tanh", "selu", "gelu", "linear"],                      # aktivasi dense
    "H7": ["adam", "rmsprop", "sgd", "adadelta",
           "adagrad", "adamax", "ftrl", "nadam"],                  # optimizer (LR bawaan)
    "H8": ["sparse_categorical_crossentropy", "categorical_crossentropy",
           "binary_crossentropy", "mean_absolute_error",
           "mean_squared_error", "squared_hinge",
           "categorical_hinge", "cosine_similarity"],              # loss
}
HP_NAMES = list(SEARCH_SPACE)

# ----------------------------------------------------------------- Nama file hasil
CANDIDATES_CSV = "aco_candidates.csv"
ITERATIONS_CSV = "aco_iterations.csv"
BEST_CONFIG_CSV = "best_configurations.csv"
FINAL_HISTORY_CSV = "final_training_history.csv"
SUMMARY_CSV = "experiment_summary.csv"


def configure(ants=None, smoke=False):
    """Atur jumlah semut dan folder keluaran. Semua parameter lain TIDAK berubah.

    smoke=True: HANYA uji cepat pipeline (hasil ke folder *_smoke, BUKAN hasil penelitian)."""
    global N_ANTS, SEEDS, N_ITERATIONS, CANDIDATE_EPOCHS, FINAL_EPOCHS, MAX_IMAGES
    global RESULTS_DIR, MODELS_DIR, PLOTS_DIR
    if ants is not None and ants < 1:
        raise ValueError("--ants harus bilangan bulat >= 1")
    if smoke:
        SEEDS = [42]
        N_ITERATIONS = 2
        CANDIDATE_EPOCHS = 1
        FINAL_EPOCHS = 2
        MAX_IMAGES = 3000
        N_ANTS = ants or 3
    else:
        N_ANTS = ants or DEFAULT_ANTS
    RESULTS_DIR, MODELS_DIR, PLOTS_DIR = dirs_for(N_ANTS, smoke)
