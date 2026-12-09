import time
from data_loader import load_data
from evaluator import evaluate_candidate

data = load_data()
for bs in (16, 256):
    hp = {"H1": 128, "H2": 128, "H3": 0.3, "H4": 0.3, "H5": bs,
          "H6": "relu", "H7": "adam", "H8": "sparse_categorical_crossentropy"}
    r = evaluate_candidate(hp, data)
    print(f"batch {bs}: akurasi={r['fitness']:.4f}  waktu={r['execution_time']:.0f} detik")