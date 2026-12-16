"""
main.py - Menjalankan seluruh eksperimen ACO-CNN MNIST dari awal sampai akhir.

  python main.py --ants 20  # eksperimen penuh; --ants menentukan jumlah semut (hasil ke results_ants20, dst.)
  python main.py            # sama dengan --ants 20 (3 seed x 100 kandidat + 3 pelatihan akhir = 303)
  python main.py --resume   # lanjutkan run yang terhenti (dari CSV di results/)
  python main.py --verify   # hanya verifikasi jumlah baris hasil yang sudah ada
  python main.py --smoke    # uji cepat pipeline (BUKAN hasil penelitian; folder *_smoke)
"""
import argparse
import os
import platform
import shutil
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

import config as cfg


# ------------------------------------------------------------------ pencatatan CSV
def _columns():
    cand = (["seed", "iteration", "ant"] + cfg.HP_NAMES +
            ["validation_accuracy", "validation_loss", "fitness",
             "execution_time", "status", "error_message"])
    it = ["seed", "iteration", "best_iteration_fitness", "best_global_fitness",
          "best_ant", "valid_candidates", "failed_candidates", "execution_time"]
    best = ["seed"] + [f"best_{h}" for h in cfg.HP_NAMES] + ["best_validation_accuracy"]
    hist = ["seed", "epoch", "training_accuracy", "validation_accuracy",
            "training_loss", "validation_loss"]
    summary = (["seed", "final_val_accuracy", "final_val_loss", "final_loss_name",
                "final_train_accuracy", "final_train_loss", "aco_search_time_s",
                "final_training_time_s", "valid_candidates", "failed_candidates"] +
               [f"best_{h}" for h in cfg.HP_NAMES])
    return {cfg.CANDIDATES_CSV: cand, cfg.ITERATIONS_CSV: it, cfg.BEST_CONFIG_CSV: best,
            cfg.FINAL_HISTORY_CSV: hist, cfg.SUMMARY_CSV: summary}


def init_result_files():
    """Arsipkan hasil lama (jika ada) lalu buat CSV kosong berisi header."""
    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    old = [p for p in cfg.RESULTS_DIR.glob("*.csv")]
    if old:
        backup = cfg.RESULTS_DIR / f"backup_{datetime.now():%Y%m%d_%H%M%S}"
        backup.mkdir()
        for p in old:
            shutil.move(str(p), backup / p.name)
        print(f"[INFO] Hasil lama dipindahkan ke {backup}")
    for name, cols in _columns().items():
        pd.DataFrame(columns=cols).to_csv(cfg.RESULTS_DIR / name, index=False)


def append_rows(name, rows):
    """Tambahkan baris ke CSV segera (hasil tidak hilang bila program terhenti)."""
    pd.DataFrame(rows, columns=_columns()[name]).to_csv(
        cfg.RESULTS_DIR / name, mode="a", header=False, index=False)


def write_summary(rows):
    df = pd.DataFrame(rows, columns=_columns()[cfg.SUMMARY_CSV])
    acc = pd.to_numeric(df["final_val_accuracy"], errors="coerce")
    extra = []
    for label, value in (("mean", acc.mean()), ("std", acc.std(ddof=cfg.STD_DDOF))):
        row = {c: np.nan for c in df.columns}
        row.update(seed=label, final_val_accuracy=value)
        extra.append(row)
    pd.concat([df.astype(object), pd.DataFrame(extra).astype(object)], ignore_index=True).to_csv(
        cfg.RESULTS_DIR / cfg.SUMMARY_CSV, index=False)


# ------------------------------------------------------------------ lingkungan
def log_environment(append=False):
    import tensorflow as tf
    lines = [f"Waktu mulai : {datetime.now():%Y-%m-%d %H:%M:%S}",
             f"Python      : {sys.version.split()[0]}",
             f"TensorFlow  : {tf.__version__}",
             f"Keras       : {getattr(tf.keras, '__version__', 'n/a')}",
             f"NumPy/Pandas: {np.__version__} / {pd.__version__}",
             f"OS          : {platform.platform()}",
             f"CPU         : {platform.processor() or platform.machine()} ({os.cpu_count()} core logis)",
             f"GPU         : {[d.name for d in tf.config.list_physical_devices('GPU')] or 'tidak ada'}"]
    try:
        import psutil
        lines.append(f"RAM         : {psutil.virtual_memory().total / 2**30:.1f} GiB")
    except ImportError:
        lines.append("RAM         : (pasang psutil untuk mencatat)")
    text = "\n".join(lines)
    path = cfg.RESULTS_DIR / "environment.txt"
    if append:
        text_out = "\n--- DILANJUTKAN (resume) ---\n" + text + "\n"
        with open(path, "a", encoding="utf-8") as f:
            f.write(text_out)
    else:
        path.write_text(text + "\n", encoding="utf-8")
    print("[ENV]\n" + text)


# ------------------------------------------------------------------ resume
def load_resume_state():
    """Baca CSV yang ada. Kandidat yang sudah selesai dipakai ulang (tidak dilatih lagi)."""
    missing = [n for n in _columns() if not (cfg.RESULTS_DIR / n).exists()]
    if missing:
        sys.exit(f"[RESUME] Tidak ada hasil untuk dilanjutkan di {cfg.RESULTS_DIR} (hilang: {missing}).")
    cand = pd.read_csv(cfg.RESULTS_DIR / cfg.CANDIDATES_CSV)
    its = pd.read_csv(cfg.RESULTS_DIR / cfg.ITERATIONS_CSV)
    best = pd.read_csv(cfg.RESULTS_DIR / cfg.BEST_CONFIG_CSV)
    summ = pd.read_csv(cfg.RESULTS_DIR / cfg.SUMMARY_CSV)
    hist = pd.read_csv(cfg.RESULTS_DIR / cfg.FINAL_HISTORY_CSV)

    summ = summ[pd.to_numeric(summ["seed"], errors="coerce").notna()].copy()   # buang baris mean/std
    summ["seed"] = summ["seed"].astype(int)
    summ_rows = [r for r in summ.to_dict("records") if pd.notna(r["final_val_accuracy"])]
    done_seeds = {int(r["seed"]) for r in summ_rows}
    # riwayat pelatihan akhir seed yang belum selesai dibuang agar tidak terduplikasi
    hist[hist["seed"].isin(done_seeds)].to_csv(cfg.RESULTS_DIR / cfg.FINAL_HISTORY_CSV, index=False)
    return {
        "candidates": {(int(r["seed"]), int(r["iteration"]), int(r["ant"])): r for r in cand.to_dict("records")},
        "iterations": {(int(r["seed"]), int(r["iteration"])) for r in its.to_dict("records")},
        "best_seeds": {int(s) for s in best["seed"]},
        "summary_rows": summ_rows, "done_seeds": done_seeds,
    }


# ------------------------------------------------------------------ satu seed
def run_seed(seed, data, counter, state=None):
    import tensorflow as tf
    from aco_optimizer import AntColonyOptimizer
    from evaluator import evaluate_candidate, train_final_model

    state = state or {"candidates": {}, "iterations": set(), "best_seeds": set()}
    print(f"\n{'=' * 70}\nSEED {seed}\n{'=' * 70}")
    tf.keras.utils.set_random_seed(seed)                 # Python + NumPy + TensorFlow
    aco = AntColonyOptimizer(cfg.SEARCH_SPACE, np.random.default_rng(seed))  # feromon baru

    def evaluate(hp, it, a):
        """Pakai hasil dari CSV bila kandidat ini sudah selesai (resume); jika belum, latih."""
        row = state["candidates"].get((seed, it, a))
        if row is None:
            return evaluate_candidate(hp, data)
        if {h: str(row[h]) for h in cfg.HP_NAMES} != {h: str(hp[h]) for h in cfg.HP_NAMES}:
            raise RuntimeError(f"Resume tidak konsisten di seed {seed} iterasi {it} semut {a}: "
                               "CSV tidak cocok dengan hasil pemilihan semut. Jalankan ulang tanpa --resume.")
        msg = row["error_message"]
        return {"status": row["status"], "error_message": "" if pd.isna(msg) else msg,
                "validation_accuracy": row["validation_accuracy"], "validation_loss": row["validation_loss"],
                "fitness": float(row["fitness"]), "execution_time": float(row["execution_time"]), "cached": True}

    def on_candidate(seed_, it, ant):
        counter["done"] += 1
        hp = ant["hp"]
        if ant.get("cached"):
            print(f"[seed {seed_}] iter {it}/{cfg.N_ITERATIONS} semut {ant['ant']:>2}/{cfg.N_ANTS} "
                  f"(evaluasi {counter['done']}/{counter['total']}) -> dipakai ulang dari CSV")
            return
        append_rows(cfg.CANDIDATES_CSV, [[
            seed_, it, ant["ant"], *[hp[h] for h in cfg.HP_NAMES],
            ant["validation_accuracy"], ant["validation_loss"], ant["fitness"],
            round(ant["execution_time"], 3), ant["status"], ant["error_message"]]])
        print(f"[seed {seed_}] iter {it}/{cfg.N_ITERATIONS} semut {ant['ant']:>2}/{cfg.N_ANTS} "
              f"(evaluasi {counter['done']}/{counter['total']}) -> {ant['status']:<6} "
              f"acc={ant['fitness']:.4f} {ant['execution_time']:.1f}s "
              f"| {hp['H6']},{hp['H7']},{hp['H8']},bs={hp['H5']}"
              + (f" | {ant['error_message'][:80]}" if ant["error_message"] else ""))

    def on_iteration(rec):
        if (seed, rec["iteration"]) not in state["iterations"]:
            append_rows(cfg.ITERATIONS_CSV, [[rec[c] for c in _columns()[cfg.ITERATIONS_CSV]]])
        print(f"[seed {seed}] === iterasi {rec['iteration']} selesai: best_iter={rec['best_iteration_fitness']:.4f} "
              f"best_global={rec['best_global_fitness']:.4f} valid={rec['valid_candidates']} "
              f"gagal={rec['failed_candidates']}")

    best = aco.run(seed, evaluate, on_candidate, on_iteration)
    cand = pd.read_csv(cfg.RESULTS_DIR / cfg.CANDIDATES_CSV)
    search_time = float(cand.loc[cand["seed"] == seed, "execution_time"].sum())  # jumlah waktu evaluasi kandidat

    row = {"seed": seed, "aco_search_time_s": round(search_time, 2),
           "valid_candidates": best["valid_candidates"], "failed_candidates": best["failed_candidates"]}
    if best["hp"] is None:
        print(f"[seed {seed}] TIDAK ADA kandidat valid; pelatihan akhir dilewati.")
        return row

    hp = best["hp"]
    row.update({f"best_{h}": hp[h] for h in cfg.HP_NAMES})
    if seed not in state["best_seeds"]:
        append_rows(cfg.BEST_CONFIG_CSV, [[seed, *[hp[h] for h in cfg.HP_NAMES], best["fitness"]]])
    print(f"[seed {seed}] Konfigurasi terbaik (fitness {best['fitness']:.4f}): {hp}")

    try:
        history, train_time = train_final_model(hp, data, seed, cfg.MODELS_DIR / f"best_model_seed{seed}.keras")
    except Exception as exc:
        print(f"[seed {seed}] Pelatihan akhir GAGAL: {type(exc).__name__}: {exc}")
        return row
    counter["final_done"] += 1
    n = len(history["loss"])
    append_rows(cfg.FINAL_HISTORY_CSV, [[seed, e + 1, history["accuracy"][e], history["val_accuracy"][e],
                                         history["loss"][e], history["val_loss"][e]] for e in range(n)])
    row.update(final_val_accuracy=history["val_accuracy"][-1], final_val_loss=history["val_loss"][-1],
               final_loss_name=hp["H8"], final_train_accuracy=history["accuracy"][-1],
               final_train_loss=history["loss"][-1], final_training_time_s=round(train_time, 2))
    print(f"[seed {seed}] Model akhir epoch {n}: val_acc={history['val_accuracy'][-1]:.4f} "
          f"val_loss={history['val_loss'][-1]:.4f} ({hp['H8']}) waktu={train_time:.1f}s")
    return row


# ------------------------------------------------------------------ verifikasi
def verify_results() -> bool:
    n_seed = len(cfg.SEEDS)
    per_seed = cfg.N_ANTS * cfg.N_ITERATIONS
    cand = pd.read_csv(cfg.RESULTS_DIR / cfg.CANDIDATES_CSV)
    it = pd.read_csv(cfg.RESULTS_DIR / cfg.ITERATIONS_CSV)
    best = pd.read_csv(cfg.RESULTS_DIR / cfg.BEST_CONFIG_CSV)
    hist = pd.read_csv(cfg.RESULTS_DIR / cfg.FINAL_HISTORY_CSV)
    checks = {
        f"evaluasi kandidat = {n_seed * per_seed}": len(cand) == n_seed * per_seed,
        f"{per_seed} kandidat per seed": all(cand.groupby("seed").size() == per_seed) and cand["seed"].nunique() == n_seed,
        f"{cfg.N_ANTS} semut di setiap (seed, iterasi)": all(cand.groupby(["seed", "iteration"]).size() == cfg.N_ANTS),
        f"baris iterasi = {n_seed * cfg.N_ITERATIONS}": len(it) == n_seed * cfg.N_ITERATIONS,
        "valid+gagal = jumlah semut tiap iterasi": all(it["valid_candidates"] + it["failed_candidates"] == cfg.N_ANTS),
        f"pelatihan akhir = {n_seed} seed x {cfg.FINAL_EPOCHS} epoch": len(hist) == n_seed * cfg.FINAL_EPOCHS
            and all(hist.groupby("seed")["epoch"].max() == cfg.FINAL_EPOCHS),
        f"baris best_configurations = {n_seed}": len(best) == n_seed,
        f"file model = {n_seed}": len(list(cfg.MODELS_DIR.glob("best_model_seed*.keras"))) == n_seed,
        "tidak ada kandidat gagal sebagai best": True,
    }
    if len(best) and "fitness" in cand:
        failed_fit = cand.loc[cand["status"] == "failed", "fitness"]
        checks["tidak ada kandidat gagal sebagai best"] = bool((failed_fit == 0).all())
    print("\n[VERIFIKASI]")
    ok = True
    for name, passed in checks.items():
        print(f"  [{'OK' if passed else 'GAGAL'}] {name}")
        ok &= passed
    print(f"  Total proses pelatihan tercatat = {len(cand)} kandidat + {hist['seed'].nunique()} akhir = "
          f"{len(cand) + hist['seed'].nunique()} (rencana {n_seed * per_seed + n_seed})")
    return ok


# ------------------------------------------------------------------ folder lama
def check_legacy_folders(smoke):
    """Hasil 20 semut versi lama ada di results/. Minta dipindah agar tidak terulang 20 jam."""
    legacy = cfg.BASE_DIR / "results"
    if (not smoke and cfg.N_ANTS == cfg.DEFAULT_ANTS and legacy.is_dir()
            and any(legacy.glob("*.csv")) and not cfg.RESULTS_DIR.exists()):
        sys.exit("[STOP] Folder hasil lama 'results' ditemukan, tetapi 'results_ants20' belum ada.\n"
                 "Ganti nama dulu supaya hasil 20 semut tidak dijalankan ulang:\n"
                 "  git mv results results_ants20\n  git mv plots plots_ants20\n  git mv models models_ants20\n"
                 "(atau Rename-Item bila belum memakai git), lalu jalankan ulang perintah tadi.")


# ------------------------------------------------------------------ main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="uji cepat (bukan hasil penelitian)")
    parser.add_argument("--verify", action="store_true", help="hanya verifikasi hasil yang ada")
    parser.add_argument("--resume", action="store_true", help="lanjutkan run yang terhenti dari CSV di results/")
    parser.add_argument("--ants", type=int, default=None,
                        help=f"jumlah semut (bawaan {cfg.DEFAULT_ANTS}); hasil ke results_ants<N>/")
    args = parser.parse_args()
    cfg.configure(ants=args.ants, smoke=args.smoke)
    if args.smoke:
        print("[SMOKE] Mode uji cepat: parameter DIPERKECIL, hasil bukan untuk laporan.")
    check_legacy_folders(args.smoke)
    print(f"[INFO] Jumlah semut = {cfg.N_ANTS} | folder hasil = {cfg.RESULTS_DIR.name}")
    if args.verify:
        sys.exit(0 if verify_results() else 1)

    import tensorflow as tf
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    from data_loader import load_data
    from visualization import make_all_plots

    if args.resume:
        state = load_resume_state()
        print(f"[RESUME] Seed selesai: {sorted(state['done_seeds'])}; "
              f"kandidat tercatat: {len(state['candidates'])}")
    else:
        init_result_files()
        state = None
    log_environment(append=args.resume)
    data = load_data()

    per_seed = cfg.N_ANTS * cfg.N_ITERATIONS
    counter = {"done": 0, "final_done": 0, "total": len(cfg.SEEDS) * per_seed}
    summary_rows = list(state["summary_rows"]) if state else []
    done_seeds = state["done_seeds"] if state else set()
    t_all = time.perf_counter()
    for seed in cfg.SEEDS:
        if seed in done_seeds:
            print(f"[RESUME] Seed {seed} sudah selesai, dilewati.")
            counter["done"] += per_seed
            counter["final_done"] += 1
            continue
        summary_rows.append(run_seed(seed, data, counter, state))
        write_summary(summary_rows)                      # simpan setelah tiap seed

    print(f"\n[SELESAI] {counter['done']} evaluasi kandidat (termasuk yang dipakai ulang dari CSV) + "
          f"{counter['final_done']} pelatihan akhir; sesi ini {(time.perf_counter() - t_all) / 3600:.2f} jam")
    try:
        make_all_plots()
        print(f"[PLOT] Tersimpan di {cfg.PLOTS_DIR}")
    except Exception as exc:
        print(f"[PLOT] Gagal membuat grafik: {exc}")
    verify_results()


if __name__ == "__main__":
    main()
