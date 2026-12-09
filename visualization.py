"""visualization.py - Membuat 6 grafik PNG dari file CSV hasil eksperimen."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config as cfg


def _read(name):
    return pd.read_csv(cfg.RESULTS_DIR / name)


def _save(fig, name):
    cfg.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(cfg.PLOTS_DIR / name, dpi=150)
    plt.close(fig)


def _line_by_seed(df, column, title, ylabel, filename):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for seed, g in df.groupby("seed"):
        ax.plot(g["iteration"], g[column], marker="o", label=f"Seed {seed}")
    ax.set(title=title, xlabel="Iterasi", ylabel=ylabel)
    ax.set_xticks(sorted(df["iteration"].unique()))
    ax.grid(alpha=.3); ax.legend()
    _save(fig, filename)


def _history_plot(hist, train_col, val_col, title, ylabel, filename):
    seeds = sorted(hist["seed"].unique())
    fig, axes = plt.subplots(1, len(seeds), figsize=(5 * len(seeds), 4), squeeze=False)
    for ax, seed in zip(axes[0], seeds):
        g = hist[hist["seed"] == seed]
        ax.plot(g["epoch"], g[train_col], label="Latih")
        ax.plot(g["epoch"], g[val_col], label="Validasi")
        ax.set(title=f"Seed {seed}", xlabel="Epoch", ylabel=ylabel); ax.grid(alpha=.3); ax.legend()
    fig.suptitle(title)
    _save(fig, filename)


def make_all_plots():
    it = _read(cfg.ITERATIONS_CSV)
    cand = _read(cfg.CANDIDATES_CSV)
    hist = _read(cfg.FINAL_HISTORY_CSV)

    _line_by_seed(it, "best_global_fitness", "Fitness terbaik global per iterasi",
                  "Akurasi validasi (fitness)", "1_best_global_fitness.png")
    _line_by_seed(it, "best_iteration_fitness", "Fitness terbaik tiap iterasi",
                  "Akurasi validasi (fitness)", "2_best_iteration_fitness.png")
    _history_plot(hist, "training_accuracy", "validation_accuracy",
                  "Akurasi model akhir", "Akurasi", "3_final_accuracy.png")
    _history_plot(hist, "training_loss", "validation_loss",
                  "Loss model akhir", "Loss", "4_final_loss.png")

    last = hist.sort_values("epoch").groupby("seed").tail(1)          # epoch terakhir
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar([str(s) for s in last["seed"]], last["validation_accuracy"])
    ax.bar_label(bars, fmt="%.4f")
    ax.set(title="Akurasi validasi model akhir (epoch terakhir)", xlabel="Seed", ylabel="Akurasi validasi")
    lo = max(0.0, last["validation_accuracy"].min() - 0.05)
    ax.set_ylim(lo, 1.0); ax.grid(axis="y", alpha=.3)
    _save(fig, "5_final_accuracy_by_seed.png")

    seeds = sorted(cand["seed"].unique())
    fig, axes = plt.subplots(1, len(seeds), figsize=(5 * len(seeds), 4), squeeze=False)
    for ax, seed in zip(axes[0], seeds):
        counts = (cand[cand["seed"] == seed].groupby(["iteration", "status"]).size()
                  .unstack(fill_value=0).reindex(columns=["valid", "failed"], fill_value=0))
        counts.plot(kind="bar", stacked=True, ax=ax, color=["tab:green", "tab:red"], rot=0)
        ax.set(title=f"Seed {seed}", xlabel="Iterasi", ylabel="Jumlah kandidat")
    fig.suptitle("Distribusi kandidat valid dan gagal")
    _save(fig, "6_valid_vs_failed.png")
