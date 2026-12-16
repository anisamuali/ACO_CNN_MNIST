"""
compare.py - Membandingkan hasil beberapa jumlah semut (bawaan 10 vs 20).

  python compare.py                 # membaca results_ants10/ dan results_ants20/
  python compare.py --ants 10 20 30 # kondisi lain (dibandingkan dengan jumlah semut terkecil)
  python compare.py --smoke --ants 3 5   # uji cepat dari hasil smoke

Keluaran di folder comparison/ (atau comparison_smoke/):
  comparison_per_seed.csv   metrik tiap (jumlah semut, seed)
  comparison_aggregate.csv  rata-rata dan simpangan baku antar seed
  comparison_paired.csv     selisih berpasangan per seed (seed yang sama) terhadap kondisi terkecil
  grafik PNG
"""
import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as cfg

METRICS = ["best_search_fitness", "mean_candidate_accuracy", "final_val_accuracy", "final_val_loss",
           "final_train_accuracy", "search_time_s", "final_training_time_s",
           "valid_candidates", "failed_candidates"]
PAIRED_METRICS = ["best_search_fitness", "final_val_accuracy", "search_time_s", "final_training_time_s"]


def load_condition(n_ants, smoke):
    res, _, _ = cfg.dirs_for(n_ants, smoke)
    files = {k: res / v for k, v in (("cand", cfg.CANDIDATES_CSV), ("it", cfg.ITERATIONS_CSV),
                                     ("summ", cfg.SUMMARY_CSV))}
    missing = [p for p in files.values() if not p.exists()]
    if missing:
        sys.exit(f"[COMPARE] Hasil untuk {n_ants} semut tidak lengkap, hilang: {[p.name for p in missing]} di {res}")
    cand, it, summ = (pd.read_csv(files[k]) for k in ("cand", "it", "summ"))
    summ = summ[pd.to_numeric(summ["seed"], errors="coerce").notna()].copy()    # buang baris mean/std
    summ["seed"] = summ["seed"].astype(int)
    return cand, it, summ


def per_seed_table(n_ants, smoke):
    cand, it, summ = load_condition(n_ants, smoke)
    rows = []
    for _, s in summ.iterrows():
        seed = int(s["seed"])
        c = cand[cand["seed"] == seed]
        i = it[it["seed"] == seed].sort_values("iteration")
        valid = c[c["status"] == "valid"]
        row = {"ants": n_ants, "seed": seed,
               "best_search_fitness": i["best_global_fitness"].iloc[-1] if len(i) else np.nan,
               "mean_candidate_accuracy": valid["validation_accuracy"].mean(),
               "final_val_accuracy": s["final_val_accuracy"], "final_val_loss": s["final_val_loss"],
               "final_loss_name": s["final_loss_name"], "final_train_accuracy": s["final_train_accuracy"],
               # waktu pencarian dihitung seragam: jumlah waktu evaluasi semua kandidat
               "search_time_s": c["execution_time"].sum(),
               "final_training_time_s": s["final_training_time_s"],
               "valid_candidates": int((c["status"] == "valid").sum()),
               "failed_candidates": int((c["status"] == "failed").sum())}
        row.update({f"best_{h}": s[f"best_{h}"] for h in cfg.HP_NAMES})
        rows.append(row)
    return pd.DataFrame(rows), it


def grouped_bar(df, col, ylabel, title, path, scale=1.0, fmt="%.4f", zoom=False):
    seeds = sorted(df["seed"].unique())
    conds = sorted(df["ants"].unique())
    width = 0.8 / len(conds)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, n in enumerate(conds):
        sub = df[df["ants"] == n].set_index("seed").reindex(seeds)
        bars = ax.bar(np.arange(len(seeds)) + k * width, sub[col] / scale, width, label=f"{n} semut")
        ax.bar_label(bars, fmt=fmt, fontsize=8)
    ax.set_xticks(np.arange(len(seeds)) + width * (len(conds) - 1) / 2)
    ax.set_xticklabels([f"Seed {s}" for s in seeds])
    if zoom:
        vals = (df[col] / scale).dropna()
        ax.set_ylim(max(0.0, vals.min() - 0.01), min(1.0, vals.max() + 0.005))
    ax.set(title=title, ylabel=ylabel); ax.grid(axis="y", alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def convergence_plot(iters, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for n, it in sorted(iters.items()):
        mean = it.groupby("iteration")["best_global_fitness"].mean()
        line, = ax.plot(mean.index, mean.values, marker="o", lw=2.2, label=f"{n} semut (rata-rata seed)")
        for _, g in it.groupby("seed"):
            ax.plot(g["iteration"], g["best_global_fitness"], color=line.get_color(), alpha=.3, lw=1)
    ax.set(title="Fitness terbaik global per iterasi", xlabel="Iterasi", ylabel="Akurasi validasi (fitness)")
    ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ants", type=int, nargs="+", default=[10, 20])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    conds = sorted(set(args.ants))
    if len(conds) < 2:
        sys.exit("[COMPARE] Beri minimal dua nilai jumlah semut berbeda.")
    out = cfg.BASE_DIR / ("comparison_smoke" if args.smoke else "comparison")
    out.mkdir(exist_ok=True)

    tables, iters = [], {}
    for n in conds:
        t, it = per_seed_table(n, args.smoke)
        tables.append(t); iters[n] = it
    per_seed = pd.concat(tables, ignore_index=True)
    per_seed.to_csv(out / "comparison_per_seed.csv", index=False)

    # rata-rata dan simpangan baku antar seed
    agg = per_seed.groupby("ants")[METRICS].agg(["mean", lambda x: x.std(ddof=cfg.STD_DDOF)])
    agg.columns = [f"{m}_{'mean' if s == 'mean' else 'std'}" for m, s in agg.columns]
    agg.insert(0, "n_seeds", per_seed.groupby("ants")["seed"].nunique())
    agg.to_csv(out / "comparison_aggregate.csv")

    # selisih berpasangan (seed yang sama) terhadap kondisi terkecil
    base_n = conds[0]
    base = per_seed[per_seed["ants"] == base_n].set_index("seed")
    paired = []
    for n in conds[1:]:
        cur = per_seed[per_seed["ants"] == n].set_index("seed")
        common = sorted(set(base.index) & set(cur.index))
        for seed in common:
            row = {"comparison": f"{n} - {base_n} semut", "seed": seed}
            row.update({f"diff_{m}": cur.loc[seed, m] - base.loc[seed, m] for m in PAIRED_METRICS})
            paired.append(row)
        for label, fn in (("mean", np.mean), ("std", lambda x: np.std(x, ddof=cfg.STD_DDOF))):
            row = {"comparison": f"{n} - {base_n} semut", "seed": label}
            row.update({f"diff_{m}": fn([r[f"diff_{m}"] for r in paired
                                         if r["comparison"] == f"{n} - {base_n} semut"
                                         and r["seed"] in common]) for m in PAIRED_METRICS})
            paired.append(row)
    pd.DataFrame(paired).to_csv(out / "comparison_paired.csv", index=False)

    convergence_plot(iters, out / "1_convergence.png")
    grouped_bar(per_seed, "final_val_accuracy", "Akurasi validasi (epoch terakhir)",
                "Akurasi validasi model akhir", out / "2_final_val_accuracy_by_seed.png", zoom=True)
    grouped_bar(per_seed, "best_search_fitness", "Fitness terbaik (5 epoch)",
                "Fitness terbaik hasil pencarian", out / "3_best_search_fitness_by_seed.png", zoom=True)
    grouped_bar(per_seed, "search_time_s", "Jam", "Waktu pencarian ACO (jumlah waktu evaluasi)",
                out / "4_search_time_by_seed.png", scale=3600.0, fmt="%.2f")

    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
    print("\n[PER SEED]\n", per_seed[["ants", "seed", "best_search_fitness", "final_val_accuracy",
                                      "search_time_s", "valid_candidates", "failed_candidates"]].to_string(index=False))
    print("\n[AGREGAT]\n", agg[["n_seeds", "best_search_fitness_mean", "best_search_fitness_std",
                               "final_val_accuracy_mean", "final_val_accuracy_std",
                               "search_time_s_mean"]].to_string())
    print("\n[SELISIH BERPASANGAN]\n", pd.DataFrame(paired).to_string(index=False))
    print(f"\n[COMPARE] Tersimpan di {out}")


if __name__ == "__main__":
    main()
