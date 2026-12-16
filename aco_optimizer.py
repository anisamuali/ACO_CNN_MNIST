"""
aco_optimizer.py - ACO untuk memilih satu opsi per hyperparameter (graf berlapis 8x8).

Persamaan proposal:
  (2.4a) p(i,j) = tau(i,j)^a * eta(i,j)^b / sum_l tau(i,l)^a * eta(i,l)^b
  evaporasi:  tau <- (1 - rho) * tau          (dilakukan SETELAH semua semut dievaluasi)
  deposit:    tau(i, x_best[i]) += Q * f(x_best)   (hanya semut valid terbaik iterasi itu)
"""
import time

import numpy as np

import config as cfg


class AntColonyOptimizer:
    def __init__(self, search_space: dict, rng: np.random.Generator):
        self.names = list(search_space)
        self.options = [list(search_space[n]) for n in self.names]
        self.n_hp = len(self.names)
        self.n_opt = len(self.options[0])
        self.rng = rng
        # A. Inisialisasi: matriks feromon 8x8 bernilai tau0 (=1) dan eta = 1
        self.tau = np.full((self.n_hp, self.n_opt), cfg.TAU0, dtype=float)
        self.eta = np.full((self.n_hp, self.n_opt), cfg.ETA, dtype=float)

    # B. Probabilitas ------------------------------------------------------
    def probabilities(self) -> np.ndarray:
        w = (self.tau ** cfg.ALPHA) * (self.eta ** cfg.BETA)
        p = w / w.sum(axis=1, keepdims=True)
        if not np.allclose(p.sum(axis=1), 1.0):
            raise AssertionError("Jumlah probabilitas tiap baris harus 1")
        return p

    # C. Konstruksi solusi: roulette wheel ---------------------------------
    def construct_solution(self, p: np.ndarray) -> list:
        indices = []
        for i in range(self.n_hp):
            cumulative = np.cumsum(p[i])
            r = self.rng.random() * cumulative[-1]
            j = int(np.searchsorted(cumulative, r, side="right"))
            indices.append(min(j, self.n_opt - 1))
        return indices

    def decode(self, indices: list) -> dict:
        return {n: self.options[i][j] for i, (n, j) in enumerate(zip(self.names, indices))}

    # G & H. Evaporasi lalu deposit ----------------------------------------
    def update_pheromone(self, iteration_best):
        self.tau *= (1.0 - cfg.RHO)                       # G. evaporasi semua elemen
        if iteration_best is not None:                     # H. deposit hanya semut valid terbaik
            for i, j in enumerate(iteration_best["indices"]):
                self.tau[i, j] += cfg.Q * iteration_best["fitness"]
        # bila semua gagal: evaporasi saja

    # Loop utama ------------------------------------------------------------
    def run(self, seed, evaluate_fn, on_candidate=None, on_iteration=None) -> dict:
        best = {"fitness": -np.inf, "indices": None, "hp": None, "iteration": None, "ant": None}
        n_valid = n_failed = 0
        for it in range(1, cfg.N_ITERATIONS + 1):
            t_iter = time.perf_counter()
            p = self.probabilities()          # probabilitas sama untuk semua semut pada iterasi ini
            ants = []
            for a in range(1, cfg.N_ANTS + 1):
                indices = self.construct_solution(p)
                hp = self.decode(indices)
                ant = {"ant": a, "indices": indices, "hp": hp, **evaluate_fn(hp, it, a)}
                ants.append(ant)
                if on_candidate:
                    on_candidate(seed, it, ant)
                # F. best global: hanya valid, strict '>' (seri -> yang lebih dulu bertahan)
                if ant["status"] == "valid" and ant["fitness"] > best["fitness"]:
                    best.update(fitness=ant["fitness"], indices=indices, hp=hp, iteration=it, ant=a)

            valid = [x for x in ants if x["status"] == "valid"]
            iter_best = None
            for x in valid:                    # seri -> semut dengan nomor lebih kecil
                if iter_best is None or x["fitness"] > iter_best["fitness"]:
                    iter_best = x
            self.update_pheromone(iter_best)

            n_valid += len(valid)
            n_failed += len(ants) - len(valid)
            if on_iteration:
                on_iteration({
                    "seed": seed, "iteration": it,
                    "best_iteration_fitness": iter_best["fitness"] if iter_best else np.nan,
                    "best_global_fitness": best["fitness"] if best["indices"] is not None else np.nan,
                    "best_ant": iter_best["ant"] if iter_best else np.nan,
                    "valid_candidates": len(valid),
                    "failed_candidates": len(ants) - len(valid),
                    "execution_time": sum(x["execution_time"] for x in ants),
                })
        best.update(valid_candidates=n_valid, failed_candidates=n_failed)
        return best
