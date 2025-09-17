#!/usr/bin/env python3
"""
Combined comparison: PTM vs GPR for selected training fractions.

Produces a single figure overlaying PTM and GPR curves for TF ∈ {1.0, 0.2}
using consistent style: color encodes method (PTM orange, GPR blue),
linestyle encodes TF (solid = 1.0, dashed = 0.2).
"""

from __future__ import annotations
import os
from typing import Dict, List, Tuple
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 16,
    "axes.titlesize": 20,
    "axes.labelsize": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 16,
})

try:
    from .gpr_shot import run_shot_constrained_gpr_learning as run_gpr
except Exception:
    from gpr_shot import run_shot_constrained_gpr_learning as run_gpr

try:
    from .ptm_fdm import run_shot_constrained_ptm_learning as run_ptm
except Exception:
    from ptm_fdm import run_shot_constrained_ptm_learning as run_ptm


CONFIG: Dict[str, object] = dict(
    # physics/simulation (shared)
    n_prim=3,
    n_env=3,
    time_interval=3.0,
    time_steps=200,
    fixed_time=8.0,

    # budgets and training fractions to include on the combined plot
    shot_budgets=[1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000],
    training_fractions=[1.0, 0.2],  # exact prediction and TF=0.2 only

    # GPR specific
    gpr_K=4,  # default K used for the GPR curve

    # observables to average over (each entry length must match n_prim)
    observables_list=[
        ['X', 'I', 'Z'],
        ['Y', 'Z', 'X'],
        ['X', 'Z', 'X'],
        ['Z', 'Y', 'Z'],
    ],

    # time averaging
    num_time_points=200,
    time_range=(0.0, 0.99),

    # repetitions for error bars (SEM across repetitions)
    num_repetitions=5,
    base_seed=47,

    # runtime policy
    infinite_shots=False,

    # output
    out_dir="plots_ptm_vs_gpr",
    save_prefix="ptm_vs_gpr_combined",
)


def _ensure_dir(d: str) -> None:
    """Create directory if it does not exist (idempotent)."""
    os.makedirs(d, exist_ok=True)


def _log_progress(current: int, total: int, prefix: str) -> None:
    if total <= 0:
        return
    step = max(1, total // 10)
    if (current % step == 0) or (current == total):
        print(f"{prefix} {current}/{total}", flush=True)


def _split_shots(total: int, frac: float) -> Tuple[float, float, bool, bool]:
    """Split shot budget for labeling/feasibility checks (mirrors drivers)."""
    if frac == 0.0:
        return float('inf'), total, True, False
    if frac == 1.0:
        return total, float('inf'), False, True
    tr = int(total * frac)
    pr = total - tr
    return tr, pr, False, False


def _min_gpr_requirements(K: int) -> Tuple[int, int]:
    """Minimum GPR requirements for training values and covariance entries."""
    return K, K * (K + 1) // 2


def _min_ptm_train_shots(n_prim: int) -> int:
    """Minimum non-identity PTM elements to estimate for n_prim qubits."""
    return (4 ** n_prim) - 1


def _tf_label(frac: float) -> str:
    """Human-friendly label for training fraction values used in legends."""
    if abs(float(frac) - 0.0) < 1e-12:
        return "Exact training"
    if abs(float(frac) - 1.0) < 1e-12:
        return "Exact prediction"
    return f"TF={frac}"


def run_gpr_subset(cfg: Dict[str, object]) -> Dict[float, Dict[int, Dict[str, float]]]:
    """Run a limited GPR grid (budgets × selected TFs) and compute MSE/SEM."""
    n_prim = int(cfg['n_prim']); n_env = int(cfg['n_env'])
    T = float(cfg['time_interval']); steps = int(cfg['time_steps']); tfixed = float(cfg['fixed_time'])
    budgets: List[int] = list(cfg['shot_budgets'])  # type: ignore[arg-type]
    fracs: List[float] = list(cfg['training_fractions'])  # type: ignore[arg-type]
    observables_list: List[List[str]] = [list(o) for o in cfg['observables_list']]  # type: ignore[index]
    R = int(cfg['num_repetitions']); base_seed = int(cfg['base_seed'])
    t0, t1 = cfg['time_range']  # type: ignore[assignment]
    nt = int(cfg['num_time_points'])
    time_fracs = np.linspace(float(t0), float(t1), int(nt))
    infinite_shots = bool(cfg['infinite_shots'])
    K = int(cfg['gpr_K'])

    out: Dict[float, Dict[int, Dict[str, float]]] = {}
    min_train, min_pred = _min_gpr_requirements(K)

    for frac in fracs:
        out[frac] = {}
        for N in budgets:
            tr, pr, inf_tr, inf_pr = _split_shots(N, float(frac))
            feasible = True
            if not inf_tr and tr < min_train:
                feasible = False
            if not inf_pr and pr < min_pred:
                feasible = False

            if not feasible:
                out[frac][N] = {'mse': np.nan, 'sem': np.nan}
                continue

            rep_mse: List[float] = []
            for rep in range(R):
                seed = int(base_seed + 1000 * rep + 37 * K + 7 * int(1000 * float(frac)))
                se2_all: List[float] = []
                total_tp = len(time_fracs)
                for idx, tau in enumerate(time_fracs, start=1):
                    for obs in observables_list:
                        res = run_gpr(
                            n_prim=n_prim, n_env=n_env,
                            time_interval=T, time_steps=steps, fixed_time=tfixed,
                            total_shots=N, num_training_points=int(K),
                            training_fraction=float(frac),
                            target_pauli_string=obs,
                            prediction_target_time_fraction=float(tau),
                            infinite_shots=infinite_shots,
                        )
                        err = float(res['prediction_error'])
                        se2_all.append(err * err)
                    _log_progress(idx, total_tp, prefix=f"[GPR K={K} N={N} rep={rep+1}/{R}]")
                rep_mse.append(float(np.mean(se2_all)))

            mse_mean = float(np.mean(rep_mse))
            rep_std = float(np.std(rep_mse, ddof=1)) if len(rep_mse) > 1 else 0.0
            sem = float(rep_std / np.sqrt(len(rep_mse))) if len(rep_mse) > 1 else 0.0
            out[frac][N] = {'mse': mse_mean, 'sem': sem}

    return out


def run_ptm_subset(cfg: Dict[str, object]) -> Dict[float, Dict[int, Dict[str, float]]]:
    """Run a limited PTM grid (budgets × selected TFs) and compute MSE/SEM."""
    n_prim = int(cfg['n_prim']); n_env = int(cfg['n_env'])
    T = float(cfg['time_interval']); steps = int(cfg['time_steps']); tfixed = float(cfg['fixed_time'])
    budgets: List[int] = list(cfg['shot_budgets'])  # type: ignore[arg-type]
    fracs: List[float] = list(cfg['training_fractions'])  # type: ignore[arg-type]
    observables_list: List[List[str]] = [list(o) for o in cfg['observables_list']]  # type: ignore[index]
    R = int(cfg['num_repetitions']); base_seed = int(cfg['base_seed'])
    t0, t1 = cfg['time_range']  # type: ignore[assignment]
    nt = int(cfg['num_time_points'])
    time_fracs = np.linspace(float(t0), float(t1), int(nt))
    infinite_shots = bool(cfg['infinite_shots'])

    out: Dict[float, Dict[int, Dict[str, float]]] = {}
    min_train = _min_ptm_train_shots(n_prim)

    for frac in fracs:
        out[frac] = {}
        for N in budgets:
            tr, _, inf_tr, _ = _split_shots(N, float(frac))
            feasible = True
            if not inf_tr and tr < min_train:
                feasible = False

            if not feasible:
                out[frac][N] = {'mse': np.nan, 'sem': np.nan}
                continue

            rep_mse: List[float] = []
            for rep in range(R):
                seed = int(base_seed + 1000 * rep + 7 * int(1000 * float(frac)))
                se2_all: List[float] = []
                total_tp = len(time_fracs)
                for idx, tau in enumerate(time_fracs, start=1):
                    for obs in observables_list:
                        res = run_ptm(
                            n_prim=n_prim, n_env=n_env,
                            time_interval=T, time_steps=steps,
                            fixed_time=tfixed, total_shots=N,
                            training_fraction=float(frac),
                            prediction_target_time_fraction=float(tau),
                            target_pauli_string=obs, bootstrap=0,
                            infinite_shots=infinite_shots, rng_seed=seed,
                        )
                        err = float(res['prediction_error'])
                        se2_all.append(err * err)
                    _log_progress(idx, total_tp, prefix=f"[PTM N={N} rep={rep+1}/{R}]")
                rep_mse.append(float(np.mean(se2_all)))

            mse_mean = float(np.mean(rep_mse))
            rep_std = float(np.std(rep_mse, ddof=1)) if len(rep_mse) > 1 else 0.0
            sem = float(rep_std / np.sqrt(len(rep_mse))) if len(rep_mse) > 1 else 0.0
            out[frac][N] = {'mse': mse_mean, 'sem': sem}

    return out


def plot_combined(gpr_res: Dict[float, Dict[int, Dict[str, float]]],
                  ptm_res: Dict[float, Dict[int, Dict[str, float]]],
                  cfg: Dict[str, object]) -> Tuple[str, str]:
    """Create overlay plots for PTM vs GPR across shared budgets and TFs."""
    budgets_all = sorted({*{N for mp in gpr_res.values() for N in mp.keys()},
                          *{N for mp in ptm_res.values() for N in mp.keys()}})
    x = np.array(budgets_all, dtype=float)

    # Helper to extract arrays
    def series_to_arrays(series: Dict[int, Dict[str, float]]) -> Tuple[np.ndarray, np.ndarray]:
        y = np.array([np.nan if (series.get(N) is None or np.isnan(series[N]['mse'])) else series[N]['mse']
                      for N in budgets_all], dtype=float)
        e = np.array([0.0 if (series.get(N) is None or np.isnan(series[N]['sem'])) else series[N]['sem']
                      for N in budgets_all], dtype=float)
        return y, e

    # Style policy: color encodes METHOD, linestyle encodes TF
    # - GPR: blue, marker 'o'
    # - PTM: orange, marker 's'
    # - TF=1.0 (Exact prediction): solid line
    # - TF=0.2: dashed line
    style = {
        ('GPR', 1.0): dict(color='#1f77b4', marker='o', linestyle='-'),
        ('GPR', 0.2): dict(color='#1f77b4', marker='o', linestyle='--'),
        ('PTM', 1.0): dict(color='#ff7f0e', marker='s', linestyle='-'),
        ('PTM', 0.2): dict(color='#ff7f0e', marker='s', linestyle='--'),
    }

    # log-log
    fig1, ax1 = plt.subplots(figsize=(12, 8))
    for frac in sorted(cfg['training_fractions'], reverse=True):  # type: ignore[index]
        y_gpr, e_gpr = series_to_arrays(gpr_res.get(float(frac), {}))
        y_ptm, e_ptm = series_to_arrays(ptm_res.get(float(frac), {}))
        ax1.errorbar(x, y_gpr, yerr=e_gpr, linewidth=2, capsize=5,
                     label=f"GPR {_tf_label(float(frac))}", **style[('GPR', float(frac))])
        ax1.errorbar(x, y_ptm, yerr=e_ptm, linewidth=2, capsize=5,
                     label=f"PTM {_tf_label(float(frac))}", **style[('PTM', float(frac))])
    ax1.set_xlabel("Total shots"); ax1.set_ylabel("MSE")
    ax1.set_xscale("log"); ax1.set_yscale("log"); ax1.grid(True, which='both', alpha=0.3); ax1.legend()
    _ensure_dir(str(cfg['out_dir']))
    p1 = os.path.join(str(cfg['out_dir']), f"{cfg['save_prefix']}_loglog.png")
    plt.tight_layout(); plt.savefig(p1, dpi=300, bbox_inches='tight'); plt.close(fig1)

    # log-linear
    fig2, ax2 = plt.subplots(figsize=(12, 8))
    for frac in sorted(cfg['training_fractions'], reverse=True):  # type: ignore[index]
        y_gpr, e_gpr = series_to_arrays(gpr_res.get(float(frac), {}))
        y_ptm, e_ptm = series_to_arrays(ptm_res.get(float(frac), {}))
        ax2.errorbar(x, y_gpr, yerr=e_gpr, linewidth=2, capsize=5,
                     label=f"GPR {_tf_label(float(frac))}", **style[('GPR', float(frac))])
        ax2.errorbar(x, y_ptm, yerr=e_ptm, linewidth=2, capsize=5,
                     label=f"PTM {_tf_label(float(frac))}", **style[('PTM', float(frac))])
    ax2.set_xlabel("Total shots"); ax2.set_ylabel("MSE")
    ax2.set_xscale("log"); ax2.grid(True, which='both', alpha=0.3); ax2.legend()
    p2 = os.path.join(str(cfg['out_dir']), f"{cfg['save_prefix']}_loglinear.png")
    plt.tight_layout(); plt.savefig(p2, dpi=300, bbox_inches='tight'); plt.close(fig2)

    return p1, p2


def main(cfg: Dict[str, object] = CONFIG) -> None:
    print("▶ Combined PTM + GPR: MSE vs budget for TF ∈ {1.0, 0.2}")
    print(f"  • Using GPR K={cfg['gpr_K']}")
    gpr_res = run_gpr_subset(cfg)
    ptm_res = run_ptm_subset(cfg)
    p1, p2 = plot_combined(gpr_res, ptm_res, cfg)
    print(f"✅ Figures: {p1}, {p2}")


if __name__ == "__main__":
    main()


