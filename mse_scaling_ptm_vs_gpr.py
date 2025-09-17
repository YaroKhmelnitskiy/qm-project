"""
MSE scaling: PTM (FDM) vs GPR as a function of total shot budget.

What this script does:
- For PTM: runs a single curve at a fixed training_fraction
- For GPR: runs multiple curves for different numbers of training points (K)
- Aggregates MSE across selected time points and observables
- Saves a CSV summary and two figures (log-log and log-linear)

How to read the results:
- Lower curves are better (lower MSE)
- Exact training/prediction cases can be explored by setting training fractions
  to 0.0 or 1.0 in the config (not used by default here)
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple, Optional


import numpy as np
import matplotlib.pyplot as plt  # type: ignore
plt.rcParams.update({
    "font.size": 16,
    "axes.titlesize": 20,
    "axes.labelsize": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 16
})
from datetime import datetime
import pandas as pd  # type: ignore

# --- Imports of your drivers ---
try:
    from .ptm_fdm import run_shot_constrained_ptm_learning as run_ptm
    from .gpr_shot import run_shot_constrained_gpr_learning as run_gpr
except Exception:
    from ptm_fdm import run_shot_constrained_ptm_learning as run_ptm
    from gpr_shot import run_shot_constrained_gpr_learning as run_gpr

# ----------------------- Config (edit as needed) -----------------------

CONFIG = dict(
    # physics/simulation
    n_prim=3,
    n_env=3,
    time_interval=3.0,
    time_steps=200,
    fixed_time=8.0,

    # experiment budget grid
    shot_budgets=[1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000],

    # training splits
    ptm_training_fraction=0.2,   # single PTM curve at this fraction
    gpr_training_fraction=0.2,   # used for all K
    gpr_K_list=[1, 4, 8],

    # observables: average results over these four (each must match n_prim length)
    observables_list=[
        ['X', 'I', 'Z'],
        ['Y', 'Z', 'X'],
        ['X', 'Z', 'X'],
        ['Z', 'Y', 'Z'],
    ],

    # time averaging
    num_time_points=200,
    time_range=(0.0, 0.99),

    # repetitions
    num_repetitions=3,
    base_seed=47,

    # runtime
    infinite_shots=False,  # keep False for fair scaling

    # output
    out_dir="plots_mse_scaling",
    save_prefix="mse_scaling_ptm_vs_gpr",
)

# --------------------------- Helpers -----------------------------------

def _min_ptm_train_shots(n_prim: int) -> int:
    """Minimum PTM training shots required (non-identity Paulis count = 4^n - 1)."""
    return (4 ** n_prim) - 1

def _min_gpr_requirements(K: int) -> Tuple[int, int]:
    """Minimum GPR requirements: ≥1 shot per training value and per covariance entry."""
    min_train = K
    min_pred = K * (K + 1) // 2
    return min_train, min_pred

def _split_shots(total: int, frac: float) -> Tuple[float, float, bool, bool]:
    """Split a total shot budget per training_fraction.

    Returns (training_shots, prediction_shots, infinite_training, infinite_prediction).
    """
    if frac == 0.0:
        return float('inf'), total, True, False
    elif frac == 1.0:
        return total, float('inf'), False, True
    else:
        tr = int(total * frac)
        pr = total - tr
        return tr, pr, False, False

def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def _log_progress(current: int, total: int, prefix: str) -> None:
    if total <= 0:
        return
    step = max(1, total // 10)
    if (current % step == 0) or (current == total):
        print(f"{prefix} {current}/{total}", flush=True)

# --------------------------- Core Experiment ---------------------------

def run_mse_scaling(cfg: Dict) -> Dict:
    """Core experiment: sweep budgets; log, aggregate, and return MSE results."""
    n_prim = cfg['n_prim']
    n_env = cfg['n_env']
    time_interval = cfg['time_interval']
    time_steps = cfg['time_steps']
    fixed_time = cfg['fixed_time']

    shot_budgets = cfg['shot_budgets']
    ptm_tf = cfg['ptm_training_fraction']
    gpr_tf = cfg['gpr_training_fraction']
    K_list = cfg['gpr_K_list']
    observables_list: List[List[str]] = [list(o) for o in cfg['observables_list']]

    num_time_points = cfg['num_time_points']
    t0, t1 = cfg['time_range']
    time_fracs = np.linspace(float(t0), float(t1), int(num_time_points))

    R = int(cfg['num_repetitions'])
    base_seed = int(cfg['base_seed'])
    infinite_shots = bool(cfg['infinite_shots'])

    results = {
        'PTM': {},
        'GPR': {K: {} for K in K_list},
        '_meta': {
            'time_fracs': time_fracs.tolist(),
            'config': cfg,
        }
    }

    # --- Feasibility notes per budget for PTM ---
    min_ptm = _min_ptm_train_shots(n_prim)

    for N in shot_budgets:
        # ===== PTM (one curve) =====
        tr_shots, pr_shots, inf_tr, inf_pr = _split_shots(N, ptm_tf)
        feasible_ptm = True
        if not inf_tr:  # finite training for PTM must be >= (#paulis without I)
            feasible_ptm = tr_shots >= min_ptm

        if not feasible_ptm:
            results['PTM'][N] = {'mse': None, 'std': None, 'sem': None, 'note': f'PTM infeasible at N={N} (need ≥{min_ptm} training shots)'}
        else:
            rep_mse = []
            for rep in range(R):
                seed = base_seed + 1000 * rep
                se2 = []
                total_tp = len(time_fracs)
                for idx, tau in enumerate(time_fracs, start=1):
                    for obs in observables_list:
                        res = run_ptm(
                            n_prim=n_prim, n_env=n_env,
                            time_interval=time_interval, time_steps=time_steps,
                            fixed_time=fixed_time,
                            total_shots=N,
                            training_fraction=ptm_tf,
                            prediction_target_time_fraction=float(tau),
                            target_pauli_string=obs,
                            bootstrap=0,
                            infinite_shots=infinite_shots,
                            rng_seed=seed,
                        )
                        # pred_error is |μ - exact|
                        err = float(res['prediction_error'])
                        se2.append(err * err)
                    _log_progress(idx, total_tp, prefix=f"[PTM N={N} rep={rep+1}/{R}]")
                rep_mse.append(float(np.mean(se2)))
            mse_mean = float(np.mean(rep_mse))
            rep_std = float(np.std(rep_mse, ddof=1)) if len(rep_mse) > 1 else 0.0
            sem = float(rep_std / np.sqrt(len(rep_mse))) if len(rep_mse) > 1 else 0.0
            results['PTM'][N] = {
                'mse': mse_mean,
                'std': rep_std,
                'sem': sem,
                'note': None
            }

        # ===== GPR (multiple K) =====
        for K in K_list:
            tr_gpr, pr_gpr, inf_tr_gpr, inf_pr_gpr = _split_shots(N, gpr_tf)
            min_train, min_pred = _min_gpr_requirements(K)
            feasible_gpr = True
            if not inf_tr_gpr and tr_gpr < min_train:
                feasible_gpr = False
            if not inf_pr_gpr and pr_gpr < min_pred:
                feasible_gpr = False

            if not feasible_gpr:
                results['GPR'][K][N] = {
                    'mse': None, 'std': None, 'sem': None,
                    'note': f'GPR infeasible at N={N}, K={K} (need ≥{min_train} train & ≥{min_pred} pred shots)'
                }
                continue

            rep_mse = []
            for rep in range(R):
                seed = base_seed + 1000 * rep + 17 * K  # small K offset
                se2 = []
                total_tp = len(time_fracs)
                for idx, tau in enumerate(time_fracs, start=1):
                    for obs in observables_list:
                        res = run_gpr(
                            n_prim=n_prim, n_env=n_env,
                            time_interval=time_interval, time_steps=time_steps,
                            fixed_time=fixed_time,
                            total_shots=N,
                            num_training_points=int(K),
                            training_fraction=gpr_tf,
                            target_pauli_string=obs,
                            prediction_target_time_fraction=float(tau),
                            infinite_shots=infinite_shots,
                        )
                        # exact_values[prediction_idx] is inside res; we used abs diff already computed:
                        err = float(res['prediction_error'])
                        se2.append(err * err)
                    _log_progress(idx, total_tp, prefix=f"[GPR K={K} N={N} rep={rep+1}/{R}]")
                rep_mse.append(float(np.mean(se2)))

            mse_mean = float(np.mean(rep_mse))
            rep_std = float(np.std(rep_mse, ddof=1)) if len(rep_mse) > 1 else 0.0
            sem = float(rep_std / np.sqrt(len(rep_mse))) if len(rep_mse) > 1 else 0.0
            results['GPR'][K][N] = {
                'mse': mse_mean,
                'std': rep_std,
                'sem': sem,
                'note': None
            }

    return results

# --------------------------- Saving & Plotting --------------------------

def save_csv(results: Dict, out_dir: str, prefix: str) -> str:
    """Persist PTM and GPR results into a tidy CSV for external analysis."""
    rows = []
    # PTM
    for N, v in results['PTM'].items():
        rows.append(dict(Method='PTM', K=None, ShotBudget=N,
                         MSE=v['mse'], MSE_Std=v['std'], MSE_Sem=v.get('sem', None), Note=v['note']))
    # GPR
    for K, mp in results['GPR'].items():
        for N, v in mp.items():
            rows.append(dict(Method='GPR', K=K, ShotBudget=N,
                             MSE=v['mse'], MSE_Std=v['std'], MSE_Sem=v.get('sem', None), Note=v['note']))
    df = pd.DataFrame(rows)
    _ensure_dir(out_dir)
    path = os.path.join(out_dir, f"{prefix}.csv")
    df.to_csv(path, index=False)
    return path

def plot_curves(results: Dict, out_dir: str, prefix: str) -> Tuple[str, str]:
    """Create log-log and log-linear figures comparing PTM vs GPR(K)."""
    budgets = sorted(results['PTM'].keys())
    # build series (MSE)
    ptm_y, ptm_ye = [], []
    for N in budgets:
        v = results['PTM'][N]
        ptm_y.append(np.nan if v['mse'] is None else v['mse'])
        ptm_ye.append(0.0 if (v['std'] is None or v['mse'] is None) else v['std'])

    series = [('PTM', None, np.array(ptm_y, dtype=float), np.array(ptm_ye, dtype=float))]
    for K, mp in sorted(results['GPR'].items(), key=lambda kv: kv[0]):
        ys, es = [], []
        for N in budgets:
            v = mp.get(N, {'mse': None, 'std': None})
            ys.append(np.nan if v['mse'] is None else v['mse'])
            es.append(0.0 if (v['std'] is None or v['mse'] is None) else v['std'])
        series.append((f'GPR (K={K})', K, np.array(ys, dtype=float), np.array(es, dtype=float)))

    x = np.array(budgets, dtype=float)
    _ensure_dir(out_dir)

    # log-log
    fig1, ax1 = plt.subplots(figsize=(12, 8))
    for label, K, y, e in series:
        ax1.errorbar(x, y, yerr=e, label=label, marker='o', capsize=5, linewidth=2)
    ax1.set_xlabel("Total shots")
    ax1.set_ylabel("MSE")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.grid(True, which='both', alpha=0.3)
    ax1.legend()
    path1 = os.path.join(out_dir, f"{prefix}_loglog.png")
    plt.tight_layout(); plt.savefig(path1, dpi=300, bbox_inches='tight'); plt.close(fig1)

    # log-linear
    fig2, ax2 = plt.subplots(figsize=(12, 8))
    for label, K, y, e in series:
        ax2.errorbar(x, y, yerr=e, label=label, marker='o', capsize=5, linewidth=2)
    ax2.set_xlabel("Total shots")
    ax2.set_ylabel("MSE")
    ax2.set_xscale("log")
    ax2.grid(True, which='both', alpha=0.3)
    ax2.legend()
    path2 = os.path.join(out_dir, f"{prefix}_loglinear.png")
    plt.tight_layout(); plt.savefig(path2, dpi=300, bbox_inches='tight'); plt.close(fig2)

    return path1, path2

# ------------------------------- Main -----------------------------------

def main(cfg=CONFIG):
    """Entry point: run scaling, save CSV, generate figures and a short report."""
    print("▶ Running MSE scaling: PTM vs GPR(K)")
    print(f"  budgets: {cfg['shot_budgets']}")
    print(f"  K list:  {cfg['gpr_K_list']}")
    print(f"  time window: {cfg['time_range']} with {cfg['num_time_points']} points; reps={cfg['num_repetitions']}")
    res = run_mse_scaling(cfg)
    csv_path = save_csv(res, cfg['out_dir'], cfg['save_prefix'])
    p1, p2 = plot_curves(res, cfg['out_dir'], cfg['save_prefix'])

    # Short textual report
    txt = os.path.join(cfg['out_dir'], f"{cfg['save_prefix']}.txt")
    with open(txt, "w") as f:
        f.write("MSE scaling PTM vs GPR(K)\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("PTM:\n")
        for N in sorted(res['PTM'].keys()):
            v = res['PTM'][N]
            f.write(f"  N={N:<7}  MSE={v['mse']}  ±{v['std']}  {('('+v['note']+')') if v['note'] else ''}\n")
        f.write("\nGPR:\n")
        for K in sorted(res['GPR'].keys()):
            f.write(f"  K={K}:\n")
            for N in sorted(res['GPR'][K].keys()):
                v = res['GPR'][K][N]
                f.write(f"    N={N:<7}  MSE={v['mse']}  ±{v['std']}  {('('+v['note']+')') if v['note'] else ''}\n")
    print(f"✅ CSV: {csv_path}\n✅ Figures: {p1}, {p2}\n✅ Report: {txt}")

if __name__ == "__main__":
    main()
