"""
GPR baseline: MSE vs total shots for multiple training fractions.

This script mirrors ptm_mse_vs_budget.py but uses the GPR pipeline (gpr_shot.py):
1) Split shot budget between training/prediction
2) Collect training data with shot noise
3) Estimate covariance matrix with swap tests
4) Perform GPR prediction and aggregate MSE across time points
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
    "legend.fontsize": 16
})
import pandas as pd
from datetime import datetime

try:
    from .gpr_shot import (
        run_shot_constrained_gpr_learning as run_gpr,
    )
except Exception:
    from gpr_shot import (
        run_shot_constrained_gpr_learning as run_gpr,
    )

CONFIG = dict(
    # physics/simulation
    n_prim=3,
    n_env=3,
    time_interval=3.0,
    time_steps=200,
    fixed_time=8.0,

    # budgets & fractions
    shot_budgets=[1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000],
    training_fractions=[0.8, 0.6, 0.4, 0.2],

    # time averaging
    num_time_points=200,
    time_range=(0.0, 0.99),

    # repetitions
    num_repetitions=3,
    base_seed=47,

    # runtime policy
    infinite_shots=False,  # keep false for fair scaling

    # output
    out_dir="plots_gpr_mse",
    save_prefix="gpr_mse_vs_budget",
)


def _ensure_dir(d: str) -> None:
    """Create directory if it does not exist (idempotent)."""
    os.makedirs(d, exist_ok=True)


def _log_progress(current: int, total: int, prefix: str) -> None:
    """Print progress like "10/100" at ~10% intervals and on completion."""
    if total <= 0:
        return
    step = max(1, total // 10)
    if (current % step == 0) or (current == total):
        print(f"{prefix} {current}/{total}", flush=True)


def _tf_legend_label(frac: float) -> str:
    """Map training fraction to a clear legend label for plots."""
    if abs(float(frac) - 0.0) < 1e-12:
        return "Exact training"
    if abs(float(frac) - 1.0) < 1e-12:
        return "Exact prediction"
    return f"TF={frac}"


def run_gpr_grid(cfg: Dict) -> Dict:
    """Sweep budgets/fractions and compute MSE aggregates for GPR baseline."""
    n_prim = cfg['n_prim']
    T = cfg['time_interval']
    steps = cfg['time_steps']
    budgets = cfg['shot_budgets']
    fracs = cfg['training_fractions']
    R = cfg['num_repetitions']
    base_seed = cfg['base_seed']
    t0, t1 = cfg['time_range']
    nt = cfg['num_time_points']
    time_fracs = np.linspace(float(t0), float(t1), int(nt))
    infinite_shots = cfg['infinite_shots']

    out = { 'time_fracs': time_fracs.tolist(), 'series': {} }

    for frac in fracs:
        out['series'][frac] = {}
        for N in budgets:
            rep_mse = []
            for rep in range(R):
                seed = int(base_seed + 1000*rep + 7*int(1000*frac))
                se2_all: List[float] = []
                total_tp = len(time_fracs)
                for idx, tau in enumerate(time_fracs, start=1):
                    res = run_gpr(
                        n_prim=n_prim,
                        n_env=cfg['n_env'],
                        time_interval=T,
                        time_steps=steps,
                        fixed_time=cfg['fixed_time'],
                        total_shots=N,
                        num_training_points=20,
                        training_fraction=float(frac),
                        prediction_target_time_fraction=float(tau),
                        infinite_shots=infinite_shots,
                    )
                    err = float(abs(res['prediction_mean'] - res['exact_values'][res['prediction_target_idx']]))
                    se2_all.append(err*err)
                    _log_progress(idx, total_tp, prefix=f"[GPR N={N} rep={rep+1}/{R}]")
                rep_mse.append(float(np.mean(se2_all)))

            mse_mean = float(np.mean(rep_mse))
            rep_std = float(np.std(rep_mse, ddof=1)) if len(rep_mse) > 1 else 0.0
            sem = float(rep_std / np.sqrt(len(rep_mse))) if len(rep_mse) > 1 else 0.0
            out['series'][frac][N] = {
                'mse': mse_mean,
                'std': rep_std,
                'sem': sem,
                'note': None
            }
    return out


def save_csv_and_txt(res: Dict, cfg: Dict) -> Tuple[str, str]:
    """Save summary CSV and a lightweight text report for quick inspection."""
    rows = []
    for frac, mp in res['series'].items():
        for N, v in mp.items():
            rows.append(dict(Method='GPR', TrainingFraction=frac, ShotBudget=N,
                             MSE=v['mse'], MSE_Std=v.get('std', None), MSE_Sem=v.get('sem', None), Note=v['note']))
    df = pd.DataFrame(rows)
    _ensure_dir(cfg['out_dir'])
    csv_path = os.path.join(cfg['out_dir'], f"{cfg['save_prefix']}.csv")
    df.to_csv(csv_path, index=False)

    txt_path = os.path.join(cfg['out_dir'], f"{cfg['save_prefix']}.txt")
    with open(txt_path, "w") as f:
        f.write("GPR MSE vs budget\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        for frac, mp in sorted(res['series'].items(), key=lambda kv: kv[0], reverse=True):
            f.write(f"Training fraction {frac}:\n")
            for N in sorted(mp.keys()):
                v = mp[N]
                sem_str = v.get('sem', None)
                f.write(f"  N={N:<7} MSE={v['mse']}  ±{sem_str} (SEM)  {v['note'] or ''}\n")
            f.write("\n")
    return csv_path, txt_path


def plot_curves(res: Dict, cfg: Dict) -> Tuple[str, str]:
    """Generate log-log and log-linear MSE curves with SEM error bars."""
    budgets_all = sorted({N for mp in res['series'].values() for N in mp.keys()})
    x = np.array(budgets_all, dtype=float)

    # log-log
    fig1, ax1 = plt.subplots(figsize=(12, 8))
    for frac, mp in sorted(res['series'].items(), key=lambda kv: kv[0], reverse=True):
        y = np.array([np.nan if mp[N]['mse'] is None else mp[N]['mse'] for N in budgets_all], dtype=float)
        e = np.array([0.0 if (mp[N].get('sem', None) is None or mp[N]['mse'] is None) else mp[N]['sem'] for N in budgets_all], dtype=float)
        ax1.errorbar(x, y, yerr=e, marker='o', capsize=5, linewidth=2, label=_tf_legend_label(frac))
    ax1.set_xlabel("Total shots"); ax1.set_ylabel("MSE ")
    ax1.set_xscale("log"); ax1.set_yscale("log"); ax1.grid(True, which='both', alpha=0.3); ax1.legend()
    _ensure_dir(cfg['out_dir'])
    p1 = os.path.join(cfg['out_dir'], f"{cfg['save_prefix']}_loglog.png")
    plt.tight_layout(); plt.savefig(p1, dpi=300, bbox_inches='tight'); plt.close(fig1)

    # log-linear
    fig2, ax2 = plt.subplots(figsize=(12, 8))
    for frac, mp in sorted(res['series'].items(), key=lambda kv: kv[0], reverse=True):
        y = np.array([np.nan if mp[N]['mse'] is None else mp[N]['mse'] for N in budgets_all], dtype=float)
        e = np.array([0.0 if (mp[N].get('sem', None) is None or mp[N]['mse'] is None) else mp[N]['sem'] for N in budgets_all], dtype=float)
        ax2.errorbar(x, y, yerr=e, marker='o', capsize=5, linewidth=2, label=_tf_legend_label(frac))
    ax2.set_xlabel("Total shots"); ax2.set_ylabel("MSE")
    ax2.set_xscale("log"); ax2.grid(True, which='both', alpha=0.3); ax2.legend()
    p2 = os.path.join(cfg['out_dir'], f"{cfg['save_prefix']}_loglinear.png")
    plt.tight_layout(); plt.savefig(p2, dpi=300, bbox_inches='tight'); plt.close(fig2)
    return p1, p2


def main(cfg=CONFIG):
    """Entry point: run grid, persist results, and create plots."""
    print("▶ GPR: MSE vs budget (multiple training fractions)")
    res = run_gpr_grid(cfg)
    csv_path, txt_path = save_csv_and_txt(res, cfg)
    p1, p2 = plot_curves(res, cfg)
    print(f"✅ CSV: {csv_path}\n✅ Report: {txt_path}\n✅ Figures: {p1}, {p2}")


if __name__ == "__main__":
    main()


