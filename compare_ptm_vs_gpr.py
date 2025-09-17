"""
Compare PTM (FDM) vs GPR on a single observable across time.

Notes for readers:
- Uses consistent simulation resolution for both methods (physics accuracy)
- Varies prediction time across [0,1] and overlays predictions against exact
- Shows GPR training points on the exact curve for interpretability
- Enables bootstrap for PTM uncertainty to improve error bars
"""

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
import os
os.environ["TQDM_DISABLE"] = "1"

from ptm_fdm import run_shot_constrained_ptm_learning as run_ptm
from gpr_shot import run_shot_constrained_gpr_learning as run_gpr

# -----------------------------
# CONFIG
# -----------------------------
CONFIG = dict(
    n_prim=3,
    n_env=3,
    time_interval=3.0,
    time_steps=200,           # Simulation resolution - how finely we compute quantum evolution
    fixed_time=1.0,

    # experiment budget
    total_shots=100_000,
    training_fraction=0.2,
    num_training_points=8,

    # observable
    target_pauli_string=['Z', 'Y', 'Z'],
                        # ['X', 'I', 'Z'],
                        # ['X', 'Z', 'X'],
                        # ['Z', 'Y', 'Z']


    # sweep
    num_pred_points=200,       # How many prediction points to evaluate

    # reproducibility
    ptm_rng_seed=42,

    # debugging
    infinite_shots=False,

)


CONFIG['save_path'] = f"ptm_vs_gpr_comparison_{CONFIG['target_pauli_string'][0]}{CONFIG['target_pauli_string'][1]}{CONFIG['target_pauli_string'][2]}_{CONFIG['training_fraction']}.png"


def main(cfg=CONFIG):
    """Run a side-by-side comparison across many prediction times and plot results."""
    # FIX 1: Don't overwrite time_steps - keep simulation resolution separate from prediction points
    simulation_steps = cfg['time_steps']  # 500 - for physics accuracy
    num_predictions = cfg['num_pred_points']  # 200 - how many predictions we want

    # FIX 2: Use linspace with endpoint=True to include t=1.0
    # Create prediction fractions that span the full interval [0, 1]
    tfrac_grid = np.linspace(0.0, 1.0, num_predictions, endpoint=True)

    # Storage
    t_pts = []
    exact_curve = None
    ptm_mu, ptm_sd = [], []
    gpr_mu, gpr_sd = [], []
    gpr_training_indices = None

    # FIX 3: Get exact curve once with proper time_steps
    print(f"Computing exact evolution at {simulation_steps} points...")
    warmup = run_ptm(
        n_prim=cfg['n_prim'],
        n_env=cfg['n_env'],
        time_interval=cfg['time_interval'],
        time_steps=simulation_steps,  # Use full resolution
        fixed_time=cfg['fixed_time'],
        total_shots=cfg['total_shots'],
        training_fraction=cfg['training_fraction'],
        prediction_target_time_fraction=0.5,
        bootstrap=0,
        infinite_shots=True,  # Use infinite shots for exact curve
        rng_seed=cfg['ptm_rng_seed'],
        target_pauli_string=cfg['target_pauli_string'],
    )
    times = warmup['times']
    exact_curve = warmup['exact_values']

    print(f"Making {num_predictions} predictions across the interval...")
    print(f"First prediction at t={tfrac_grid[0]:.3f}, last at t={tfrac_grid[-1]:.3f}")

    # Main prediction loop
    for i, frac in enumerate(tfrac_grid):
        # FIX 4: Use consistent simulation_steps for both methods

        # PTM prediction
        res_ptm = run_ptm(
            n_prim=cfg['n_prim'],
            n_env=cfg['n_env'],
            time_interval=cfg['time_interval'],
            time_steps=simulation_steps,  # FIX: Use full resolution, not num_pred_points
            fixed_time=cfg['fixed_time'],
            total_shots=cfg['total_shots'],
            training_fraction=cfg['training_fraction'],
            prediction_target_time_fraction=float(frac),
            bootstrap=100,  # FIX 5: Enable bootstrap for better uncertainty estimates
            infinite_shots=cfg['infinite_shots'],
            rng_seed=cfg['ptm_rng_seed'] + i if cfg['ptm_rng_seed'] else None,  # Vary seed
            target_pauli_string=cfg['target_pauli_string'],
        )

        # GPR prediction
        res_gpr = run_gpr(
            n_prim=cfg['n_prim'],
            n_env=cfg['n_env'],
            time_interval=cfg['time_interval'],
            time_steps=simulation_steps,  # FIX: Use full resolution
            fixed_time=cfg['fixed_time'],
            total_shots=cfg['total_shots'],
            num_training_points=cfg['num_training_points'],
            training_fraction=cfg['training_fraction'],
            target_pauli_string=cfg['target_pauli_string'],
            prediction_target_time_fraction=float(frac),
            infinite_shots=cfg['infinite_shots'],
        )

        # Store results
        pred_idx = int(frac * (simulation_steps - 1))  # FIX: Calculate index correctly
        t_pts.append(times[pred_idx])
        ptm_mu.append(res_ptm['prediction_mean'])
        ptm_sd.append(res_ptm['prediction_std'])
        gpr_mu.append(res_gpr['prediction_mean'])
        gpr_sd.append(res_gpr['prediction_uncertainty'])

        # Store GPR training indices (should be same each time)
        if gpr_training_indices is None:
            gpr_training_indices = res_gpr['training_indices']

        # Progress indicator
        if i % 20 == 0 or i == num_predictions - 1:
            print(f"  Completed {i+1}/{num_predictions} predictions")

    # Convert to arrays
    t_pts = np.array(t_pts)
    ptm_mu, ptm_sd = np.array(ptm_mu), np.array(ptm_sd)
    gpr_mu, gpr_sd = np.array(gpr_mu), np.array(gpr_sd)

    # -----------------------------
    # Plotting
    # -----------------------------
    fig, ax = plt.subplots(figsize=(14, 8))

    # Exact evolution
    ax.plot(times, exact_curve, 'k-', linewidth=2.5, label='Exact Evolution', zorder=1)

    # FIX 6: No need to sort if we used linspace properly
    # But let's verify times are monotonic
    assert np.all(np.diff(t_pts) >= 0), "Time points not monotonic!"

    # PTM predictions with uncertainty band
    ax.plot(t_pts, ptm_mu, 'C1-', linewidth=2.0, label='PTM', zorder=3)
    ax.fill_between(t_pts, ptm_mu - 3*ptm_sd, ptm_mu + 3*ptm_sd,
                     color='C1', alpha=0.2, zorder=2)

    # GPR predictions with uncertainty band
    ax.plot(t_pts, gpr_mu, 'C0-', linewidth=2.0, label='GPR', zorder=3)
    ax.fill_between(t_pts, gpr_mu - 3*gpr_sd, gpr_mu + 3*gpr_sd,
                     color='C0', alpha=0.2, zorder=2)

    # Show GPR training points
    if gpr_training_indices is not None and len(gpr_training_indices) > 0:
        ax.scatter(times[gpr_training_indices], exact_curve[gpr_training_indices],
                  s=100, c='C0', marker='o', edgecolors='k', linewidths=1.5,
                  label=f'GPR Training Points (K={len(gpr_training_indices)})', zorder=4)

    # Labels and formatting
    obs_str = ''.join(cfg['target_pauli_string'])
    ax.set_xlabel('Time', fontsize=18)
    ax.set_ylabel(f'⟨{obs_str}⟩', fontsize=18)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=16)

    plt.tight_layout()

    if cfg['save_path']:
        plt.savefig(cfg['save_path'], dpi=300, bbox_inches='tight')
        print(f"\nSaved figure to {cfg['save_path']}")

    plt.show()

    # FIX 7: Add performance summary
    print(f"\nPerformance Summary:")
    print(f"  PTM mean abs error: {np.mean(np.abs(ptm_mu - exact_curve[pred_indices])):.6f}")
    print(f"  GPR mean abs error: {np.mean(np.abs(gpr_mu - exact_curve[pred_indices])):.6f}")
    print(f"  PTM mean uncertainty: {np.mean(ptm_sd):.6f}")
    print(f"  GPR mean uncertainty: {np.mean(gpr_sd):.6f}")


if __name__ == "__main__":
    # FIX 8: Calculate correct prediction indices for error computation
    sim_steps = CONFIG['time_steps']
    pred_fracs = np.linspace(0, 1, CONFIG['num_pred_points'], endpoint=True)
    pred_indices = (pred_fracs * (sim_steps - 1)).astype(int)

    main(CONFIG)