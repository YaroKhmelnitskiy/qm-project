"""
Shot-constrained Pauli Transfer Matrix (PTM) learning using FDM training.

This script wires together:
- System setup and Ising dynamics (from quantum_utils)
- PTM column estimation (training) under a shot budget
- Pauli state tomography (prediction) under a shot budget
- Combination of estimates to predict an observable at a target time

Reading guide for first-time users:
- allocate_shot_budget: divides a fixed shot budget between training/prediction.
- estimate_ptm_column_with_shots: FDM-only routine to estimate b_j = Tr[C(P_j) O].
- perform_full_pauli_tomography_with_shots: estimates a_j = Tr[ρ P_j]/d.
- combine_ptm_and_tomography: produces ⟨O⟩ and uncertainty from a_j and b_j.
- run_shot_constrained_ptm_learning: end-to-end experiment driver.
"""

import numpy as np # type: ignore
import matplotlib.pyplot as plt  # type: ignore
from qutip import tensor, basis, qeye, sigmax, sigmay, sigmaz, Qobj  # type: ignore
import time
from typing import Dict, List, Tuple, Optional

# Unified quantum utilities (support package and script runs)
from .quantum_utils import (
    construct_hamiltonian_cached as construct_hamiltonian,
    apply_ising_channel_optimized as apply_ising_channel,
    evolve_primary_states_batch as evolve_primary_states,
    setup_system_parameters,
    simulate_quantum_measurement,
    generate_pauli_observable,
    generate_all_pauli_operators,
)


# ------------------------------------------------------------
# Deterministic computation caches (no RNG state impact)
# ------------------------------------------------------------
_exact_values_cache: Dict[Tuple[int, int, float, int, float, str, int], np.ndarray] = {}
_primary_evolution_cache: Dict[Tuple[int, float, int], List[Qobj]] = {}

def _build_channel_key(
    n_prim: int,
    n_env: int,
    time_interval: float,
    time_steps: int,
    fixed_time: float,
    n_trotter_steps: int,
) -> Tuple[object, ...]:
    """Create a deterministic key describing the channel configuration.

    Used to cache exact expectation curves across repeated runs.
    """
    return (
        int(n_prim),
        int(n_env),
        float(time_interval),
        int(time_steps),
        float(fixed_time),
        int(n_trotter_steps),
    )

def _get_exact_values_cached(
    key: Tuple[object, ...],
    time_steps: int,
    psi_prim_list: List[Qobj],
    observable: Qobj,
    apply_channel_fn,
) -> np.ndarray:
    """Return exact ⟨O⟩(t) by evolving ρ(t) through the channel and caching results."""
    if key in _exact_values_cache:
        return _exact_values_cache[key].copy()

    exact_values = np.zeros(time_steps)
    for t_idx, psi in enumerate(psi_prim_list):
        rho = psi.proj()
        out = apply_channel_fn(rho)
        exact_values[t_idx] = float(np.real((out * observable).tr()))

    _exact_values_cache[key] = exact_values.copy()
    return exact_values

def _get_primary_evolution_cached(
    n_prim: int,
    time_interval: float,
    time_steps: int,
    times: np.ndarray,
    H_prim_interaction: Qobj,
    H_prim_field: Qobj,
    psi_prim_initial: Qobj,
) -> List[Qobj]:
    """Return ψ(t) list for the primary system, caching by (n_prim, T, steps)."""
    evo_key = (int(n_prim), float(time_interval), int(time_steps))
    if evo_key in _primary_evolution_cache:
        return _primary_evolution_cache[evo_key]
    psi_prim_list = evolve_primary_states(times, H_prim_interaction, H_prim_field, psi_prim_initial)
    _primary_evolution_cache[evo_key] = psi_prim_list
    return psi_prim_list

# ------------------------------------------------------------
# Shot budgeting (mirrors gpr.py semantics)
# ------------------------------------------------------------
def allocate_shot_budget(total_shots: int, training_fraction: float = 0.7):
    """Divide a total shot budget between training and prediction phases.

    Special cases:
      - 0.0: infinite shots for TRAINING, total_shots for PREDICTION
      - 1.0: total_shots for TRAINING, INFINITE shots for PREDICTION
    """
    if training_fraction == 0.0:
        return float('inf'), total_shots, True, False
    elif training_fraction == 1.0:
        return total_shots, float('inf'), False, True
    else:
        training_shots = int(total_shots * training_fraction)
        prediction_shots = total_shots - training_shots
        return training_shots, prediction_shots, False, False

# ------------------------------------------------------------
# Pauli machinery
# ------------------------------------------------------------
_single_qubit_paulis = {
    'I': qeye(2),
    'X': sigmax(),
    'Y': sigmay(),
    'Z': sigmaz(),
}

def pauli_from_string(pauli_string: List[str]) -> Qobj:
    ops = [_single_qubit_paulis[p] for p in pauli_string]
    return tensor(ops)

# ------------------------------------------------------------
# PTM column estimation (training) — FDM only
# ------------------------------------------------------------
def estimate_ptm_column_with_shots(
    n_qubits: int,
    observable: Qobj,
    channel_fn,
    training_shots: float,
    rng: Optional[np.random.Generator] = None,
    verbose: bool = True,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, int]]:
    """FDM-only estimator of the PTM column b_j = Tr[C(P_j) O] (unnormalized).

    - training_shots == inf: exact b_j via linearity (no shot noise)
    - else: simulate ±1 outcomes with mean m_j = b_j/d, return d·(sample mean)
            and an analytic SD ≈ d·sqrt((1-m_j^2)/shots)
    """
    if rng is None:
        rng = np.random.default_rng()

    pauli_ops, pauli_strings = generate_all_pauli_operators(n_qubits)
    pauli_map: Dict[str, Qobj] = {''.join(s): P for P, s in zip(pauli_ops, pauli_strings)}
    identity_key = 'I' * n_qubits
    d = 2 ** n_qubits

    ptm_elements: Dict[str, float] = {}
    ptm_stds: Dict[str, float] = {}
    shots_alloc: Dict[str, int] = {}

    def exact_bj(P: Qobj) -> float:
        # Returns b_j = Tr[ C(P) * O ] (unnormalized; tomography provides 1/d factor)
        out = channel_fn(P)
        val = np.real((out * observable).tr())
        return float(val)

    if training_shots == float('inf'):
        for key, P in pauli_map.items():
            ptm_elements[key] = exact_bj(P)
            ptm_stds[key] = 0.0
            shots_alloc[key] = 0
        return ptm_elements, ptm_stds, shots_alloc

    non_id_indices = [i for i, s in enumerate(pauli_strings) if ''.join(s) != identity_key]
    M = len(non_id_indices)
    base = int(training_shots // M)
    rem = int(training_shots % M)
    if base == 0:
        base = 1
    per_index_shots = np.array([base] * M, dtype=int)
    per_index_shots[:rem] += 1

    for local_idx, shots_for_j in zip(non_id_indices, per_index_shots):
        key = ''.join(pauli_strings[local_idx])
        P = pauli_ops[local_idx]

        true_b = exact_bj(P)                   # in [-d, d]
        m = float(np.clip(true_b / d, -1.0, 1.0))
        p = 0.5 * (1.0 + m)

        if shots_for_j > 0:
            successes = rng.binomial(shots_for_j, p)
            avg_pm1 = 2.0 * successes / shots_for_j - 1.0
            est = d * avg_pm1
            std = d * np.sqrt(max(0.0, (1.0 - m * m) / shots_for_j))
        else:
            est = true_b
            std = 0.0

        ptm_elements[key] = float(est)
        ptm_stds[key] = float(std)
        shots_alloc[key] = int(shots_for_j)

    # Identity via exact linearity
    ptm_elements[identity_key] = exact_bj(pauli_map[identity_key])
    ptm_stds[identity_key] = 0.0
    shots_alloc[identity_key] = 0

    return ptm_elements, ptm_stds, shots_alloc

# ------------------------------------------------------------
# State tomography (prediction)
# ------------------------------------------------------------
def perform_full_pauli_tomography_with_shots(
    rho: Qobj,
    n_qubits: int,
    prediction_shots: float,
    rng: Optional[np.random.Generator] = None,
):
    """Estimate a_j = Tr(ρ P_j)/d via Pauli tomography.

    - prediction_shots == inf: exact coefficients, zero uncertainty
    - else: simulate ±1 outcomes per P_j and scale by 1/d
    """
    if rng is None:
        rng = np.random.default_rng()

    pauli_ops, pauli_strings = generate_all_pauli_operators(n_qubits)
    identity_key = ''.join(['I'] * n_qubits)
    d = 2 ** n_qubits

    a_map: Dict[str, float] = {}
    a_std_map: Dict[str, float] = {}
    a_shots: Dict[str, int] = {}

    # Identity
    a_map[identity_key] = 1.0 / d
    a_std_map[identity_key] = 0.0
    a_shots[identity_key] = 0

    if prediction_shots == float('inf'):
        for P, s in zip(pauli_ops, pauli_strings):
            key = ''.join(s)
            if key == identity_key:
                continue
            mu = float(np.real((rho * P).tr()))  # exact in [-1,1]
            a_map[key] = mu / d
            a_std_map[key] = 0.0
            a_shots[key] = 0
        # sanity: no shots counted
        assert all(v == 0 for v in a_shots.values())
        return a_map, a_std_map, a_shots

    non_id_indices = [i for i, s in enumerate(pauli_strings) if ''.join(s) != identity_key]
    M = len(non_id_indices)
    base = int(prediction_shots // M)
    rem = int(prediction_shots % M)
    if base == 0:
        base = 1
    per_index_shots = np.array([base] * M, dtype=int)
    per_index_shots[:rem] += 1

    for local_idx, shots_for_j in zip(non_id_indices, per_index_shots):
        P = pauli_ops[local_idx]
        key = ''.join(pauli_strings[local_idx])
        mu = float(np.real((rho * P).tr()))  # mean of ±1

        if shots_for_j > 0:
            avg = simulate_quantum_measurement(mu, shots_for_j)  # average in [-1,1]
            std = np.sqrt(max(0.0, (1.0 - mu * mu) / shots_for_j))
        else:
            avg = mu
            std = 0.0

        a_map[key] = avg / d
        a_std_map[key] = std / d
        a_shots[key] = int(shots_for_j)

    return a_map, a_std_map, a_shots

# ------------------------------------------------------------
# Combine estimates into a prediction + uncertainty
# ------------------------------------------------------------
def combine_ptm_and_tomography(
    ptm_elements: Dict[str, float],
    ptm_stds: Dict[str, float],
    a_map: Dict[str, float],
    a_std_map: Dict[str, float],
    n_qubits: int,
    bootstrap: int = 0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float]:
    """Predict ⟨O⟩ = ∑_j a_j b_j and propagate uncertainty.

    - If bootstrap>0: sample from N(a_j, σ_a_j) and N(b_j, σ_b_j) and aggregate
    - Else: use analytic variance from independent errors
    """
    if rng is None:
        rng = np.random.default_rng()

    keys = sorted(set(ptm_elements.keys()) | set(a_map.keys()))

    pred_mean = 0.0
    for k in keys:
        pred_mean += a_map.get(k, 0.0) * ptm_elements.get(k, 0.0)

    if bootstrap and bootstrap > 0:
        samples = np.empty(bootstrap, dtype=float)
        for b_idx in range(bootstrap):
            total = 0.0
            for k in keys:
                a_mu = a_map.get(k, 0.0)
                a_sd = a_std_map.get(k, 0.0)
                b_mu = ptm_elements.get(k, 0.0)
                b_sd = ptm_stds.get(k, 0.0)

                a_samp = rng.normal(a_mu, a_sd) if a_sd > 0 else a_mu
                b_samp = rng.normal(b_mu, b_sd) if b_sd > 0 else b_mu
                total += a_samp * b_samp
            samples[b_idx] = total
        return float(np.mean(samples)), float(np.std(samples, ddof=1))

    var = 0.0
    for k in keys:
        a = a_map.get(k, 0.0)
        b = ptm_elements.get(k, 0.0)
        sa = a_std_map.get(k, 0.0)
        sb = ptm_stds.get(k, 0.0)
        var += (sa * b) ** 2 + (sb * a) ** 2

    return pred_mean, float(np.sqrt(max(0.0, var)))

# ------------------------------------------------------------
# End-to-end experiment (FDM training only)
# ------------------------------------------------------------
def run_shot_constrained_ptm_learning(
    n_prim: int = 3,
    n_env: int = 3,
    time_interval: float = 10.0,
    time_steps: int = 100,
    fixed_time: float = 8.0,
    total_shots: int = 10_000,
    training_fraction: float = 0.7,
    prediction_target_time_fraction: float = 0.5,
    bootstrap: int = 0,
    infinite_shots: bool = False,
    rng_seed: Optional[int] = 42,
    target_pauli_string: Optional[List[str]] = None,
) -> Dict[str, object]:
    """End-to-end driver to learn a PTM column and predict an observable at time t_p.

    Steps:
      1) Build system, Hamiltonians, and evolve ψ(t)
      2) Allocate shots between training (PTM) and prediction (tomo)
      3) Estimate b_j via channel on Pauli basis (FDM); estimate a_j via tomography
      4) Combine estimates to predict ⟨O⟩(t_p) with uncertainty
    """
    rng = np.random.default_rng(rng_seed)

    # 1) Setup system & states
    n, times, psi_prim_initial, psi_env = setup_system_parameters(n_prim, n_env, time_interval, time_steps)

    # 2) Hamiltonians and evolution
    H_prim_interaction, H_prim_field = construct_hamiltonian(n_prim, J=2, h=1, rng_seed=17)
    H_full_interaction, H_full_field = construct_hamiltonian(n, J=3, h=0.5, rng_seed=63)

    psi_prim_list = _get_primary_evolution_cached(
        n_prim=n_prim,
        time_interval=time_interval,
        time_steps=time_steps,
        times=times,
        H_prim_interaction=H_prim_interaction,
        H_prim_field=H_prim_field,
        psi_prim_initial=psi_prim_initial,
    )

    # 3) Observable
    if target_pauli_string is None:
        base_paulis = ['X', 'Y', 'Z', 'X', 'Y', 'Z']
        target_pauli_string = base_paulis[:n_prim]
    observable = generate_pauli_observable(n_prim, target_pauli_string)

    # 4) Shot allocation
    if infinite_shots:
        training_shots = prediction_shots = float('inf')
        use_inf_train = use_inf_pred = True
    else:
        training_shots, prediction_shots, use_inf_train, use_inf_pred = allocate_shot_budget(total_shots, training_fraction)
        if training_fraction == 1.0:
            assert not use_inf_train and use_inf_pred
            assert training_shots == total_shots and prediction_shots == float('inf')
        if training_fraction == 0.0:
            assert use_inf_train and not use_inf_pred
            assert training_shots == float('inf') and prediction_shots == total_shots

    # 5) Channel function
    def apply_channel(op: Qobj) -> Qobj:
        return apply_ising_channel(op, H_full_interaction, H_full_field, psi_env, fixed_time, n_trotter_steps=10, n_prim=n_prim)

    # 6) Training (FDM)
    t0 = time.time()
    effective_training_shots = float('inf') if use_inf_train else training_shots
    channel_key = _build_channel_key(n_prim, n_env, time_interval, time_steps, fixed_time, 10)
    observable_str = ''.join(target_pauli_string)

    training_cache_key = (
        channel_key,
        observable_str,
        effective_training_shots,
        rng_seed,
    )

    try:
        _ptm_training_cache
    except NameError:
        _ptm_training_cache = {}

    if training_cache_key in _ptm_training_cache:
        ptm_elements, ptm_stds, ptm_shots_alloc = _ptm_training_cache[training_cache_key]
    else:
        ptm_elements, ptm_stds, ptm_shots_alloc = estimate_ptm_column_with_shots(
            n_qubits=n_prim,
            observable=observable,
            channel_fn=apply_channel,
            training_shots=effective_training_shots,
            rng=rng,
            verbose=True,
        )
        _ptm_training_cache[training_cache_key] = (ptm_elements, ptm_stds, ptm_shots_alloc)
    t_train = time.time() - t0

    # 7) Prediction state
    prediction_idx = int(prediction_target_time_fraction * len(times))
    prediction_idx = min(max(prediction_idx, 0), len(times) - 1)
    rho_pred = psi_prim_list[prediction_idx].proj()

    # 8) Tomography on ρ(t_p)
    t1 = time.time()
    a_map, a_std_map, a_shots_alloc = perform_full_pauli_tomography_with_shots(
        rho=rho_pred,
        n_qubits=n_prim,
        prediction_shots=float('inf') if use_inf_pred else prediction_shots,
        rng=rng,
    )
    t_pred = time.time() - t1

    # Optional sanity of shot sums
    if not use_inf_train:
        assert sum(ptm_shots_alloc.values()) == training_shots, \
            f"PTM shot mismatch: {sum(ptm_shots_alloc.values())} vs {training_shots}"
    if not use_inf_pred:
        assert sum(a_shots_alloc.values()) == prediction_shots, \
            f"Tomo shot mismatch: {sum(a_shots_alloc.values())} vs {prediction_shots}"

    # 9) Combine
    pred_mean, pred_std = combine_ptm_and_tomography(
        ptm_elements=ptm_elements,
        ptm_stds=ptm_stds,
        a_map=a_map,
        a_std_map=a_std_map,
        n_qubits=n_prim,
        bootstrap=bootstrap,
        rng=rng,
    )

    # 10) Exact curve
    exact_values = _get_exact_values_cached(
        key=(channel_key + (observable_str, 10)),
        time_steps=len(times),
        psi_prim_list=psi_prim_list,
        observable=observable,
        apply_channel_fn=apply_channel,
    )
    pred_error = abs(pred_mean - exact_values[prediction_idx])

    # 11) Pack results
    results: Dict[str, object] = {
        'times': times,
        'exact_values': exact_values,
        'prediction_idx': prediction_idx,
        'prediction_mean': pred_mean,
        'prediction_std': pred_std,
        'prediction_error': pred_error,
        'observable': ''.join(target_pauli_string),
        'ptm_elements': ptm_elements,
        'ptm_stds': ptm_stds,
        'ptm_shots_alloc': ptm_shots_alloc,
        'a_map': a_map,
        'a_std_map': a_std_map,
        'a_shots_alloc': a_shots_alloc,
        'resources': {
            'training_shots': training_shots,
            'prediction_shots': prediction_shots,
            'training_time_s': t_train,
            'prediction_time_s': t_pred,
            'method': 'fdm',  # constant tag for compatibility
            'bootstrap': bootstrap,
            'infinite_training': use_inf_train,
            'infinite_prediction': use_inf_pred,
        },
        'parameters': {
            'n_prim': n_prim,
            'n_env': n_env,
            'time_interval': time_interval,
            'time_steps': time_steps,
            'fixed_time': fixed_time,
        }
    }
    return results

# ------------------------------------------------------------
# Plotting
# ------------------------------------------------------------
def plot_shot_constrained_ptm_results(results: Dict[str, object], filename: Optional[str] = None):
    """Visualize the exact trajectory and the PTM-based prediction at t_p (±3σ)."""
    times = results['times']
    exact_values = results['exact_values']
    idx = results['prediction_idx']
    mu = results['prediction_mean']
    sd = results['prediction_std']
    obs = results['observable']

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.plot(times, exact_values, label='Exact Evolution', linewidth=2.0)
    ax.axvline(times[idx], linestyle='--', alpha=0.7, label='Prediction Time')
    ax.errorbar([times[idx]], [mu], yerr=[3 * sd], fmt='o', capsize=6,
                label=f'PTM Prediction: {mu:.4f} ± {3*sd:.4f} (3σ)')

    ax.set_xlabel('Time')
    ax.set_ylabel(f'⟨{obs}⟩')
    ax.set_title('Shot-Constrained PTM Prediction (FDM training)')
    ax.grid(True, alpha=0.3)
    ax.legend()

    r = results['resources']
    text = (f"Training shots: {'∞' if r['infinite_training'] else r['training_shots']}\n"
            f"Prediction shots: {'∞' if r['infinite_prediction'] else r['prediction_shots']}\n"
            f"Training time: {r['training_time_s']:.2f}s | Prediction time: {r['prediction_time_s']:.2f}s\n"
            f"Method: FDM | Bootstrap: {r['bootstrap']}")
    ax.text(0.02, 0.02, text, transform=ax.transAxes,
            bbox=dict(facecolor='white', alpha=0.8))

    if filename:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
    return fig

# ------------------------------------------------------------
# Example usage
# ------------------------------------------------------------
if __name__ == "__main__":
    common = dict(
        n_prim=3,
        n_env=3,
        time_interval=3.0,
        time_steps=500,
        fixed_time=8.0,
        total_shots=500,
        bootstrap=500,   # set 0 to disable
        rng_seed=123,
        infinite_shots=True,
    )

    # 1) Infinite training shots, finite prediction shots
    res_inf_train = run_shot_constrained_ptm_learning(
        **common,
        training_fraction=0.0  # ∞ training, finite prediction
    )
    plot_shot_constrained_ptm_results(res_inf_train, filename="ptm_inf_training.png")

    # 2) Finite training shots, infinite prediction shots
    res_inf_pred = run_shot_constrained_ptm_learning(
        **common,
        training_fraction=1.0  # finite training, ∞ prediction
    )
    plot_shot_constrained_ptm_results(res_inf_pred, filename="ptm_inf_prediction.png")

    # 3) Normal division (baseline)
    res_normal = run_shot_constrained_ptm_learning(
        **common,
        training_fraction=0.8  # 80% training, 20% prediction
    )
    plot_shot_constrained_ptm_results(res_normal, filename="ptm_normal.png")
