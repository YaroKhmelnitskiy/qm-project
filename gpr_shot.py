"""
Shot-constrained Gaussian Process Regression (GPR) baseline.

This script models a realistic experimental workflow for GPR under finite shot
budgets:
- Training phase: measure an observable at selected times with limited shots
- Covariance estimation: build a kernel matrix via swap tests with limited shots
- Prediction: perform GPR using noisy training data and a noisy covariance

It is intended for ablation/benchmark comparisons against the PTM approach
implemented in ptm_fdm.py. All heavy quantum primitives (Hamiltonians, channel,
state evolution, and observables) are imported from quantum_utils.py.
"""

import numpy as np # type: ignore
import matplotlib.pyplot as plt # type: ignore
from tqdm import tqdm # type: ignore
from qutip import tensor, basis, sigmaz, sigmax, sigmay, qeye # type: ignore


from quantum_utils import (
    setup_system_parameters, simulate_quantum_measurement,
    generate_pauli_observable, calculate_errors,
    construct_hamiltonian_cached as construct_hamiltonian,
    apply_ising_channel_optimized as apply_ising_channel,
    evolve_primary_states_batch as evolve_primary_states,
)


def allocate_shot_budget(total_shots, training_fraction=0.7):
    """
    Divide total shot budget between training and prediction phases.

    Special cases for ablation studies:
    - training_fraction = 0.0: Infinite shots for training, all total_shots for prediction
    - training_fraction = 1.0: Infinite shots for prediction, all total_shots for training
    - 0 < training_fraction < 1: Normal division between training and prediction

    Args:
        total_shots: Total experimental budget (N_tot in the paper)
        training_fraction: Fraction of shots for training
                          - 0.0: infinite training shots, total_shots for prediction
                          - 1.0: infinite prediction shots, total_shots for training
                          - else: normal division

    Returns:
        tuple: (training_shots, prediction_shots, use_infinite_training, use_infinite_prediction)
    """
    if training_fraction == 0.0:
        # Infinite shots for training, all budget for prediction
        return float('inf'), total_shots, True, False
    elif training_fraction == 1.0:
        # Infinite shots for prediction, all budget for training
        return total_shots, float('inf'), False, True
    else:
        # Normal division
        training_shots = int(total_shots * training_fraction)
        prediction_shots = total_shots - training_shots
        return training_shots, prediction_shots, False, False


def simulate_swap_test_measurement(state_i, state_j, n_shots, rng=None, infinite_shots=False):
    """
    Simulate swap test protocol to measure overlap ⟨ψᵢ|ψⱼ⟩ with shot noise.

    The swap test is the standard experimental protocol for measuring state overlaps.
    It gives a success probability of (1 + |⟨ψᵢ|ψⱼ⟩|²)/2, from which we can extract
    the overlap. This is the realistic way GPR would measure covariance matrix entries.

    Theoretical foundation:
    - True overlap: |⟨ψᵢ|ψⱼ⟩|²
    - Swap test success probability: p = (1 + overlap)/2
    - From n_shots measurements, estimate overlap with O(1/√n_shots) precision

    Args:
        state_i, state_j: Quantum states to compare
        n_shots: Number of swap test measurements (ignored if infinite_shots=True)
        rng: Random number generator for reproducibility
        infinite_shots: If True, return exact overlap without shot noise

    Returns:
        float: estimated_overlap
    """
    # Calculate true overlap for simulation
    true_overlap = np.abs(state_i.overlap(state_j))**2

    if infinite_shots:
        # Return exact overlap without shot noise
        return true_overlap

    # Original finite shot simulation
    if rng is None:
        rng = np.random.default_rng()

    # Swap test success probability
    prob_success = (1 + true_overlap) / 2
    prob_success = np.clip(prob_success, 0, 1)  # Ensure valid probability

    # Simulate n_shots swap test measurements
    # Each measurement gives success (1) or failure (0)
    measurements = rng.choice([0, 1], size=n_shots, p=[1-prob_success, prob_success])

    # Extract overlap estimate from success rate
    success_rate = np.mean(measurements)
    estimated_overlap = 2 * success_rate - 1

    return estimated_overlap


def estimate_covariance_matrix_with_shots(state_list, n_qubits, prediction_shots, infinite_shots=False):
    """
    Estimate covariance matrix entries using swap tests with finite shot budget.

    This is the core experimental bottleneck for GPR that Section 5 analyzes.
    We need to estimate (K+1)²/2-(K+1)/2 matrix entries, and each estimate
    gets worse as we spread our prediction shots thinner.

    The kernel formula from the paper is:
    K_ij = (d/(d²-1)) * (Tr[ρᵢρⱼ] - 1/d)

    where d = 4^n_qubits and Tr[ρᵢρⱼ] = |⟨ψᵢ|ψⱼ⟩|² for pure states.

    Args:
        state_list: List of quantum states
        n_qubits: Number of qubits in primary system
        prediction_shots: Total shots available for covariance estimation (ignored if infinite_shots=True)
        infinite_shots: If True, compute exact covariance matrix without shot noise

    Returns:
        tuple: (covariance_matrix, shots_per_entry)
    """
    K = len(state_list)
    d = 4 ** n_qubits

    if infinite_shots:

        covariance_matrix = np.zeros((K, K))

        for i in range(K):
            for j in range(i, K):
                if i == j:
                    overlap = 1.0
                else:
                    overlap = np.abs(state_list[i].overlap(state_list[j]))**2

                # Convert overlap to kernel value using paper's formula
                kernel_value = d / (d**2 - 1) * (overlap - 1/d)

                covariance_matrix[i, j] = kernel_value
                covariance_matrix[j, i] = kernel_value

        return covariance_matrix, float('inf')  # Infinite shots per entry

    # Calculate number of unique matrix entries we need to estimate
    # Upper triangular matrix: K(K+1)/2 total entries
    num_entries = K * (K + 1) // 2

    # Distribute prediction shots among all entries we need to estimate
    shots_per_entry = prediction_shots // num_entries
    remaining_shots = prediction_shots % num_entries

    # Initialize matrix
    covariance_matrix = np.zeros((K, K))

    # Track shot allocation for validation
    shots_used = 0

    # Estimate each unique matrix entry
    for i in range(K):
        for j in range(i, K):  # Upper triangular iteration

            # Give some entries one extra shot if we have remainder
            shots_for_this_entry = shots_per_entry
            if shots_used < remaining_shots:
                shots_for_this_entry += 1
            shots_used += 1

            if i == j:
                # Diagonal entries: overlap with self is always 1
                overlap_estimate = 1.0
            else:
                # Off-diagonal: measure with swap test
                overlap_estimate = simulate_swap_test_measurement(
                    state_list[i], state_list[j], shots_for_this_entry, infinite_shots=infinite_shots
                )

            # Convert overlap to kernel value using paper's formula
            kernel_value = d / (d**2 - 1) * (overlap_estimate - 1/d)

            # Fill symmetric matrix
            covariance_matrix[i, j] = kernel_value
            covariance_matrix[j, i] = kernel_value

    return covariance_matrix, shots_per_entry


def collect_training_data_with_shots(state_list, observable, channel_function,
                                    training_shots, num_training_points, infinite_shots=False):
    """
    Collect GPR training data with realistic shot noise in the training phase.

    This implements the training phase scaling O(√(K/N_T)) mentioned in Section 5.
    We measure the observable at K training points, giving each measurement
    only N_T/K shots and introducing noise that grows with the number of training points.

    Args:
        state_list: List of all quantum states over time
        observable: Target observable to measure
        channel_function: Function that applies quantum channel
        training_shots: Total shots available for training phase (ignored if infinite_shots=True)
        num_training_points: Number of training points to use (K)
        infinite_shots: If True, use exact expectation values without shot noise

    Returns:
        tuple: (training_indices, training_values, training_uncertainties, shots_per_point)
    """
    total_states = len(state_list)

    # Select training points evenly distributed across time
    training_indices = np.linspace(0, total_states - 1, num_training_points, dtype=int)
    training_indices = np.unique(training_indices)  # Remove duplicates
    K = len(training_indices)

    if infinite_shots:
        # Use exact values without any shot noise

        training_values = np.zeros(K)
        training_uncertainties = np.zeros(K)  # Zero uncertainty

        for idx, state_idx in enumerate(training_indices):
            # Convert state to density matrix and apply channel
            rho = state_list[state_idx].proj()
            channel_output = channel_function(rho)

            # Calculate exact expectation value (no shot noise)
            exact_value = np.real((channel_output * observable).tr())

            training_values[idx] = exact_value
            training_uncertainties[idx] = 0.0  # No uncertainty

        return training_indices, training_values, training_uncertainties, float('inf')

    # Distribute training shots among K training points
    shots_per_point = training_shots // K
    remaining_shots = training_shots % K


    training_values = np.zeros(K)
    training_uncertainties = np.zeros(K)

    for idx, state_idx in enumerate(training_indices):

        # Give some points one extra shot if we have remainder
        shots_for_this_point = shots_per_point
        if idx < remaining_shots:
            shots_for_this_point += 1

        # Convert state to density matrix and apply channel
        rho = state_list[state_idx].proj()
        channel_output = channel_function(rho)

        # Calculate exact expectation value
        exact_value = np.real((channel_output * observable).tr())

        # Simulate measurement with shot noise
        measured_value = simulate_quantum_measurement(exact_value, shots_for_this_point)

        # Estimate uncertainty from shot noise
        # For Pauli measurements: variance = (1 - ⟨O⟩²)/n_shots
        clamped_exact = np.clip(exact_value, -1.0, 1.0)
        theoretical_uncertainty = np.sqrt((1 - clamped_exact**2) / shots_for_this_point)

        training_values[idx] = measured_value
        training_uncertainties[idx] = theoretical_uncertainty

    return training_indices, training_values, training_uncertainties, shots_per_point


def perform_shot_constrained_gpr_prediction(training_indices, training_values, training_uncertainties,
                                          covariance_matrix, state_list, prediction_target_idx):
    """
    Perform GPR prediction using shot-noise affected training data and covariance matrix.

    This combines the noisy training data with the noisy covariance estimates to make
    predictions. Both sources of noise contribute to the final prediction uncertainty,
    demonstrating why GPR can become unfavorable when shot budgets are limited.

    The GPR prediction formula is:
    μ_prediction = μ_prior + K_test_train @ K_train_train^(-1) @ (y_train - μ_train)

    Args:
        training_indices: Indices of training points
        training_values: Measured values at training points
        training_uncertainties: Uncertainties in training measurements
        covariance_matrix: Estimated covariance matrix with shot noise (now K×K, not full size)
        state_list: Full list of quantum states
        prediction_target_idx: Index of state we want to predict

    Returns:
        tuple: (prediction_mean, prediction_uncertainty, numerics)
    """
    K = len(training_indices)

    # FIX: Since covariance_matrix now contains only training states (K×K),
    # we use sequential indices instead of original time indices
    sequential_indices = np.arange(K)  # [0, 1, 2, ..., K-1]

    # Extract relevant blocks of covariance matrix
    # K_train_train: covariance between training points
    K_train_train = covariance_matrix[np.ix_(sequential_indices, sequential_indices)]

    # Add measurement noise to training covariance (diagonal regularization)
    K_train_train_noisy = K_train_train.copy()
    np.fill_diagonal(K_train_train_noisy,
                    np.diag(K_train_train_noisy) + training_uncertainties**2)

    # K_test_train: covariance between prediction point and training points
    # Since we only have training×training covariance, we need to compute this exactly
    K_test_train = np.zeros(K)

    # Calculate exact covariance between prediction point and each training point
    pred_state = state_list[prediction_target_idx]
    n_qubits = int(np.log2(pred_state.shape[0]))
    d_kernel = 4 ** n_qubits

    for i, train_idx in enumerate(training_indices):
        overlap = np.abs(pred_state.overlap(state_list[train_idx]))**2
        K_test_train[i] = d_kernel / (d_kernel**2 - 1) * (overlap - 1/d_kernel)

    # Diagnostics container
    numerics: dict = {
        'cond_before_reg': None,
        'cond_after_reg': None,
        'min_eig': None,
        'max_eig': None,
        'neg_eigs': None,
        'reg_strength': 0.0,
        'eigvals': None,
        'fallback_used': False,
    }

    # GPR prediction with ultra-robust numerical handling

    # First check for basic matrix validity
    if np.any(np.isnan(K_train_train_noisy)) or np.any(np.isinf(K_train_train_noisy)):
        print("Error: Covariance matrix contains NaN/Inf values")
        prediction_mean = np.mean(training_values)
        prediction_uncertainty = np.std(training_values) / np.sqrt(K)
        return prediction_mean, prediction_uncertainty

    # Try to compute condition number, but handle SVD failure
    try:
        cond_num = np.linalg.cond(K_train_train_noisy)
        numerics['cond_before_reg'] = float(cond_num)

        if cond_num > 1e12:
            print(f"Warning: Matrix is ill-conditioned, adding regularization")
            # Add regularization to improve conditioning
            reg_strength = np.trace(K_train_train_noisy) / K * 0.01
            K_train_train_noisy += reg_strength * np.eye(K)
            numerics['reg_strength'] = float(reg_strength)

    except np.linalg.LinAlgError:
        print("Error: Cannot compute condition number (SVD failed)")
        print("Adding heavy regularization as precaution")
        # SVD failed, so matrix is extremely ill-conditioned
        # Add significant regularization
        reg_strength = np.trace(K_train_train_noisy) / K * 0.1  # 10% regularization
        K_train_train_noisy += reg_strength * np.eye(K)
        numerics['reg_strength'] = float(reg_strength)

    # Eigen diagnostics
    try:
        eigvals = np.linalg.eigvalsh(K_train_train_noisy)
        numerics['eigvals'] = eigvals.tolist()
        numerics['min_eig'] = float(np.min(eigvals))
        numerics['max_eig'] = float(np.max(eigvals))
        numerics['neg_eigs'] = int(np.sum(eigvals < 0))
    except np.linalg.LinAlgError:
        pass

    try:
        # Use pseudoinverse for numerical stability
        K_inv = np.linalg.pinv(K_train_train_noisy, rcond=1e-8)
        try:
            numerics['cond_after_reg'] = float(np.linalg.cond(K_train_train_noisy))
        except np.linalg.LinAlgError:
            numerics['cond_after_reg'] = None

        # Check if inversion produced valid results
        if np.any(np.isnan(K_inv)) or np.any(np.isinf(K_inv)):
            raise np.linalg.LinAlgError("Matrix inversion produced NaN/Inf values")

        alpha = K_inv @ training_values
        prediction_mean = K_test_train @ alpha

        # Check prediction for NaN
        if np.isnan(prediction_mean) or np.isinf(prediction_mean):
            raise ValueError("Prediction mean is NaN/Inf")

        # Prediction uncertainty using correct GPR formula
        K_test_test = 1 / (d_kernel + 1)
        prediction_variance = np.max([0, K_test_test - K_test_train @ K_inv @ K_test_train])

        # Check uncertainty for NaN
        if np.isnan(prediction_variance) or prediction_variance < 0:
            print("Warning: Invalid prediction variance, using fallback")
            prediction_uncertainty = np.std(training_values) / np.sqrt(K)
        else:
            prediction_uncertainty = np.sqrt(prediction_variance)

    except (np.linalg.LinAlgError, ValueError) as e:
        print(f"GPR prediction failed: {e}")
        print(f"Using fallback: training data average")
        numerics['fallback_used'] = True

        # Fallback to simple statistics
        prediction_mean = np.mean(training_values)
        prediction_uncertainty = np.std(training_values) / np.sqrt(K)

        print(f"Fallback prediction: {prediction_mean:.6f} ± {prediction_uncertainty:.6f}")

    return prediction_mean, prediction_uncertainty, numerics


def run_shot_constrained_gpr_learning(
    n_prim=3,
    n_env=3,
    time_interval=10.0,
    time_steps=100,
    fixed_time=8.0,
    total_shots=10000,
    num_training_points=10,
    training_fraction=0.7,
    target_pauli_string=None,
    prediction_target_time_fraction=0.5,
    infinite_shots=False,
):
    """
    Run complete shot-constrained GPR learning experiment following Section 5.

    This function implements the full experimental protocol that Section 5 analyzes:
    1. Allocate shot budget between training and prediction
    2. Collect training data with shot noise (scales as O(√(K/N_T)))
    3. Estimate covariance matrix with shot noise (precision O(K/√(N_P)))
    4. Make prediction combining both noise sources

    Args:
        n_prim: Number of qubits in primary system
        n_env: Number of qubits in environment
        time_interval: Total evolution time
        time_steps: Number of time points to consider
        fixed_time: Channel evolution time
        total_shots: Total experimental shot budget (ignored if infinite_shots=True)
        num_training_points: Number of training points (K)
        training_fraction: Fraction of shots for training phase
                          - 0.0: infinite training shots, all total_shots for prediction
                          - 1.0: infinite prediction shots, all total_shots for training
                          - 0<x<1: normal division between training and prediction
        target_pauli_string: Observable to measure (e.g., ['Y', 'Z', 'X'])
        prediction_target_time_fraction: When to make prediction (0.5 = middle)
        infinite_shots: If True, simulate infinite shots (no noise) for validation

    Returns:
        dict: Complete results including errors, uncertainties, and resource usage
    """
    rng = np.random.default_rng(42)

    # 1. Setup quantum system
    n, times, psi_prim_initial, psi_env = setup_system_parameters(
        n_prim, n_env, time_interval, time_steps
    )

    # 2. Construct Hamiltonians and evolve states
    H_prim_interaction, H_prim_field = construct_hamiltonian(n_prim, J=2, h=1, rng_seed=17)
    H_full_interaction, H_full_field = construct_hamiltonian(n, J=3, h=0.5, rng_seed=63)

    psi_prim_list = evolve_primary_states(times, H_prim_interaction, H_prim_field, psi_prim_initial)

    # 3. Define observable
    if target_pauli_string is None:
        # Create a default Pauli string that extends to any system size
        base_paulis = ['X', 'Y', 'Z', 'X', 'Y', 'Z']  # Extended list
        target_pauli_string = base_paulis[:n_prim]
    observable = generate_pauli_observable(n_prim, target_pauli_string)

    # 4. Allocate shot budget (skip for infinite shots)
    if not infinite_shots:
        training_shots, prediction_shots, use_infinite_training, use_infinite_prediction = allocate_shot_budget(total_shots, training_fraction)
    else:
        training_shots = prediction_shots = float('inf')
        use_infinite_training = use_infinite_prediction = True
        print(": INFINITE training, INFINITE prediction")


    # 5. Define channel function
    def apply_channel(state):
        return apply_ising_channel(
            state, H_full_interaction, H_full_field, psi_env,
            fixed_time, n_trotter_steps=10, n_prim=n_prim
        )

    # 6. Collect training data with shot constraints
    # Use infinite training shots if requested (training_fraction = 0.0) or global infinite_shots
    use_infinite_for_training = infinite_shots or (not infinite_shots and use_infinite_training)
    training_indices, training_values, training_uncertainties, shots_per_training = \
        collect_training_data_with_shots(
            psi_prim_list, observable, apply_channel,
            training_shots, num_training_points, use_infinite_for_training
        )

    # 7. Estimate covariance matrix with shot constraints
    # Use infinite prediction shots if requested (training_fraction = 1.0) or global infinite_shots
    use_infinite_for_prediction = infinite_shots or (not infinite_shots and use_infinite_prediction)
    training_states = [psi_prim_list[i] for i in training_indices]
    covariance_matrix, shots_per_cov_entry = \
        estimate_covariance_matrix_with_shots(
            training_states, n_prim, prediction_shots, use_infinite_for_prediction
        )

    # 8. Calculate exact values for comparison
    exact_values = np.zeros(len(times))
    for t_idx, psi in enumerate(psi_prim_list):
        rho = psi.proj()
        channel_output = apply_channel(rho)
        exact_values[t_idx] = np.real((channel_output * observable).tr())

    # 9. Make prediction at target time
    prediction_target_idx = int(prediction_target_time_fraction * len(times))
    prediction_target_idx = max(0, min(prediction_target_idx, len(times) - 1))
    prediction_mean, prediction_uncertainty, numerics = perform_shot_constrained_gpr_prediction(
        training_indices, training_values, training_uncertainties,
        covariance_matrix, psi_prim_list, prediction_target_idx
    )

    # 10. Calculate errors and analyze results
    training_errors = calculate_errors(training_values, exact_values[training_indices])
    prediction_error = abs(prediction_mean - exact_values[prediction_target_idx])

    # 11. Compile comprehensive results
    results = {
        # Fundamental data
        'times': times,
        'exact_values': exact_values,
        'training_indices': training_indices,
        'training_values': training_values,
        'training_uncertainties': training_uncertainties,
        'prediction_target_idx': prediction_target_idx,
        'prediction_mean': prediction_mean,
        'prediction_uncertainty': prediction_uncertainty,
        'numerics': numerics,

        # Matrices and intermediate results
        'covariance_matrix': covariance_matrix,

        # Error analysis
        'training_errors': training_errors,
        'prediction_error': prediction_error,

        # Experimental parameters
        'parameters': {
            'n_prim': n_prim,
            'target_observable': ''.join(target_pauli_string),
        }
    }

    return results

def plot_shot_constrained_gpr_results(results, filename=None):
    """Visualize exact evolution, training points (±3σ), and the GPR prediction at t_p.

    Args:
        results: Dict returned by run_shot_constrained_gpr_learning
        filename: Optional path to save the figure
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    # Extract data
    times = results['times']
    exact_values = results['exact_values']
    training_indices = results['training_indices']
    training_values = results['training_values']
    training_uncertainties = results['training_uncertainties']
    prediction_idx = results['prediction_target_idx']
    prediction_mean = results['prediction_mean']
    prediction_uncertainty = results['prediction_uncertainty']
    params = results['parameters']

    print(f"Training indices \n: {results['covariance_matrix']}")

    # Main plot: Exact evolution
    ax.plot(times, exact_values, 'k-', label='Exact Evolution', linewidth=2.5)

    # Training data with 3σ error bars (99.7% confidence)
    ax.errorbar(times[training_indices], training_values,
                yerr=3 * training_uncertainties, fmt='ro',
                label=f'Training Data ({len(training_indices)} points)',
                markersize=8, capsize=4, alpha=0.8)

    print(f"Prediction:  {prediction_mean}, {prediction_uncertainty}")

    # GPR prediction with 3σ error bars (99.7% confidence)
    ax.errorbar([times[prediction_idx]], [prediction_mean],
                yerr=[3 * prediction_uncertainty], fmt='bs',
                label=f'GPR Prediction: {prediction_mean:.4f} ± {3 * prediction_uncertainty:.4f} (3σ)',
                markersize=12, capsize=8, capthick=2)

    # Vertical line at prediction time
    ax.axvline(times[prediction_idx], color='blue', linestyle='--', alpha=0.7, linewidth=2)

    # Enhanced styling
    ax.set_xlabel('Time', fontsize=14)
    ax.set_ylabel(f'⟨{params["target_observable"]}⟩', fontsize=14)
    ax.set_title(f'GPR Quantum Channel Learning: {params["n_prim"]}-Qubit System', fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.4)
    ax.tick_params(axis='both', which='major', labelsize=12)

    # Add legend for the lines only
    ax.legend(['Exact Evolution', f'Training Data ({len(training_indices)} points)', 'GPR Prediction'],
              loc='upper right', fontsize=12, frameon=True, fancybox=True, shadow=True)

    plt.tight_layout()

    plt.savefig(filename, dpi=300, bbox_inches='tight')

    return fig

if __name__ == "__main__":
    # Common parameters for all runs
    common_params = {
        'n_prim': 3,
        'n_env': 3,
        'time_interval': 3.0,
        'time_steps': 500,
        'fixed_time': 8.0,
        'num_training_points': 20,
        'total_shots': 10_000,
        'infinite_shots': False
    }

    # Test 1: Infinite training shots, finite prediction shots
    # results_perfect_training = run_shot_constrained_gpr_learning(
    #     **common_params,
    #     training_fraction=0.0  # Special case: infinite training shots
    # )

    # Test 2: Finite training shots, infinite prediction shots
    results_perfect_prediction = run_shot_constrained_gpr_learning(
        **common_params,
        training_fraction=1.0  # Special case: infinite prediction shots
    )

    # Test 3: Normal division (baseline)
    results_normal = run_shot_constrained_gpr_learning(
        **common_params,
        training_fraction=0.8  # Normal division
    )


    # plot_shot_constrained_gpr_results(results_perfect_training, filename="gpr_infinite_training.png")
    plot_shot_constrained_gpr_results(results_perfect_prediction, filename="gpr_infinite_prediction.png")
    plot_shot_constrained_gpr_results(results_normal, filename="gpr_normal.png")
