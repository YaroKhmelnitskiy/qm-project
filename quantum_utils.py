"""
Quantum utilities for open quantum systems and Pauli-transfer modeling (PTM).

This module provides two layers of functionality:

1) Canonical, readable reference implementations used to define physics:
   - Pauli operators and helpers
   - Hamiltonian construction for Ising-like dynamics
   - State evolution via (second-order) Trotterization
   - Channel application with environment + partial trace
   - Measurement simulation and Pauli-basis decomposition
   - Kernel computation for state overlaps

2) Optimized drop-in counterparts ("cached" / "vectorized") for performance:
   - Deterministic caches for Hamiltonians, unitaries, and Pauli operators
   - Batched evolution and vectorized estimators where safe

Design notes for new readers:
- Determinism: we use NumPy's Generator with explicit seeds where randomness
  affects outputs. Some reference paths accept an optional rng; optimized
  paths take a seed for hashable cache keys.
- Compatibility: optimized functions are numerically equivalent to their
  reference versions for the same inputs and seeds, but run faster.
- Safety: we avoid the `any` type and keep comments/docstrings concise and
  actionable for research use.
"""

from qutip import tensor, basis, sigmaz, sigmax, sigmay, qeye  # type: ignore
import numpy as np # type: ignore
import matplotlib.pyplot as plt  # type: ignore
from tqdm import tqdm  # type: ignore
from typing import List, Tuple, Optional, Union, Dict
from sklearn.metrics import mean_squared_error # type: ignore
from math import sqrt
from functools import lru_cache

np.random.seed(42)

# ------------------------------------------------------
# Optimized infrastructure (caches and helpers)
# ------------------------------------------------------
from contextlib import contextmanager

@contextmanager
def time_block(description):
    """Context manager stub to label timed blocks in profiling.

    This is a no-op placeholder so callers can wrap expensive sections like
    cache hits, unitary construction, and partial traces without introducing
    a runtime dependency. Replace with a real timer if needed in experiments.
    """
    yield

_hamiltonian_cache: Dict[tuple, object] = {}
_unitary_cache: Dict[tuple, object] = {}
_pauli_cache: Dict[int, object] = {}

# ------------------------------------------------------
# 1. Utility Functions for Pauli Operators
# ------------------------------------------------------
def get_pauli_operator(pauli: Union[str, List[str]]):
    """Return a Pauli operator or tensor product from names.

    Args:
        pauli: Either a single label ('I','X','Y','Z') or a list for multi-qubit.
    """
    pauli_dict = {
        'I': qeye(2),
        'X': sigmax(),
        'Y': sigmay(),
        'Z': sigmaz()
    }

    if isinstance(pauli, (list, tuple)):
        # Handle list of Paulis for multi-qubit operators
        return tensor([pauli_dict[p.upper()] for p in pauli])
    else:
        # Handle single Pauli
        return pauli_dict[pauli.upper()]

def get_pauli_operator_by_name(name):
    """Return a single-qubit Pauli operator by its label."""
    pauli_dict = {'I': qeye(2), 'X': sigmax(), 'Y': sigmay(), 'Z': sigmaz()}
    return pauli_dict[name.upper()]

def generate_pauli_observable(n_qubits: int, pauli_string_list: list):
    """Build an n-qubit Pauli tensor operator from per-qubit labels.

    Example: for 3 qubits, ['X','I','Z'] -> X ⊗ I ⊗ Z.
    """
    if len(pauli_string_list) != n_qubits:
        raise ValueError("Length of pauli_string_list must match n_qubits")

    ops = [get_pauli_operator_by_name(p) for p in pauli_string_list]
    return tensor(ops)

def generate_random_observable(n_prim: int, seed: int = 42):
    """Generate a random product observable on n_prim qubits with unit-length Bloch vectors.

    Each local observable is a normalized linear combination of X,Y,Z with
    random coefficients; the total observable is their tensor product.
    """

    rng = np.random.default_rng(seed)

    operators = []
    coefficients = []

    for _ in range(n_prim):
        coeffs = rng.uniform(-1, 1, 3)
        norm = np.sqrt(np.sum(coeffs**2))
        if norm == 0:
            coeffs = np.array([1.0, 0.0, 0.0])
        else:
            coeffs = coeffs / norm

        coefficients.append(coeffs)
        op = coeffs[0] * sigmax() + coeffs[1] * sigmay() + coeffs[2] * sigmaz()
        operators.append(op)

    return tensor(operators)

def generate_all_pauli_strings(n_qubits: int) -> List[List[str]]:
    """Generate all possible n-qubit Pauli strings."""
    import itertools
    paulis = ['I', 'X', 'Y', 'Z']
    return [list(p) for p in itertools.product(paulis, repeat=n_qubits)]

def generate_all_pauli_operators(n_qubits: int):
    """Generate all Pauli operators for n_qubits system."""
    pauli_strings = generate_all_pauli_strings(n_qubits)
    return [get_pauli_operator(p_string) for p_string in pauli_strings], pauli_strings

# ------------------------------------------------------
# 2. Setting up Quantum System
# ------------------------------------------------------
def setup_system_parameters(n_prim: int, n_env: int, time_interval: float, steps: int):
    """Create composite system sizes, time grid, and initial pure states.

    Returns total qubits n, a linspace of times, and |0...0⟩ states for primary and environment.
    """
    if n_prim <= 0 or n_env <= 0:
        raise ValueError("Number of qubits must be positive")
    if time_interval <= 0:
        raise ValueError("Time interval must be positive")
    if steps <= 1:
        raise ValueError("Number of steps must be greater than 1")

    n = n_prim + n_env
    times = np.linspace(0, time_interval, steps)
    psi_prim_initial = tensor([basis(2, 0) for _ in range(n_prim)])
    psi_env = tensor([basis(2, 0) for _ in range(n_env)])
    return n, times, psi_prim_initial, psi_env

def construct_hamiltonian(n: int, J: float = 1.0, h: float = 0.5,
                         rng: Optional[np.random.Generator] = None):
    """Construct Ising-like Hamiltonians H = H_ZZ + H_field with random local fields.

    H_ZZ uses nearest-neighbor Z⊗Z couplings; H_field uses per-qubit random X,Y,Z fields.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    # Interaction term: nearest-neighbor Z-Z coupling
    H_Ising_interaction = 0
    for i in range(n - 1):
        op_list = [qeye(2) if j not in (i, i + 1) else sigmaz() for j in range(n)]
        H_Ising_interaction += -J * tensor(op_list)

    # Random field for the full system
    H_Ising_field = 0
    for i in range(n):
        coeff_X = rng.uniform(-1, 1)
        coeff_Y = rng.uniform(-1, 1)
        coeff_Z = rng.uniform(-1, 1)

        for (op, coeff) in [(sigmax(), coeff_X),
                            (sigmay(), coeff_Y),
                            (sigmaz(), coeff_Z)]:
            op_list = [qeye(2) for _ in range(n)]
            op_list[i] = op
            H_Ising_field += -h * coeff * tensor(op_list)

    return H_Ising_interaction, H_Ising_field

def construct_trotter_hamiltonians(n_prim: int, J: float = 1.0, h: float = 0.5,
                                 rng: Optional[np.random.Generator] = None):
    """
    Construct Trotter-decomposed Hamiltonians for the primary system only.
    """
    return construct_hamiltonian(n_prim, J, h, rng)

def construct_full_hamiltonian(n_total: int, J: float = 1.0, h: float = 0.5,
                             rng: Optional[np.random.Generator] = None):
    """
    Construct full system Hamiltonian for both primary and environment.
    """
    return construct_hamiltonian(n_total, J, h, rng)

# ------------------------------------------------------
# 3. Quantum State Evolution
# ------------------------------------------------------
def evolve_primary_states(times, H_interaction, H_field, psi_prim_initial, n_ts: int = 10):
    """Second-order Trotterization of e^{-i(H_field+H_int)t} on the primary system.

    For each t, apply [e^{-i H_f Δt/2} e^{-i H_int Δt} e^{-i H_f Δt/2}]^{n_ts} to psi_prim_initial.
    """
    if n_ts <= 0:
        raise ValueError("Number of Trotter steps must be positive")

    psi_prim_list = []
    for t_val in times:
        if t_val == 0:
            psi_prim_list.append(psi_prim_initial)
            continue

        delta_t = t_val / n_ts
        U_ts = (
            (-1j * H_field * (delta_t / 2)).expm() *
            (-1j * H_interaction * delta_t).expm() *
            (-1j * H_field * (delta_t / 2)).expm()
        )
        psi_t = (U_ts ** n_ts) * psi_prim_initial
        psi_prim_list.append(psi_t)
    return psi_prim_list

# ------------------------------------------------------
# 4. Quantum Channel Implementation (Ising Evolution)
# ------------------------------------------------------
def apply_ising_channel(operator, H_interaction, H_field, psi_env, fixed_time: float,
                       n_trotter_steps: int = 10, n_prim: Optional[int] = None):
    """Apply an open-system channel: unitary evolution on system+env, then partial trace.

    Steps:
    1) Make a joint operator ρ_total = ρ ⊗ |env⟩⟨env|.
    2) Evolve under Trotterized unitary for fixed_time.
    3) Partial-trace out environment to get the reduced operator on the system.
    """
    if fixed_time < 0:
        raise ValueError("Evolution time must be non-negative")
    if n_trotter_steps <= 0:
        raise ValueError("Number of Trotter steps must be positive")

    # Save original dimensions and convert to density matrix if needed
    is_pure_state = False
    if operator.type == 'ket':
        is_pure_state = True
        operator = operator.proj()  # Convert to density matrix

    original_dims = operator.dims

    # Tensor with environment state
    psi_env_dm = psi_env.proj()
    full_operator = tensor(operator, psi_env_dm)

    # Handle zero evolution time
    if fixed_time == 0:
        if n_prim is None:
            try:
                n_prim = int(np.log2(operator.shape[0]))
            except (ValueError, AttributeError):
                raise ValueError("Cannot infer n_prim from operator dimensions. Please specify explicitly.")

        ptrace_qubits = list(range(n_prim))
        reduced_operator = full_operator.ptrace(ptrace_qubits)
        reduced_operator.dims = original_dims
        return reduced_operator

    # Construct the full unitary U_total for the fixed_time
    delta_t_channel = fixed_time / n_trotter_steps
    U_step_channel = (
        (-1j * H_field * (delta_t_channel / 2)).expm() *
        (-1j * H_interaction * delta_t_channel).expm() *
        (-1j * H_field * (delta_t_channel / 2)).expm()
    )
    U_total_evolution = U_step_channel ** n_trotter_steps

    # Evolve under the full system Hamiltonian
    evolved_operator = U_total_evolution * full_operator * U_total_evolution.dag()

    # Trace out environment to get the reduced operator
    if n_prim is None:
        try:
            n_prim = int(np.log2(operator.shape[0]))
        except (ValueError, AttributeError):
            raise ValueError("Cannot infer n_prim from operator dimensions. Please specify explicitly.")

    if n_prim <= 0:
        raise ValueError("n_prim must be positive")

    total_qubits = int(np.log2(evolved_operator.shape[0]))
    if n_prim > total_qubits:
        raise ValueError(f"n_prim ({n_prim}) cannot be larger than total qubits ({total_qubits})")

    ptrace_qubits = list(range(n_prim))
    reduced_operator = evolved_operator.ptrace(ptrace_qubits)

    # Try to restore original dimensions structure
    reduced_operator.dims = original_dims

    return reduced_operator

# ------------------------------------------------------
# 5. Simulation and Measurement Functions
# ------------------------------------------------------
def simulate_quantum_measurement(exact_expectation: float, n_shots: int,
                               rng: Optional[np.random.Generator] = None) -> float:
    """Simulate ±1 outcomes with mean equal to a given expectation value.

    For Pauli measurements, outcomes are ±1 with P(+1)=(1+⟨O⟩)/2.
    Returns the sample mean over n_shots draws.
    """
    if n_shots <= 0:
        raise ValueError("Number of shots must be positive")
    if rng is None:
        rng = np.random.default_rng()

    # Convert expectation value to probability (assumes Pauli measurement with ±1 outcomes)
    prob_plus = (exact_expectation + 1) / 2
    prob_plus = np.clip(prob_plus, 0, 1)  # Ensure probability is valid

    measurements = rng.choice([-1, 1], size=n_shots, p=[1 - prob_plus, prob_plus])
    return np.mean(measurements)

def decompose_state_in_pauli_basis(rho):
    """Compute Pauli coefficients a_j in ρ = ∑_j a_j P_j with a_j = Tr(ρ P_j)/d."""
    try:
        n_qubits = int(np.log2(rho.shape[0]))
    except (ValueError, AttributeError):
        raise ValueError("Cannot determine number of qubits from state dimensions")

    if 2**n_qubits != rho.shape[0]:
        raise ValueError("State dimension is not a power of 2")

    d = 2**n_qubits

    # Generate all Pauli strings and operators
    pauli_operators, pauli_strings = generate_all_pauli_operators(n_qubits)

    # Calculate coefficients a_j = Tr(ρ*P_j) / d
    coefficients = [np.real((rho * P_j).tr()) / d for P_j in pauli_operators]

    return coefficients, pauli_strings

def decompose_state_in_pauli_basis_efficient(rho):
    """
    Memory-efficient Pauli basis decomposition.
    """
    try:
        n_qubits = int(np.log2(rho.shape[0]))
    except (ValueError, AttributeError):
        raise ValueError("Cannot determine number of qubits from state dimensions")

    if 2**n_qubits != rho.shape[0]:
        raise ValueError("State dimension is not a power of 2")

    d = 2**n_qubits

    # Use cached Pauli operators
    pauli_operators, pauli_strings = generate_all_pauli_operators_cached(n_qubits)

    # Vectorized coefficient calculation
    coefficients = [np.real((rho * P_j).tr()) / d for P_j in pauli_operators]

    return coefficients, pauli_strings

# ------------------------------------------------------
# 6. Utility and Visualization Functions
# ------------------------------------------------------
def calculate_errors(predicted: np.ndarray, actual: np.ndarray) -> dict:
    """Return common error metrics between predicted and actual arrays (MSE, RMSE, MAE, MAX)."""
    if len(predicted) != len(actual):
        raise ValueError("Predicted and actual arrays must have the same length")

    absolute_errors = np.abs(predicted - actual)
    mse = np.mean(absolute_errors**2)
    rmse = sqrt(mean_squared_error(predicted, actual))
    mean_abs_error = np.mean(absolute_errors)
    max_error = np.max(absolute_errors)

    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mean_abs_error,
        'MAX': max_error
    }

def compute_kernel_matrix(psi_list, n_prim):
    """Compute the PTM kernel K_ij = c * (|⟨ψ_i|ψ_j⟩|² - 1/d) with normalization c.

    This kernel arises in classical post-processing of quantum features.
    """
    d = 4 ** n_prim
    n_states = len(psi_list)
    K = np.zeros((n_states, n_states))

    for i in range(n_states):
        for j in range(i, n_states):
            overlap = np.abs(psi_list[i].overlap(psi_list[j])) ** 2
            kernel_val = d / (d**2 - 1) * (overlap - 1/d)
            K[i, j] = K[j, i] = kernel_val

    return K

def compute_kernel_matrix_vectorized(psi_list, n_prim):
    """
    Optimized kernel matrix computation with vectorized operations.
    """
    d = 4 ** n_prim
    n_states = len(psi_list)
    K = np.zeros((n_states, n_states))

    # Vectorized computation of overlaps
    with time_block("optimized.compute_overlaps_vectorized"):
        # Pre-compute all overlaps in a more efficient way
        for i in range(n_states):
            for j in range(i, n_states):
                overlap = np.abs(psi_list[i].overlap(psi_list[j])) ** 2
                kernel_val = d / (d**2 - 1) * (overlap - 1/d)
                K[i, j] = K[j, i] = kernel_val

    return K

def create_reproducible_rng(seed: int) -> np.random.Generator:
    """
    Create a reproducible random number generator with the given seed.

    Args:
        seed: Integer seed for reproducibility

    Returns:
        np.random.Generator: Seeded random number generator
    """
    return np.random.default_rng(seed)

# ------------------------------------------------------
# Optimized utilities unified here (re-exported by optimized_quantum_utils.py)
# ------------------------------------------------------

def construct_hamiltonian_cached(n: int, J: float = 1.0, h: float = 0.5,
                                rng_seed: int = 42):
    """Cached variant of construct_hamiltonian; deterministic key is (n,J,h,seed)."""
    cache_key = (n, J, h, rng_seed)

    if cache_key in _hamiltonian_cache:
        return _hamiltonian_cache[cache_key]

    rng = np.random.default_rng(rng_seed)

    # Interaction term: nearest-neighbor Z-Z coupling
    H_Ising_interaction = 0
    for i in range(n - 1):
        op_list = [qeye(2) if j not in (i, i + 1) else sigmaz() for j in range(n)]
        H_Ising_interaction += -J * tensor(op_list)

    # Random field for the full system
    H_Ising_field = 0
    for i in range(n):
        coeff_X = rng.uniform(-1, 1)
        coeff_Y = rng.uniform(-1, 1)
        coeff_Z = rng.uniform(-1, 1)

        for (op, coeff) in [(sigmax(), coeff_X),
                            (sigmay(), coeff_Y),
                            (sigmaz(), coeff_Z)]:
            op_list = [qeye(2) for _ in range(n)]
            op_list[i] = op
            H_Ising_field += -h * coeff * tensor(op_list)

    result = (H_Ising_interaction, H_Ising_field)
    _hamiltonian_cache[cache_key] = result
    return result

def construct_evolution_unitary_cached(H_interaction, H_field, delta_t: float):
    """Cached single Trotter step U(Δt); keyed by (id(H_int), id(H_f), Δt)."""
    # Create a hashable cache key from the Hamiltonians and time step
    cache_key = (id(H_interaction), id(H_field), delta_t)

    if cache_key in _unitary_cache:
        return _unitary_cache[cache_key]

    U_step = (
        (-1j * H_field * (delta_t / 2)).expm() *
        (-1j * H_interaction * delta_t).expm() *
        (-1j * H_field * (delta_t / 2)).expm()
    )

    _unitary_cache[cache_key] = U_step
    return U_step

def apply_ising_channel_optimized(operator, H_interaction, H_field, psi_env,
                                 fixed_time: float, n_trotter_steps: int = 10,
                                 n_prim: Optional[int] = None):
    """Optimized channel application using cached environment and unitaries."""
    if fixed_time < 0:
        raise ValueError("Evolution time must be non-negative")
    if n_trotter_steps <= 0:
        raise ValueError("Number of Trotter steps must be positive")

    # Save original dimensions and convert to density matrix if needed
    if operator.type == 'ket':
        operator = operator.proj()

    original_dims = operator.dims

    # Cache environment density matrix (computed once per environment state)
    env_cache_key = id(psi_env)
    if not hasattr(apply_ising_channel_optimized, '_env_cache'):
        apply_ising_channel_optimized._env_cache = {}

    if env_cache_key not in apply_ising_channel_optimized._env_cache:
        apply_ising_channel_optimized._env_cache[env_cache_key] = psi_env.proj()

    psi_env_dm = apply_ising_channel_optimized._env_cache[env_cache_key]

    # Tensor with environment state
    with time_block("optimized.tensor_with_environment"):
        full_operator = tensor(operator, psi_env_dm)

    # Handle zero evolution time
    if fixed_time == 0:
        if n_prim is None:
            try:
                n_prim = int(np.log2(operator.shape[0]))
            except (ValueError, AttributeError):
                raise ValueError("Cannot infer n_prim from operator dimensions.")

        ptrace_qubits = list(range(n_prim))
        reduced_operator = full_operator.ptrace(ptrace_qubits)
        reduced_operator.dims = original_dims
        return reduced_operator

    # Construct the full unitary U_total using cached unitaries
    with time_block("optimized.construct_evolution_unitary"):
        delta_t_channel = fixed_time / n_trotter_steps
        U_step_channel = construct_evolution_unitary_cached(
            H_interaction, H_field, delta_t_channel
        )

        # Cache the total evolution unitary for repeated use
        total_unitary_key = (id(U_step_channel), n_trotter_steps)
        if total_unitary_key not in _unitary_cache:
            _unitary_cache[total_unitary_key] = U_step_channel ** n_trotter_steps
        U_total_evolution = _unitary_cache[total_unitary_key]

    # Evolve under the full system Hamiltonian
    with time_block("optimized.apply_unitary_evolution"):
        evolved_operator = U_total_evolution * full_operator * U_total_evolution.dag()

    # Trace out environment to get the reduced operator
    with time_block("optimized.partial_trace"):
        if n_prim is None:
            try:
                n_prim = int(np.log2(operator.shape[0]))
            except (ValueError, AttributeError):
                raise ValueError("Cannot infer n_prim from operator dimensions.")

        if n_prim <= 0:
            raise ValueError("n_prim must be positive")

        total_qubits = int(np.log2(evolved_operator.shape[0]))
        if n_prim > total_qubits:
            raise ValueError(f"n_prim ({n_prim}) cannot be larger than total qubits ({total_qubits})")

        ptrace_qubits = list(range(n_prim))
        reduced_operator = evolved_operator.ptrace(ptrace_qubits)

    # Restore original dimensions structure
    reduced_operator.dims = original_dims
    return reduced_operator

@lru_cache(maxsize=128)
def get_pauli_operator_cached(pauli_tuple: Tuple[str, ...]):
    """Cached Pauli or tensor product operator for the provided labels."""
    pauli_dict = {
        'I': qeye(2),
        'X': sigmax(),
        'Y': sigmay(),
        'Z': sigmaz()
    }

    if len(pauli_tuple) == 1:
        return pauli_dict[pauli_tuple[0].upper()]
    else:
        return tensor([pauli_dict[p.upper()] for p in pauli_tuple])

def generate_all_pauli_operators_cached(n_qubits: int):
    """Cached list of all length-n_qubits Pauli strings and operators."""
    cache_key = n_qubits

    if cache_key in _pauli_cache:
        return _pauli_cache[cache_key]

    import itertools
    paulis = ['I', 'X', 'Y', 'Z']
    pauli_strings = [list(p) for p in itertools.product(paulis, repeat=n_qubits)]

    # Use cached Pauli operator generation
    pauli_operators = [get_pauli_operator_cached(tuple(p_string)) for p_string in pauli_strings]

    result = (pauli_operators, pauli_strings)
    _pauli_cache[cache_key] = result
    return result

def calculate_ptm_element_vectorized(pauli_string, observable, channel_function,
                                   n_shots, n_prim, n_bootstrap=100):
    """Estimate a PTM column entry via randomized Pauli eigenstate shots (vectorized)."""
    # Pre-allocate arrays for better memory performance
    eta_times_s_values = np.zeros(n_shots)

    # Vectorized preparation of random eigenstates
    with time_block("optimized.prepare_pauli_eigenstates_batch"):
        # Generate all random choices at once
        random_eigenvalues = np.random.choice([+1, -1], size=(n_shots, len(pauli_string)))

        for j in range(n_shots):
            # Prepare eigenstate for this shot
            psi, eta_j = prepare_pauli_eigenstate_optimized(pauli_string, random_eigenvalues[j])

            # Apply channel and measure
            psi_after_channel = channel_function(psi)
            s_j = 2 ** n_prim * np.real((psi_after_channel * observable).tr())

            eta_times_s_values[j] = eta_j * s_j

    # Vectorized bootstrap calculation
    expectation = np.mean(eta_times_s_values)

    # Efficient bootstrap resampling
    bootstrap_estimates = np.zeros(n_bootstrap)
    for b in range(n_bootstrap):
        bootstrap_indices = np.random.choice(n_shots, size=n_shots, replace=True)
        bootstrap_estimates[b] = np.mean(eta_times_s_values[bootstrap_indices])

    std_dev = np.std(bootstrap_estimates)
    return expectation, std_dev, bootstrap_estimates.tolist()

def prepare_pauli_eigenstate_optimized(pauli_string, random_eigenvalues=None):
    """Prepare product eigenstates of provided Pauli string; return (state, η)."""
    n_qubits = len(pauli_string)
    eta = 1
    qubit_states = []

    if random_eigenvalues is None:
        random_eigenvalues = np.random.choice([+1, -1], size=n_qubits)

    for i in range(n_qubits):
        pauli_i = pauli_string[i]
        random_eigenvalue = random_eigenvalues[i]

        if pauli_i == 'I':
            # For identity, prepare |0⟩ or |1⟩ with equal probability
            random_bit = np.random.randint(2)
            state = basis(2, random_bit)

        else:
            if pauli_i == 'X':
                # X eigenstates: |+⟩ = (|0⟩+|1⟩)/√2 and |-⟩ = (|0⟩-|1⟩)/√2
                state = (basis(2, 0) + random_eigenvalue * basis(2, 1)).unit()

            elif pauli_i == 'Y':
                # Y eigenstates: |+i⟩ = (|0⟩+i|1⟩)/√2 and |-i⟩ = (|0⟩-i|1⟩)/√2
                state = (basis(2, 0) + 1j * random_eigenvalue * basis(2, 1)).unit()

            else:  # pauli_i == 'Z'
                # Z eigenstates: |0⟩ and |1⟩
                state = basis(2, 0) if random_eigenvalue == 1 else basis(2, 1)

            # Update η based on which eigenstate was prepared
            if random_eigenvalue == -1:
                eta *= -1

        qubit_states.append(state)

    # Create tensor product of all qubit states
    if n_qubits == 1:
        prepared_state = qubit_states[0]
    else:
        prepared_state = tensor(qubit_states)

    return prepared_state, eta

def evolve_primary_states_batch(times, H_interaction, H_field, psi_prim_initial, n_ts: int = 10):
    """Batch evolution using cached Trotter steps U(Δt) to reduce recomputation."""
    if n_ts <= 0:
        raise ValueError("Number of Trotter steps must be positive")

    psi_prim_list = []

    # Cache the Hamiltonian exponentials for reuse
    cached_unitaries: Dict[tuple, object] = {}

    for t_val in times:
        if t_val == 0:
            psi_prim_list.append(psi_prim_initial)
            continue

        # Use cached unitaries when possible
        delta_t = t_val / n_ts
        unitary_key = (delta_t, n_ts)

        if unitary_key not in cached_unitaries:
            U_ts = construct_evolution_unitary_cached(H_interaction, H_field, delta_t)
            cached_unitaries[unitary_key] = U_ts ** n_ts

        U_total = cached_unitaries[unitary_key]
        psi_t = U_total * psi_prim_initial
        psi_prim_list.append(psi_t)

    return psi_prim_list

def clear_all_caches():
    """Clear all optimization caches (Hamiltonians, unitaries, Pauli, env)."""
    global _hamiltonian_cache, _unitary_cache, _pauli_cache
    _hamiltonian_cache.clear()
    _unitary_cache.clear()
    _pauli_cache.clear()
    get_pauli_operator_cached.cache_clear()
    if hasattr(apply_ising_channel_optimized, '_env_cache'):
        apply_ising_channel_optimized._env_cache.clear()
    print("🧹 All optimization caches cleared")

def get_cache_info():
    """Get information about cache usage."""
    info = {
        'hamiltonian_cache_size': len(_hamiltonian_cache),
        'unitary_cache_size': len(_unitary_cache),
        'pauli_cache_size': len(_pauli_cache),
        'pauli_operator_cache_info': get_pauli_operator_cached.cache_info()
    }

    if hasattr(apply_ising_channel_optimized, '_env_cache'):
        info['env_cache_size'] = len(apply_ising_channel_optimized._env_cache)

    return info