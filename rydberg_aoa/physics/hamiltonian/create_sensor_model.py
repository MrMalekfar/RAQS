"""
Create the QuTiP Hamiltonian and collapse operators for the 4-level sensor.

Implements the 4-level cascade system |1⟩→|2⟩→|3⟩→|4⟩ in the rotating wave
approximation (RWA) with ℏ = 1. The system represents a Rydberg electromagnetically
induced transparency (EIT) sensor with:
  - Probe field coupling |1⟩↔|2⟩ at Rabi frequency Ω_p
  - Coupling field coupling |2⟩↔|3⟩ at Rabi frequency Ω_c
  - RF/LO field coupling |3⟩↔|4⟩ at Rabi frequency Ω_rf

Reference: Bussey et al. (2024), "Numerical model of N-level cascade systems"
"""

import numpy as np  # RF conjugation and rate validation
import qutip as qt  # probe observable in the ordered basis

from .resolved_operators import resolved_hamiltonian, resolved_collapse_ops
from ..lindblad.create_transit_reset_collapse_ops import create_transit_reset_collapse_ops
from ...arc.prepared_decay import PreparedRadiativeGraph
from ...config.laboratory import _integer, _real
from ...exceptions import PhysicsConfigurationError


def create_sensor_model(
    omega_p: float,        # Ω_p — Probe Rabi frequency [rad/μs]
    omega_c: float,        # Ω_c — Coupling Rabi frequency [rad/μs]
    omega_rf_lo: float,    # Ω_rf — RF/LO Rabi frequency [rad/μs]
    delta_p: float,        # Δ_p = ω_probe - ω_21 — Probe detuning [rad/μs]
    delta_c: float,        # Δ_c = ω_coupling - ω_32 — Coupling detuning [rad/μs]
    delta_rf: float,       # Δ_rf = ω_rf - ω_43 — RF detuning [rad/μs]
    gammas: list[float] | PreparedRadiativeGraph | None,
    dephasing_rates_list: list[float],  # [γ_deph2, γ_deph3, γ_deph4] — Dephasing rates [1/μs]
    transit_rate_per_us: float = 0.0,   # Effective Markovian transit rate Γ_t [1/μs]
    rf_orientation=None,   # RF-DIR-001B/001C: RFTransitionOrientation | None — energy direction of the |3>↔|4> RF edge: spontaneous-emission jump (001B) + sign of Delta_rf in the state-4 rotating-frame diagonal (001C); None → historical build (bit-identical)
    *,
    population_jumps: tuple | None = None,
    rf_detuning_sign: float | None = None,
) -> tuple:
    """
    Creates the QuTiP Hamiltonian and collapse operators for the 4-level sensor.

    Constructs H = H_detuning + H_int in the rotating frame (ℏ = 1) following
    Bussey et al. (2024). Collapse operators include spontaneous emission jumps
    and pure dephasing (linewidth and collisions), with transit as a separate reset.

    Parameters
    ----------
    omega_p : float
        Ω_p — Probe Rabi frequency for |1⟩↔|2⟩ transition [rad/μs].
        Ω_p = μ_21 · E_probe / ℏ, where μ_21 is the dipole matrix element.
    omega_c : float
        Ω_c — Coupling Rabi frequency for |2⟩↔|3⟩ transition [rad/μs].
    omega_rf_lo : float
        Ω_rf — RF/LO Rabi frequency for |3⟩↔|4⟩ transition [rad/μs].
    delta_p : float
        Δ_p = ω_probe - ω_21 — Probe detuning from |1⟩→|2⟩ resonance [rad/μs].
    delta_c : float
        Δ_c = ω_coupling - ω_32 — Coupling detuning from |2⟩→|3⟩ resonance [rad/μs].
    delta_rf : float
        Δ_rf = ω_rf - ω_43 — RF detuning from |3⟩→|4⟩ resonance [rad/μs].
    gammas : list[float] or PreparedRadiativeGraph or None
        [γ_21, γ_32, γ_43] — Spontaneous decay rates for each transition [1/μs].
        (RF-DIR-001B: γ_43 is the energy-downward RF-edge spontaneous rate,
        produced by ``arc.decay_rates.calculate_decay_rates``.)
        A named graph instead builds ONLY its prepared-state internal jumps,
        including nonadjacent E1 edges. It replaces all three legacy jumps;
        outside-space loss/return is not modelled. Its RF orientation is used
        and any conflicting explicit orientation is rejected. None is required
        when population_jumps are explicitly declared.
    dephasing_rates_list : list[float]
        [γ_deph2, γ_deph3, γ_deph4] — Pure dephasing rates on levels |2⟩, |3⟩, |4⟩ [1/μs].
        (DPH-002B: linewidth + collision ONLY; transit must NOT be included here.)
    transit_rate_per_us : float, optional
        Effective Markovian transit (loss/repopulation) rate Γ_t [1/μs].
        When > 0, four reset collapse operators C_j = √Γ_t·|1⟩⟨j| (j = 1..4)
        are appended, implementing Σ_j D[C_j](ρ) = Γ_t(|1⟩⟨1|Tr ρ − ρ):
        coherences decay at Γ_t, excited populations relax at Γ_t, ground
        state is replenished, trace preserved exactly. Default 0.0 keeps the
        exact pre-DPH-002B model (zero-transit invariant).
    rf_orientation : RFTransitionOrientation, optional
        RF-DIR-001B: energy orientation of the ``|3> <-> |4>`` (R1 <-> R2)
        edge, published by ``atomic_config.get_rf_orientation()``.  When
        provided, the RF spontaneous-emission jump is built from its
        upper/lower ladder indices (top→bottom, i.e. ``|4><3|`` for a
        DOWNWARD edge).  ``None`` (default) keeps the historical ladder-index
        jump ``|3><4|`` bit-for-bit (pre-RF-DIR-001B compatibility).
    population_jumps : tuple or None, optional
        Effective population transfer channels in (source, target, rate)
        triples with 1-based state indices and event rates [1/μs]. Each
        channel contributes sqrt(rate) |target><source|. The declared
        direction is independent of the RF detuning convention and has no
        implied ARC energy or branching interpretation. This route replaces
        all legacy/ARC population channels and requires gammas and
        rf_orientation to be None. A zero rate adds no collapse operator.
    rf_detuning_sign : float or None, optional
        Explicit +1 or -1 multiplier of the RF detuning in H44, available
        only with population_jumps. None uses the historical +1 convention.

    Returns
    -------
    tuple[qt.Qobj, list[qt.Qobj], qt.Qobj]
        H : qt.Qobj — Total system Hamiltonian (4×4) in rotating frame.
        c_ops : list[qt.Qobj] — Collapse operators for Lindblad master equation.
        obs_probe_coherence : qt.Qobj — σ_{21} = |2⟩⟨1|, the probe coherence operator.
    """
    def rates(values, name):
        if not isinstance(values, (tuple, list, np.ndarray)) \
                or (isinstance(values, np.ndarray) and values.ndim != 1) or len(values) != 3:
            raise PhysicsConfigurationError(f'{name} requires exactly three rates [1/us].')
        return tuple(_real(rate, name, nonnegative=True) for rate in values)

    if population_jumps is not None:
        if gammas is not None or rf_orientation is not None:
            raise PhysicsConfigurationError('Explicit population jumps require gammas=None and rf_orientation=None.')
        if not isinstance(population_jumps, tuple):
            raise PhysicsConfigurationError('Explicit population jumps require an immutable tuple of channels.')
        validated_jumps = []
        for channel in population_jumps:
            if not isinstance(channel, tuple) or len(channel) != 3:
                raise PhysicsConfigurationError('Each population jump requires (source, target, rate_per_us).')
            source = _integer(channel[0], 'population jump source', minimum=1)
            target = _integer(channel[1], 'population jump target', minimum=1)
            if source > 4 or target > 4 or source == target:
                raise PhysicsConfigurationError('Population jumps require distinct state indices in 1..4.')
            rate = _real(channel[2], 'population jump rate [1/us]', nonnegative=True)
            validated_jumps.append((source, target, rate))
        population_jumps = tuple(validated_jumps)
        if rf_detuning_sign is not None:
            rf_detuning_sign = _real(rf_detuning_sign, 'RF detuning sign')
            if rf_detuning_sign not in (-1.0, 1.0):
                raise PhysicsConfigurationError('RF detuning sign must be -1 or +1.')
    elif rf_detuning_sign is not None:
        raise PhysicsConfigurationError('RF detuning sign can only be set with explicit population jumps.')
    elif isinstance(gammas, PreparedRadiativeGraph):
        rf_orientation = gammas.require_orientation(rf_orientation)
    else:
        gammas = rates(gammas, 'decay')
    dephasing_rates_list = rates(dephasing_rates_list, 'pure dephasing')
    if transit_rate_per_us is not None:
        transit_rate_per_us = _real(transit_rate_per_us, 'transit rate [1/us]', nonnegative=True)

    # --- DETUNING HAMILTONIAN (ROTATING FRAME, ℏ = 1) ---
    # RF-DIR-001C - energy-oriented RF rotating frame (oracle:
    # tests/test_rfdir001c_hamiltonian_direction.py, independent two-state RWA).
    # The LABORATORY detuning is orientation-independent:
    #     Delta_rf = w_rf - |nu_signed|            (positive above the carrier)
    # but the co-rotating field exponential flips with the energy direction:
    #     upward   (E4 > E3): |4> rotates at +w_rf -> H44 gains +Delta_rf
    #     downward (E4 < E3): |4> rotates at -w_rf -> H44 gains -Delta_rf
    # rf_orientation=None (legacy) and direction=+1 keep the historical
    # +Delta_rf term bit-identically; only direction=-1 flips its sign.
    # The RF off-diagonal block below is untouched (Hermitian pairing only).
    rf_sign = 1.0 if rf_detuning_sign is None else rf_detuning_sign
    if rf_orientation is not None:
        _upper = int(rf_orientation.upper_ladder_index)
        _lower = int(rf_orientation.lower_ladder_index)
        if {_upper, _lower} != {3, 4}:
            raise ValueError(
                "rf_orientation must describe the |3> <-> |4> RF edge "
                f"(got upper={_upper}, lower={_lower}). "
                "RF-DIR-001B/F05: no silent substitution."
            )
        if rf_orientation.is_downward:
            rf_sign = -1.0
    # The physical ladder accepts real optical Rabi amplitudes and a
    # complex RF amplitude in the historical upper-right convention.
    # Convert that RF amplitude to the shared forward (target, source)
    # convention before assembling the conjugate pair.
    if not np.isreal(omega_p) or not np.isreal(omega_c):
        raise PhysicsConfigurationError('The prepared ladder requires real optical Rabi amplitudes.')
    H = resolved_hamiltonian(
        (0., delta_p, delta_p + delta_c, delta_p + delta_c + rf_sign * delta_rf),
        ((0, 1, omega_p), (1, 2, omega_c), (2, 3, np.conj(omega_rf_lo))),
        dtype='csr',
    )

    # Adapt exclusive population declarations to zero-based directed
    # channels. Ladder/energy orientation is resolved here, never by the
    # common operator builder. Preserve original channel order.
    if population_jumps is not None:
        jumps = [(source - 1, target - 1, rate) for source, target, rate in population_jumps]
    elif isinstance(gammas, PreparedRadiativeGraph):
        jumps = [(edge.source, edge.target, edge.rate_per_us) for edge in gammas.edges]
    else:
        rf_source, rf_target = (3, 2) if rf_orientation is None else (_upper - 1, _lower - 1)
        jumps = [(1, 0, gammas[0]), (2, 1, gammas[1]), (rf_source, rf_target, gammas[2])]
    c_ops = resolved_collapse_ops(4, jumps, dephasing_rates_list)

    # 3. Transit loss/repopulation (DPH-002B) — C_j = √Γ_t |1⟩⟨j|, j = 1..4
    # Effective Markovian reset channel: Σ_j D[C_j](ρ) = Γ_t(|1⟩⟨1|Tr ρ − ρ).
    # Transit is represented ONLY here (never inside dephasing_rates_list,
    # which would double-count the mechanism).
    if transit_rate_per_us is not None and transit_rate_per_us > 0:
        c_ops.extend(create_transit_reset_collapse_ops(transit_rate_per_us))

    # --- OBSERVABLE: PROBE COHERENCE ---
    # ⟨σ_{21}⟩ = Tr[ρ · σ_{21}] — Probe coherence used to compute susceptibility
    # χ ∝ ⟨σ_{21}⟩ / Ω_p  — Linear susceptibility from probe coherence (Bussey et al. Eq. 8)
    obs_probe_coherence = qt.basis(4, 1) * qt.basis(4, 0).dag()

    return H, c_ops, obs_probe_coherence
