"""Operator assembly from already validated rotating-frame declarations.

Indices are zero-based. The adapters own preparation, detuning/phase
conventions, rate validation, and transition selection. These helpers only
assemble matrices in that declared basis; they have no atomic initialization.
"""

import numpy as np
import qutip


def resolved_hamiltonian(diagonal, couplings, *, dtype):
    """H/ℏ in rad/us from diagonal entries and (source, target, Ω_forward).

    Ω_forward is the complex Rabi amplitude for |target><source|; the
    reverse entry is its conjugate. Input edges are distinct, as enforced
    by the route adapters. Retain the caller's QuTiP storage convention.
    """
    matrix = np.diag(np.asarray(diagonal, dtype=complex))
    for source, target, rabi in couplings:
        forward = -0.5 * rabi
        matrix[target, source] = forward
        matrix[source, target] = np.conj(forward)
    return qutip.Qobj(matrix, dtype=dtype)


def resolved_collapse_ops(dimension, jumps, dephasing):
    """Directed population jumps and excited-state projector coefficients.

    Each jump is (source, target, rate_per_us). Dephasing is in ordered
    excited-state order, with the ground at index zero. Preserve the order
    of channels and include no zero-rate operators. Transit is a separate
    prepared-state reset; the existing reset builder is used by callers.
    """
    basis = [qutip.basis(dimension, i) for i in range(dimension)]
    collapse = [
        np.sqrt(rate) * (basis[target] * basis[source].dag())
        for source, target, rate in jumps if rate > 0
    ]
    collapse.extend(
        np.sqrt(rate) * basis[index].proj()
        for index, rate in enumerate(dephasing, 1) if rate > 0
    )
    return collapse
