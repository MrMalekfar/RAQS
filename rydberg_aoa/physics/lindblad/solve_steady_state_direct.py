"""
Exact direct steady-state solver for the Lindblad master equation (DOP-003S).

Replaces ``qutip.steadystate`` in the adaptive Doppler hot path ONLY.

DOP-003P established that the dominant per-solve cost in the adaptive
Maxwell velocity integration is QuTiP's per-call framework overhead
(Options/dtype machinery), not the numerical linear algebra itself.  For
the four-level sensor model the Liouvillian is 16x16 and an exact dense
trace-constrained solve is both cheaper (~36-40x) and mathematically
identical: this module solves EXACTLY the same master equation

    d rho / dt = L(rho) = -i[H, rho] + sum_k D[L_k] rho,
    L(rho) = 0,  Tr(rho) = 1,

constructed from the SAME Hamiltonian and collapse operators the caller
already holds.  No weak-probe approximation, no state elimination, no
analytical shortcut.

Vectorization convention (HARD GATE, pinned by test):
    QuTiP uses COLUMN stacking (Fortran order):

        vec(rho) = rho.flatten(order="F")
        rho      = vec.reshape(N, N, order="F")

    and the Liouvillian matrix acts as ``L @ vec(rho)`` in that basis
    (verified elementwise against the explicit Lindblad generator and
    against ``vector_to_operator(L * operator_to_vector(rho))``).

Trace constraint (DOP-003P lesson): the chosen row of the dense
Liouvillian matrix is FIRST zeroed completely and only then loaded with
the trace functional coefficients.  Overwriting just the diagonal of an
unmodified Liouvillian row mixes genuine population-rate equations into
the constraint and corrupts the solution.

Fail-loud contract: a singular (or otherwise unsolvable) constrained
system raises ``np.linalg.LinAlgError`` with diagnostics -- this helper
NEVER silently returns zeros or falls back to different physics.

An opt-in Hermitian-coordinate backend uses the same original-generator
certification with a real, trace-augmented least-squares system. Numerical
rank diagnostics are available independently of a successful solution.
"""

from __future__ import annotations

import numpy as np
import qutip

from ...utils import validation as gate
from ...utils.validation import validate_steady_state
from ...exceptions import PhysicsCalculationError

__all__ = ["solve_steady_state_direct", "solve_steady_state_hermitian",
           "steady_state_diagnostics", "DetuningAffineSteadyState",
           "AffineHermitianSteadyState"]

# Documented trace-row weight conventions.
_TRACE_WEIGHT_SCALE = "scale"   # mean |L| of the dense Liouvillian (default)
_TRACE_WEIGHT_UNIT = "unit"     # plain unit weight


def _vec(rho: np.ndarray) -> np.ndarray:
    """Column-stacking vectorization matching qutip.operator_to_vector."""
    return rho.flatten(order="F")


def _unvec(vec: np.ndarray, n: int) -> np.ndarray:
    """Inverse of :func:`_vec` (column stacking)."""
    return vec.reshape((n, n), order="F")


def _trace_functional(n: int) -> np.ndarray:
    """Row vector ``e`` with ``e @ vec(rho) == Tr(rho)`` in column-stacking.

    In column-stacking order the diagonal entries of ``rho`` live at flat
    indices ``i * n + i``; ``vec(identity)`` places exactly these entries,
    and since they are real units no conjugation is required.
    """
    e = np.zeros(n * n, dtype=complex)
    e[np.arange(n) * (n + 1)] = 1.0
    return e


def _diagonal_commutator(diagonal):
    """Diagonal of -i[diag(diagonal), ·] in column-stacked coordinates."""
    diagonal = np.asarray(diagonal, dtype=float)
    return -1j * (diagonal[:, None] - diagonal[None, :]).ravel(order="F")


def _hermitian_basis(n: int) -> np.ndarray:
    """Columns are column-stacked matrices of an orthonormal Hermitian basis.

    Real coordinates span all Hermitian operators: n diagonal entries and
    two real coordinates for each off-diagonal conjugate pair. The basis
    preserves the Frobenius norm without preferring populations/coherences.
    """
    basis = np.zeros((n * n, n * n), dtype=complex)
    for i in range(n):
        basis[i * (n + 1), i] = 1.0
    column = n
    scale = 1.0 / np.sqrt(2.0)
    for i in range(n):
        for j in range(i + 1, n):
            ij, ji = i + j * n, j + i * n
            basis[[ij, ji], column] = scale
            basis[[ij, ji], column + 1] = (1j * scale, -1j * scale)
            column += 2
    return basis


def _hermitian_system(H, c_ops):
    """Construct the original L and its real, trace-augmented system A x = b."""
    if not H.isherm:
        raise ValueError('The Hermitian-coordinate steady-state system requires a Hermitian H.')
    n = H.shape[0]
    ldense = np.asarray(qutip.liouvillian(H, list(c_ops)).full(), dtype=complex)
    if ldense.shape != (n * n, n * n) or not np.isfinite(ldense).all():
        raise PhysicsCalculationError('Invalid Liouvillian for the Hermitian-coordinate steady-state system.')

    basis = _hermitian_basis(n)
    generator = ldense @ basis
    trace = (_trace_functional(n) @ basis).real
    # Keep every original stationarity equation. Include the real and
    # imaginary parts explicitly instead of dropping rows or symmetrizing L.
    trace_weight = float(np.mean(np.abs(ldense)))
    if not np.isfinite(trace_weight):
        raise PhysicsCalculationError('Nonfinite trace scale in the Hermitian-coordinate steady-state system.')
    if trace_weight == 0.0:
        # A zero generator imposes only normalization; rank diagnostics must
        # still distinguish that constraint from its zero stationarity rows.
        trace_weight = 1.0
    a = np.vstack((generator.real, generator.imag, trace_weight * trace))
    if not np.isfinite(a).all():
        raise PhysicsCalculationError('Nonfinite augmented Hermitian-coordinate steady-state system.')
    b = np.zeros(a.shape[0], dtype=float)
    b[-1] = trace_weight
    rcond = np.finfo(float).eps * max(a.shape)
    return ldense, basis, a, b, trace_weight, rcond


def _rank_diagnostics(singular_values, required_rank, trace_weight, rcond):
    if not np.isfinite(singular_values).all():
        raise PhysicsCalculationError('Nonfinite singular values in the stationary-system rank diagnostic.')
    threshold = rcond * singular_values[0]
    rank = int(np.count_nonzero(singular_values > threshold))
    smallest = float(singular_values[-1])
    with np.errstate(over='ignore', divide='ignore'):
        condition = float(singular_values[0] / smallest) if smallest > 0 else float('inf')
    return {
        'rank': rank,
        'required_rank': required_rank,
        'numerically_unique': rank == required_rank,
        'condition_number': condition if np.isfinite(condition) else None,
        'smallest_singular_value': smallest,
        'rank_threshold': float(threshold),
        'trace_weight': trace_weight,
    }


def steady_state_diagnostics(H, c_ops) -> dict:
    """Report numerical rank and condition of the trace-augmented system.

    The SVD threshold uses machine precision times the largest matrix
    dimension and singular value. A deficient numerical rank signals an
    unresolved stationary state in the working precision, including both
    physically nonunique and sufficiently ill-conditioned cases. Full rank
    certifies numerical uniqueness of the normalized Hermitian linear
    system; density certification remains a separate requirement.
    ``condition_number=None`` represents an infinite condition number.
    """
    _, basis, a, _, trace_weight, rcond = _hermitian_system(H, c_ops)
    singular_values = np.linalg.svd(a, compute_uv=False)
    return _rank_diagnostics(singular_values, basis.shape[1], trace_weight, rcond)


def solve_steady_state_hermitian(H, c_ops, *, return_diagnostics=False):
    """Solve all stationarity equations in real Hermitian coordinates.

    This opt-in backend uses a full-rank least-squares solve of L rho = 0
    with a trace-one equation. Hermiticity is a property of the parameterized
    solution rather than a repair of some other solver's output. Rank-
    deficient systems fail rather than selecting an arbitrary stationary
    state. The original, unchanged L and current NUM-SS-001 tolerances
    certify trace, Hermiticity, positivity and stationarity before return.
    """
    ldense, basis, a, b, trace_weight, rcond = _hermitian_system(H, c_ops)
    coordinates, _, rank, singular_values = np.linalg.lstsq(a, b, rcond=rcond)
    diagnostics = _rank_diagnostics(singular_values, basis.shape[1], trace_weight, rcond)
    if rank != basis.shape[1] or not diagnostics['numerically_unique']:
        raise PhysicsCalculationError(
            'solve_steady_state_hermitian: numerical rank '
            f'{diagnostics["rank"]}/{diagnostics["required_rank"]} for the normalized '
            f'Hermitian system (condition={diagnostics["condition_number"]!r}); '
            'a unique stationary state cannot be resolved at working precision.')
    rho = _unvec(basis @ coordinates, H.shape[0])
    metrics = validate_steady_state(rho, ldense, context='solve_steady_state_hermitian',
                                    backend='hermitian')
    result = qutip.Qobj(rho)
    if return_diagnostics:
        diagnostics.update(metrics)
        return result, diagnostics
    return result



def _solve_trace_constrained(ldense, n, trace_weight="scale",
                             context="solve_steady_state_direct"):
    """Shared core: solve ``L vec(rho) = 0, Tr(rho) = 1`` for a dense L.

    Used by :func:`solve_steady_state_direct` and by
    :class:`DetuningAffineSteadyState`; both therefore run the identical
    linear algebra and the identical NUM-SS-001 certification.
    """
    dim = n * n
    # Trace-constrained augmented system:  A @ vec(rho) = b, Tr(rho) = 1.
    # The LAST row is REPLACED: zero it completely first (DOP-003P lesson:
    # overwriting only the diagonal of an unmodified Liouvillian row mixes
    # population-rate equations into the constraint), then load the trace
    # functional scaled by the chosen weight.
    a = ldense.copy()
    b = np.zeros(dim, dtype=complex)
    if trace_weight == "scale":
        weight = float(np.mean(np.abs(ldense)))
    else:
        weight = 1.0
    trace_row = _trace_functional(n)
    a[-1, :] = 0.0
    a[-1, :] = weight * trace_row
    b[-1] = weight

    vec_rho = np.linalg.solve(a, b)
    rho = _unvec(vec_rho, n)

    # NUM-SS-001 fail-loud gate: certify the state BEFORE any consumer can
    # reach it.  ``ldense`` is the ORIGINAL Liouvillian captured before the
    # last row was replaced by the trace constraint, i.e. exactly the
    # generator whose stationary state was solved for.  A rejected state is
    # raised, never repaired, renormalized or replaced (F05).
    validate_steady_state(
        rho, ldense,
        context=context, backend="direct",
    )

    return rho, vec_rho, a, weight, trace_row


class DetuningAffineSteadyState:
    """Steady-state probe coherence for many (delta_p, delta_c) pairs.

    Performance kernel for the Doppler velocity integral.  For a ladder
    model whose rotating-frame Hamiltonian carries the probe detuning on
    every level above the ground state and the coupling detuning on every
    level above the intermediate state, the Liouvillian is AFFINE in the
    two optical detunings:

        L(dp, dc) = L(0, 0) - i * (dp * (a_i - a_j) + dc * (b_i - b_j))

    on the element rho_ij, with a = (0, 1, 1, ...), b = (0, 0, 1, ...).
    The reference Liouvillian L(0, 0) is built ONCE from the caller's own
    (H, c_ops); each further velocity class then costs one small dense
    solve instead of rebuilding QuTiP operators.  The same trace-constrained
    solve and the same NUM-SS-001 certification as
    :func:`solve_steady_state_direct` are applied to every state.

    The affine structure is an assumption about the model builder, so the
    caller MUST confirm parity against the reference path before trusting
    this kernel (``simulate_spectrum`` does so at every scan point and
    falls back to the reference path on any disagreement).
    """

    def __init__(self, H0, c_ops, observable):
        if not H0.isherm:
            raise ValueError("DetuningAffineSteadyState requires Hermitian H.")
        self.n = int(H0.shape[0])
        if self.n < 3:
            raise ValueError("DetuningAffineSteadyState requires a ladder of >= 3 levels.")
        self._l0 = np.asarray(qutip.liouvillian(H0, list(c_ops)).full(), dtype=complex)
        self._obs = np.asarray(observable.full(), dtype=complex)
        n = self.n
        a = np.zeros(n); a[1:] = 1.0
        b = np.zeros(n); b[2:] = 1.0
        # column stacking: vec index of rho[i, j] is j * n + i
        self._gen_p = _diagonal_commutator(a)
        self._gen_c = _diagonal_commutator(b)
        self._diag = np.arange(n * n)

    def coherence(self, delta_p, delta_c):
        """Tr[observable * rho_ss] at optical detunings (delta_p, delta_c)."""
        ldense = self._l0.copy()
        ldense[self._diag, self._diag] += (
            float(delta_p) * self._gen_p + float(delta_c) * self._gen_c)
        rho = _solve_trace_constrained(
            ldense, self.n, "scale", context="DetuningAffineSteadyState")[0]
        return complex(np.trace(self._obs @ rho))


class AffineHermitianSteadyState:
    """Certified batch stationary solve for a resolved affine Hamiltonian.

    H(x) = H0 + diag(coefficients @ x); coefficients have shape (N, F)
    and detunings shape (B, F), in supplied field order and rad/us.
    Real Hermitian coordinates retain the graph backend's trace-row
    replacement and rank threshold. The ordinary scalar, direct and
    least-squares routes retain their own solver algorithms.
    """

    def __init__(self, H0, c_ops, coefficients, *, context="AffineHermitianSteadyState"):
        if not H0.isherm:
            raise ValueError(f"{context}: a Hermitian base Hamiltonian is required.")
        self.n = n = H0.shape[0]
        self.context = context
        coefficients = np.asarray(coefficients)
        if (coefficients.ndim != 2 or coefficients.shape[0] != n or coefficients.shape[1] == 0
                or coefficients.dtype.kind not in "iuf" or not np.isfinite(coefficients).all()):
            raise ValueError(f"{context}: finite real diagonal coefficients of shape (N, F) are required.")
        self.field_count = coefficients.shape[1]
        self.basis = _hermitian_basis(n)
        transform = self.basis.conj().T
        generator = qutip.liouvillian(H0, list(c_ops)).full()
        self.complex_base = transform @ generator @ self.basis
        self.base = self.complex_base.real
        self.slopes = []
        self.imaginary_slopes = []
        for column in coefficients.T:
            slope = transform @ (_diagonal_commutator(column)[:, None] * self.basis)
            self.slopes.append(slope.real)
            self.imaginary_slopes.append(slope.imag)
        self.slopes = np.asarray(self.slopes)
        self.imaginary_slopes = np.asarray(self.imaginary_slopes)
        self.count = 0
        self.metrics = {
            'max_trace_error': 0., 'max_hermiticity_error': 0., 'min_density_eigenvalue': 1.,
            'max_stationarity_residual': 0., 'max_stationarity_residual_rel': 0.,
            'max_condition_number': 0.,
        }

    def solve(self, detunings):
        detunings = np.asarray(detunings)
        if (detunings.ndim != 2 or detunings.shape[1] != self.field_count or len(detunings) == 0
                or detunings.dtype.kind not in "iuf" or not np.isfinite(detunings).all()):
            raise ValueError(f"{self.context}: finite real detunings of shape (B, F) are required.")
        n = self.n
        dim = n*n
        generator = self.base + np.einsum('bf,fij->bij', detunings, self.slopes)
        weight = np.mean(np.abs(generator), axis=(1, 2))
        if not np.all(np.isfinite(generator)) or not np.isfinite(weight).all() or np.any(weight <= 0):
            raise PhysicsCalculationError(f'{self.context}: invalid stationary generator.')
        system = generator.copy()
        system[:, 0, :] = 0
        system[:, 0, :n] = weight[:, None]
        rhs = np.zeros((len(detunings), dim, 1))
        rhs[:, 0, 0] = weight
        singular = np.linalg.svd(system, compute_uv=False)
        if np.any(singular[:, -1] <= np.finfo(float).eps * dim * singular[:, 0]):
            raise PhysicsCalculationError(f'{self.context}: unresolved numerical stationary rank.')
        coordinates = np.linalg.solve(system, rhs)[..., 0]
        rho = (coordinates @ self.basis.T).reshape((-1, n, n)).transpose(0, 2, 1)
        trace = abs(np.trace(rho, axis1=1, axis2=2)-1)
        herm = np.max(abs(rho-rho.conj().transpose(0, 2, 1)), axis=(1, 2))
        eig = np.linalg.eigvalsh((rho+rho.conj().transpose(0, 2, 1))/2)[:, 0]
        imaginary = self.complex_base.imag + np.einsum('bf,fij->bij', detunings, self.imaginary_slopes)
        real_residual = np.einsum('bij,bj->bi', generator, coordinates)
        imag_residual = np.einsum('bij,bj->bi', imaginary, coordinates)
        residual = np.sqrt(np.sum(real_residual**2 + imag_residual**2, axis=1))
        relative = residual / np.sqrt(np.sum(generator**2 + imaginary**2, axis=(1, 2)))
        metrics = (trace, herm, eig, residual, relative, singular[:, 0]/singular[:, -1])
        if not all(np.isfinite(v).all() for v in metrics) or (
            trace.max() > gate.STEADY_STATE_TRACE_TOLERANCE or
            herm.max() > gate.STEADY_STATE_HERMITICITY_TOLERANCE or
            eig.min() < -gate.STEADY_STATE_POSITIVITY_TOLERANCE or
            residual.max() > gate.STEADY_STATE_STATIONARITY_ABS_TOLERANCE or
            relative.max() > gate.STEADY_STATE_STATIONARITY_REL_TOLERANCE):
            raise PhysicsCalculationError(f'{self.context}: NUM-SS-001 rejected stationary density state.')
        for name, value in zip(self.metrics, metrics):
            if name.startswith('min'):
                self.metrics[name] = min(self.metrics[name], float(value.min()))
            else:
                self.metrics[name] = max(self.metrics[name], float(value.max()))
        self.count += len(detunings)
        return rho


def solve_steady_state_direct(H, c_ops, trace_weight: str = "scale",
                              return_diagnostics: bool = False):
    """Exact dense trace-constrained steady state of ``d rho/dt = L(rho)``.

    Solves the SAME Lindblad master equation ``qutip.steadystate(H, c_ops)``
    solves, by direct linear algebra on the dense Liouvillian.

    Parameters
    ----------
    H : qutip.Qobj
        Hermitian Hamiltonian (must satisfy ``H.isherm``; the Liouvillian
        column-stacking action is validated for Hermitian H).
    c_ops : list of qutip.Qobj
        Collapse operators, exactly as passed to ``qutip.steadystate``.
    trace_weight : str
        ``"scale"`` (default): scale the trace row by ``mean(|L|)`` of the
        dense Liouvillian -- a Liouvillian-scale weight comparable to the
        matrix rows, following the spirit of QuTiP's scale-aware
        formulation.  ``"unit"``: plain unit weight.  Both are
        machine-equivalent (validated); the choice must not be tuned per
        spectrum point.
    return_diagnostics : bool
        If True, additionally return a diagnostics dict
        ``(rho_qobj, diagnostics)``.  The dict is a validation/research
        aid and is NOT computed on the production hot path by default; the
        inexpensive NUM-SS-001 certification gate itself IS always executed
        (see below).

    Returns
    -------
    qutip.Qobj
        The steady-state density matrix (dense operator Qobj), directly
        usable in ``(obs * rho_ss).tr()`` coherence extraction.

    Raises
    ------
    ValueError
        If ``H`` is not Hermitian or ``trace_weight`` is unknown.
    np.linalg.LinAlgError
        If the trace-constrained system is singular or the solve fails.
        The exception carries diagnostics.  Never swallowed.
    rydberg_aoa.exceptions.PhysicsCalculationError
        NUM-SS-001: if the returned state is structurally invalid (shape,
        NaN/Inf), not Hermitian, not trace one, not positive, or not
        stationary for the ORIGINAL Liouvillian.  Never swallowed, never
        repaired; this is the same contract the ``"qutip"`` backend passes
        through in ``simulation.steady_state._steady_state_solve``.
    """
    if trace_weight not in ("scale", "unit"):
        raise ValueError(
            "trace_weight must be 'scale' or 'unit', got %r" % (trace_weight,)
        )
    if not H.isherm:
        raise ValueError(
            "solve_steady_state_direct requires a Hermitian Hamiltonian; "
            "the column-stacking Liouvillian action is validated for H = H+."
        )

    # The Liouvillian of the SAME (H, c_ops) pair -- no physics change.
    liou = qutip.liouvillian(H, list(c_ops))
    ldense = np.asarray(liou.full(), dtype=complex)
    n = H.shape[0]
    dim = n * n

    if ldense.shape != (dim, dim):
        raise np.linalg.LinAlgError(
            "Liouvillian shape %r does not match N^2 = %d for N=%d"
            % (ldense.shape, dim, n)
        )

    rho, vec_rho, a, weight, trace_row = _solve_trace_constrained(
        ldense, n, trace_weight, context="solve_steady_state_direct")

    if not return_diagnostics:
        return qutip.Qobj(rho)

    # ---- validation-only diagnostics (optional, off the hot path) ----
    # NUM-SS-001: the trace error is the COMPLEX modulus |Tr(rho) - 1|.
    # The old expression took np.real() first and therefore discarded any
    # imaginary part of the trace; report the full distance from 1.
    trace_err = float(abs(trace_row @ vec_rho - 1.0))
    herm_err = float(np.max(np.abs(rho - rho.conj().T)))
    residual = float(np.linalg.norm(ldense @ vec_rho))
    try:
        cond = float(np.linalg.cond(a))
    except np.linalg.LinAlgError:
        cond = float("inf")
    min_eval = float(np.min(np.abs(np.linalg.eigvals(ldense))))
    herm_part = 0.5 * (rho + rho.conj().T)
    min_eig_rho = float(np.min(np.linalg.eigvalsh(herm_part)))
    diagnostics = {
        "trace_error": trace_err,
        "hermiticity_error": herm_err,
        "liouvillian_residual": residual,
        "condition_number": cond,
        "min_abs_liouvillian_eigenvalue": min_eval,
        "min_rho_eigenvalue": min_eig_rho,
        "trace_weight": weight,
    }
    return qutip.Qobj(rho), diagnostics
