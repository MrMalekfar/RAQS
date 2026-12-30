"""A01 (#57): independent synthetic checks of the multilevel preparation contract."""

import numpy as np
import pytest
from scipy.constants import c

from rydberg_aoa.arc.prepared_channel import _angular_zero
from rydberg_aoa.arc.types import AtomicLevel
from rydberg_aoa.config.magnetic_core import MagneticCoreOptions
from rydberg_aoa.exceptions import PhysicsCalculationError, PhysicsConfigurationError
from rydberg_aoa.physics.lindblad.create_transit_reset_collapse_ops import (
    create_prepared_transit_reset_ops,
)
from rydberg_aoa.physics.magnetic_core import build_magnetic_core


class SyntheticAtom:
    """Invented frequencies and signed dipoles, for structural tests only."""

    I = 0.5

    def __init__(self, direction=1):
        excited = c / 780e-9
        rydberg = excited + c / 480e-9
        self.frequencies = {
            (5, 0, 0.5): 0.0,
            (5, 1, 0.5): excited,
            (26, 2, 1.5): rydberg,
            (27, 1, 0.5): rydberg + direction * 10e9,
        }

    def getTransitionFrequency(self, *states):
        return self.frequencies[states[3:]] - self.frequencies[states[:3]]

    def getTransitionRate(self, *states, temperature):
        assert temperature == 0
        assert self.getTransitionFrequency(*states) < 0
        return 1e6

    def getHFSCoefficients(self, n, l, j):
        return (4e6 if l == 0 else 8e6), 0.0

    def getHFSEnergyShift(self, j, f, a, b):
        # I=J=1/2: singlet -3A/4, triplet +A/4.
        return {0: -0.75, 1: 0.25}[f] * a

    # Synthetic ARC outputs with exact zeros for impossible electronic
    # projections, and signed sentinels for testing amplitude ratios.
    def getDipoleMatrixElementHFS(self, *args):
        return -2.0

    def getDipoleMatrixElementHFStoFS(self, n, l, j, f, mf, n2, l2, j2, mj2, q):
        if abs(mj2 - q) > j:
            return 0.0
        if l == 1 and l2 == 2 and q == 1 and mj2 == 0.5:
            return -1.5
        return 3.0

    def getDipoleMatrixElement(self, *args):
        return -4.0


@pytest.fixture
def declaration():
    levels = {
        "ground": dict(n=5, l=0, j=0.5, f=1, mf=-1),
        "excited": dict(n=5, l=1, j=0.5, f=1, mf=0),
        "rydberg1": dict(n=26, l=2, j=1.5, mj=1.5),
        "rydberg2": dict(n=27, l=1, j=0.5, mj=0.5),
    }
    fields = {
        "probe": dict(wavelength_nm=780, power_mw=1, beam_waist_mm=1,
                      detuning_mhz=3, polarization=1),
        "coupling": dict(wavelength_nm=480, power_mw=1, beam_waist_mm=1,
                         detuning_mhz=-4, polarization=1),
        "lo": dict(frequency_hz=10e9 + 5e6, electric_field_vm=1, polarization=-1),
    }
    options = MagneticCoreOptions("hfs_optical_rydberg_fs_internal_e1", False, 300)
    return levels, fields, (2.0, 4.0, 6.0), -0.5, options


@pytest.mark.parametrize("direction", [1, -1])
def test_prepared_basis_energy_orientation_and_internal_edges(declaration, direction):
    model = build_magnetic_core(SyntheticAtom(direction), *declaration)
    roles = [s.role for s in model.basis]
    assert roles == ["ground"] * 4 + ["excited"] * 4 + ["rydberg1"] * 8 + ["rydberg2"] * 4
    hfs_order = [(0, 0), (1, -1), (1, 0), (1, 1)]
    assert [(s.f, s.mf) for s in model.basis[:4]] == hfs_order
    assert [(s.f, s.mf) for s in model.basis[4:8]] == hfs_order
    assert [(s.mj, s.mi) for s in model.basis[8:16]] == [
        (-1.5, -0.5), (-1.5, 0.5), (-0.5, -0.5), (-0.5, 0.5),
        (0.5, -0.5), (0.5, 0.5), (1.5, -0.5), (1.5, 0.5),
    ]
    assert [(s.mj, s.mi) for s in model.basis[16:]] == [
        (-0.5, -0.5), (-0.5, 0.5), (0.5, -0.5), (0.5, 0.5),
    ]
    assert model.active_indices == (1, 6, 14, 18)
    expected = np.zeros((20, 20))
    expected[1, 1] = 1
    np.testing.assert_array_equal(model.initial_density(), expected)
    assert model.charges[list(model.active_indices)].tolist() == [-1] * 4

    hamiltonian = model.hamiltonian.toarray()
    # MHz offsets including the singlet/triplet reference shifts above:
    # probe +3-(2-1)=+2, coupling -4+2=-2, RF +5.
    np.testing.assert_allclose(
        model.report["detunings_reference_rad_per_us"], 2*np.pi*np.array([2, -2, 5]),
        rtol=0, atol=1e-6,
    )
    np.testing.assert_allclose(
        hamiltonian.diagonal()[[1, 6, 14, 18]], 2*np.pi*np.array([0, 2, 0, direction*5]),
        rtol=0, atol=1e-6,
    )
    np.testing.assert_allclose(hamiltonian, hamiltonian.conj().T, rtol=0, atol=0)
    assert hamiltonian[1, 6] == -1
    assert hamiltonian[6, 14] == -2
    assert hamiltonian[14, 18] == -3
    assert model.rf_orientation.signed_frequency_hz == direction * 10e9
    assert model.rf_orientation.carrier_hz == 10e9
    assert model.rf_orientation.direction == direction

    # At zero effective radiation temperature the RF jumps go only from the
    # energetic upper to lower role. In each RF jump mI is conserved.
    rf_edges = {(line["upper"][0], line["lower"][0]) for line in
                model.report["internal_e1_lines"]
                if {line["upper"][0], line["lower"][0]} == {"rydberg1", "rydberg2"}}
    upper, lower = ("rydberg2", "rydberg1") if direction == 1 else ("rydberg1", "rydberg2")
    assert rf_edges == {(upper, lower)}
    rf_support = set()
    for collapse in model.collapse_operators:
        for target, source in zip(*collapse.nonzero()):
            a, b = model.basis[source], model.basis[target]
            if {a.role, b.role} == {"rydberg1", "rydberg2"}:
                assert (a.role, b.role) == (upper, lower)
                assert a.mi == b.mi
                rf_support.add((source, target))
    assert rf_support
    assert model.report["effective_radiation_temperature_k"] == 0
    assert all(line["occupation"] == 0 for line in model.report["internal_e1_lines"])
    assert model.report["closed_physical_space"] is False
    assert model.report["outside_fs_rates_or_return_added"] is False
    assert model.report["nonradiative_channels_included"] is False
    assert model.report["zeeman_included"] is False
    assert model.report["IF_or_AoA_qualified"] is False


def test_coherent_support_and_charge_coordinates(declaration):
    model = build_magnetic_core(SyntheticAtom(), *declaration)
    h = model.hamiltonian.toarray()
    expected_pairs = set()
    for i in range(4):
        for j in range(4, 8):
            if model.basis[j].mf == model.basis[i].mf + 1:
                expected_pairs.add((i, j))
    for i in range(4, 8):
        for j in range(8, 16):
            s = model.basis[j]
            if s.mj + s.mi == model.basis[i].mf + 1:
                expected_pairs.add((i, j))
    for i in range(8, 16):
        for j in range(16, 20):
            a, b = model.basis[i], model.basis[j]
            if b.mj == a.mj - 1 and b.mi == a.mi:
                expected_pairs.add((i, j))
    # E,mF=-1 → R1,mJ=-1/2,mI=+1/2 would require mJ(E)=-3/2.
    expected_pairs.remove((5, 11))
    assert set(zip(*np.nonzero(np.triu(h, 1)))) == expected_pairs
    # E,mF=0 → R1,mJ=+1/2,mI=+1/2 has a signed dipole ratio -1/2.
    assert h[6, 13] == 1.0
    full, reduced = model.liouvillians()
    assert full.shape == (400, 400)
    coordinates = model.coordinates
    omitted = np.setdiff1d(np.arange(400), coordinates)
    assert full[omitted][:, coordinates].nnz == 0
    assert (full[coordinates][:, coordinates] - reduced).nnz == 0
    # A well-formed density with coherence between distinct charges must
    # fail the charge projection rather than being silently truncated.
    state = np.zeros(20)
    state[[1, 2]] = 1 / np.sqrt(2)
    with pytest.raises(PhysicsConfigurationError, match="inter-charge coherence"):
        model.reduce_density(np.outer(state, state))
    vector = model.reduce_density(model.initial_density())
    assert np.count_nonzero(vector) == 1
    assert model.coordinates[np.flatnonzero(vector)[0]] == 21


def test_angular_zeros_have_independent_analytic_examples():
    # 1⊗1→1 has a vanishing m1=m2=0 coefficient (antisymmetry).
    probe_g = AtomicLevel(5, 0, 0.5, f=1, mf=0)
    probe_e = AtomicLevel(5, 1, 0.5, f=1, mf=0)
    assert _angular_zero("probe", probe_g, probe_e, 0, 0.5)
    assert not _angular_zero("probe", AtomicLevel(5, 0, 0.5, f=1, mf=-1), probe_e, 1, 0.5)
    # The stretched electronic coupling +1/2 → +3/2 is allowed;
    # q=0 would imply mJ(E)=+3/2, outside j(E)=1/2.
    r1 = AtomicLevel(26, 2, 1.5, mj=1.5)
    r2 = AtomicLevel(27, 1, 0.5, mj=0.5)
    assert not _angular_zero("coupling", probe_e, r1, 1, 0.5)
    assert _angular_zero("coupling", probe_e, r1, 0, 0.5)
    assert not _angular_zero("rf", r1, r2, -1, 0.5)
    assert _angular_zero("rf", r1, r2, 1, 0.5)


def test_reference_channel_and_degenerate_rf_fail_without_repair(declaration):
    levels, fields, rabis, _, options = declaration
    atom = SyntheticAtom()
    with pytest.raises(PhysicsConfigurationError, match="mI differs"):
        build_magnetic_core(atom, levels, fields, rabis, 0.5, options)
    fields["lo"]["polarization"] = 1
    with pytest.raises(PhysicsConfigurationError, match="reference polarisations"):
        build_magnetic_core(atom, *declaration)
    fields["lo"]["polarization"] = -1
    atom.getDipoleMatrixElement = lambda *args: 0.0
    with pytest.raises(PhysicsConfigurationError, match="reference is dark"):
        build_magnetic_core(atom, *declaration)
    with pytest.raises(PhysicsCalculationError, match="signed RF frequency"):
        build_magnetic_core(SyntheticAtom(0), *declaration)


def test_prepared_transit_generator_returns_to_nonzero_basis_index(declaration):
    model = build_magnetic_core(SyntheticAtom(), *declaration)
    rate = 0.25
    reset = create_prepared_transit_reset_ops(rate, 20, model.active_indices[0])
    assert len(reset) == 20
    state = np.zeros(20)
    state[[6, 14]] = 1 / np.sqrt(2)
    rho = np.outer(state, state)
    result = np.zeros((20, 20), complex)
    for op in reset:
        matrix = op.full()
        weight = matrix.conj().T @ matrix
        result += matrix @ rho @ matrix.conj().T - (weight @ rho + rho @ weight)/2
    np.testing.assert_allclose(
        result, rate*(model.initial_density()*np.trace(rho) - rho), rtol=0, atol=1e-15
    )
