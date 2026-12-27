#!/usr/bin/env python3
r"""
Landau-Lifshitz equation on a quantum computer via the inverse scattering transform
===================================================================================

Equation (isotropic Heisenberg ferromagnet, |S| = 1, S -> (0,0,1) for |x| -> inf):

        S_t = S x S_xx

Lax pair, with the matrix  S = S . sigma:   Phi_x = -i lambda S(x) Phi.
The IST replaces the nonlinear PDE by three linear steps, and each has its own circuit:

   S(x,0) --(1) direct scattering--> r(lambda), {lambda_j, b_j}
          --(2) trivial evolution--> r e^{-4i lambda^2 t},  b_j e^{-4i lambda_j^2 t}
          --(3) inverse scattering (Gelfand-Levitan-Marchenko, GLM)--> S(x,t)

WHY THESE CIRCUITS
------------------
Circuit A: scattering on the real axis + time evolution   (n_lambda + 1 qubits)
  * For real lambda the Lax equation IS the Schroedinger equation of one qubit in the
    "magnetic field" lambda*S(x), with x playing the role of time. It is already
    unitary: no block encoding, no ancilla, no post-selection. One slice of width dx is
        exp(-i lambda dx S.sigma) = V(x) exp(-i lambda dx Z) V(x)^+ ,  V = Rz(phi)Ry(theta).
  * lambda = lambda_0 + dl * sum_k 2^k b_k is linear in the bits of a register, so the
    slice factorises EXACTLY into one Rz and n_lambda ZZ rotations. All 2^n_lambda
    spectral points are processed in superposition with O(n_lambda) gates per slice.
  * Time evolution is the diagonal phase exp(-4i lambda^2 t), a quadratic polynomial in
    the bits: O(n_lambda^2) Z-string rotations. Its depth does NOT depend on t. This is
    the reason to use IST rather than Trotterising the PDE, whose depth grows with t.
  * r = b/a is a ratio of the two spin amplitudes at the same lambda, so measuring the
    spin in X, Y, Z gives it completely. No phase reference (Hadamard test) is needed.

Circuit B: bound states = solitons   (2 + n_blocks qubits)
  * Solitons sit at complex lambda_j, where the evolution is not unitary. Each block M is
    applied through its SVD, M/s0 = U diag(1, s1/s0) V^+, with one "damping" ancilla.
  * A "side" qubit runs the left Jost solution phi and the right one psi in superposition
    to a meeting point x0. There phi = b_j psi, so the state is
    (b_j|0> + |1>)_side (x) psi: a product state whose side qubit directly stores b_j.
    Its purity is a built-in test: Bloch length 1  <=>  a(lambda_j) = 0.
  * Meeting in the middle avoids the exponentially small success probability that
    crossing the whole line would have.

Circuit C: GLM inversion   (n_y + m + 2 qubits)
  * Discretised GLM is A X = B with A = I + iH, H Hermitian. Then
        A^{-1} = int_0^inf e^{-s} e^{-isH} ds ,
    a linear combination of Hamiltonian simulations (LCHS) with total weight exactly 1.
    Compared with HHL there is no phase estimation and no eigenvalue-inversion rotation;
    compared with VQLS there is no optimisation loop or barren plateau.
  * The weights e^{-s} factorise over the bits of s, so PREPARE is just one Ry per ancilla.
  * H anticommutes with Z on its top qubit (chiral symmetry). Hence the controlled
    e^{-isH} needs only CZ gates around UNcontrolled e^{+isH/2}, which avoids the most
    expensive part of an ordinary LCU circuit.
  * With a reference branch added, the post-selected top qubit holds the Jost spinor at
    lambda = 0, which determines S(x,t) by gauge equivalence. So
        S(x,t) = (<X>, <Y>, -<Z>) of ONE qubit: the qubit is the physical spin.
    This avoids the usual linear-solver problem of having to read out a whole vector.

ACCURACY
--------
  * Slices: error O(dx^2), --slices. Spectral grid: --n-lambda, --lambda-max.
  * Radiation (case "pulse") spreads, so its GLM kernel decays slowly: raise --n-y and
    --y-max together for later times, otherwise the error grows with t.
  * Between well-separated solitons ||H|| grows exponentially with the distance and the
    success probability of circuit C drops accordingly; finite-shot runs suffer there first.

HOW MANY SOLITONS
-----------------
  * No limit in the theory, and the qubit number hardly depends on N: circuit B runs once
    per soliton, circuit A is unchanged, circuit C needs log2(quadrature nodes) qubits.
  * The practical limits are (i) solitons that are far apart: ||H|| and hence the number of
    shots grow exponentially with the distance; (ii) resolution: more --n-y and --y-max.
  * Try it:  --case n_soliton --solitons 6

NOISE AND ERROR MITIGATION (needs mitiq, Python 3.11 or 3.12)
-------------------------------------------------------------
  * rem     readout-error mitigation (mitiq.rem). Two calibration circuits, |0..0> and |1..1>,
            give one confusion matrix per qubit; its inverse is applied to the outcomes.
  * zne     zero-noise extrapolation (mitiq.zne). Each circuit is folded, U -> U U^+ U, run at
            several noise strengths and extrapolated to zero noise. The exponential fit uses
            the known infinite-noise limit (the uniform distribution). Numerators and
            denominators of post-selected averages are extrapolated separately.
  * purify  not mitiq but physics: every output qubit is a pure state in theory (for circuit C
            this is |S| = 1), so the measured Bloch vector is rescaled to length 1.
  Recommendation: "rem purify" always (almost free). Add "zne" only with >= 200000 shots:
  extrapolation amplifies shot noise, and with 20000 shots it made the result worse in tests.
  Why not the others: PEC needs a number of shots exponential in the ~200 CNOTs here; dynamical
  decoupling helps only against slow dephasing of idle qubits; Pauli twirling only against
  coherent errors. The noise model below contains neither.

FINDINGS (measured with this script; RMS error per spin component against the direct PDE solver)
--------
  1. Accuracy, exact simulation, default settings
         one soliton            t = 0, 0.5, 1      0.002  0.002  0.002    10 qubits
         two solitons           t = 0, 0.5, 1      0.003  0.004  0.004    13 qubits
         soliton + radiation    t = 0, 0.25, 0.5   0.002  0.002  0.004    12 qubits
     Circuit C itself contributes 0.001-0.0025 (compared with a classical GLM solve).
  2. Number of solitons (all colliding at x = 0 at t = 0), 21 output points, --m-max 8
                       t = 0   0.05    0.1     qubits
         4 solitons    0.005   0.005   0.006   14
         6 solitons    0.004   0.004   0.007   14      (0.004 at t = 0.1 with --m-max 10, 16 qubits)
         8 solitons    0.003   0.010   0.040   14      (error of circuit C: ||H|| reaches 225)
     Three or more solitons need a GLM window of about 11/min Im(lambda) and 16 nodes; with a
     window of 7 the error for 6 solitons was 0.14. For 8 solitons circuit A needs 640 slices
     and 6060 CNOTs.
     The individual lambda_j become extremely sensitive to the slicing (8 solitons: error 0.46
     with 2400 slices, 0.04 with 9600) although S(x,t) stays accurate. A PDE reference with only
     960 points is itself wrong by 0.14 for 8 solitons at t = 0.1, so its grid is now adaptive.
  3. Distance is the real limit. Smallest success probability of circuit C on the output grid
     for solitons spread evenly over -2.5 < x < 2.5 (computed classically):
         N = 2: 2e-6     N = 4: 1e-7     N = 6: 4e-11     N = 8: 1e-13
     For colliding solitons it stays between 4e-2 (N = 1) and 2e-3 (N = 8).
  4. Error mitigation (one soliton, t = 0.5, 5 output points, readout error 0.02; the same
     circuits without noise give 0.012)
         CNOT error  shots     none   rem    rem+zne  rem+purify  rem+zne+purify
         0.001       20000     0.122  0.103  0.084    0.048       0.079
         0.001       200000    0.119  0.093  0.038    0.030       0.017
         0.001       infinite  0.118  0.093  0.037    0.016       0.013
         0.005       infinite  0.374  0.361  0.283    0.057       0.053
     purify is the most effective single step and costs nothing. zne helps only once shot noise
     is small. Finite-shot rows are single runs; a second seed gave the same ranking.
     Caveat: depolarising noise shrinks Bloch vectors almost uniformly, which is the ideal case
     for purify and zne. Real devices will gain less.
  5. Merging slices in which S is (0,0,1) roughly halves circuit A for one soliton (1932 -> 876
     CNOTs) at no loss of accuracy.
  6. Classical comparison (ll_classical.py): the classical IST reaches errors of 1e-5 to 5e-4 in
     1-11 s on one CPU core. It is both faster and more accurate than simulating the circuits.
  7. Not tested: execution on Classiq's servers or on hardware. The Classiq path was checked by
     simulating the generated Qmod text and with a mock of synthesize() and sample().

WHAT IS CLASSICAL, AND WHAT IS NOT CLAIMED
------------------------------------------
  * Locating the zeros lambda_j is done classically (products of 2x2 matrices). Circuit B
    then verifies each zero and measures b_j.
  * r and b_j are measured and then used to build circuit C, i.e. this is a hybrid
    algorithm, not one coherent circuit. The small matrices e^{-isH} (2^(n_y+1) square)
    are compiled classically, as are the blocks of circuit B.
  * The 1D problem is easy classically. This is a demonstration, not a quantum speed-up.

USAGE
-----
  pip install numpy scipy matplotlib pennylane classiq        (classiq only for Classiq)
  pip install mitiq                                           (only for --mitigate rem / zne)

  python ll_ist_quantum.py                                    # PennyLane, exact
  python ll_ist_quantum.py --case two_soliton --times 0 0.4
  python ll_ist_quantum.py --case pulse                       # solitons + radiation
  python ll_ist_quantum.py --case two_soliton --frames 21 --t-max 1
         # 21 evenly spaced times 0..1: one PNG per time, GIFs, a space-time map
         # and the precession of the spins on the unit sphere
  python ll_ist_quantum.py --shots 100000                     # PennyLane, finite shots

  python ll_ist_quantum.py --noise 0.001 --readout-error 0.02 --shots 20000 --mitigate rem purify
  python ll_ist_quantum.py --noise 0.001 --readout-error 0.02 --shots 200000 \
         --compare-mitigation                                # all methods, table + figure

  python ll_rh_quantum.py --case two_soliton                  # Riemann-Hilbert instead of GLM
  python ll_classical.py --case two_soliton                   # same problem on the CPU only
  python ll_ist_quantum.py --draw-circuits                    # store diagrams + OpenQASM

  python ll_ist_quantum.py --backend classiq --dry-run        # build Qmod only, no login
  python -c "import classiq; classiq.authenticate()"          # once
  python ll_ist_quantum.py --backend classiq                  # Classiq cloud simulator
  python ll_ist_quantum.py --backend classiq --classiq-backend ibm/<device> \
         --classiq-config '{"...": "..."}'                    # real hardware
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import expm
from scipy.optimize import newton

try:
    import pennylane as qml
except ImportError:     # ll_classical.py uses the classical functions of this file without it
    qml = None

PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex)


# ============================================================================
# Initial data
# ============================================================================
def soliton_field(x, lams, cs):
    """Exact N-soliton field by Darboux dressing of S = (0,0,1). Returns (len(x), 3)."""
    S = np.einsum("i,jk->ijk", np.ones(len(x)), PAULI[2])
    h = [np.stack([np.exp(-1j * l * x), c * np.exp(1j * l * x)], 1) for l, c in zip(lams, cs)]
    for j, l in enumerate(lams):
        v = h[j] / np.linalg.norm(h[j], axis=1, keepdims=True)
        n_sigma = 2 * np.einsum("ia,ib->iab", v, v.conj()) - np.eye(2)
        G = (l.real * np.eye(2) - 1j * l.imag * n_sigma) / abs(l)
        S = G @ S @ G.conj().transpose(0, 2, 1)
        for k in range(j + 1, len(lams)):
            h[k] = lams[k] / abs(l) * np.einsum("iab,ib->ia", G, h[k]) - h[k]
    return np.einsum("iab,pba->ip", S, PAULI).real / 2


def n_soliton_data(n):
    """n solitons with different speeds and widths, all colliding near x = 0 at t = 0."""
    xi = np.linspace(-1, 1, n) if n > 1 else np.array([0.5])
    eta = 0.8 + 0.4 * (np.arange(n) % 2) + 0.05 * np.arange(n)
    return list(xi + 1j * eta), [1.0] * n


def soliton_data(case, n=3):
    """(lambda_j, c_j) of the pure soliton cases, None for other initial states."""
    return {"soliton": ([0.5 + 0.8j], [1.0]), "n_soliton": n_soliton_data(n),
            "two_soliton": ([0.5 + 0.8j, -0.5 + 1.0j], [0.3, 4.0])}.get(case)


def exact_field(case, n, x, t):
    """Exact S(x,t) of the pure soliton cases (Darboux formula), otherwise None."""
    data = soliton_data(case, n)
    if data is None:
        return None
    return soliton_field(x, data[0], [c * np.exp(-4j * l * l * t) for l, c in zip(*data)])


def initial_field(case, n=3):
    if soliton_data(case, n):
        return lambda x: exact_field(case, n, x, 0.0)

    def pulse(x):  # generic data: one soliton plus radiation
        th, ph = 2.8 / np.cosh(1.3 * x), 1.2 * x
        return np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
    return pulse


# ============================================================================
# Executing a circuit: one circuit description, two backends
# ============================================================================
# (rz, ry) applied to the readout qubit so that a Z measurement measures Z, X, Y
BASES = [(0.0, 0.0), (0.0, -np.pi / 2), (-np.pi / 2, -np.pi / 2)]


def lower(ops):
    """Compile to {RX, RY, RZ, CNOT}. Classiq gets exactly these gates, which also removes
    any ambiguity about the qubit ordering of multi-qubit matrices."""
    tape = qml.tape.QuantumScript(ops)
    (tape,), _ = qml.transforms.decompose(
        tape, gate_set={"RX", "RY", "RZ", "CNOT", "GlobalPhase"}, max_expansion=None)
    bad = {op.name for op in tape.operations} - {"RX", "RY", "RZ", "CNOT", "GlobalPhase"}
    if bad:
        raise RuntimeError(f"gates not compiled: {bad}")
    return simplify([op for op in tape.operations if op.name != "GlobalPhase"])


def simplify(gates):
    """Cancel neighbouring equal CNOTs and merge neighbouring equal rotations, in linear time."""
    out, last = [], {}                  # last[w]: indices of the remaining gates on wire w
    for g in gates:
        wires = [int(w) for w in g.wires]
        tops = {last[w][-1] if last.get(w) else None for w in wires}
        i = tops.pop() if len(tops) == 1 else None
        if i is not None and out[i].name == g.name and list(out[i].wires) == wires:
            angle = 0.0 if g.name == "CNOT" else float(out[i].parameters[0]) + float(g.parameters[0])
            if abs(angle) > 1e-12:
                out[i] = type(g)(angle, wires[0])
            else:
                out[i] = None
                for w in wires:
                    last[w].pop()
            continue
        if g.name != "CNOT" and abs(float(g.parameters[0])) < 1e-12:
            continue
        for w in wires:
            last.setdefault(w, []).append(len(out))
        out.append(g)
    return [g for g in out if g is not None]


def noisy_probabilities(gates, n, p2, endings=((),)):
    """Exact density-matrix simulation of {RX, RY, RZ, CNOT} with depolarising noise:
    probability p2 on each qubit of a CNOT, p2/10 after RX and RY; RZ is virtual (noiseless).
    Same result as PennyLane's default.mixed, but fast enough for folded circuits.
    Returns one probability vector per ending (one-qubit gates appended to the circuit)."""
    def depolarise(p):
        ks = [np.eye(2), *PAULI]
        return sum(c * np.kron(k, k.conj()) for c, k in zip([1 - p] + [p / 3] * 3, ks))
    d1, d2 = depolarise(p2 / 10), depolarise(p2).reshape(2, 2, 2, 2)
    cx = np.eye(4)[[0, 1, 3, 2]]
    pair = np.einsum("acik,bdjl->abcdijkl", d2, d2).reshape(16, 16) @ np.kron(cx, cx)
    rho = np.zeros((2,) * (2 * n), np.complex64)
    rho[(0,) * (2 * n)] = 1
    one = [np.eye(4, dtype=complex) for _ in range(n)]      # pending one-qubit maps

    def apply(M, axes, rho):
        k = len(axes)
        out = np.tensordot(M.astype(np.complex64).reshape((2,) * (2 * k)), rho,
                           axes=(range(k, 2 * k), axes))
        return np.moveaxis(out, range(k), axes)

    def one_qubit(g, one):
        U = qml.matrix(g)
        M = np.kron(U, U.conj())
        one[g.wires[0]] = (M if g.name == "RZ" else d1 @ M) @ one[g.wires[0]]
    for g in gates:
        if g.name != "CNOT":
            one_qubit(g, one)
            continue
        a, b = g.wires
        both = np.einsum("acik,bdjl->abcdijkl", one[a].reshape(2, 2, 2, 2),
                         one[b].reshape(2, 2, 2, 2)).reshape(16, 16)
        rho = apply(pair @ both, (a, b, n + a, n + b), rho)
        one[a] = one[b] = np.eye(4, dtype=complex)
    out = []
    for ending in endings:
        last, final = list(one), rho
        for g in ending:
            one_qubit(g, last)
        for q in range(n):
            final = apply(last[q], (q, n + q), final)
        p = np.clip(np.diagonal(final.reshape(2 ** n, 2 ** n)).real.astype(float), 0, None)
        out.append(p / p.sum())
    return out


def on_each_qubit(p, matrices):
    """Apply one 2x2 matrix per qubit to a probability vector."""
    p = p.reshape((2,) * len(matrices))
    for q, M in enumerate(matrices):
        p = np.moveaxis(np.tensordot(M, p, axes=(1, q)), 0, q)
    return p.ravel()


class Runner:
    """run(ops, n, readout, label, select) executes a circuit in the readout bases Z, X, Y and
    returns select(p), where p has shape (3, 2^n), wire 0 being the most significant bit.
    select must be linear (sums and slices of probabilities), so that error mitigation can be
    applied to exactly the numbers that are used."""

    def __init__(self, args):
        self.a, self.stats, self.dry_run = args, {}, args.dry_run
        self.devices = {}
        self.rng = np.random.default_rng(args.seed)
        self.inverse_confusion = {}
        self.kept = {}      # the largest circuit of each kind, for --draw-circuits

    def run(self, ops, n, readout, label, select):
        result = self._run(ops, n, readout, label, select)
        # among equally large circuits prefer the one with the lowest success probability: for
        # circuit C that is a point inside a soliton instead of the trivial far field
        score = (n, len(ops), -float(np.sum(result)))
        if label not in self.kept or score > self.kept[label][0]:
            self.kept[label] = (score, ops, n, readout)
        return result

    def _run(self, ops, n, readout, label, select):
        s = self.stats.setdefault(label, dict(circuits=0, qubits=0, cnots=0, depth=0))
        s["circuits"] += 1
        s["qubits"] = max(s["qubits"], n)
        # exact PennyLane runs need the compiled form only for the resource table; for n_y >= 4
        # that compilation takes minutes, so it is skipped there
        plain = self.a.backend == "pennylane" and not (self.a.noise or self.a.mitigate)
        cheap = not label.startswith("C") or (self.a.n_y <= 3 and s["circuits"] == 1)
        low = None
        if not plain or cheap:
            low = lower(ops)
            res = qml.tape.QuantumScript(low).specs["resources"]
            s["cnots"] = max(s["cnots"], sum(o.name == "CNOT" for o in low))
            s["depth"] = max(s["depth"], res.depth)
        if "zne" not in self.a.mitigate:
            return select(self._measure(ops if plain else low, n, readout, label))
        from mitiq import zne
        scales = self.a.zne_scales
        folded = zne.construct_circuits(to_cirq(low), scales, zne.scaling.fold_global)
        data = np.array([select(self._measure(from_cirq(c), n, readout, label)) for c in folded])
        limit = select(np.full((3, 2 ** n), 2.0 ** -n))     # value at infinite noise
        out = np.empty(limit.shape)
        for i in np.ndindex(out.shape):
            out[i] = extrapolate(scales, data[(slice(None),) + i], limit[i])
        return out

    def _measure(self, ops, n, readout, label):
        """Probabilities on the chosen backend, with readout mitigation if requested."""
        p = self._execute(ops, n, readout, label)
        if "rem" in self.a.mitigate:
            p = np.array([on_each_qubit(v, self._calibrate(n)) for v in p])
        return p

    def _calibrate(self, n):
        """Inverse confusion matrix of every qubit, from |0..0> and |1..1>. (Tensor product of
        one-qubit matrices: applied qubit by qubit it never needs a 2^n x 2^n matrix.)"""
        if n not in self.inverse_confusion:
            from mitiq import rem
            zero = self._execute([], n, 0, "calibration")[0].reshape((2,) * n)
            one = self._execute([qml.RY(np.pi, q) for q in range(n)], n, 0, "calibration")[0]
            one, inv = one.reshape((2,) * n), []
            for q in range(n):
                rest = tuple(k for k in range(n) if k != q)
                confusion = np.stack([zero.sum(rest), one.sum(rest)], axis=1)
                inv.append(rem.generate_tensored_inverse_confusion_matrix(1, [confusion]))
            self.inverse_confusion[n] = inv
        return self.inverse_confusion[n]

    def _execute(self, ops, n, readout, label):
        if self.a.backend == "classiq":
            return self._classiq(ops, n, readout, label)
        return self._pennylane(ops, n, readout)

    def _pennylane(self, ops, n, readout):
        if self.a.noise:
            endings = [[qml.RZ(rz, readout), qml.RY(ry, readout)] for rz, ry in BASES]
            p = noisy_probabilities(ops, n, self.a.noise, endings)
        else:       # one simulation of the state, then the three readout bases
            if n not in self.devices:
                self.devices[n] = qml.device("lightning.qubit", wires=n)
            state = qml.execute([qml.tape.QuantumScript(list(ops), [qml.state()])], self.devices[n])[0]
            state = np.asarray(state).reshape(2 ** readout, 2, -1)
            turn = [qml.matrix(qml.RY(ry, 0)) @ qml.matrix(qml.RZ(rz, 0)) for rz, ry in BASES]
            p = [np.abs(np.einsum("ab,ibj->iaj", U, state)).ravel() ** 2 for U in turn]
        e = self.a.readout_error
        p = np.array([on_each_qubit(np.asarray(v), [np.array([[1 - e, e], [e, 1 - e]])] * n)
                      for v in p])
        if self.a.shots:
            p = np.array([self.rng.multinomial(self.a.shots, v / v.sum()) for v in p]) / self.a.shots
        return p

    def _classiq(self, low, n, readout, label):
        model = classiq_model(low, n, readout)
        if self.dry_run:  # nothing leaves this computer; continue with PennyLane numbers
            name = "ll_ist_" + label.split()[0]
            if name not in self.stats[next(iter(self.stats))].setdefault("written", set()):
                from classiq import write_qmod
                write_qmod(model, name, decimal_precision=12, symbolic_only=False)
                self.stats[next(iter(self.stats))]["written"].add(name)
                print(f"    wrote {name}.qmod")
            return self._pennylane(low, n, readout)
        from classiq import Preferences, sample, synthesize
        # ZNE inserts U^+ U on purpose, so the compiler must not optimise it away
        folding = "zne" in self.a.mitigate
        prefs = Preferences(transpilation_option="none") if folding else None
        qprog = synthesize(model, preferences=prefs)
        if folding:
            from classiq import export
            want, left = sum(o.name == "CNOT" for o in low), export(qprog).count("cx ")
            if left < want:
                print(f"    WARNING: {want} CNOTs requested, {left} left after synthesis:"
                      " folding was optimised away, do not trust ZNE")
        config = json.loads(self.a.classiq_config) if self.a.classiq_config else None
        frames = sample(qprog, backend=self.a.classiq_backend, config=config,
                        parameters=[{"rz_b": rz, "ry_b": ry} for rz, ry in BASES],
                        num_shots=self.a.shots, run_via_classiq=self.a.run_via_classiq)
        p = np.zeros((3, 2 ** n))
        for i, df in enumerate(frames):
            for bits, c in zip(df["q"], df["counts"]):  # bits[k] belongs to q[k]
                p[i, int("".join(str(int(b)) for b in bits), 2)] += c
        return p / p.sum(1, keepdims=True)


# ---------------------------------------------------------------- mitiq helpers
def to_cirq(gates):
    """mitiq folds Cirq circuits; {RX, RY, RZ, CNOT} translate one to one."""
    import cirq
    make = {"RX": cirq.rx, "RY": cirq.ry, "RZ": cirq.rz}
    q = cirq.LineQubit.range(64)
    return cirq.Circuit(cirq.CNOT(q[g.wires[0]], q[g.wires[1]]) if g.name == "CNOT"
                        else make[g.name](float(g.parameters[0]))(q[g.wires[0]]) for g in gates)


def from_cirq(circuit):
    import cirq
    out = []
    for op in circuit.all_operations():
        w, g = [q.x for q in op.qubits], op.gate
        if isinstance(g, cirq.CXPowGate) and abs(g.exponent) == 1:
            out.append(qml.CNOT(w))
        elif isinstance(g, cirq.XPowGate):
            out.append(qml.RX(g.exponent * np.pi, w[0]))
        elif isinstance(g, cirq.YPowGate):
            out.append(qml.RY(g.exponent * np.pi, w[0]))
        elif isinstance(g, cirq.ZPowGate):
            out.append(qml.RZ(g.exponent * np.pi, w[0]))
        else:
            raise RuntimeError(f"unexpected gate after folding: {op}")
    return out


def extrapolate(scales, values, limit):
    """Exponential decay towards the known infinite-noise limit; linear if the data do not
    look like such a decay (e.g. dominated by shot noise)."""
    from mitiq import zne
    d = values - limit
    decays = np.all(d * d[0] > 0) and abs(d[-1]) < abs(d[0]) and abs(d[0]) > 1e-6
    if decays:
        return zne.combine_results(scales, list(values), lambda x, y:
                                   zne.inference.ExpFactory.extrapolate(x, y, asymptote=limit))
    return zne.combine_results(scales, list(values), zne.inference.LinearFactory.extrapolate)


def bloch_vector(p, purify):
    """p has shape (3, ..., 2): bases Z, X, Y and readout bit. Returns x, y, z, the measured
    length and the post-selection probability."""
    ok = p.sum(-1)
    z, x, y = (p[..., 0] - p[..., 1]) / np.where(ok > 1e-12, ok, np.inf)
    length = np.sqrt(x * x + y * y + z * z)
    if purify:
        x, y, z = (v / np.maximum(length, 1e-12) for v in (x, y, z))
    return x, y, z, length, ok.mean(0)


def classiq_model(low, n, readout):
    """Translate {RX, RY, RZ, CNOT} gates to a Qmod model (runs locally)."""
    from classiq import CX, RX, RY, RZ, CReal, Output, QArray, QBit, allocate, create_model, qfunc

    rotation = {"RX": RX, "RY": RY, "RZ": RZ}

    @qfunc
    def main(rz_b: CReal, ry_b: CReal, q: Output[QArray[QBit]]):
        allocate(n, q)
        for op in low:
            w = [int(i) for i in op.wires]
            if op.name == "CNOT":
                CX(q[w[0]], q[w[1]])
            else:
                rotation[op.name](float(op.parameters[0]), q[w[0]])
        RZ(rz_b, q[readout])
        RY(ry_b, q[readout])
    return create_model(main)


# ============================================================================
# Circuit A: scattering on the real axis + time evolution
# ============================================================================
def circuit_A(S, dx, lam0, dlam, n, L, t):
    """Wires 0..n-1: lambda register (wire 0 = most significant bit); wire n: spin."""
    spin = n
    ops = [qml.Hadamard(k) for k in range(n)]
    # lambda = c0 + sum_k c_k Z_k
    ck = np.array([-dlam * 2 ** (n - 1 - k) / 2 for k in range(n)])
    c0 = lam0 - ck.sum()
    for v, dx in merge_uniform(S, dx):
        th, ph = np.arccos(np.clip(v[2], -1, 1)), np.arctan2(v[1], v[0])
        ops += [qml.RZ(-ph, spin), qml.RY(-th, spin), qml.RZ(2 * dx * c0, spin)]
        ops += [qml.IsingZZ(2 * dx * ck[k], [k, spin]) for k in range(n)]
        ops += [qml.RY(th, spin), qml.RZ(ph, spin)]
    # Phase exp(iP), P = -2 lambda L - 4 lambda^2 t, on spin |1> relative to |0>.
    # Rz(P) = exp(-i P Z/2), with P expanded in the Z_k.
    ops.append(qml.RZ(-2 * L * c0 - 4 * t * (c0 ** 2 + (ck ** 2).sum()), spin))
    for k in range(n):
        ops.append(qml.IsingZZ(-2 * L * ck[k] - 8 * t * c0 * ck[k], [k, spin]))
        if t:
            ops += [qml.MultiRZ(-8 * t * ck[k] * ck[j], [j, k, spin]) for j in range(k)]
    return ops


def merge_uniform(S, dx, tilt=3e-3):
    """Neighbouring slices where S is (0,0,1) up to a tiny tilt become one long slice."""
    out = []
    for v in S:
        flat = np.hypot(v[0], v[1]) < tilt and v[2] > 0
        if flat and out and out[-1][2]:
            out[-1][1] += dx
        else:
            out.append([np.array([0, 0, 1.0]) if flat else v, dx, flat])
    return [(v, width) for v, width, _ in out]


def measure_reflection(runner, S, dx, lam, L, t):
    """r(lambda, t) = b/a and |a|^2 from the spin in three bases."""
    n = int(np.log2(len(lam)))
    ops = circuit_A(S, dx, lam[0], lam[1] - lam[0], n, L, t)
    p = runner.run(ops, n + 1, n, "A scattering+evolution", lambda p: p.reshape(3, -1, 2))
    x, y, z, *_ = bloch_vector(p, "purify" in runner.a.mitigate)
    a2 = np.clip((1 + z) / 2, 1e-3, 1)
    return (x + 1j * y) / 2 / a2, a2


# ============================================================================
# Bound states: classical search, then circuit B
# ============================================================================
def slices(S, lam, dx):
    """exp(-i lam dx S.sigma) for every slice; lam may be complex."""
    return np.cos(lam * dx) * np.eye(2) - 1j * np.sin(lam * dx) * np.einsum("ip,pab->iab", S, PAULI)


def a_of_lambda(S, lam, dx, L):
    lam = np.asarray(lam, complex)
    if lam.ndim == 0:       # one lambda: multiply neighbouring slices pairwise (vectorised)
        M = slices(S, lam, dx)
        while len(M) > 1:
            last = M[-1:] if len(M) % 2 else M[:0]
            M = np.concatenate([M[1::2] @ M[:len(M) - len(M) % 2:2], last])
        return M[0, 0, 0] * np.exp(2j * lam * L)
    v = np.zeros(lam.shape + (2,), complex)
    v[..., 0] = 1
    c, s = np.cos(lam * dx), -1j * np.sin(lam * dx)
    for M in np.einsum("ip,pab->iab", S, PAULI):
        v = c[..., None] * v + s[..., None] * (v @ M.T)
    return v[..., 0] * np.exp(2j * lam * L)


def find_bound_states(S, dx, L, re=(-4, 4), im=(0.03, 3.5)):
    """Zeros of a(lambda) in the upper half plane, checked with the argument principle."""
    s = np.linspace(0, 1, 1500, endpoint=False)
    c = [re[0] + 1j * im[0], re[1] + 1j * im[0], re[1] + 1j * im[1], re[0] + 1j * im[1]]
    path = np.concatenate([c[i] + (c[(i + 1) % 4] - c[i]) * s for i in range(4)])
    arg = np.angle(a_of_lambda(S, np.append(path, path[0]), dx, L))
    winding = int(round(np.sum(np.angle(np.exp(1j * np.diff(arg)))) / (2 * np.pi)))

    X, Y = np.meshgrid(np.linspace(*re, 81), np.geomspace(*im, 41))
    grid = X + 1j * Y
    values, zeros = a_of_lambda(S, grid, dx, L), []

    def deflated(l, a):     # divide out the zeros already found, so that others stand out
        for z in zeros:
            a = a * (l - np.conj(z)) / (l - z)
        return a
    for _ in range(winding + 2):
        found = len(zeros)
        A = np.pad(np.abs(deflated(grid, values)), 1, constant_values=np.inf)
        nb = np.min([np.roll(A, k, (0, 1))[1:-1, 1:-1] for k in
                     [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]], 0)
        for z0 in grid[A[1:-1, 1:-1] <= nb]:
            try:
                z = newton(lambda l: deflated(l, a_of_lambda(S, l, dx, L)), z0 + 1e-4j,
                           tol=1e-11, maxiter=60)
            except (RuntimeError, ZeroDivisionError):
                continue
            inside = re[0] < z.real < re[1] and im[0] < z.imag < im[1]
            is_zero = inside and abs(a_of_lambda(S, z, dx, L)) < 1e-7
            if is_zero and all(abs(z - w) > 1e-5 for w in zeros):
                zeros.append(complex(z))
        if len(zeros) >= winding or len(zeros) == found:
            break
    if winding != len(zeros):
        print(f"    WARNING: found {len(zeros)} zeros but the argument principle gives {winding}")
    return sorted(zeros, key=lambda z: z.real)


def meeting_point(S, lam, dx):
    """Slice index where |phi||psi| (both rescaled) is largest: best success probability."""
    M, N = slices(S, lam, dx), len(S)
    phi, psi = np.zeros(N + 1), np.zeros(N + 1)
    v, w, decay = np.array([1, 0j]), np.array([0j, 1]), np.exp(-lam.imag * dx)
    phi[0] = psi[N] = 1
    for i in range(N):
        v = decay * M[i] @ v
        phi[i + 1] = np.linalg.norm(v)
        w = decay * np.linalg.inv(M[N - 1 - i]) @ w
        psi[N - 1 - i] = np.linalg.norm(w)
    return int(np.clip(np.argmax(phi * psi), 1, N - 1))


def circuit_B(S, lam, dx, n_blocks):
    """Wires: 0 side, 1 spin, 2.. damping ancillas. Returns ops, scale_left / scale_right."""
    M, cut = slices(S, lam, dx), meeting_point(S, lam, dx)
    halves = [list(M[:cut]), [np.linalg.inv(m) for m in M[cut:][::-1]]]
    ops, scale = [qml.Hadamard(0), qml.CNOT([0, 1])], [1.0, 1.0]
    for i in range(n_blocks):
        for side, ms in enumerate(halves):
            B = np.eye(2, dtype=complex)
            for j in np.array_split(np.arange(len(ms)), n_blocks)[i]:
                B = ms[j] @ B
            U, sv, Vh = np.linalg.svd(B)
            scale[side] *= sv[0]
            ops += [qml.ctrl(qml.QubitUnitary(Vh, 1), 0, control_values=[side]),
                    qml.ctrl(qml.RY(2 * np.arccos(min(1, sv[1] / sv[0])), 2 + i),
                             [0, 1], control_values=[side, 1]),
                    qml.ctrl(qml.QubitUnitary(U, 1), 0, control_values=[side])]
    return ops, scale[0] / scale[1]


def measure_bound_state(runner, S, lam, dx, n_blocks):
    ops, ratio = circuit_B(S, lam, dx, n_blocks)
    p = runner.run(ops, 2 + n_blocks, 0, "B bound states",
                   lambda p: p.reshape(3, 2, 2, -1)[..., 0].sum(2))
    x, y, z, length, ok = bloch_vector(p, "purify" in runner.a.mitigate)
    if ok <= 0:
        raise RuntimeError("Circuit B: no shot survived post-selection; increase --shots")
    b = ratio * (x - 1j * y) / max(1 - z, 1e-9)
    return b, length, ok


def a_prime(lams, lam_grid, a2):
    """a'(lambda_j) from the zeros and the measured |a|^2 (trace formula), with a(0) = 1."""
    lams, dl = np.array(lams), lam_grid[1] - lam_grid[0]
    outer = lambda l: np.exp(np.sum(np.log(a2) / (lam_grid - l)) * dl / (2j * np.pi))
    # at lambda = 0 on the real axis the Cauchy integral is principal value + half residue;
    # b(0) = 0 for LL, so the half residue vanishes (grid is symmetric and skips 0)
    norm = np.prod(lams / lams.conj()) * outer(0.0)
    return np.array([np.prod([(l - m) for m in lams if m != l]) / np.prod(l - lams.conj())
                     * outer(l) / norm for l in lams])


# ============================================================================
# Circuit C: GLM inversion with a product-state LCHS
# ============================================================================
class Kernel:
    """GLM kernel F(y,t) = 1/(2 pi) int r e^{i lam y} dlam - i sum_j c_j e^{i lam_j y}."""

    def __init__(self, lam, r_t, lams, b_t, da):
        self.lam, self.r = lam, r_t * (lam[1] - lam[0]) / (2 * np.pi)
        self.lj, self.c = np.array(lams, complex), -1j * np.array(b_t) / np.array(da)

    def __call__(self, y):
        y = np.asarray(y)[..., None]
        return (np.exp(1j * y * self.lam) @ self.r) + (np.exp(1j * y * self.lj) @ self.c)

    def mirrored(self):
        """Kernel of the reflected field S(-x)."""
        k = Kernel.__new__(Kernel)
        k.lam, k.r = -self.lam, self.r_mirror
        k.lj, k.c = -self.lj.conj(), self.c_mirror
        return k


def make_kernels(lam, r, a2, lams, b, da):
    """Kernels for S(x) and for S(-x). Reflection maps lam -> -conj(lam), b_j -> -1/conj(b_j),
    a'_j -> -conj(a'_j) and, on the real axis, a -> conj(a), b -> -b."""
    k = Kernel(lam, r, lams, b, da)
    phase = a_phase(lam, a2, lams)              # a/|a| on the real axis
    k.r_mirror = -k.r * phase ** 2              # -b/conj(a) = -(b/a)(a/conj(a))
    k.c_mirror = -1j * (1 / np.conj(b)) / np.conj(da) if len(lams) else k.c
    return k, k.mirrored()


def a_phase(lam, a2, lams):
    """a/|a| on the grid: Blaschke factors + Hilbert transform of log|a|^2, a(0) = 1."""
    lams, dl, la = np.array(lams, complex), lam[1] - lam[0], np.log(a2)
    d = lam[None, :] - lam[:, None]
    np.fill_diagonal(d, np.inf)
    # alternate-point rule for the principal value: spectrally accurate
    odd = (np.abs(np.subtract.outer(np.arange(len(lam)), np.arange(len(lam)))) % 2) == 1
    pv = (odd * 2 * dl / d) @ la
    phase = np.exp(pv / (2j * np.pi))
    for m in lams:
        phase = phase * (lam - m) / (lam - np.conj(m)) * np.conj(m) / m
    return phase * np.exp(-np.sum(la / lam) * dl / (2j * np.pi))


def glm_system(F, x, y, wy):
    sw = np.sqrt(wy)
    K = sw[:, None] * F(2 * x + y[:, None] + y[None, :]) * sw[None, :]
    H = np.block([[np.zeros_like(K), 1j * K.conj().T], [-1j * K, np.zeros_like(K)]])
    return H, sw * np.conj(F(2 * x + y)), sw


def circuit_C(H, rhs, sw, m, ds):
    """Wires: 0 ref, 1..m LCHS time register (wire 1 = least significant), m+1 top, then y."""
    ny = int(np.log2(len(rhs)))
    ref, anc, top = 0, list(range(1, m + 1)), m + 1
    ywires = list(range(m + 2, m + 2 + ny))
    sys = [top] + ywires
    nb, nw = np.linalg.norm(rhs), np.linalg.norm(sw)
    # Joint input: cos|0>|1>|sw> + sin|1>|0>|rhs>. This angle makes both branches add up
    # to the spinor with the right relative weight.
    th = np.arctan(nb * nw)
    psi = np.zeros((2, 2, len(rhs)), complex)
    psi[0, 1] = np.cos(th) * sw / nw
    psi[1, 0] = np.sin(th) * rhs / max(nb, 1e-300)
    ops = [qml.StatePrep(psi.ravel() / np.linalg.norm(psi), wires=[ref] + sys)]
    # PREPARE sum_k sqrt(e^{-k ds}) |k> : a product state
    angles = [2 * np.arctan(np.exp(-2 ** k * ds / 2)) for k in range(m)]
    ops += [qml.CRY(a, [ref, q]) for a, q in zip(angles, anc)]
    # SELECT e^{-i (k + 1/2) ds H}. Each bit uses
    #   e^{-i s b H} = e^{-i s H/2} . CZ e^{+i s H/2} CZ     (because Z_top H Z_top = -H)
    bits = [(ref, ds / 2)] + [(q, 2 ** k * ds) for k, q in enumerate(anc)]
    ops.append(qml.QubitUnitary(expm(-0.5j * sum(s for _, s in bits) * H), sys))
    for q, s in bits:
        ops += [qml.CZ([q, top]), qml.QubitUnitary(expm(0.5j * s * H), sys), qml.CZ([q, top])]
    # PREPARE^+ , interference of the two branches, overlap with <sw|
    ops += [qml.CRY(-a, [ref, q]) for a, q in zip(angles, anc)]
    ops += [qml.Hadamard(ref), qml.adjoint(qml.MottonenStatePreparation(sw / nw, ywires))]
    return ops, m + 2 + ny, top


def quantum_spin(runner, kernels, x, y, wy, m_max, t_cut):
    """S(x,t) = Bloch vector (X, Y, -Z) of the post-selected top qubit."""
    direct = glm_system(kernels[0], x, y, wy)
    mirror = glm_system(kernels[1], -x, y, wy)
    # integrate from the side on which the kernel is small (better conditioned)
    H, rhs, sw = min(direct, mirror, key=lambda s: np.linalg.norm(s[0], 2))
    mu = np.linalg.norm(H, 2)
    m = int(np.clip(np.ceil(np.log2(t_cut * np.sqrt(1 + mu ** 2) / 0.35)), 3, m_max))
    ops, n, top = circuit_C(H, rhs, sw, m, t_cut / 2 ** m)
    p = runner.run(ops, n, top, "C GLM inversion",
                   lambda p: p.reshape(3, 2 ** (m + 1), 2, -1)[:, 0, :, 0])
    sx, sy, z, _, ok = bloch_vector(p, "purify" in runner.a.mitigate)
    if p.sum(1).min() <= 0:
        return np.full(3, np.nan), 0.0, mu
    return np.array([sx, sy, -z]), ok, mu


def classical_glm(kernels, x, y, wy):
    """Same linear system solved with numpy: separates circuit error from IST error."""
    H, rhs, sw = min(glm_system(kernels[0], x, y, wy), glm_system(kernels[1], -x, y, wy),
                     key=lambda s: np.linalg.norm(s[0], 2))
    X = np.linalg.solve(np.eye(len(H)) + 1j * H, np.append(rhs, 0 * rhs))
    u, wc = sw @ X[:len(sw)], 1 + sw @ X[len(sw):]
    c = np.conj(u) * wc
    return np.array([2 * c.real, 2 * c.imag, abs(wc) ** 2 - abs(u) ** 2]) / (abs(u) ** 2 + abs(wc) ** 2)


# ============================================================================
# Independent reference: direct integration of S_t = S x S_xx
# ============================================================================
def pde_reference(S0, times, half_width=24.0, n=None):
    """4th-order finite differences + RK4. Knows nothing about the IST.
    By default the grid adapts to the steepest slope of the initial state."""
    if n is None:
        fine = np.linspace(-half_width, half_width, 40001)
        slope = np.linalg.norm(np.gradient(S0(fine), fine, axis=0), axis=1).max()
        n = max(960, 2 * int(np.ceil(half_width * slope / 0.4)))
    x = np.linspace(-half_width, half_width, n, endpoint=False)
    dx, S, t, out = x[1] - x[0], S0(x), 0.0, []

    def rhs(S):
        d2 = (-np.roll(S, 2, 0) + 16 * np.roll(S, 1, 0) - 30 * S
              + 16 * np.roll(S, -1, 0) - np.roll(S, -2, 0)) / (12 * dx ** 2)
        return np.cross(S, d2)
    for target in times:
        steps = int(np.ceil((target - t) / (0.35 * dx ** 2)))
        for _ in range(steps):
            h = (target - t) / steps
            k1 = rhs(S)
            k2 = rhs(S + h / 2 * k1)
            k3 = rhs(S + h / 2 * k2)
            S = S + h / 6 * (k1 + 2 * k2 + 2 * k3 + rhs(S + h * k3))
            S /= np.linalg.norm(S, axis=1, keepdims=True)
        t = target
        out.append(S.copy())
    return x, out


# ============================================================================
# Main program
# ============================================================================
def solve(args, inversion=None):
    """inversion: replacement for quantum_spin (used by ll_rh_quantum.py)."""
    S0, L, runner = initial_field(args.case, args.solitons), args.L, Runner(args)
    dx = 2 * L / args.slices
    S = S0(-L + dx * (np.arange(args.slices) + 0.5))
    # circuit B fuses slices classically, so a fine grid costs it no gates
    dxb = 2 * L / args.slices_bound
    Sb = S0(-L + dxb * (np.arange(args.slices_bound) + 0.5))
    n_l = 2 ** args.n_lambda
    dl = 2 * args.lambda_max / n_l
    lam = -args.lambda_max + dl * (np.arange(n_l) + 0.5)
    xs = np.linspace(-args.x_max, args.x_max, args.nx)

    print("[1] bound states (solitons)")
    lams = find_bound_states(Sb, dxb, L)
    if args.backend == "classiq" and not args.dry_run:
        jobs = len(lams) + len(args.times) * (1 + len(xs))
        jobs *= len(args.zne_scales) if "zne" in args.mitigate else 1
        print(f"    Classiq: {jobs} circuits x 3 bases x {args.shots} shots on {args.classiq_backend}")
    b0 = []
    for l in lams:
        b, purity, ok = measure_bound_state(runner, Sb, l, dxb, args.blocks)
        b0.append(b)
        print(f"    lambda = {l:.4f}   b = {b:.4f}   side-qubit Bloch length = {purity:.4f}"
              f"   success prob = {ok:.3f}")
    if not lams:
        print("    none")
        if purity < 0.9:
            print("    WARNING: Bloch length well below 1: not a bound state, or noise / too few shots")
    b0 = np.array(b0)
    # the GLM solution decays like exp(-Im(lambda) y): choose the quadrature window accordingly
    y_max = args.y_max or (np.clip((5.5 if len(lams) < 3 else 11) / min(l.imag for l in lams), 5, 14) if lams else 10.0)
    node, w = np.polynomial.legendre.leggauss(2 ** args.n_y)
    y, wy = y_max * (node + 1) / 2, y_max * w / 2

    results = []
    for t in args.times:
        print(f"[2] t = {t:g}: reflection coefficient and phase evolution")
        r, a2 = measure_reflection(runner, S, dx, lam, L, t)
        print(f"    max |r| = {np.abs(r).max():.4f}")
        b_t = b0 * np.exp(-4j * np.array(lams) ** 2 * t) if lams else b0
        da = a_prime(lams, lam, a2) if lams else b0
        kernels = make_kernels(lam, r, a2, lams, b_t, da)
        print(f"[3] t = {t:g}: {'GLM' if inversion is None else 'Riemann-Hilbert'} inversion at {len(xs)} points")
        q = [(inversion or quantum_spin)(runner, kernels, x, y, wy, args.m_max, args.t_cut) for x in xs]
        results.append(dict(t=t, S=np.array([v[0] for v in q]), p=np.array([v[1] for v in q]),
                            glm=np.array([classical_glm(kernels, x, y, wy) for x in xs])))
        print(f"    success prob = {results[-1]['p'].min():.3f} .. {results[-1]['p'].max():.3f}"
              f"   max ||H|| = {max(v[2] for v in q):.2f}")

    xr, ref = pde_reference(S0, args.times)
    print("\nRMS error per spin component")
    print("      t   circuit vs direct PDE   circuit vs classical GLM")
    for res, R in zip(results, ref):
        res["ref"] = CubicSpline(xr, R)(xs)
        e = [np.sqrt(np.nanmean((res["S"] - res[k]) ** 2)) for k in ("ref", "glm")]
        res["err"] = e[0]
        print(f"  {res['t']:5.2f}   {e[0]:21.2e}   {e[1]:24.2e}")
    if args.mitigate:
        print("\nError mitigation: " + ", ".join(args.mitigate)
              + (f"; ZNE runs each circuit at noise scales {args.zne_scales}" if "zne" in args.mitigate else ""))
    print("\nCircuit resources after compiling to RX, RY, RZ, CNOT (3 measurement bases each)")
    for k, s in runner.stats.items():
        note = "" if args.backend == "classiq" or args.noise or args.mitigate else "  (CNOTs, depth: first circuit)" if k[0] == "C" else "  (CNOTs, depth: largest)"
        print(f"  {k:24s} circuits {s['circuits']:4d}  qubits {s['qubits']:3d}"
              f"  CNOTs {s['cnots'] or 'n/a':>6}  depth {s['depth'] or 'n/a':>6}{note}")
    if args.draw_circuits:
        draw_circuits(runner, args)
    return xs, results, (xr, ref)


def plot(xs, results, reference, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xr, ref = reference
    pick = np.unique(np.linspace(0, len(results) - 1, min(4, len(results))).round().astype(int))
    results, ref = [results[i] for i in pick], [ref[i] for i in pick]  # at most 4 columns
    fig, ax = plt.subplots(3, len(results), figsize=(4.2 * len(results), 6.6),
                           sharex=True, sharey=True, squeeze=False)
    for j, (res, R) in enumerate(zip(results, ref)):
        for i, name in enumerate(["$S_x$", "$S_y$", "$S_z$"]):
            ax[i, j].plot(xr, R[:, i], color="0.55", lw=2, label="direct PDE solver")
            ax[i, j].plot(xs, res["S"][:, i], "o", color="#1f5fa8", ms=4,
                          label=getattr(args, "method_label", "quantum IST"))
            ax[i, j].set_xlim(xs[0], xs[-1])
            ax[i, j].set_ylim(-1.1, 1.1)
            ax[i, 0].set_ylabel(name)
        ax[0, j].set_title(f"t = {res['t']:g}")
        ax[2, j].set_xlabel("x")
    ax[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(args.output + ".png", dpi=150)
    plt.close(fig)


def plot_frames(xs, results, reference, args):
    """One PNG per time, an animated GIF of all of them, and a space-time map."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    xr, ref = reference
    ts = np.array([res["t"] for res in results])
    cmap, norm = plt.get_cmap("viridis"), Normalize(-1, 1)

    def frame(k):
        res, R = results[k], ref[k]
        fig = plt.figure(figsize=(8, 8))
        fig.suptitle(f"Landau-Lifshitz spin field, {args.case.replace('_', ' ')}, t = {res['t']:.3f}")
        # top: the spins themselves, measured on the quantum circuit
        ax = fig.add_axes([0.0, 0.47, 0.88, 0.48], projection="3d")
        V, zero = np.nan_to_num(res["S"]), np.zeros(len(xs))
        ax.plot(xs, zero, zero, color="0.6", lw=1, clip_on=False)
        ax.quiver(xs, zero, zero, *V.T, colors=cmap(norm(V[:, 2])), lw=1.8,
                  arrow_length_ratio=0.25, clip_on=False)
        ax.set(xlim=(xs[0], xs[-1]), ylim=(-1, 1), zlim=(-1, 1), xlabel="x")
        ax.set_yticks([-1, 0, 1], [])
        ax.set_zticks([-1, 0, 1], [])
        ax.set_box_aspect((4, 1.2, 1.2), zoom=1.5)
        ax.view_init(elev=18, azim=-72)
        fig.colorbar(plt.cm.ScalarMappable(norm, cmap), cax=fig.add_axes([0.9, 0.58, 0.018, 0.27]),
                     label="$S_z$")
        # bottom: components against the independent PDE solution
        ax = fig.add_axes([0.09, 0.07, 0.88, 0.41])
        for i, (name, color) in enumerate(zip("xyz", ["#0072b2", "#d55e00", "#009e73"])):
            ax.plot(xr, R[:, i], color=color, lw=1.5, alpha=0.6)
            ax.plot(xs, res["S"][:, i], "o", color=color, ms=4, label=f"$S_{name}$")
        ax.set(xlim=(xs[0], xs[-1]), ylim=(-1.1, 1.45), xlabel="x", ylabel="spin component")
        ax.legend(frameon=False, ncol=3, loc="upper left")
        ax.text(0.99, 0.96, f"dots: {getattr(args, 'method_label', 'quantum IST')}, lines: direct PDE solver", transform=ax.transAxes,
                ha="right", va="top", fontsize=9, color="0.35")
        return fig

    folder = Path(args.output + "_frames")
    save_frames(folder, args.output + ".gif", ts, frame, args.frame_ms)

    # space-time map; each row is one computed time, nothing is interpolated
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True, layout="constrained")
    for i, ax in enumerate(axes):
        im = ax.pcolormesh(xs, ts, [res["S"][:, i] for res in results], shading="nearest",
                           cmap="RdBu_r" if i < 2 else "viridis", vmin=-1, vmax=1)
        ax.set(title=f"$S_{'xyz'[i]}$", xlabel="x")
        fig.colorbar(im, ax=ax)
    axes[0].set_ylabel("t")
    fig.savefig(args.output + "_spacetime.png", dpi=150)
    plt.close(fig)
    print(f"Saved {len(ts)} frames in {folder}/, {args.output}.gif and {args.output}_spacetime.png")


def to_qasm(gates, n, readout, comment):
    """Complete circuit as OpenQASM 2.0. q[0] is wire 0; c[k] is the outcome of q[k]."""
    lines = [f"// {c}" for c in comment] + ["OPENQASM 2.0;", 'include "qelib1.inc";',
                                            f"qreg q[{n}];", f"creg c[{n}];"]
    for g in gates:
        if g.name == "CNOT":
            lines.append(f"cx q[{g.wires[0]}],q[{g.wires[1]}];")
        else:
            lines.append(f"{g.name.lower()}({float(g.parameters[0]):.15g}) q[{g.wires[0]}];")
    lines += [f"// for <X>: ry(-pi/2) q[{readout}];   for <Y>: rz(-pi/2) q[{readout}]; ry(-pi/2) q[{readout}];",
              "measure q -> c;"]
    return "\n".join(lines) + "\n"


EXTRA_DRAWINGS = {}     # circuit letter -> function(n, args) giving (wire names, gates, title)


def draw_circuits(runner, args):
    """Diagram (PNG) and full gate list (OpenQASM) of the circuits that were executed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = Path(args.output + "_circuits")
    folder.mkdir(parents=True, exist_ok=True)
    for label, (_, ops, n, readout) in sorted(runner.kept.items()):
        kind, shown = label[0], list(ops)
        if kind == "A":
            nl = n - 1
            names = [f"$\\lambda$ bit {nl - 1 - k}" for k in range(nl)] + ["spin"]
            size = nl + 5                                        # gates per slice
            tail = 1 + nl + (nl * (nl - 1) // 2 if any(o.name == "MultiRZ" for o in ops) else 0)
            count = (len(ops) - nl - tail) // size
            mid = nl + size * (count // 2)
            shown = ops[:nl] + ops[mid:mid + size] + [qml.Barrier(range(n))] + ops[-tail:]
            title = (f"Circuit A: scattering and time evolution. Shown: Hadamards, ONE of {count} slices, "
                     "then (after the barrier) the phase $-2\\lambda L-4\\lambda^2t$")
        elif kind == "B":
            names = ["side", "spin"] + [f"damping {k + 1}" for k in range(n - 2)]
            title = (f"Circuit B: bound state. {n - 2} blocks per side (side = 0: left, 1: right solution); "
                     "keep runs with all damping qubits = 0")
        elif kind in EXTRA_DRAWINGS:
            names, shown, title = EXTRA_DRAWINGS[kind](n, args)
        else:
            ny = args.n_y
            m = n - 2 - ny
            names = (["reference"] + [f"time bit {k}" for k in range(m)] + ["output spin"]
                     + [f"y bit {ny - 1 - k}" for k in range(ny)])
            title = ("Circuit C: GLM inversion. Unitaries U = $e^{-i\\theta H}$; keep runs with every qubit "
                     "except the output spin = 0")
        tape = qml.tape.QuantumScript([qml.map_wires(o, dict(enumerate(names))) for o in shown],
                                      [qml.probs(wires=names)])
        fig, ax = qml.drawer.tape_mpl(tape, wire_order=names, show_all_wires=True, style="black_white",
                                      decimals=None)
        ax.set_title(f"{title}\nReadout qubit: {names[readout]}, measured in the Z, X and Y basis",
                     fontsize=16, loc="left")
        fig.savefig(folder / f"circuit_{kind}.png", dpi=80, bbox_inches="tight")
        plt.close(fig)
        if kind == "C" and args.n_y > 3:
            print("    circuit_C.qasm skipped: compiling 5-qubit unitaries takes minutes (n_y > 3)")
            continue
        low = lower(ops)
        note = [f"Circuit {label}, case {args.case}, complete (all slices), without error mitigation",
                "qubits: " + ", ".join(f"q[{i}] = {v.replace('$', '').replace(chr(92), '')}"
                                       for i, v in enumerate(names)),
                f"{sum(o.name == 'CNOT' for o in low)} CNOTs, {len(low)} gates"]
        (folder / f"circuit_{kind}.qasm").write_text(to_qasm(low, n, readout, note))
    print(f"Saved circuit diagrams and OpenQASM files in {folder}/")


def compare_mitigation(args, inversion=None):
    """Same noisy problem with different mitigation; table and figure."""
    import contextlib
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    settings = [("no mitigation", []), ("rem", ["rem"]), ("rem + zne", ["rem", "zne"]),
                ("rem + purify", ["rem", "purify"]), ("rem + zne + purify", ["rem", "zne", "purify"])]
    runs, noise = [], (args.noise, args.readout_error, args.shots)
    for name, methods in [("noiseless circuit", None)] + settings:
        args.mitigate = methods or []
        args.noise, args.readout_error, args.shots = noise if methods is not None else (0, 0, None)
        with contextlib.redirect_stdout(io.StringIO()):
            xs, results, (xr, ref) = solve(args, inversion)
        runs.append((name, results))
        print(f"  {name:20s} RMS error vs direct PDE: "
              + "  ".join(f"t={r['t']:g}: {r['err']:.4f}" for r in results), flush=True)
    args.noise, args.readout_error, args.shots = noise
    fig, ax = plt.subplots(3, len(settings), figsize=(3 * len(settings), 6.4), sharex=True,
                           sharey=True, layout="constrained")
    for j, (name, results) in enumerate(runs[1:]):
        for i in range(3):
            ax[i, j].plot(xr, ref[-1][:, i], color="0.55", lw=2, label="direct PDE solver")
            ax[i, j].plot(xs, results[-1]["S"][:, i], "o", color="#1f5fa8", ms=5, label="noisy circuit")
            ax[i, j].set(xlim=(xs[0] - 0.2, xs[-1] + 0.2), ylim=(-1.15, 1.15))
            ax[i, 0].set_ylabel(f"$S_{'xyz'[i]}$")
        ax[0, j].set_title(f"{name}\nRMS error {results[-1]['err']:.3f}", fontsize=10)
        ax[2, j].set_xlabel("x")
    ax[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle(f"t = {args.times[-1]:g}, CNOT error {args.noise:g} per qubit, "
                 f"readout error {args.readout_error:g}, {args.shots or 'infinitely many'} shots")
    fig.savefig(args.output + "_mitigation.png", dpi=150)
    print(f"Saved {args.output}_mitigation.png")


SPHERE_VIEW = dict(elev=24, azim=35)


def draw_sphere(ax, title):
    """Empty unit sphere. Whatever lies behind it is drawn faintly (see on_sphere)."""
    ax.set_proj_type("ortho")
    ax.view_init(**SPHERE_VIEW)
    ax.set_box_aspect((1, 1, 1), zoom=1.3)
    ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
    ax.text2D(0.5, 1.0, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=10)
    ax.set_axis_off()
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 49), np.linspace(0, np.pi, 25))
    ax.plot_surface(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="0.85",
                    alpha=0.18, lw=0, shade=False, zorder=1)
    a = np.linspace(0, 2 * np.pi, 121)
    c, s, o = np.cos(a), np.sin(a), 0 * a
    for ring in ([c, s, o], [c, o, s], [o, c, s]):
        on_sphere(ax, np.array(ring).T, color="0.6", lw=0.7)
    for i, name in enumerate("xyz"):
        e = np.eye(3)[i]
        ax.plot(*np.outer([1, 1.15], e).T, color="0.4", lw=1, zorder=4)
        ax.text(*(1.28 * e), f"$S_{name}$", ha="center", va="center", fontsize=9)


def in_front(P):
    e, a = np.radians([SPHERE_VIEW["elev"], SPHERE_VIEW["azim"]])
    return P @ [np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)] >= 0


def dots_on_sphere(ax, P, **style):
    """Points on the sphere: solid on the visible side, faint on the far side."""
    front = in_front(P)
    values = style.pop("c", None)
    for side in (False, True):
        if (front == side).any():
            c = {} if values is None else dict(c=np.asarray(values)[front == side])
            ax.scatter(*P[front == side].T, **c, **style, depthshade=False,
                       alpha=1.0 if side else 0.35, zorder=5 if side else 0)


def on_sphere(ax, P, **style):
    """Curve on the sphere: solid on the visible side, faint on the far side."""
    front = in_front(P)
    for visible in (False, True):
        # also keep the point before each run, so that the two parts join at a crossing
        keep = front == visible
        keep = keep | np.append(keep[1:], False)
        Q = np.where(keep[:, None], P, np.nan)
        ax.plot(*Q.T, **style, alpha=1.0 if visible else 0.25, zorder=3 if visible else 0)


def plot_sphere(xs, results, args):
    """Precession of S(x,t) on the unit sphere: PNG per time, GIF, and a static summary."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    ts = np.array([res["t"] for res in results])
    S = np.array([res["S"] for res in results])                     # (time, x, component)
    # smooth guide lines from the direct PDE solver: 8 sub-steps between frames
    fine_t = np.interp(np.arange(8 * (len(ts) - 1) + 1) / 8, np.arange(len(ts)), ts)
    xr, ref = pde_reference(initial_field(args.case, args.solitons), fine_t)
    ref = np.array(ref)
    ref_at = np.stack([[np.interp(xs, xr, R[:, i]) for i in range(3)] for R in ref])
    ref_at = ref_at.transpose(0, 2, 1)                              # (fine time, x, component)
    sites = sorted({int(np.argmin(abs(xs - x))) for x in args.sphere_x})
    colors = ["#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9", "#000000"]
    color = {j: colors[i % len(colors)] for i, j in enumerate(sites)}
    near = (xr >= xs[0]) & (xr <= xs[-1])
    norm, cmap = Normalize(xs[0], xs[-1]), plt.get_cmap("coolwarm")

    def frame(k):
        fig = plt.figure(figsize=(10, 5.6))
        fig.suptitle(f"Spin precession, {args.case.replace('_', ' ')}, t = {ts[k]:.3f}")
        ax = fig.add_axes([0.0, 0.08, 0.47, 0.8], projection="3d", computed_zorder=False)
        draw_sphere(ax, "spins at fixed x, with their path so far")
        for j in sites:
            on_sphere(ax, ref_at[:8 * k + 1, j], color=color[j], lw=1.6)
            dots_on_sphere(ax, S[:k + 1, j], color=color[j], s=10)
            ax.quiver(0, 0, 0, *np.nan_to_num(S[k, j]), color=color[j], lw=2.2,
                      arrow_length_ratio=0.12, zorder=5)
            ax.plot([], [], color=color[j], lw=2.2, label=f"x = {xs[j]:g}")
        fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=len(sites),
                   frameon=False, bbox_to_anchor=(0.235, 0.02), columnspacing=1.0, handlelength=1.2)
        ax = fig.add_axes([0.47, 0.08, 0.47, 0.8], projection="3d", computed_zorder=False)
        draw_sphere(ax, "all spins at this time (curve from x = %g to %g)" % (xs[0], xs[-1]))
        on_sphere(ax, ref[8 * k][near], color="0.45", lw=1.2)
        dots_on_sphere(ax, S[k], c=xs, cmap=cmap, norm=norm, s=22, edgecolors="0.3", linewidths=0.4)
        fig.colorbar(plt.cm.ScalarMappable(norm, cmap), label="x",
                     cax=fig.add_axes([0.935, 0.25, 0.013, 0.5]))
        return fig

    folder = Path(args.output + "_sphere_frames")
    save_frames(folder, args.output + "_sphere.gif", ts, frame, args.frame_ms)

    # static summary: one sphere per position, complete path from 0 to t
    fig = plt.figure(figsize=(3 * len(sites) + 0.6, 3.6))
    width, tn = 0.93 / len(sites), Normalize(ts[0], ts[-1])
    for i, j in enumerate(sites):
        ax = fig.add_axes([i * width, 0.02, width, 0.8], projection="3d", computed_zorder=False)
        draw_sphere(ax, f"x = {xs[j]:g}")
        on_sphere(ax, ref_at[:, j], color="0.45", lw=1.2)
        dots_on_sphere(ax, S[:, j], c=ts, cmap="plasma", norm=tn, s=22, edgecolors="0.3",
                       linewidths=0.4)
        ax.quiver(0, 0, 0, *np.nan_to_num(S[0, j]), color="0.3", lw=1.8, arrow_length_ratio=0.12,
                  zorder=4)
    fig.colorbar(plt.cm.ScalarMappable(tn, "plasma"), label="t",
                 cax=fig.add_axes([0.94, 0.2, 0.012, 0.6]))
    fig.suptitle(f"Path of each spin (arrow: t = 0; dots: {getattr(args, 'method_label', 'quantum IST')}; "
                 "line: direct PDE solver)",
                 fontsize=10)
    fig.savefig(args.output + "_sphere.png", dpi=150)
    plt.close(fig)
    print(f"Saved {len(ts)} frames in {folder}/, {args.output}_sphere.gif and {args.output}_sphere.png")


def save_frames(folder, gif, ts, make_figure, frame_ms):
    """Write one PNG per time and combine them into a GIF."""
    import matplotlib.pyplot as plt
    from PIL import Image
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("frame_[0-9][0-9][0-9]_t*.png"):  # frames of an earlier run
        old.unlink()
    images = []
    for k, t in enumerate(ts):
        fig = make_figure(k)
        path = folder / f"frame_{k:03d}_t{t:.3f}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        with Image.open(path) as im:
            images.append(im.convert("RGB").quantize(128))
    images[0].save(gif, save_all=True, append_images=images[1:], loop=0,
                   duration=[frame_ms] * (len(images) - 1) + [4 * frame_ms])


def parse_args(argv=None, extend=None):
    p = argparse.ArgumentParser(description="Landau-Lifshitz equation via quantum inverse scattering")
    p.add_argument("--backend", choices=["pennylane", "classiq"], default="pennylane")
    p.add_argument("--case", choices=["soliton", "two_soliton", "n_soliton", "pulse"], default="soliton")
    p.add_argument("--solitons", type=int, default=3, help="number of solitons for --case n_soliton")
    p.add_argument("--times", type=float, nargs="+", help="increasing, >= 0")
    p.add_argument("--frames", type=int, help="visualise this many evenly spaced times from 0 to t-max")
    p.add_argument("--t-max", type=float, help="last time for --frames; default 1 (pulse: 0.5, n_soliton: 0.1)")
    p.add_argument("--sphere-x", type=float, nargs="+", default=[-2, -1, 0, 1, 2],
                   help="positions x whose precession is drawn on the sphere (with --frames)")
    p.add_argument("--frame-ms", type=int, default=250, help="GIF: milliseconds per frame")
    p.add_argument("--shots", type=int, help="per basis; default exact (PennyLane) / 20000 (Classiq)")
    p.add_argument("--nx", type=int, help="number of output points x")
    p.add_argument("--x-max", type=float, default=5.0)
    p.add_argument("--L", type=float, default=10.0, help="scattering domain [-L, L]")
    p.add_argument("--slices", type=int, help="x slices in circuit A")
    p.add_argument("--slices-bound", type=int, help="x slices for the bound states (no gate cost)")
    p.add_argument("--n-lambda", type=int, help="qubits of the spectral register")
    p.add_argument("--lambda-max", type=float, default=5.0)
    p.add_argument("--n-y", type=int, help="qubits for the GLM quadrature nodes")
    p.add_argument("--y-max", type=float, help="GLM window; default 5.5 / min Im(lambda_j)")
    p.add_argument("--m-max", type=int, help="maximum LCHS ancillas")
    p.add_argument("--t-cut", type=float, default=7.0, help="cut-off of the LCHS integral")
    p.add_argument("--blocks", type=int, default=3, help="damping ancillas in circuit B")
    p.add_argument("--draw-circuits", action="store_true",
                   help="store a diagram and the OpenQASM code of circuits A, B and C")
    p.add_argument("--noise", type=float, default=0.0,
                   help="PennyLane: depolarising probability per qubit and CNOT (1/10 for RX, RY)")
    p.add_argument("--readout-error", type=float, default=0.0, help="PennyLane: bit-flip probability at readout")
    p.add_argument("--mitigate", nargs="*", choices=["rem", "zne", "purify"], default=[])
    p.add_argument("--zne-scales", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    p.add_argument("--compare-mitigation", action="store_true", help="table and figure of all methods")
    p.add_argument("--classiq-backend", default="simulator", help="'simulator' or provider/device")
    p.add_argument("--classiq-config", help="provider settings as JSON")
    p.add_argument("--run-via-classiq", action="store_true", help="bill hardware to the Classiq budget")
    p.add_argument("--dry-run", action="store_true",
                   help="with --backend classiq: build Qmod models, evaluate them in PennyLane")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--output", default="ll_ist_result")
    finish = extend(p) if extend else None
    a = p.parse_args(argv)
    if {"rem", "zne"} & set(a.mitigate) or a.compare_mitigation:
        try:
            import mitiq  # noqa: F401
        except ImportError:
            p.error("this needs mitiq (Python 3.11 or 3.12): pip install mitiq")
    if len(a.zne_scales) < 2 or min(a.zne_scales) < 1 or a.zne_scales != sorted(set(a.zne_scales)):
        p.error("--zne-scales needs at least two increasing values >= 1")
    if a.backend == "classiq" and not a.dry_run and (a.noise or a.readout_error):
        p.error("--noise and --readout-error simulate noise in PennyLane; use --dry-run or drop them")
    if a.compare_mitigation and (a.backend != "pennylane" or not (a.noise or a.readout_error)):
        p.error("--compare-mitigation needs the PennyLane backend with --noise and/or --readout-error")
    noisy = a.noise or a.readout_error or a.mitigate
    small = a.backend == "classiq" or noisy   # fewer and shallower circuits for the cloud
    # radiation or many solitons: slowly decaying GLM kernel, more nodes
    many = a.solitons if a.case == "n_soliton" else 0   # colliding solitons are steep
    pulse = a.case == "pulse" or (a.case == "n_soliton" and a.solitons > 2)
    if a.t_max is not None and a.frames is None:
        p.error("--t-max needs --frames")
    if a.frames is not None:
        if a.times is not None:
            p.error("use either --times or --frames/--t-max")
        a.t_max = (0.1 if many else 0.5 if pulse else 1.0) if a.t_max is None else a.t_max
        if a.frames < 2 or a.t_max <= 0:
            p.error("--frames must be >= 2 and --t-max > 0")
        a.times = [float(t) for t in np.linspace(0, a.t_max, a.frames)]
    for key, big, little in [("times", [0.0, 0.05, 0.1] if many else [0.0, 0.25, 0.5] if pulse else [0.0, 0.5, 1.0],
                              [0.0] if many else [0.5]), ("nx", 41, 9), 
                             ("slices", max(160, 80 * many), max(64, 40 * many)),
                             ("slices_bound", max(480, 1200 * many), max(480, 1200 * many)),
                             ("n_lambda", 6, 4), ("n_y", 4 if pulse else 3, 3 if pulse else 2), ("m_max", 8, 5),
                             ("shots", None, 20000 if a.backend == "classiq" else None)]:
        if getattr(a, key) is None:
            setattr(a, key, little if small else big)
    if a.times != sorted(a.times) or a.times[0] < 0:
        p.error("--times must be increasing and >= 0")
    if finish:
        finish(a, small)
    return a


def main(extend=None, inversion=None):
    args = parse_args(extend=extend)
    if qml is None:
        raise SystemExit("PennyLane is missing: pip install pennylane   (ll_classical.py works without it)")
    np.random.seed(args.seed)
    start = time.time()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    if args.compare_mitigation:
        return compare_mitigation(args, inversion)
    xs, results, reference = solve(args, inversion)
    np.savez(args.output + ".npz", x=xs, t=args.times, S=[r["S"] for r in results],
             S_reference=[r["ref"] for r in results], success=[r["p"] for r in results])
    plot(xs, results, reference, args)
    print(f"\nSaved {args.output}.npz and {args.output}.png   ({time.time() - start:.0f} s)")
    if args.frames:
        plot_frames(xs, results, reference, args)
        plot_sphere(xs, results, args)


if __name__ == "__main__":
    main()
